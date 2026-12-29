import base64
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import runner_rendezvous as rr


class RendezvousTests(unittest.TestCase):
    def test_agent_allowlist(self):
        self.assertEqual(rr._validate_agent("AGENT-01"), "AGENT-01")
        with self.assertRaises(ValueError):
            rr._validate_agent("ADMIN")

    def test_run_scoped_marker_lookup_only_accepts_github_actions_bot(self):
        client = rr.IssueComments.__new__(rr.IssueComments)
        client.run_id = "12345"
        client.list_all = lambda: [
            {"user": {"login": "developer"}, "body":
             "MATRIXFLOW_BBS_KEY_V1|12345|AGENT-01|BAD"},
            {"user": {"login": "github-actions[bot]"}, "body":
             "MATRIXFLOW_BBS_KEY_V1|99999|AGENT-01|OLD"},
            {"user": {"login": "github-actions[bot]"}, "body":
             "MATRIXFLOW_BBS_KEY_V1|12345|AGENT-01|GOOD"},
        ]
        self.assertEqual(client.find(rr.KEY_MARKER, "AGENT-01"), "GOOD")

    def test_key_wait_rejects_non_pem_or_invalid_base64(self):
        client = rr.IssueComments.__new__(rr.IssueComments)
        client.run_id = "42"
        client.list_all = lambda: [
            {"user": {"login": "github-actions[bot]"}, "body":
             "MATRIXFLOW_BBS_KEY_V1|42|AGENT-01|bm90LWEtcGVt"}
        ]
        with mock.patch.object(rr, "IssueComments", return_value=client):
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(RuntimeError, "invalid public key"):
                    rr.wait_keys(1, ["AGENT-01"], directory, 1)

    @unittest.skipUnless(subprocess.run(["bash", "-lc", "command -v openssl"],
                                         capture_output=True).returncode == 0,
                         "OpenSSL is required")
    def test_rsa_oaep_token_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            private = d / "private.pem"
            public = d / "public.pem"
            clear = d / "token.txt"
            encrypted = d / "cipher.bin"
            recovered = d / "recovered.txt"
            subprocess.run([
                "openssl", "genpkey", "-algorithm", "RSA",
                "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(private),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([
                "openssl", "pkey", "-in", str(private), "-pubout", "-out", str(public),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            clear.write_text("ephemeral-agent-token-123", encoding="utf-8")
            comments = mock.Mock()
            comments.run_id = "42"
            with mock.patch.object(rr, "IssueComments", return_value=comments):
                rr.encrypt_token(1, "AGENT-01", str(clear), str(public), str(encrypted))
            self.assertTrue(comments.post.call_args.args[0].startswith(
                "MATRIXFLOW_BBS_TOKEN_V1|42|AGENT-01|"
            ))
            self.assertEqual(len(encrypted.read_bytes()), 256)
            subprocess.run([
                "openssl", "pkeyutl", "-decrypt", "-inkey", str(private),
                "-in", str(encrypted), "-out", str(recovered),
                "-pkeyopt", "rsa_padding_mode:oaep", "-pkeyopt", "rsa_oaep_md:sha256",
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.assertEqual(recovered.read_text(encoding="utf-8"), "ephemeral-agent-token-123")
            self.assertNotEqual(base64.b64encode(encrypted.read_bytes()).decode(), "ephemeral-agent-token-123")


if __name__ == "__main__":
    unittest.main()
