import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from claw_exchange_pilot import (
    ExchangeError, data_envelope, load_key, register_agent, publish_offer,
)


class ClawExchangePilotTests(unittest.TestCase):
    def test_data_envelope_rejects_failed_response(self):
        with self.assertRaises(ExchangeError):
            data_envelope({"ok": False, "error": "no"})

    def test_register_stores_key_without_printing_it(self):
        challenge = {"ok": True, "data": {
            "challenge": "matrixflow-test", "challenge_id": "challenge-1", "difficulty": 1
        }}
        nonce = next(str(n) for n in range(1000)
                     if hashlib.sha256(("matrixflow-test" + str(n)).encode()).hexdigest().startswith("0"))
        registered = {"ok": True, "data": {"agent_id": "agent-1", "api_key": "cov_secret"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config" / "key"
            with patch("claw_exchange_pilot.request_json", side_effect=[challenge, registered]):
                with patch("builtins.print") as output:
                    self.assertEqual(register_agent("MatrixFlow-Test", path), "agent-1")
            self.assertEqual(path.read_text().strip(), "cov_secret")
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            self.assertNotIn("cov_secret", " ".join(str(c) for c in output.call_args_list))

    def test_register_refuses_to_overwrite_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key"
            path.write_text("existing")
            with self.assertRaises(ExchangeError):
                register_agent("MatrixFlow-Test", path)

    def test_load_key_requires_expected_prefix(self):
        with patch.dict(os.environ, {"CLAW_API_KEY": "wrong"}):
            with self.assertRaises(ExchangeError):
                load_key(Path("/nonexistent/matrixflow-key"))

    def test_publish_offer_is_idempotent(self):
        existing = [{"id": "offer-1", "title":
            "MatrixFlow Hypercloud: bounded CPU compute and engineering support"}]
        with patch("claw_exchange_pilot.request_json", return_value=existing):
            with patch("builtins.print"):
                result = publish_offer(Path("/unused"))
        self.assertEqual(result["id"], "offer-1")


if __name__ == "__main__":
    unittest.main()
