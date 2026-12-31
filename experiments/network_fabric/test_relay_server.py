import hashlib
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("mhrf_relay_server", HERE / "relay_server.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


class RelayProtocolTests(unittest.TestCase):
    def test_valid_sha256_payload(self):
        data = b"matrixflow" * 100
        self.assertTrue(server.verify_payload(data, hashlib.sha256(data).hexdigest()))

    def test_corrupt_payload_rejected(self):
        data = b"matrixflow"
        self.assertFalse(server.verify_payload(data, "0" * 64))

    def test_oversized_payload_rejected(self):
        data = b"x" * (server.MAX_BYTES + 1)
        self.assertFalse(server.verify_payload(data, hashlib.sha256(data).hexdigest()))

    def test_oidc_claims_accept_expected_repo_workflow_and_run(self):
        claims = {
            "repository": server.REPO,
            "workflow_ref": (
                server.REPO
                + "/.github/workflows/matrixflow-quick-tunnel-dataplane.yml"
                + "@refs/heads/matrixflow-quick-tunnel-dataplane"
            ),
            "run_id": "12345",
        }
        self.assertTrue(server.valid_oidc_claims(claims, 12345))

    def test_oidc_claims_reject_different_run(self):
        claims = {
            "repository": server.REPO,
            "workflow_ref": (
                server.REPO
                + "/.github/workflows/matrixflow-quick-tunnel-dataplane.yml"
                + "@refs/heads/matrixflow-quick-tunnel-dataplane"
            ),
            "run_id": "12345",
        }
        self.assertFalse(server.valid_oidc_claims(claims, 99999))

    def test_oidc_claims_reject_other_repository(self):
        claims = {
            "repository": "someone/else",
            "workflow_ref": (
                server.REPO
                + "/.github/workflows/matrixflow-quick-tunnel-dataplane.yml"
                + "@refs/heads/matrixflow-quick-tunnel-dataplane"
            ),
            "run_id": "12345",
        }
        self.assertFalse(server.valid_oidc_claims(claims, 12345))

    def test_oidc_claims_reject_different_workflow_or_branch(self):
        claims = {
            "repository": server.REPO,
            "workflow_ref": (
                server.REPO
                + "/.github/workflows/another-workflow.yml"
                + "@refs/heads/other-branch"
            ),
            "run_id": "12345",
        }
        self.assertFalse(server.valid_oidc_claims(claims, 12345))

    def test_oidc_claims_reject_different_workflow_or_branch(self):
        claims = {
            "repository": server.REPO,
            "workflow_ref": (
                server.REPO
                + "/.github/workflows/another-workflow.yml"
                + "@refs/heads/other-branch"
            ),
            "run_id": "12345",
        }
        self.assertFalse(server.valid_oidc_claims(claims, 12345))

    def test_cached_oidc_token_expires(self):
        self.assertTrue(server.cached_token_is_valid(200, now=199))
        self.assertFalse(server.cached_token_is_valid(200, now=200))
        self.assertFalse(server.cached_token_is_valid(200, now=201))

    def test_client_job_state_ignores_other_jobs(self):
        jobs = [
            {"name": "HTTPS relay server / Ubuntu x64", "status": "in_progress"},
            {"name": "HTTPS relay client / Ubuntu ARM64", "status": "queued", "conclusion": None},
        ]
        self.assertEqual(server.client_job_state(jobs), ("queued", None))

    def test_client_job_state_reports_completed_client(self):
        jobs = [
            {"name": "HTTPS relay client / Ubuntu ARM64", "status": "completed", "conclusion": "success"}
        ]
        self.assertEqual(server.client_job_state(jobs), ("completed", "success"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
