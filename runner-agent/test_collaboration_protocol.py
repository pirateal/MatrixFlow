"""Unit tests for the fail-fast agent coordination circuit."""
import os
import sys
import unittest
import json
from unittest import mock

os.environ.setdefault("MATRIXFLOW_SHARED_DIR", "/tmp/matrixflow-agent-protocol-tests")
os.environ.setdefault("MATRIXFLOW_ADMIN_TOKEN", "unit-test-admin")
os.environ.setdefault("MATRIXFLOW_REPOSITORY", "pirateal/MatrixFlow")
os.environ.setdefault("MATRIXFLOW_RUN_ID", "12345")
os.environ.setdefault("MATRIXFLOW_RUN_ATTEMPT", "1")
os.environ.setdefault("MATRIXFLOW_REF", "refs/heads/matrixflow-agent-collaboration-v1")
os.environ.setdefault("MATRIXFLOW_SHA", "a" * 40)
os.environ.setdefault("MATRIXFLOW_WORKFLOW_REF", "pirateal/MatrixFlow/.github/workflows/matrixflow-agent-collaboration.yml@refs/heads/matrixflow-agent-collaboration-v1")
os.environ.setdefault("MATRIXFLOW_GITHUB_TOKEN", "unit-test-token")
sys.path.insert(0, os.path.dirname(__file__))

import collaboration_server as coordinator


class CoordinationCircuitTests(unittest.TestCase):
    def setUp(self):
        self.state = coordinator.CoordinatorState()

    def register(self, agent):
        return self.state.register(agent, {"check_run_id": 1000 + int(agent)}, {
            "job_id": 2000 + int(agent),
            "job_name": f"agents ({agent}, test)",
        })


    def test_oidc_check_run_id_must_match_the_named_active_job(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({
                    "jobs": [{
                        "id": 1234,
                        "name": "agents (01, architecture and data model)",
                        "status": "in_progress",
                    }]
                }).encode("utf-8")

        with mock.patch.object(coordinator.urllib.request, "urlopen", return_value=FakeResponse()):
            accepted = coordinator._verify_active_agent_job("01", {"check_run_id": 1234})
            self.assertEqual(accepted["job_id"], 1234)
            with self.assertRaises(PermissionError):
                coordinator._verify_active_agent_job("02", {"check_run_id": 1234})

    def test_oidc_registration_rejects_missing_check_run_id(self):
        with self.assertRaises(PermissionError):
            coordinator._verify_active_agent_job("01", {"run_id": "12345"})

    def test_agent_authentication_is_signed_and_nonce_is_one_use(self):
        session = self.register("01").encode()
        timestamp = str(int(coordinator.time.time()))
        nonce = "nonce-unique-0012345678"
        body = b'{"state":"WORKING"}'
        signature = coordinator._request_mac(session, "POST", "/state", timestamp, nonce, body)

        class Headers(dict):
            pass

        headers = Headers({
            "X-MF-Timestamp": timestamp,
            "X-MF-Nonce": nonce,
            "X-MF-Signature": signature,
        })
        self.assertTrue(self.state.verify_request("01", "POST", "/state", headers, body))
        self.assertFalse(self.state.verify_request("01", "POST", "/state", headers, body))

    def test_one_required_agent_failure_aborts_and_fences_generation(self):
        self.register("01")
        self.state.set_state("01", "WORKING", "unit test work")
        self.state.set_state("01", "FAILED", "simulated required-agent failure")
        status = self.state.status()
        self.assertEqual(status["mission"], "ABORTED")
        self.assertIn("agent 01 failed", status["abort_reason"])
        self.assertEqual(status["agents"]["01"]["state"], "FAILED")

    def test_heartbeat_expiry_aborts_generation(self):
        self.register("01")
        self.state.startup_deadline += 10_000
        self.state.deadline += 10_000
        now = self.state.agents["01"]["last_heartbeat"] + coordinator.HEARTBEAT_TTL + 1
        self.state.supervise_once(now=now)
        status = self.state.status()
        self.assertEqual(status["mission"], "ABORTED")
        self.assertEqual(status["agents"]["01"]["state"], "EXPIRED")

    def test_missing_registration_expires_startup_deadline(self):
        self.state.supervise_once(now=self.state.startup_deadline + 1)
        status = self.state.status()
        self.assertEqual(status["mission"], "ABORTED")
        self.assertIn("never registered", status["abort_reason"])

    def test_wait_state_has_a_separate_bounded_deadline(self):
        self.register("01")
        self.state.set_state("01", "WAITING", "waiting for agent 02")
        now = self.state.agents["01"]["state_since"] + coordinator.WAIT_TIMEOUT + 1
        self.state.agents["01"]["last_heartbeat"] = now - 1
        self.state.startup_deadline = now + 10_000
        self.state.deadline = now + 10_000
        self.state.supervise_once(now=now)
        status = self.state.status()
        self.assertEqual(status["mission"], "ABORTED")
        self.assertIn("timed out", status["abort_reason"])

    def test_all_four_agents_must_complete_for_generation_success(self):
        for agent in ("01", "02", "03", "04"):
            self.register(agent)
        for agent in ("01", "02", "03", "04"):
            self.state.set_state(agent, "WORKING", "work complete")
            self.state.set_state(agent, "COMPLETED", "deliverables uploaded")
        self.assertEqual(self.state.status()["mission"], "COMPLETED")
        self.assertEqual(self.state.status()["completed"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
