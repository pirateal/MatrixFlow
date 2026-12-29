import unittest

from ollama_task_tools import OllamaTaskSession


class FakeAgent:
    me = {"name": "AGENT-01"}

    def __init__(self):
        self.calls = []

    def api(self, method, path, payload=None):
        self.calls.append((method, path, payload))
        if path == "/api/v1/tasks/claim":
            return {"task": {
                "id": 7, "project": "test", "title": "sum", "assigned_to": "AGENT-01",
                "payload": {"operation": "sum_i64", "values": [19, 23]},
                "attempts": 1, "lease_token": "secret-lease",
            }}
        if path.endswith("/heartbeat"):
            return {"lease_expires_at": 12345}
        if path.endswith("/submit"):
            return {"id": 7, "status": "submitted"}
        raise AssertionError(path)


class OllamaTaskSessionTests(unittest.TestCase):
    def test_claim_execute_heartbeat_submit_keeps_lease_host_side(self):
        agent = FakeAgent()
        session = OllamaTaskSession(agent)
        claimed = session.dispatch("task_claim", {})
        self.assertTrue(claimed["claimed"])
        self.assertNotIn("lease_token", claimed)
        executed = session.dispatch("task_execute", {})
        self.assertEqual(executed["result"]["output"]["sum"], 42)
        heartbeat = session.dispatch("task_heartbeat", {})
        self.assertTrue(heartbeat["heartbeat"])
        submitted = session.dispatch("task_submit_result", {})
        self.assertEqual(submitted["status"], "submitted")
        self.assertNotIn("secret-lease", repr(submitted))
        self.assertIsNone(session._task)
        self.assertEqual(agent.calls[-1][2]["lease_token"], "secret-lease")

    def test_cannot_submit_before_execution(self):
        session = OllamaTaskSession(FakeAgent())
        session.dispatch("task_claim", {})
        with self.assertRaisesRegex(RuntimeError, "MUST_BE_EXECUTED"):
            session.dispatch("task_submit_result", {})

    def test_rejects_model_supplied_arguments(self):
        session = OllamaTaskSession(FakeAgent())
        with self.assertRaisesRegex(ValueError, "NO_ARGUMENTS"):
            session.dispatch("task_claim", {"task_id": 999, "lease_token": "forged"})

    def test_rejects_unknown_tool(self):
        with self.assertRaisesRegex(ValueError, "NOT_ALLOWLISTED"):
            OllamaTaskSession(FakeAgent()).dispatch("shell", {})


if __name__ == "__main__":
    unittest.main()
