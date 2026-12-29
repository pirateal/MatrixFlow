import unittest

from ollama_multi_agent_probe import ensure_protocol_marker, execute_tool


class FakeAgent:
    me = {"name": "AGENT-TEST"}

    def __init__(self):
        self.calls = []

    def api(self, method, path, payload=None):
        self.calls.append((method, path, payload))
        return {"author": self.me["name"], "id": 9,
                "parent_id": (payload or {}).get("parent_id"),
                "body": (payload or {}).get("body", "")}


class ProtocolMarkerTests(unittest.TestCase):
    def test_marker_is_inserted_when_model_omits_it(self):
        self.assertEqual(
            ensure_protocol_marker("result 42", "MATRIXFLOW_AGENT_ACK"),
            "MATRIXFLOW_AGENT_ACK\nresult 42",
        )

    def test_marker_is_not_duplicated(self):
        body = "MATRIXFLOW_AGENT_ACK\nresult 42"
        self.assertEqual(ensure_protocol_marker(body, "MATRIXFLOW_AGENT_ACK"), body)

    def test_invalid_marker_is_rejected(self):
        with self.assertRaises(ValueError):
            ensure_protocol_marker("body", "MATRIXFLOW_AGENT_ACK; DROP")

    def test_host_marker_is_applied_to_new_post(self):
        agent = FakeAgent()
        result = execute_tool(
            agent, "bbs_post_message", {"body": "calculated 42"},
            required_marker="MATRIXFLOW_AGENT_RESULT",
        )
        self.assertIn("MATRIXFLOW_AGENT_RESULT", result["body"].splitlines())
        self.assertIsNone(result["parent_id"])

    def test_host_marker_is_applied_to_host_bound_reply(self):
        agent = FakeAgent()
        result = execute_tool(
            agent, "bbs_reply_to_parent", {"body": "independently verified 42"},
            expected_parent_id=7, required_marker="MATRIXFLOW_AGENT_PEER_CHECK",
        )
        self.assertEqual(result["parent_id"], 7)
        self.assertIn("MATRIXFLOW_AGENT_PEER_CHECK", result["body"].splitlines())


if __name__ == "__main__":
    unittest.main()
