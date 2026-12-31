import unittest
from agent_protocol import ProtocolError, make_event, validate_event


class AgentProtocolTests(unittest.TestCase):
    def test_round_trip_event(self):
        event = make_event(
            "scene_state", "spatial", "reasoning", "s-1", "t-1", "trace-1", 4,
            {"objects": [{"track_id": "obj_1"}]},
        )
        self.assertEqual(validate_event(event)["sequence"], 4)

    def test_rejects_unknown_roles_and_event_types(self):
        event = make_event("scene_state", "spatial", "reasoning", "s", "t", "x", 1, {})
        event["destination"] = "unknown"
        with self.assertRaises(ProtocolError):
            validate_event(event)
        event["destination"] = "reasoning"
        event["event_type"] = "arbitrary_command"
        with self.assertRaises(ProtocolError):
            validate_event(event)

    def test_rejects_non_object_payload(self):
        event = make_event("scene_state", "spatial", "reasoning", "s", "t", "x", 1, {})
        event["payload"] = []
        with self.assertRaises(ProtocolError):
            validate_event(event)


if __name__ == "__main__":
    unittest.main()
