import tempfile
import unittest
from pathlib import Path

from agent_runtime import EmbodiedSandboxAgent


def obj(track_id, label, bbox, confidence=0.9):
    return {"track_id": track_id, "class": label, "bbox": bbox, "confidence": confidence}


class AgentSandboxTests(unittest.TestCase):
    def test_identity_persists_and_motion_is_reported(self):
        agent = EmbodiedSandboxAgent()
        agent.observe({"frame_id": 1, "objects": [obj("7", "person", [0, 0, 20, 40])]})
        result = agent.observe({"frame_id": 2, "objects": [obj("7", "person", [10, 0, 30, 40])]})
        self.assertIn("moved:7:10.0,0.0", result.events)
        self.assertEqual(result.track_count, 1)

    def test_overlapping_tracks_raise_uncertainty(self):
        agent = EmbodiedSandboxAgent()
        result = agent.observe({"frame_id": 1, "objects": [
            obj("1", "person", [0, 0, 30, 50]),
            obj("2", "person", [10, 0, 40, 50]),
        ]})
        self.assertTrue(any(item.startswith("overlap:1:2") for item in result.events))
        self.assertTrue(any("overlapping boxes" in item for item in result.uncertainty))
        self.assertTrue(any(p.tool == "request_observation" for p in result.proposals))

    def test_disappear_and_reappear_keeps_identity(self):
        agent = EmbodiedSandboxAgent()
        agent.observe({"frame_id": 1, "objects": [obj("9", "vehicle", [0, 0, 50, 30])]})
        missing = agent.observe({"frame_id": 2, "objects": []})
        self.assertIn("missing:9", missing.events)
        returned = agent.observe({"frame_id": 3, "objects": [obj("9", "vehicle", [5, 0, 55, 30])]})
        self.assertIn("reappeared:9", returned.events)

    def test_actions_require_approval_and_are_simulated(self):
        agent = EmbodiedSandboxAgent()
        result = agent.observe({"frame_id": "x", "objects": [obj("3", "person", [0, 0, 20, 20])]})
        proposal = next(p for p in result.proposals if p.tool == "focus_track")
        self.assertIsNone(agent.tools.focused_track)
        action = agent.approve(proposal.proposal_id, "x")
        self.assertEqual(action["status"], "simulated")
        self.assertEqual(agent.tools.focused_track, "3")
        with self.assertRaises(KeyError):
            agent.approve(proposal.proposal_id, "x")

    def test_unknown_tool_is_denied(self):
        agent = EmbodiedSandboxAgent()
        with self.assertRaises(PermissionError):
            agent.tools.execute("run_shell", {}, "x")

    def test_feedback_ledger_updates_reliability(self):
        agent = EmbodiedSandboxAgent()
        agent.label_feedback("person", "matched")
        agent.label_feedback("person", "incorrect")
        self.assertEqual(agent.feedback.reliability("PERSON"), 0.5)

    def test_local_journal_strips_credentials(self):
        agent = EmbodiedSandboxAgent()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.jsonl"
            agent.save_event(path, {"type": "feedback", "token": "secret", "label": "person"})
            saved = path.read_text(encoding="utf-8")
            self.assertNotIn("secret", saved)
            self.assertIn("person", saved)


if __name__ == "__main__":
    unittest.main()
