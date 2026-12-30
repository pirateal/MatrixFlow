from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from swarm import SwarmOrchestrator


class SwarmOrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "swarm-state.json"
        self.roles = ("coordinator", "architect", "planner", "coder", "reviewer", "operations")
        self.swarm = SwarmOrchestrator(self.path, self.roles)

    def tearDown(self):
        self.temp.cleanup()

    def test_round_robin_covers_roles_and_rotates_start(self):
        first = self.swarm.schedule(0)
        second = self.swarm.schedule(1)
        self.assertEqual(first, list(self.roles))
        self.assertEqual(set(first), set(self.roles))
        self.assertEqual(second[0], first[1])
        self.assertEqual(second[-1], first[0])

    def test_handover_packet_contains_full_payload_and_digest(self):
        payload = "Full specialist output\nwith multiple lines\n"
        packet = self.swarm.handover_packet("demo", 2, "architect", "planner", payload, "agent_output")
        self.assertEqual(packet["payload"], payload)
        self.assertTrue(packet["full_payload"])
        self.assertEqual(packet["payload_bytes"], len(payload.encode("utf-8")))
        self.assertEqual(packet["payload_sha256"], hashlib.sha256(payload.encode("utf-8")).hexdigest())

    def test_six_agent_run_hands_each_complete_output_forward_and_persists(self):
        seen = []
        def model_status():
            return {"models": [{"name": "test-model", "installed": True}]}
        def expert(role, model, prompt):
            seen.append((role, prompt))
            return {"role": role, "model": model, "content": role + " full output", "tool_calls": 2}
        first = self.swarm.run("test-model", "original request", model_status, expert)
        self.assertEqual([x["role"] for x in first["results"]], list(self.roles))
        self.assertEqual(first["state"]["stats"]["handover_total"], 6)
        self.assertEqual(first["state"]["stats"]["tasks_completed_total"], 6)
        self.assertEqual(first["state"]["stats"]["tool_calls_total"], 12)
        self.assertEqual(first["state"]["handovers"][1]["payload"], "coordinator full output")
        self.assertEqual(first["state"]["handovers"][2]["payload"], "architect full output")
        self.assertTrue(all(x["full_payload"] for x in first["state"]["handovers"]))
        second = self.swarm.run("test-model", "second request", model_status, expert)
        self.assertEqual(second["results"][0]["role"], "architect")
        self.assertEqual(second["state"]["stats"]["runs_completed"], 2)
        reloaded = SwarmOrchestrator(self.path, self.roles)
        self.assertEqual(reloaded.snapshot()["round_robin_cursor"], 2)
        self.assertEqual(reloaded.snapshot()["stats"]["tasks_completed_total"], 12)


if __name__ == "__main__":
    unittest.main()
