import json
import tempfile
import unittest
from pathlib import Path

from runner_pool_registry import build_snapshot, load_profiles


def profiles(run_id="9001", attempt="1"):
    return [
        {"worker_id": f"{run_id}-{attempt}-x86-1", "slot": "x86-1", "architecture": "x86_64",
         "cpu_count": 4, "memory_mb": 16000, "l3_bytes": 32 * 1024**2,
         "github_run_id": run_id, "github_run_attempt": attempt, "hostname": "must-not-persist"},
        {"worker_id": f"{run_id}-{attempt}-x86-2", "slot": "x86-2", "architecture": "x86_64",
         "cpu_count": 4, "memory_mb": 16000, "l3_bytes": 480 * 1024**2,
         "github_run_id": run_id, "github_run_attempt": attempt},
        {"worker_id": f"{run_id}-{attempt}-arm-1", "slot": "arm-1", "architecture": "arm64",
         "cpu_count": 4, "memory_mb": 15000, "l3_bytes": 128 * 1024**2,
         "github_run_id": run_id, "github_run_attempt": attempt},
        {"worker_id": f"{run_id}-{attempt}-arm-2", "slot": "arm-2", "architecture": "arm64",
         "cpu_count": 4, "memory_mb": 15000, "l3_bytes": 96 * 1024**2,
         "github_run_id": run_id, "github_run_attempt": attempt},
    ]


class RunnerPoolRegistryTests(unittest.TestCase):
    def test_snapshot_marks_ephemeral_workers_not_live(self):
        state = build_snapshot(profiles(), observed_at="2026-12-30T00:00:00Z")
        self.assertEqual(state["cohort_count"], 1)
        self.assertEqual(state["latest_cohort"]["worker_count"], 4)
        self.assertTrue(all(w["lifecycle"] == "observed_not_live"
                            for w in state["latest_cohort"]["workers"]))
        self.assertNotIn("hostname", state["latest_cohort"]["workers"][0])

    def test_history_is_preserved_and_bounded(self):
        state = None
        for n in range(30):
            state = build_snapshot(profiles(str(9000+n)), state, observed_at=f"t{n}")
        self.assertEqual(state["cohort_count"], 25)
        self.assertEqual(state["cohorts"][0]["run_id"], "9005")
        self.assertEqual(state["latest_cohort"]["run_id"], "9029")

    def test_same_run_attempt_is_idempotent(self):
        first = build_snapshot(profiles(), observed_at="first")
        second = build_snapshot(profiles(), first, observed_at="second")
        self.assertEqual(second["cohort_count"], 1)
        self.assertEqual(second["latest_cohort"]["observed_at"], "second")

    def test_mixed_runs_rejected(self):
        data = profiles()
        data[-1]["github_run_id"] = "different"
        with self.assertRaises(ValueError):
            build_snapshot(data)

    def test_missing_architecture_rejected(self):
        data = profiles()
        data[2]["architecture"] = "x86_64"
        data[3]["architecture"] = "x86_64"
        with self.assertRaises(ValueError):
            build_snapshot(data)

    def test_profile_directory_requires_four_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "one.json").write_text(json.dumps(profiles()[0]))
            with self.assertRaises(ValueError):
                load_profiles(Path(tmp))


if __name__ == "__main__":
    unittest.main()
