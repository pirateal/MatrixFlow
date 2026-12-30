import unittest

from cohort_rotation import Cohort, CohortRotation, RotationError, Task


class CohortRotationTests(unittest.TestCase):
    def setUp(self):
        self.rotation = CohortRotation(Cohort(
            "cohort-A", {"x86_64": 2, "arm64": 2}, 4, "ACTIVE"
        ))
        self.rotation.register_task(Task("job-x", "x86_64", "cohort-A:worker-x86"))
        self.rotation.register_task(Task("job-arm", "arm64", "cohort-A:worker-arm"))

    def acquire_ready_successor(self):
        self.rotation.acquire_successor(Cohort("cohort-B", {}, 0))
        self.rotation.qualify_successor(4, {"x86_64": 2, "arm64": 2})
        self.rotation.promote_successor()

    def test_successor_must_cover_both_architectures(self):
        self.rotation.acquire_successor(Cohort("cohort-B", {}, 0))
        with self.assertRaises(RotationError):
            self.rotation.qualify_successor(2, {"x86_64": 2})

    def test_active_cohort_not_drained_until_successor_ready(self):
        self.rotation.acquire_successor(Cohort("cohort-B", {}, 0))
        with self.assertRaises(RotationError):
            self.rotation.promote_successor()
        self.assertEqual(self.rotation.active.state, "ACTIVE")

    def test_checkpoint_required_before_handoff(self):
        self.acquire_ready_successor()
        with self.assertRaises(RotationError):
            self.rotation.handoff_task("job-x", "cohort-B:worker-x86", "x86_64")

    def test_checkpoint_handoff_fences_old_worker(self):
        self.acquire_ready_successor()
        self.rotation.checkpoint_task("job-x", "cohort-A:worker-x86", 1, "sha256:checkpoint")
        task = self.rotation.handoff_task("job-x", "cohort-B:worker-x86", "x86_64")
        self.assertEqual((task.worker_id, task.generation, task.state),
                         ("cohort-B:worker-x86", 2, "RUNNING"))
        with self.assertRaises(RotationError):
            self.rotation.complete_task("job-x", "cohort-A:worker-x86", 1, "sha256:old")
        self.rotation.complete_task("job-x", "cohort-B:worker-x86", 2, "sha256:result")
        self.assertEqual(self.rotation.tasks["job-x"].state, "COMPLETED")

    def test_checkpoint_sequence_must_increase(self):
        self.rotation.checkpoint_task("job-x", "cohort-A:worker-x86", 2, "sha256:one")
        with self.assertRaises(RotationError):
            self.rotation.checkpoint_task("job-x", "cohort-A:worker-x86", 2, "sha256:two")

    def test_retirement_waits_for_all_active_cohort_tasks(self):
        self.acquire_ready_successor()
        self.rotation.checkpoint_task("job-x", "cohort-A:worker-x86", 1, "sha256:x")
        self.rotation.handoff_task("job-x", "cohort-B:worker-x86", "x86_64")
        with self.assertRaises(RotationError):
            self.rotation.retire_active()
        self.rotation.checkpoint_task("job-arm", "cohort-A:worker-arm", 1, "sha256:arm")
        self.rotation.handoff_task("job-arm", "cohort-B:worker-arm", "arm64")
        self.rotation.retire_active()
        self.assertEqual(self.rotation.active.state, "RETIRED")

    def test_architecture_mismatch_handoff_rejected(self):
        self.acquire_ready_successor()
        self.rotation.checkpoint_task("job-arm", "cohort-A:worker-arm", 1, "sha256:arm")
        with self.assertRaises(RotationError):
            self.rotation.handoff_task("job-arm", "cohort-B:worker-x86", "x86_64")

    def test_duplicate_successor_prevented(self):
        self.rotation.acquire_successor(Cohort("cohort-B", {}, 0))
        with self.assertRaises(RotationError):
            self.rotation.acquire_successor(Cohort("cohort-C", {}, 0))


if __name__ == "__main__":
    unittest.main()
