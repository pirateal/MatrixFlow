import unittest

from runner_pool import PoolError, RunnerPool, WorkerProfile


def profile(name, arch="x86_64", l3=64 * 1024 * 1024, score=10):
    return WorkerProfile(name, arch, 4, 16000, l3, score, 5.0)


class RunnerPoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = RunnerPool(heartbeat_timeout=30, min_ready=1)

    def test_admission_and_duplicate_rejection(self):
        self.pool.admit(profile("a"), 0)
        with self.assertRaises(PoolError):
            self.pool.admit(profile("a"), 1)

    def test_cache_first_dispatch_and_completion(self):
        self.pool.admit(profile("small", l3=32), 0)
        self.pool.admit(profile("large", l3=256), 0)
        selected = self.pool.dispatch(1)
        self.assertEqual(selected.profile.worker_id, "large")
        self.assertEqual(selected.state, "BUSY")
        self.pool.complete_job("large", 2)
        self.assertEqual(self.pool.snapshot(2)["ready"], 2)

    def test_architecture_filter(self):
        self.pool.admit(profile("x86", "x86_64"), 0)
        self.pool.admit(profile("arm", "arm64"), 0)
        self.assertEqual(self.pool.dispatch(1, "arm64").profile.worker_id, "arm")

    def test_stale_worker_removed_from_capacity(self):
        self.pool.admit(profile("old"), 0)
        self.assertEqual(self.pool.mark_stale(31), ["old"])
        with self.assertRaises(PoolError):
            self.pool.dispatch(31)

    def test_rotation_requires_healthy_same_arch_replacement(self):
        self.pool.admit(profile("old"), 0)
        self.pool.admit(profile("new", l3=128), 0)
        self.assertEqual(self.pool.rotate("old", "new", 1).state, "DRAINING")
        self.assertEqual(self.pool.retire("old").state, "OFFLINE")

    def test_rotation_refuses_wrong_architecture(self):
        self.pool.admit(profile("old", "x86_64"), 0)
        self.pool.admit(profile("new", "arm64"), 0)
        with self.assertRaises(PoolError):
            self.pool.rotate("old", "new", 1)

    def test_rotation_refuses_unhealthy_replacement(self):
        self.pool.admit(profile("old"), 0)
        self.pool.admit(profile("new"), 0)
        with self.assertRaises(PoolError):
            self.pool.rotate("old", "new", 31)

    def test_active_jobs_must_finish_before_retirement(self):
        self.pool.admit(profile("old"), 0)
        self.pool.admit(profile("new"), 0)
        self.pool.heartbeat("old", 1, active_jobs=1)
        self.pool.rotate("old", "new", 2)
        with self.assertRaises(PoolError):
            self.pool.retire("old")
        self.pool.complete_job("old", 3)
        self.assertEqual(self.pool.retire("old").state, "OFFLINE")

    def test_minimum_capacity_is_preserved(self):
        self.pool.admit(profile("only"), 0)
        with self.assertRaises(PoolError):
            self.pool.rotate("only", "missing", 1)

    def test_snapshot_counts_pool_states(self):
        self.pool.admit(profile("ready"), 0)
        self.pool.admit(profile("busy"), 0)
        self.pool.heartbeat("busy", 1, active_jobs=1)
        snap = self.pool.snapshot(1)
        self.assertEqual((snap["ready"], snap["busy"], snap["offline"]), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
