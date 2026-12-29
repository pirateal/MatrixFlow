import unittest
from handover import HandoverCoordinator, HandoverError, Worker

class HandoverTests(unittest.TestCase):
    def make_cluster(self):
        c = HandoverCoordinator()
        c.register(Worker("intel-a", "x86_64"))
        c.register(Worker("arm-b", "aarch64"))
        c.register(Worker("intel-c", "x86_64"))
        c.bootstrap("intel-a", b"persistent-volume:version-1")
        return c

    def test_cross_architecture_handover_preserves_state(self):
        c = self.make_cluster()
        digest = c.prepare("arm-b")
        epoch = c.commit_handover("arm-b")
        self.assertEqual(epoch, 2)
        self.assertEqual(c.active_id, "arm-b")
        self.assertEqual(c.workers["arm-b"].digest, digest)
        self.assertFalse(c.workers["intel-a"].active)

    def test_new_active_worker_can_accept_write(self):
        c = self.make_cluster()
        c.prepare("arm-b")
        c.commit_handover("arm-b")
        c.accept_write("arm-b", 2, b"persistent-volume:version-2")
        self.assertEqual(c.workers["arm-b"].state, b"persistent-volume:version-2")

    def test_old_worker_is_fenced_after_handover(self):
        c = self.make_cluster()
        c.prepare("arm-b")
        c.commit_handover("arm-b")
        with self.assertRaisesRegex(HandoverError, "stale worker"):
            c.accept_write("intel-a", 1, b"split-brain-write")

    def test_failed_candidate_does_not_interrupt_active_worker(self):
        c = self.make_cluster()
        c.workers["arm-b"].healthy = False
        with self.assertRaisesRegex(HandoverError, "unhealthy"):
            c.prepare("arm-b")
        self.assertEqual(c.active_id, "intel-a")
        self.assertTrue(c.workers["intel-a"].active)

    def test_corrupt_replica_is_not_promoted(self):
        c = self.make_cluster()
        c.prepare("arm-b")
        c.workers["arm-b"].state = b"corrupted"
        with self.assertRaisesRegex(HandoverError, "stale or corrupt"):
            c.commit_handover("arm-b")
        self.assertEqual(c.active_id, "intel-a")

    def test_failed_active_can_fail_over_to_prepared_replica(self):
        c = self.make_cluster()
        c.prepare("arm-b")
        c.workers["intel-a"].healthy = False
        epoch = c.recover_to("arm-b")
        self.assertEqual(epoch, 2)
        self.assertEqual(c.active_id, "arm-b")

    def test_no_promotion_of_unprepared_worker(self):
        c = self.make_cluster()
        with self.assertRaisesRegex(HandoverError, "not healthy and prepared"):
            c.commit_handover("arm-b")
        self.assertEqual(c.active_id, "intel-a")

    def test_rejects_unsupported_architecture(self):
        c = HandoverCoordinator()
        with self.assertRaisesRegex(HandoverError, "unsupported architecture"):
            c.register(Worker("odd", "riscv64"))

if __name__ == "__main__":
    unittest.main()
