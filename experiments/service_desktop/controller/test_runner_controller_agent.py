import unittest
from runner_lease import ControllerLeaseManager, InMemoryLeaseStore
from runner_controller_agent import ControllerAgent

class ControllerAgentTests(unittest.TestCase):
    def setUp(self):
        self.manager = ControllerLeaseManager(InMemoryLeaseStore(), ttl_seconds=30)

    def test_standby_takes_over_after_expiry_and_old_owner_is_fenced(self):
        primary = ControllerAgent(self.manager, "gha-primary", renew_seconds=10)
        standby = ControllerAgent(self.manager, "gha-standby", renew_seconds=10)
        self.assertEqual(primary.tick(100), "active")
        generation = primary.lease.generation
        self.assertEqual(standby.tick(101), "standby")
        self.assertEqual(primary.tick(110), "active")
        self.assertEqual(standby.tick(141), "active")
        self.assertEqual(standby.lease.generation, generation + 1)
        self.assertEqual(primary.tick(142), "fenced")
        self.assertIsNone(primary.lease)

    def test_graceful_shutdown_releases_lease_for_standby(self):
        primary = ControllerAgent(self.manager, "gha-primary", renew_seconds=10)
        standby = ControllerAgent(self.manager, "gha-standby", renew_seconds=10)
        self.assertEqual(primary.tick(100), "active")
        self.assertEqual(standby.tick(101), "standby")
        self.assertTrue(primary.shutdown(102))
        self.assertEqual(standby.tick(103), "active")
        self.assertEqual(standby.lease.generation, 2)

    def test_active_controller_can_yield_lease_to_ready_successor(self):
        primary = ControllerAgent(self.manager, "gha-primary", renew_seconds=10)
        standby = ControllerAgent(self.manager, "gha-standby", renew_seconds=10)
        self.assertEqual(primary.tick(100), "active")
        self.assertEqual(standby.tick(101), "standby")
        self.assertTrue(primary.yield_to_successor(102))
        self.assertEqual(primary.role, "standby")
        self.assertEqual(standby.tick(103), "active")
        self.assertEqual(standby.lease.generation, 2)

    def test_invalid_renew_interval_is_rejected(self):
        with self.assertRaises(ValueError):
            ControllerAgent(self.manager, "gha-invalid", renew_seconds=30)

if __name__ == "__main__":
    unittest.main()
