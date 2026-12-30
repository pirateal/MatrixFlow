import base64
import tempfile
import unittest
from pathlib import Path

from wireguard_controller import FabricRegistry, RegistryError


def key(seed):
    return base64.b64encode(bytes([seed]) * 32).decode()


class FabricRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.registry = FabricRegistry(Path(self.tmp.name) / "fabric.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_primary_and_standby_allocate_unique_addresses_and_routes(self):
        a = self.registry.register("worker-01", "primary", key(1))
        b = self.registry.register("worker-05", "standby", key(2))
        self.assertEqual(a["overlay_ip"], "10.240.0.2")
        self.assertEqual(b["overlay_ip"], "10.240.0.3")
        config = self.registry.render_router_peers()
        self.assertIn("AllowedIPs = 10.240.0.2/32", config)
        self.assertIn("AllowedIPs = 10.240.0.3/32", config)
        primary_only = self.registry.render_router_peers(include_standby=False)
        self.assertIn("worker-01", primary_only)
        self.assertNotIn("worker-05", primary_only)

    def test_registration_is_idempotent_and_heartbeat_is_generation_fenced(self):
        first = self.registry.register("worker-01", "primary", key(1))
        again = self.registry.register("worker-01", "primary", key(1))
        self.assertEqual(first["overlay_ip"], again["overlay_ip"])
        self.assertEqual(first["generation"], again["generation"])
        self.assertTrue(self.registry.heartbeat("worker-01", first["generation"]))
        self.assertFalse(self.registry.heartbeat("worker-01", first["generation"] + 1))

    def test_key_rotation_fences_old_generation(self):
        old = self.registry.register("worker-01", "primary", key(1))
        new = self.registry.register("worker-01", "primary", key(3))
        self.assertGreater(new["generation"], old["generation"])
        self.assertFalse(self.registry.heartbeat("worker-01", old["generation"]))
        with self.assertRaises(RegistryError):
            self.registry.render_worker_config("worker-01", old["generation"], key(9), "router.example:51820")
        conf = self.registry.render_worker_config("worker-01", new["generation"], key(9), "router.example:51820")
        self.assertIn("Address = 10.240.0.2/32", conf)
        self.assertIn("AllowedIPs = 10.240.0.0/24", conf)

    def test_duplicate_public_key_and_bad_identity_are_rejected(self):
        self.registry.register("worker-01", "primary", key(1))
        with self.assertRaises(RegistryError):
            self.registry.register("worker-02", "standby", key(1))
        with self.assertRaises(RegistryError):
            self.registry.register("../bad", "primary", key(2))

    def test_deactivation_removes_peer_and_fences_old_heartbeat(self):
        node = self.registry.register("worker-01", "primary", key(1))
        self.assertTrue(self.registry.deactivate("worker-01", node["generation"]))
        self.assertFalse(self.registry.heartbeat("worker-01", node["generation"]))
        self.assertNotIn("worker-01", self.registry.render_router_peers())

    def test_invalid_wireguard_key_is_rejected(self):
        with self.assertRaises(RegistryError):
            self.registry.register("worker-01", "primary", "not-a-key")


if __name__ == "__main__":
    unittest.main()
