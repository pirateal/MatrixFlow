import unittest
from control_plane import NodeRegistry, WorkloadScheduler


class FakeClock:
    def __init__(self): self.now = 100.0
    def __call__(self): return self.now


class ControlPlaneTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.registry = NodeRegistry(heartbeat_ttl=10, clock=self.clock)
        self.scheduler = WorkloadScheduler(self.registry)

    def add(self, node_id, arch="x86_64", cpus=4, memory=4096,
            score=1.0, accelerators=(), transport="https-relay"):
        return self.registry.heartbeat(
            node_id=node_id, architecture=arch, logical_cpus=cpus,
            memory_mb=memory, cpu_score=score, accelerators=accelerators,
            transport=transport)

    def test_register_refresh_and_inventory(self):
        self.add("arm-worker", arch="aarch64")
        self.assertEqual(self.registry.get("arm-worker").architecture, "aarch64")
        self.clock.now += 5
        self.add("arm-worker", arch="aarch64", cpus=8)
        self.assertEqual(self.registry.get("arm-worker").logical_cpus, 8)
        self.assertEqual(len(self.registry.inventory()), 1)

    def test_expired_node_removed(self):
        self.add("worker")
        self.clock.now += 10.1
        self.assertEqual(self.registry.live_nodes(), ())

    def test_scheduler_respects_requirements(self):
        self.add("small", cpus=2, memory=1024)
        self.add("arm-gpu", arch="aarch64", cpus=8, memory=8192,
                 accelerators=("cuda",), score=2.0)
        chosen = self.scheduler.select(min_memory_mb=4096,
                                       architecture="aarch64",
                                       accelerator="cuda")
        self.assertEqual(chosen.node_id, "arm-gpu")

    def test_scheduler_rejects_missing_capability(self):
        self.add("cpu-only")
        with self.assertRaises(LookupError):
            self.scheduler.select(accelerator="cuda")

    def test_invalid_inventory_rejected(self):
        with self.assertRaises(ValueError):
            self.add("bad", cpus=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
