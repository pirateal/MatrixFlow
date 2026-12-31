import unittest

from resource_view import aggregate_resources


def worker(worker_id, arch="x86_64", role="active", status="online",
           cpus=4, memory_gib=16, available_gib=12, l3_mib=32):
    return {
        "worker_id": worker_id, "architecture": arch, "role": role, "status": status,
        "inventory": {
            "cpu": {"architecture": arch, "logical_cpus": cpus, "cache": [
                {"level": 1, "type": "Data", "size_bytes": 32 * 1024},
                {"level": 3, "type": "Unified", "size_bytes": l3_mib * 1024 * 1024},
            ]},
            "memory": {"memtotal_bytes": memory_gib * 1024**3,
                       "memavailable_bytes": available_gib * 1024**3},
            "storage": {"root_total_bytes": 100 * 1024**3,
                        "root_free_bytes": 60 * 1024**3},
        },
    }


class ResourceViewTests(unittest.TestCase):
    def test_eight_node_swarm_aggregates_without_claiming_shared_ram(self):
        workers = [
            worker(f"x86-{i}", "x86_64", "active" if i < 2 else "standby")
            for i in range(4)
        ] + [
            worker(f"arm-{i}", "aarch64", "active" if i < 4 else "standby")
            for i in range(4)
        ]
        snapshot = {"pool": {"active_capacity": 4, "standby_capacity": 4},
                    "workers": workers, "tasks": {"queued": 3, "leased": 2}}
        result = aggregate_resources(snapshot)
        self.assertEqual(result["workers"]["online"], 8)
        self.assertEqual(result["workers"]["active_online"], 4)
        self.assertEqual(result["workers"]["standby_online"], 4)
        self.assertEqual(result["online_capacity"]["logical_cpus"], 32)
        self.assertEqual(result["online_capacity"]["memory_total_bytes"], 128 * 1024**3)
        self.assertEqual(result["online_capacity"]["memory_available_bytes"], 96 * 1024**3)
        self.assertEqual(result["active_capacity"]["logical_cpus"], 16)
        self.assertEqual(result["architectures"]["x86_64"]["workers"], 4)
        self.assertEqual(result["architectures"]["aarch64"]["workers"], 4)
        self.assertEqual(result["cache_domains"]["L3_unified"]["domains"], 8)
        self.assertIn("not a coherent shared address space",
                      " ".join(result["accounting_notes"]))

    def test_offline_worker_is_not_counted_as_online_capacity(self):
        snapshot = {
            "pool": {"active_capacity": 1, "standby_capacity": 1},
            "workers": [worker("up"), worker("down", status="offline")],
            "tasks": {},
        }
        result = aggregate_resources(snapshot)
        self.assertEqual(result["workers"]["registered"], 2)
        self.assertEqual(result["workers"]["online"], 1)
        self.assertEqual(result["workers"]["offline_or_unavailable"], 1)
        self.assertEqual(result["online_capacity"]["memory_total_bytes"], 16 * 1024**3)

    def test_missing_or_malformed_inventory_is_zero_not_fabricated(self):
        result = aggregate_resources({
            "pool": {}, "workers": [{"worker_id": "unknown", "status": "online",
                                     "role": "active", "inventory": {}}], "tasks": {},
        })
        self.assertEqual(result["online_capacity"]["logical_cpus"], 0)
        self.assertEqual(result["online_capacity"]["memory_total_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
