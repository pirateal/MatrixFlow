import json
import unittest
from unittest.mock import patch

from mf_discovery import collect_hardware, current_nodes, register_node, NODES, NODES_LOCK


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        with NODES_LOCK:
            NODES.clear()

    def tearDown(self):
        with NODES_LOCK:
            NODES.clear()

    def test_hardware_report_with_cuda_visible_gpu(self):
        gpu = {"index": 0, "name": "Test GPU", "memory_bytes": 123,
               "backend": "CUDA/PyTorch"}
        with patch("mf_discovery._gpu_info", return_value=[gpu]):
            report = collect_hardware()
        self.assertIn("logical_cores", report)
        self.assertIn("ram_bytes", report)
        self.assertEqual(report["gpus"][0]["name"], "Test GPU")
        self.assertEqual(report["gpu_count"], 1)
        self.assertTrue(report["cuda_available"])
        self.assertIn("cuda-visible", report["capabilities"])
        self.assertIn("cpu", report["compute_backends"])
        self.assertIn("cuda", report["compute_backends"])

    def test_cpu_only_runner_is_valid_compute_node(self):
        with patch("mf_discovery._gpu_info", return_value=[]):
            report = collect_hardware()
        self.assertEqual(report["gpus"], [])
        self.assertEqual(report["gpu_count"], 0)
        self.assertFalse(report["cuda_available"])
        self.assertNotIn("gpu-visible", report["capabilities"])
        self.assertNotIn("cuda-visible", report["capabilities"])
        self.assertIn("cpu-visible", report["capabilities"])
        self.assertEqual(report["compute_backends"], ["cpu"])
        self.assertGreaterEqual(report["available_cpu_capacity"], 0.1)
        self.assertGreaterEqual(report["available_cpu_threads"], 1)
        self.assertEqual(report["recommended_compute_threads"], report["available_cpu_threads"])

    def test_cpu_capacity_respects_reported_affinity(self):
        with patch("mf_discovery.os.sched_getaffinity", return_value={0, 1}):
            with patch("mf_discovery.os.cpu_count", return_value=8):
                with patch("builtins.open", side_effect=OSError("no cgroup files")):
                    from mf_discovery import _cpu_capacity
                    capacity, source = _cpu_capacity()
        self.assertEqual(capacity, 2.0)
        self.assertIn("process-affinity", source)

    def test_register_and_list_node(self):
        node = {"node_id": "node-1", "hostname": "runner-a", "os": "Linux",
                "architecture": "x86_64", "logical_cores": 8, "gpus": []}
        register_node(node)
        result = current_nodes()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["hostname"], "runner-a")
        self.assertIn("last_seen", result[0])

    def test_reject_incomplete_node(self):
        with self.assertRaises(ValueError):
            register_node({"node_id": "bad"})

    def test_reject_invalid_node_id(self):
        with self.assertRaises(ValueError):
            register_node({"node_id": 3, "hostname": "x", "os": "Linux",
                           "architecture": "x86_64", "logical_cores": 1})

    def test_dashboard_contains_detected_gpu(self):
        node = {"node_id": "gpu-1", "hostname": "desktop", "role": "controller",
                "os": "Windows", "architecture": "AMD64", "cpu": "Intel",
                "logical_cores": 12, "ram_bytes": 16 * 1024**3,
                "gpus": [{"name": "RTX 3060", "memory_bytes": 12 * 1024**3}]}
        register_node(node)
        from mf_discovery import _dashboard
        page = _dashboard().decode()
        self.assertIn("RTX 3060", page)
        self.assertIn("desktop", page)


if __name__ == "__main__":
    unittest.main()
