#!/usr/bin/env python3
"""Standard-library tests for the MHRF discovery utilities."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load_module("mhrf_probe", "probe.py")
aggregate = load_module("mhrf_aggregate", "aggregate.py")


class ProbeTests(unittest.TestCase):
    def test_cpuinfo_x86(self):
        sample = """processor : 0
vendor_id : GenuineIntel
model name : Example Xeon
physical id : 0
core id : 0
flags : fpu avx avx2 aes

processor : 1
vendor_id : GenuineIntel
model name : Example Xeon
physical id : 0
core id : 0
flags : fpu avx avx2 aes

processor : 2
vendor_id : GenuineIntel
model name : Example Xeon
physical id : 0
core id : 1
flags : fpu avx avx2 aes
"""
        result = probe.parse_cpuinfo(sample, "x86_64")
        self.assertEqual(result["logical_cpus"], 3)
        self.assertEqual(result["visible_physical_cores"], 2)
        self.assertTrue(result["features"]["avx2"])

    def test_cpuinfo_arm(self):
        sample = """processor : 0
Processor : AArch64 Processor
CPU implementer : 0x41
Features : fp asimd aes sha1 sha2 crc32 atomics sve
"""
        result = probe.parse_cpuinfo(sample, "aarch64")
        self.assertEqual(result["vendor"], "0x41")
        self.assertTrue(result["features"]["asimd"])
        self.assertTrue(result["features"]["sve"])

    def test_lscpu_summary_fills_arm_model_and_core_topology(self):
        result = probe.parse_lscpu_summary({
            "returncode": 0,
            "stdout": json.dumps({"lscpu": [
                {"field": "Architecture:", "data": "aarch64"},
                {"field": "Vendor ID:", "data": "ARM"},
                {"field": "Model name:", "data": "Neoverse-V3"},
                {"field": "Core(s) per socket:", "data": "4"},
                {"field": "Socket(s):", "data": "1"},
                {"field": "Thread(s) per core:", "data": "1"},
                {"field": "Flags:", "data": "asimd sve sve2 i8mm"}
            ]})
        })
        self.assertEqual(result["model_name"], "Neoverse-V3")
        self.assertEqual(result["visible_physical_cores"], 4)
        self.assertEqual(result["visible_sockets"], 1)
        self.assertIn("sve2", result["features"])

    def test_cpuinfo_without_core_topology_does_not_guess_physical_cores(self):
        result = probe.parse_cpuinfo(
            "processor : 0\\nFeatures : fp asimd\\n\\n"
            "processor : 1\\nFeatures : fp asimd\\n",
            "aarch64"
        )
        self.assertEqual(result["logical_cpus"], 2)
        self.assertIsNone(result["visible_physical_cores"])

    def test_meminfo(self):
        result = probe.parse_meminfo(
            "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\nSwapTotal:             0 kB"
        )
        self.assertEqual(result["MemTotal"], 16384000 * 1024)
        self.assertEqual(result["MemAvailable"], 8192000 * 1024)
        self.assertEqual(result["SwapTotal"], 0)

    def test_cache_size_parser(self):
        self.assertEqual(probe.size_bytes("480MiB"), 480 * 1024 * 1024)
        self.assertEqual(probe.size_bytes("2G"), 2 * 1024**3)
        self.assertEqual(probe.size_bytes("32K"), 32 * 1024)
        self.assertIsNone(probe.size_bytes("not-a-size"))

    def test_flatten_missing_values_are_none(self):
        row = aggregate.flatten_profile({
            "schema_version": "mhrf.hardware-profile.v1",
            "worker_key": "ubuntu-24.04:0",
            "candidate_id": 0,
            "runner_label": "ubuntu-24.04",
            "cpu": {}, "memory": {}, "cache": {}, "storage": {}, "network": {},
        })
        self.assertIsNone(row["cpu_model"])
        self.assertIsNone(row["memory_read_gbs"])
        self.assertIsNone(row["github_tcp_connect_dns_ms"])

    def test_report_generation_empty_and_single_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "report"
            aggregate.build_report([], out)
            self.assertTrue((out / "MHRF_PHASE1_DISCOVERY.md").exists())
            self.assertTrue((out / "hardware-capabilities.csv").exists())
            profile = {
                "schema_version": "mhrf.hardware-profile.v1",
                "worker_key": "ubuntu-24.04:1",
                "candidate_id": 1,
                "runner_label": "ubuntu-24.04",
                "cpu": {"architecture": "x86_64", "model_name": "Fixture CPU",
                        "logical_cpus": 4, "features": {}},
                "memory": {"total_bytes": 8 * 1024**3, "benchmark": {}},
                "cache": {"l2_bytes_guest_visible": 0, "l3_bytes_guest_visible": 0},
                "storage": {}, "network": {},
            }
            aggregate.build_report([profile], out)
            self.assertIn("Profiles received: **1**",
                          (out / "MHRF_PHASE1_DISCOVERY.md").read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
