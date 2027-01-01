#!/usr/bin/env python3
"""Cross-architecture correctness tests for every distributed CPU workload."""
from __future__ import annotations

import unittest

from compute_benchmarks import (
    COMPUTE_CAPABILITIES,
    build_compute_suite,
    reference_compute_output,
)
from worker import WorkerRuntime, validate_task


class DistributedComputeWorkloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.worker = WorkerRuntime("compute-qualification-local")

    def test_every_campaign_workload_matches_reference(self) -> None:
        tasks = build_compute_suite()
        self.assertEqual(len(tasks), 65)
        seen = set()
        for entry in tasks:
            with self.subTest(task_id=entry["task_id"]):
                task = {
                    "protocol_version": 1,
                    "task_id": entry["task_id"],
                    "capability": entry["capability"],
                    "payload": entry["payload"],
                }
                result = self.worker.execute(task)
                self.assertEqual(result["status"], "success", result.get("error"))
                self.assertEqual(
                    result["output"],
                    reference_compute_output(task),
                )
                self.assertGreaterEqual(result["compute_seconds"], 0)
                self.assertGreater(result.get("work_units", 0), 0)
                seen.add(entry["capability"])
        self.assertEqual(seen, set(COMPUTE_CAPABILITIES) - {"image.fractal_tile"})

    def test_fp4_and_gemm_are_repeatable(self) -> None:
        tasks = [
            {
                "protocol_version": 1,
                "task_id": "repeat-fp4",
                "capability": "compute.fp4_vector",
                "payload": {"length": 65536, "seed": 991, "operation": "xor"},
            },
            {
                "protocol_version": 1,
                "task_id": "repeat-gemm",
                "capability": "compute.int32_gemm",
                "payload": {"size": 48, "seed": 77},
            },
        ]
        for task in tasks:
            first = self.worker.execute(task)
            second = self.worker.execute(task)
            self.assertEqual(first["output"], second["output"])


    def test_cache_layouts_touch_identical_data_with_expected_ordering(self) -> None:
        outputs = {}
        for traversal in ("linear", "tiled", "line_interleaved"):
            task = {
                "protocol_version": 1,
                "task_id": "cache-" + traversal,
                "capability": "compute.cache_layout",
                "payload": {
                    "size_bytes": 65536, "passes": 2, "seed": 613,
                    "traversal": traversal,
                },
            }
            result = self.worker.execute(task)
            self.assertEqual(result["status"], "success", result.get("error"))
            self.assertEqual(result["output"], reference_compute_output(task))
            outputs[traversal] = result["output"]

        self.assertEqual(
            len({item["buffer_sha256"] for item in outputs.values()}), 1
        )
        self.assertEqual(len({item["checksum"] for item in outputs.values()}), 1)
        self.assertEqual(
            outputs["linear"]["traversal_sha256"],
            outputs["tiled"]["traversal_sha256"],
        )
        self.assertNotEqual(
            outputs["linear"]["traversal_sha256"],
            outputs["line_interleaved"]["traversal_sha256"],
        )

    def test_cellular_lattice_is_repeatable_and_reference_verified(self) -> None:
        task = {
            "protocol_version": 1,
            "task_id": "life-repeat",
            "capability": "compute.cellular_lattice",
            "payload": {
                "width": 48, "height": 40, "generations": 18, "seed": 719,
            },
        }
        first = self.worker.execute(task)
        second = self.worker.execute(task)
        self.assertEqual(first["status"], "success", first.get("error"))
        self.assertEqual(first["output"], reference_compute_output(task))
        self.assertEqual(first["output"], second["output"])

    def test_large_task_descriptors_remain_bounded(self) -> None:
        task = {
            "protocol_version": 1,
            "task_id": "largest-fp4",
            "capability": "compute.fp4_vector",
            "payload": {
                "length": 1_048_576,
                "seed": 5,
                "operation": "add",
            },
        }
        validated = validate_task(task)
        self.assertEqual(validated["payload"]["length"], 1_048_576)
        self.assertLess(len(str(validated).encode()), 1024)

    def test_unknown_compute_capability_is_default_deny(self) -> None:
        with self.assertRaises(PermissionError):
            validate_task({
                "protocol_version": 1,
                "task_id": "not-allowed",
                "capability": "compute.shell",
                "payload": {},
            })

    def test_invalid_workload_limits_fail_closed(self) -> None:
        invalid = [
            ("compute.fp4_vector", {"length": 1_048_577, "seed": 1, "operation": "add"}),
            ("compute.int32_gemm", {"size": 193, "seed": 1}),
            ("compute.sha256", {"size_mib": 65, "seed": 1}),
            ("compute.memory_scan", {"size_mib": 65, "passes": 1, "seed": 1}),
            ("compute.prime_sieve", {"limit": 5_000_001}),
            ("compute.sort", {"count": 500_001, "seed": 1}),
            ("compute.monte_carlo", {"samples": 5_000_001, "seed": 1}),
            ("compute.cache_layout", {"size_bytes": 4_194_305, "passes": 1, "seed": 1, "traversal": "linear"}),
            ("compute.cache_layout", {"size_bytes": 65536, "passes": 1, "seed": 1, "traversal": "random"}),
            ("compute.cellular_lattice", {"width": 129, "height": 32, "generations": 4, "seed": 1}),
            ("image.fractal_tile", {"image_width": 256, "image_height": 256, "x0": 0, "y0": 0, "width": 129, "height": 128, "max_iter": 64}),
        ]
        for capability, payload in invalid:
            with self.subTest(capability=capability):
                result = self.worker.execute({
                    "protocol_version": 1,
                    "task_id": "invalid-limit",
                    "capability": capability,
                    "payload": payload,
                })
                self.assertEqual(result["status"], "failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
