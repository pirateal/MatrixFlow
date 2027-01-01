#!/usr/bin/env python3
"""Tests for bounded worker fractal tiles and deterministic PNG assembly."""
from __future__ import annotations

import json
import unittest

from compute_benchmarks import reference_compute_output
from image_generation_campaign import assemble_fractal_png, build_image_suite
from worker import WorkerRuntime


class HypercloudImageGenerationTests(unittest.TestCase):
    def setUp(self):
        self.worker = WorkerRuntime("fractal-test-worker")

    def test_tile_tasks_are_bounded_and_independently_verified(self):
        tasks = build_image_suite(256, 128, 128, 64)
        self.assertEqual(len(tasks), 2)
        outputs = []
        for entry in tasks:
            task = {
                "protocol_version": 1,
                "task_id": entry["task_id"],
                "capability": entry["capability"],
                "payload": entry["payload"],
            }
            result = self.worker.execute(task)
            self.assertEqual(result["status"], "success", result.get("error"))
            self.assertEqual(result["output"], reference_compute_output(task))
            self.assertLess(len(json.dumps(result["output"]).encode()), 48 * 1024)
            outputs.append(result["output"])
        png = assemble_fractal_png(256, 128, outputs, 64)
        self.assertTrue(png.startswith(bytes([137, 80, 78, 71, 13, 10, 26, 10])))
        self.assertGreater(len(png), 100)

    def test_image_suite_rejects_oversized_or_invalid_requests(self):
        invalid = [
            (4096, 128, 128, 64),
            (128, 128, 64, 64),
            (128, 128, 128, 256),
        ]
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(ValueError):
                build_image_suite(*args)

    def test_png_assembly_rejects_missing_or_corrupt_tiles(self):
        with self.assertRaises(ValueError):
            assemble_fractal_png(128, 128, [], 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
