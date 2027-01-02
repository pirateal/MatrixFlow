#!/usr/bin/env python3
"""Integration tests for Compute Factory using the real SQLite HardwarePool and worker runtime."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
sys.path.insert(0, str(EXPERIMENTS / "hardware_pool"))
sys.path.insert(0, str(EXPERIMENTS / "hypercloud"))

from hardware_pool.pool_manager import HardwarePool
from hardware_pool.worker import WorkerRuntime
from control_plane import HypercloudControlPlane
from compute_factory import ComputeFactory


class ComputeFactoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.pool = HardwarePool(
            root / "pool.sqlite3",
            active_capacity=4,
            standby_capacity=0,
            heartbeat_timeout=60,
            lease_seconds=120,
        )
        self.runtimes = {}
        for index in range(4):
            worker_id = f"worker-{index}"
            runtime = WorkerRuntime(worker_id)
            self.runtimes[worker_id] = runtime
            self.pool.register(worker_id, runtime.inventory, runtime.capabilities)
        self.control_plane = HypercloudControlPlane(self.pool)
        self.factory_db = root / "factory.sqlite3"
        self.factory = ComputeFactory(self.control_plane, self.factory_db)

    def tearDown(self):
        self.temp.cleanup()

    def _execute_round_robin(self):
        completed = 0
        while True:
            progressed = False
            for worker_id, runtime in self.runtimes.items():
                claim = self.pool.claim(worker_id)
                if claim is None:
                    continue
                progressed = True
                result = runtime.execute({
                    "protocol_version": 1,
                    "task_id": claim["task_id"],
                    "capability": claim["capability"],
                    "payload": claim["payload"],
                })
                self.pool.complete(worker_id, claim["task_id"], claim["lease_token"], result)
                completed += 1
            if not progressed:
                return completed

    def test_catalog_is_explicit_and_default_deny(self):
        catalog = self.factory.catalog()
        names = {item["workload"] for item in catalog["workloads"]}
        self.assertEqual(names, {"mandelbrot.render", "matrixflow.fp4.logic_fabric"})
        with self.assertRaises(PermissionError):
            self.factory.submit("arbitrary.shell", {}, job_id="denied-job")

    def test_mandelbrot_job_fans_out_and_reduces_exact_coverage(self):
        job = self.factory.submit(
            "mandelbrot.render",
            {"image_width": 320, "image_height": 192, "tile_size": 64, "max_iter": 48},
            job_id="mandelbrot-test",
        )
        self.assertEqual(job["state"], "queued")
        self.assertEqual(job["task_count"], 15)
        completed = self._execute_round_robin()
        self.assertEqual(completed, 15)

        result = self.factory.status("mandelbrot-test")
        self.assertEqual(result["state"], "completed")
        self.assertEqual(result["result"]["pixels_covered"], 320 * 192)
        self.assertTrue(result["result"]["coverage_exact"])
        self.assertFalse(result["result"]["assembled_image"])
        self.assertEqual(result["result"]["tile_count"], 15)
        self.assertEqual(len(result["result"]["tile_manifest_sha256"]), 64)
        self.assertGreaterEqual(len(result["result"]["worker_distribution"]), 2)
        self.assertTrue(all(task["state"] == "completed" for task in result["tasks"]))

    def test_fp4_logic_fabric_recovers_a_failed_first_attempt(self):
        job = self.factory.submit(
            "matrixflow.fp4.logic_fabric",
            {},
            job_id="fp4-fabric-test",
            requirements={"initial_worker_id": "worker-0"},
            max_attempts=3,
        )
        self.assertEqual(job["task_count"], 16)

        first = self.pool.claim("worker-0")
        self.assertIsNotNone(first)
        self.pool.fail("worker-0", first["task_id"], first["lease_token"], "injected worker interruption")
        retried = self.pool.claim("worker-1")
        self.assertIsNotNone(retried)
        self.assertEqual(retried["task_id"], first["task_id"])
        result = self.runtimes["worker-1"].execute({
            "protocol_version": 1,
            "task_id": retried["task_id"],
            "capability": retried["capability"],
            "payload": retried["payload"],
        })
        self.pool.complete("worker-1", retried["task_id"], retried["lease_token"], result)
        self._execute_round_robin()

        finished = self.factory.status("fp4-fabric-test")
        self.assertEqual(finished["state"], "completed")
        self.assertEqual(finished["result"]["truth_tables_verified"], 16)
        self.assertEqual(finished["result"]["total_evaluations"], 16 * 64 * 256)
        retried_row = next(x for x in finished["tasks"] if x["task_id"] == first["task_id"])
        self.assertEqual(retried_row["attempts"], 2)

    def test_job_submission_is_idempotent_for_same_request(self):
        first = self.factory.submit(
            "matrixflow.fp4.logic_fabric", {}, job_id="same-job"
        )
        second = self.factory.submit(
            "matrixflow.fp4.logic_fabric", {}, job_id="same-job"
        )
        self.assertEqual(first["job_id"], second["job_id"])
        self.assertEqual(first["task_count"], second["task_count"])
        self.assertEqual(self.pool.snapshot()["tasks"].get("queued"), 16)

    def test_job_survives_factory_reopen(self):
        self.factory.submit("matrixflow.fp4.logic_fabric", {}, job_id="durable-job")
        reopened = ComputeFactory(self.control_plane, self.factory_db)
        status = reopened.status("durable-job")
        self.assertEqual(status["state"], "queued")
        self.assertEqual(len(status["tasks"]), 16)

    def test_workload_parameter_and_resource_limits(self):
        with self.assertRaises(ValueError):
            self.factory.submit(
                "mandelbrot.render",
                {"image_width": 4096, "image_height": 4096},
                job_id="too-large",
            )
        with self.assertRaises(ValueError):
            self.factory.submit(
                "mandelbrot.render",
                {"image_width": 320, "image_height": 192, "tile_size": 16},
                job_id="tile-too-small",
            )
        with self.assertRaises(ValueError):
            self.factory.submit(
                "matrixflow.fp4.logic_fabric",
                {"shell": "not-allowed"},
                job_id="bad-params",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
