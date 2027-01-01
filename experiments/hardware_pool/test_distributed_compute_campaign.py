#!/usr/bin/env python3
"""Local multi-threaded qualification of the full distributed campaign scheduler."""
from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from distributed_compute_campaign import run_campaign
from pool_manager import HardwarePool
from worker import WorkerRuntime


class DistributedComputeCampaignTests(unittest.TestCase):
    def test_fifty_three_jobs_use_all_eight_leased_worker_runtimes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool = HardwarePool(
                Path(tmp) / "campaign.sqlite3",
                active_capacity=4,
                standby_capacity=4,
                heartbeat_timeout=60,
                lease_seconds=180,
            )
            runtimes = {
                f"campaign-worker-{index}": WorkerRuntime(f"campaign-worker-{index}")
                for index in range(8)
            }
            for worker_id, runtime in runtimes.items():
                pool.register(worker_id, runtime.inventory, runtime.capabilities)

            stop = threading.Event()
            failures: list[str] = []

            def worker_loop(worker_id: str, runtime: WorkerRuntime) -> None:
                role = "standby"
                last_heartbeat = 0.0
                while not stop.is_set():
                    now = time.monotonic()
                    try:
                        if now - last_heartbeat >= 0.25:
                            role = pool.heartbeat(worker_id)["role"]
                            last_heartbeat = now
                        if role == "active":
                            lease = pool.claim(worker_id)
                            if lease:
                                task = {
                                    "protocol_version": 1,
                                    "task_id": lease["task_id"],
                                    "capability": lease["capability"],
                                    "payload": lease["payload"],
                                }
                                result = runtime.execute(task)
                                if result["status"] == "success":
                                    pool.complete(
                                        worker_id, lease["task_id"],
                                        lease["lease_token"], result,
                                    )
                                else:
                                    pool.fail(
                                        worker_id, lease["task_id"],
                                        lease["lease_token"], result.get("error", "failed"),
                                    )
                    except Exception as exc:
                        failures.append(f"{worker_id}: {type(exc).__name__}: {exc}")
                        return
                    time.sleep(0.005)

            threads = [
                threading.Thread(
                    target=worker_loop,
                    args=(worker_id, runtime),
                    daemon=True,
                    name=worker_id,
                )
                for worker_id, runtime in runtimes.items()
            ]
            for thread in threads:
                thread.start()
            try:
                report = run_campaign(
                    pool,
                    timeout_seconds=900,
                    report_path=Path(tmp) / "campaign-report.json",
                )
            finally:
                stop.set()
                for thread in threads:
                    thread.join(timeout=5)

            self.assertEqual(failures, [])
            self.assertTrue(report["all_results_verified"])
            self.assertEqual(report["tasks_submitted"], 53)
            self.assertEqual(report["tasks_completed"], 53)
            self.assertEqual(report["tasks_verified"], 53)
            self.assertEqual(report["workers_used"], 8)
            self.assertEqual(report["capacity"]["during"]["active_online"], 8)
            self.assertEqual(report["capacity"]["after"]["active_online"], 4)
            self.assertTrue((Path(tmp) / "campaign-report.json").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
