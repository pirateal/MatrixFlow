#!/usr/bin/env python3
"""Run a bounded, local Hypercloud elastic-pool lifecycle demonstration.

The demo registers explicitly named simulated workers in a temporary SQLite
pool, exercises the real HardwarePool lease/role transitions, and runs a
fixed allowlisted FP4-vector handler. It demonstrates orchestration policy; it
is not a claim of eight remote machines executing over the network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))

from hardware_pool.pool_manager import HardwarePool
from hardware_pool.elastic_scaler import ElasticScaler


def _inventory(architecture: str) -> dict[str, Any]:
    return {
        "cpu": {
            "architecture": architecture,
            "model": "elastic-demo simulated worker",
            "cache": [{"level": 3, "size_bytes": 32 * 1024 * 1024}],
        },
        "memory": {"memtotal_bytes": 8 * 1024 * 1024 * 1024},
        "demo": {"simulated": True},
    }


def _run(db_path: Path, task_count: int) -> dict[str, Any]:
    pool = HardwarePool(
        db_path, active_capacity=4, standby_capacity=4,
        heartbeat_timeout=3600, lease_seconds=120,
    )
    worker_ids = [f"elastic-demo-worker-{index}" for index in range(8)]
    for index, worker_id in enumerate(worker_ids):
        architecture = "x86_64" if index % 2 == 0 else "aarch64"
        pool.register(worker_id, _inventory(architecture),
                      ["fp4.vector_add"], now=1000)

    scaler = ElasticScaler(
        pool, minimum_active=4, maximum_active=8,
        scale_up_queue_threshold=4, idle_timeout_seconds=5,
        cooldown_seconds=0,
    )
    baseline = pool.snapshot(now=1000)["pool"]
    for index in range(task_count):
        a = [index % 16, (index + 1) % 16, (index + 2) % 16, (index + 3) % 16]
        b = [3, 5, 7, 9]
        pool.submit(
            f"elastic-demo-task-{index}",
            "fp4.vector_add",
            {"a": a, "b": b, "expected": [(x + y) % 16 for x, y in zip(a, b)]},
            now=1001,
        )

    burst = scaler.evaluate(now=1002)
    if burst["target_active"] != 8 or burst["active_online"] != 8:
        raise RuntimeError(
            "elastic scale-up did not activate all eight registered demo workers: "
            + json.dumps(burst, sort_keys=True)
        )

    verified = 0
    assignments: dict[str, int] = {}
    tick = 1003
    while verified < task_count:
        progress = False
        for worker_id in worker_ids:
            lease = pool.claim(worker_id, now=tick)
            if lease is None:
                continue
            payload = lease["payload"]
            output = [
                (int(x) + int(y)) % 16
                for x, y in zip(payload["a"], payload["b"])
            ]
            digest = hashlib.sha256(
                json.dumps(output, separators=(",", ":")).encode()
            ).hexdigest()
            result = {"output": output, "sha256": digest}
            if output != payload["expected"]:
                raise RuntimeError(f"reference mismatch for {lease['task_id']}")
            completed = pool.complete(
                worker_id, lease["task_id"], lease["lease_token"], result, now=tick + 1
            )
            if completed["status"] != "completed":
                raise RuntimeError(f"task did not complete: {lease['task_id']}")
            verified += 1
            assignments[worker_id] = assignments.get(worker_id, 0) + 1
            progress = True
            tick += 2
            if verified >= task_count:
                break
        if not progress:
            raise RuntimeError(
                f"no eligible worker could claim remaining work ({verified}/{task_count})"
            )

    idle_start = scaler.evaluate(now=tick + 1)
    scale_down = scaler.evaluate(now=tick + 7)
    final_pool = pool.snapshot(now=tick + 8)["pool"]
    if scale_down["action"] != "scale_down":
        raise RuntimeError("elastic scale-down did not occur after the idle window")
    if final_pool["active_online"] != 4 or final_pool["standby_online"] != 4:
        raise RuntimeError("pool did not return to the 4-active / 4-standby baseline")

    return {
        "demo": "hypercloud-elastic-worker-pool",
        "execution_mode": "local lifecycle simulation with real SQLite pool/lease transitions",
        "baseline": {
            "active": baseline["active_online"],
            "standby": baseline["standby_online"],
        },
        "burst": {
            "action": burst["action"],
            "active": burst["active_online"],
            "standby": burst["standby_online"],
        },
        "workload": {
            "capability": "fp4.vector_add",
            "submitted": task_count,
            "completed": verified,
            "results_verified": verified == task_count,
            "worker_assignments": assignments,
        },
        "idle_observation": {
            "action": idle_start["action"],
            "target_active": idle_start["target_active"],
        },
        "scale_down": {
            "action": scale_down["action"],
            "active": final_pool["active_online"],
            "standby": final_pool["standby_online"],
            "draining": final_pool.get("draining_online", 0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=16,
                        help="number of small fixed FP4 vector-add jobs (default: 16)")
    parser.add_argument("--db", type=Path, default=None,
                        help="optional persistent demo database; default uses a temporary database")
    parser.add_argument("--json", action="store_true",
                        help="print machine-readable JSON only")
    args = parser.parse_args()
    if args.tasks < 4 or args.tasks > 1024:
        parser.error("--tasks must be between 4 and 1024")

    if args.db is not None:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        result = _run(args.db, args.tasks)
    else:
        with tempfile.TemporaryDirectory(prefix="matrixflow-elastic-demo-") as tmp:
            result = _run(Path(tmp) / "pool.sqlite3", args.tasks)

    print(json.dumps(result, indent=None if args.json else 2, sort_keys=True))


if __name__ == "__main__":
    main()
