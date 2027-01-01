"""Quick FP4-versus-FP8 MatrixFlow task benchmark through HardwarePool leases.

This compares MatrixFlow's 4-bit packed symbol path against an 8-bit byte-cell
path using the same deterministic 0..15 input symbols. FP4 addition wraps at
15; FP8 keeps the carry. This is not an IEEE E4M3/E5M2 floating-point test.
"""
from __future__ import annotations

import json
import tempfile
import time
from typing import Any

try:
    from .compute_benchmarks import reference_compute_output
    from .pool_manager import HardwarePool
    from .worker import WorkerRuntime
except ImportError:
    from compute_benchmarks import reference_compute_output
    from pool_manager import HardwarePool
    from worker import WorkerRuntime


def run_quick_benchmark(
    *,
    length: int = 1_048_576,
    seed: int = 73,
    report_path: str | None = None,
) -> dict[str, Any]:
    """Run FP4 and FP8 jobs sequentially on one leased Hypercloud worker."""
    if type(length) is not int or not 1 <= length <= 1_048_576:
        raise ValueError("length must be in 1..1048576")
    if type(seed) is not int or not 0 <= seed <= 0x7FFFFFFF:
        raise ValueError("seed must be in 0..2147483647")

    worker_id = "fp4-fp8-quick-bench"
    payload = {"length": length, "seed": seed, "operation": "add"}
    records: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="matrixflow-fp4-fp8-") as tempdir:
        pool = HardwarePool(
            f"{tempdir}/pool.sqlite3",
            active_capacity=1,
            standby_capacity=0,
            heartbeat_timeout=60,
            lease_seconds=120,
        )
        worker = WorkerRuntime(worker_id)
        pool.register(worker_id, worker.inventory, worker.capabilities)

        for label, capability in (
            ("fp4", "compute.fp4_vector"),
            ("fp8", "compute.fp8_vector"),
        ):
            task_id = f"quick-{label}-{length}"
            created_at = time.time()
            pool.submit(
                task_id,
                capability,
                payload,
                requirements={"initial_worker_id": worker_id},
                max_attempts=1,
                now=created_at,
            )
            lease = pool.claim(worker_id, now=created_at + 0.001)
            if not lease or lease["task_id"] != task_id:
                raise RuntimeError(f"Hypercloud did not lease {label} task to the benchmark worker")
            task = {
                "protocol_version": 1,
                "task_id": task_id,
                "capability": capability,
                "payload": lease["payload"],
            }
            result = worker.execute(task)
            if result["status"] != "success":
                raise RuntimeError(f"{label} task failed: {result.get('error')}")
            pool.complete(
                worker_id,
                task_id,
                lease["lease_token"],
                result,
                now=result["finished_at"],
            )
            accepted = pool.task(task_id)
            if accepted["status"] != "completed":
                raise AssertionError(f"{label} result was not accepted by HardwarePool")
            expected = reference_compute_output(task)
            if accepted["result"]["output"] != expected:
                raise AssertionError(f"{label} result differs from its independent reference")

            compute_seconds = float(result["compute_seconds"])
            records[label] = {
                "task_id": task_id,
                "worker_id": worker_id,
                "architecture": worker.inventory["cpu"]["architecture"],
                "cells": length,
                "compute_seconds": compute_seconds,
                "cells_per_second": round(length / max(compute_seconds, 1e-12), 2),
                "output_bytes": result["output"]["packed_bytes"],
                "output_sha256": result["output"]["sha256"],
                "output_sum": result["output"]["sum"],
                "wrap_or_carry_count": result["output"]["carry_count"],
                "lease_attempts": accepted["attempts"],
                "verified": True,
            }

    fp4 = records["fp4"]
    fp8 = records["fp8"]
    if fp4["wrap_or_carry_count"] != fp8["wrap_or_carry_count"]:
        raise AssertionError("FP4 and FP8 inputs produced different carry counts")
    if fp8["output_sum"] - fp4["output_sum"] != 16 * fp4["wrap_or_carry_count"]:
        raise AssertionError("FP4 wrap accounting does not match the full-width FP8 sum")
    if fp8["output_bytes"] != 2 * fp4["output_bytes"]:
        raise AssertionError("expected FP8 byte cells to use twice the FP4 packed storage")

    report = {
        "schema_version": 1,
        "benchmark": "matrixflow-hypercloud-fp4-vs-fp8-quick",
        "execution_path": "HardwarePool SQLite queue -> task lease -> WorkerRuntime -> accepted result",
        "numeric_semantics": (
            "same deterministic 4-bit input symbols; FP4 add wraps modulo 16; "
            "FP8 byte-cell add retains the carry"
        ),
        "format_note": "FP8 means one-byte MatrixFlow cell here, not IEEE E4M3/E5M2.",
        "worker": worker_id,
        "architecture": fp4["architecture"],
        "cells": length,
        "operation": "add",
        "results": records,
        "comparison": {
            "fp4_to_fp8_output_storage_ratio": round(
                fp4["output_bytes"] / fp8["output_bytes"], 3
            ),
            "fp4_storage_reduction_percent": round(
                (1 - fp4["output_bytes"] / fp8["output_bytes"]) * 100, 2
            ),
            "fp8_to_fp4_cell_throughput_ratio": round(
                fp8["cells_per_second"] / max(fp4["cells_per_second"], 1e-12), 3
            ),
            "fp4_wrapped_additions": fp4["wrap_or_carry_count"],
            "fp8_preserved_addition_carries": fp8["wrap_or_carry_count"],
            "all_results_verified": True,
        },
    }
    if report_path:
        from pathlib import Path
        target = Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("MATRIXFLOW_FP4_FP8_QUICK_BENCHMARK " + json.dumps(report, sort_keys=True), flush=True)
    return report


if __name__ == "__main__":
    run_quick_benchmark()
