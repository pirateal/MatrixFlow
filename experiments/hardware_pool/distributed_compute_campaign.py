"""Drive the deterministic compute campaign through the live HardwarePool queue."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

try:
    from .compute_benchmarks import build_compute_suite, percentile, reference_compute_output
except ImportError:
    from compute_benchmarks import build_compute_suite, percentile, reference_compute_output


def _task_events(manager, task_id: str) -> list[dict[str, Any]]:
    with manager._connect() as db:
        rows = db.execute(
            "SELECT event,at,worker_id FROM events WHERE task_id=? ORDER BY event_id",
            (task_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def run_campaign(
    manager,
    *,
    timeout_seconds: float = 900.0,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Scale to eight authenticated workers, execute 65 tasks and verify all outputs."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    starting = manager.snapshot()
    worker_rows = [
        worker for worker in starting["workers"]
        if worker["status"] == "online"
    ]
    if len(worker_rows) != 8:
        raise RuntimeError(
            f"compute campaign requires eight live registered workers; found {len(worker_rows)}"
        )
    if starting["pool"]["active_online"] != 4 or starting["pool"]["standby_online"] != 4:
        raise RuntimeError("compute campaign requires a 4-active / 4-standby starting pool")

    campaign_started = time.time()
    scale_at = time.time()
    scale = manager.set_active_capacity(8, now=scale_at)
    if scale["pool"]["active_online"] != 8:
        raise RuntimeError("elastic pool failed to activate all eight workers")
    target_workers = {worker["worker_id"] for worker in worker_rows}

    # Wait for a post-promotion heartbeat from every worker. Database roles are
    # changed atomically by the controller, but each remote worker caches its
    # claim eligibility until it receives the next heartbeat response.
    ready_deadline = time.monotonic() + min(30.0, timeout_seconds)
    while time.monotonic() < ready_deadline:
        state = manager.snapshot()
        acknowledged = {
            worker["worker_id"] for worker in state["workers"]
            if worker["status"] == "online"
            and worker["role"] == "active"
            and worker["last_seen"] >= scale_at + 0.05
        }
        if acknowledged == target_workers:
            break
        time.sleep(0.25)
    else:
        raise TimeoutError(
            "not all eight remote workers acknowledged the active target: "
            + json.dumps(sorted(target_workers - acknowledged))
        )

    entries = build_compute_suite()
    expected = {
        entry["task_id"]: reference_compute_output({
            "protocol_version": 1,
            "task_id": entry["task_id"],
            "capability": entry["capability"],
            "payload": entry["payload"],
        })
        for entry in entries
    }

    submit_started = time.time()
    ordered_workers = sorted(target_workers)
    pinned_initial_wave = {}
    for index, entry in enumerate(entries):
        # Make the first wave a real eight-node qualification: one task is
        # initially assigned to each authenticated worker. The remaining
        # workload uses ordinary shared queue scheduling. If a pinned worker
        # disappears, the existing retry/lease recovery policy can reassign it.
        requirements = None
        if index < len(ordered_workers):
            worker_id = ordered_workers[index]
            requirements = {"initial_worker_id": worker_id}
            pinned_initial_wave[entry["task_id"]] = worker_id
        manager.submit(
            entry["task_id"],
            entry["capability"],
            entry["payload"],
            requirements=requirements,
            max_attempts=entry.get("max_attempts", 3),
            now=submit_started,
        )

    print("MATRIXFLOW_COMPUTE_CAMPAIGN_SUBMITTED " + json.dumps({
        "tasks": len(entries),
        "active_workers": sorted(target_workers),
        "capabilities": sorted({entry["capability"] for entry in entries}),
        "maximum_payload_bytes": max(
            len(json.dumps(entry["payload"], separators=(",", ":")).encode())
            for entry in entries
        ),
    }, sort_keys=True), flush=True)

    deadline = time.monotonic() + timeout_seconds
    tasks_by_id = {entry["task_id"]: entry for entry in entries}
    last_completed = -1
    while time.monotonic() < deadline:
        states = [manager.task(task_id) for task_id in tasks_by_id]
        completed = sum(task["status"] == "completed" for task in states)
        failed = [task for task in states if task["status"] == "failed"]
        if failed:
            raise RuntimeError(
                "compute tasks exhausted their retry budget: "
                + ", ".join(task["task_id"] for task in failed)
            )
        if completed != last_completed:
            print("MATRIXFLOW_COMPUTE_CAMPAIGN_PROGRESS " + json.dumps({
                "completed": completed, "total": len(entries),
                "queued": sum(task["status"] == "queued" for task in states),
                "leased": sum(task["status"] == "leased" for task in states),
            }, sort_keys=True), flush=True)
            last_completed = completed
        if completed == len(entries):
            break
        time.sleep(0.4)
    else:
        remaining = [
            {"task_id": task["task_id"], "status": task["status"],
             "worker_id": task["worker_id"], "attempts": task["attempts"]}
            for task in (manager.task(task_id) for task_id in tasks_by_id)
            if task["status"] != "completed"
        ]
        raise TimeoutError(
            "compute campaign timed out with unfinished tasks: "
            + json.dumps(remaining, sort_keys=True)
        )

    completed_at = time.time()
    task_records = []
    queue_waits = []
    end_to_end = []
    compute_times = []
    workers: dict[str, dict[str, Any]] = {}
    capabilities: dict[str, dict[str, Any]] = {}
    total_work_units = 0

    for task_id, entry in tasks_by_id.items():
        task = manager.task(task_id)
        if task["status"] != "completed" or not isinstance(task["result"], dict):
            raise AssertionError(f"missing completed result for {task_id}")
        result = task["result"]
        if result.get("status") != "success":
            raise AssertionError(f"worker reported failure for {task_id}")
        if result.get("output") != expected[task_id]:
            raise AssertionError(
                f"independent reference mismatch for {task_id}: "
                f"{result.get('output')} != {expected[task_id]}"
            )
        if not result.get("worker_id"):
            raise AssertionError(f"result omitted worker identity for {task_id}")

        events = _task_events(manager, task_id)
        lease_event = next((event for event in events if event["event"] == "task_leased"), None)
        complete_event = next((event for event in reversed(events)
                               if event["event"] == "task_completed"), None)
        if lease_event is None or complete_event is None:
            raise AssertionError(f"event trace incomplete for {task_id}")
        queue_wait = max(0.0, lease_event["at"] - task["created_at"])
        elapsed = max(0.0, complete_event["at"] - task["created_at"])
        compute_seconds = float(result.get("compute_seconds", 0.0))
        work_units = int(result.get("work_units", 0))
        queue_waits.append(queue_wait)
        end_to_end.append(elapsed)
        compute_times.append(compute_seconds)
        total_work_units += work_units

        worker_id = result["worker_id"]
        worker = workers.setdefault(worker_id, {
            "worker_id": worker_id,
            "architecture": manager.worker(worker_id)["architecture"],
            "tasks": 0,
            "compute_seconds": 0.0,
            "work_units": 0,
        })
        worker["tasks"] += 1
        worker["compute_seconds"] += compute_seconds
        worker["work_units"] += work_units

        cap = capabilities.setdefault(entry["capability"], {
            "tasks": 0, "compute_seconds": 0.0, "work_units": 0,
        })
        cap["tasks"] += 1
        cap["compute_seconds"] += compute_seconds
        cap["work_units"] += work_units

        task_records.append({
            "task_id": task_id,
            "capability": entry["capability"],
            "worker_id": worker_id,
            "architecture": worker["architecture"],
            "attempts": task["attempts"],
            "queue_wait_seconds": round(queue_wait, 6),
            "end_to_end_seconds": round(elapsed, 6),
            "compute_seconds": compute_seconds,
            "work_units": work_units,
            "output": result["output"],
        })

    ending = manager.snapshot()
    active_distribution = {
        worker["worker_id"]: worker["role"]
        for worker in ending["workers"]
    }
    # Restore baseline only after every accepted task is complete and verified.
    restored = manager.set_active_capacity(4)
    if restored["pool"]["active_online"] != 4 or restored["pool"]["standby_online"] != 4:
        raise AssertionError("compute campaign did not restore 4-active / 4-standby baseline")

    wall_seconds = completed_at - campaign_started
    for worker in workers.values():
        worker["compute_seconds"] = round(worker["compute_seconds"], 6)
    for cap in capabilities.values():
        cap["compute_seconds"] = round(cap["compute_seconds"], 6)

    if len(workers) != 8:
        raise AssertionError(
            "the distributed campaign did not obtain compute results from all eight workers: "
            + json.dumps(sorted(target_workers - set(workers)))
        )

    report = {
        "schema_version": 1,
        "campaign": "matrixflow-hypercloud-distributed-compute-v1",
        "execution_transport": "authenticated TLS over existing reverse-link MuxTunnel pool-control streams",
        "started_at": campaign_started,
        "completed_at": completed_at,
        "wall_seconds": round(wall_seconds, 6),
        "workers_expected": 8,
        "workers_used": len(workers),
        "pinned_initial_wave": pinned_initial_wave,
        "worker_architectures": {
            worker_id: data["architecture"] for worker_id, data in sorted(workers.items())
        },
        "worker_distribution": {
            worker_id: data for worker_id, data in sorted(workers.items())
        },
        "tasks_submitted": len(entries),
        "tasks_completed": len(task_records),
        "tasks_verified": sum(1 for record in task_records if record["output"] == expected[record["task_id"]]),
        "all_results_verified": len(task_records) == len(entries),
        "total_work_units": total_work_units,
        "tasks_per_second": round(len(task_records) / max(wall_seconds, 1e-9), 3),
        "queue_wait_seconds": {
            "p50": percentile(queue_waits, 0.50),
            "p95": percentile(queue_waits, 0.95),
            "max": round(max(queue_waits), 6) if queue_waits else None,
        },
        "end_to_end_seconds": {
            "p50": percentile(end_to_end, 0.50),
            "p95": percentile(end_to_end, 0.95),
            "max": round(max(end_to_end), 6) if end_to_end else None,
        },
        "worker_compute_seconds": {
            "total": round(sum(compute_times), 6),
            "p50": percentile(compute_times, 0.50),
            "p95": percentile(compute_times, 0.95),
        },
        "capability_summary": capabilities,
        "capacity": {
            "before": starting["pool"],
            "during": scale["pool"],
            "after": restored["pool"],
        },
        "task_records": task_records,
    }
    if report_path:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("MATRIXFLOW_HYPERCLOUD_DISTRIBUTED_COMPUTE_PASS "
          + json.dumps({key: value for key, value in report.items()
                        if key not in ("task_records",)}, sort_keys=True), flush=True)
    return report
