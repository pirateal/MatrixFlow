#!/usr/bin/env python3
"""Persistent, plugin-based job orchestration over the existing MatrixFlow Hypercloud pool.

Compute Factory owns job/workflow metadata and fan-out/fan-in. HardwarePool remains
the authority for worker identity, scheduling, task leases, retries and completion.
No new worker registry, transport, shell endpoint or network listener is introduced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
for _path in (EXPERIMENTS_ROOT, EXPERIMENTS_ROOT / "hardware_pool"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hardware_pool.pool_manager import HardwarePool
from hardware_pool.compute_benchmarks import reference_compute_output
from control_plane import HypercloudControlPlane, SERVICE_CATALOG

SCHEMA_VERSION = 1
MAX_TASKS_PER_JOB = 256
MAX_ATTEMPTS = 20
_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REQUIREMENT_KEYS = {"architecture", "min_l3_cache_bytes", "initial_worker_id", "recovery_only_promoted"}

FACTORY_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    workload TEXT NOT NULL,
    params_json TEXT NOT NULL,
    requirements_json TEXT NOT NULL,
    state TEXT NOT NULL,
    task_count INTEGER NOT NULL,
    result_json TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS jobs_recent ON jobs(created_at DESC);
CREATE TABLE IF NOT EXISTS job_tasks (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    task_id TEXT NOT NULL UNIQUE,
    service TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    state TEXT NOT NULL,
    worker_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error TEXT,
    updated_at REAL NOT NULL,
    PRIMARY KEY(job_id, ordinal)
);
CREATE INDEX IF NOT EXISTS job_tasks_state ON job_tasks(job_id, state);
CREATE TABLE IF NOT EXISTS job_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    at REAL NOT NULL,
    event TEXT NOT NULL,
    task_id TEXT,
    detail_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS job_events_recent ON job_events(job_id, event_id);
"""


class ComputeFactoryError(RuntimeError):
    """Base error for Compute Factory operations."""


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def _requirements(value: dict | None) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - _REQUIREMENT_KEYS:
        raise ValueError("requirements contain unsupported fields")
    result = dict(value)
    if "architecture" in result and result["architecture"] not in {"x86_64", "aarch64", "arm64"}:
        raise ValueError("architecture must be x86_64, aarch64 or arm64")
    if "min_l3_cache_bytes" in result:
        result["min_l3_cache_bytes"] = _integer(
            result["min_l3_cache_bytes"], "min_l3_cache_bytes", 0, 2**50
        )
    if "initial_worker_id" in result:
        worker_id = result["initial_worker_id"]
        if not isinstance(worker_id, str) or not worker_id or len(worker_id) > 128:
            raise ValueError("initial_worker_id must contain 1..128 characters")
    if "recovery_only_promoted" in result and type(result["recovery_only_promoted"]) is not bool:
        raise ValueError("recovery_only_promoted must be a boolean")
    return result


class Workload:
    """Small explicit plugin contract. Plugins are registered in code, never loaded dynamically."""

    name = ""
    description = ""
    services: tuple[str, ...] = ()

    def normalize(self, params: dict) -> dict:
        raise NotImplementedError

    def plan(self, params: dict) -> list[dict]:
        raise NotImplementedError

    def reduce(self, params: dict, task_records: list[dict]) -> dict:
        raise NotImplementedError


class MandelbrotRenderWorkload(Workload):
    name = "mandelbrot.render"
    description = "Split a bounded Mandelbrot image into independently scheduled CPU tiles."
    services = ("compute.mandelbrot.tile",)

    def normalize(self, params: dict) -> dict:
        if not isinstance(params, dict):
            raise ValueError("workload parameters must be an object")
        unknown = set(params) - {"image_width", "image_height", "tile_size", "max_iter"}
        if unknown:
            raise ValueError("unsupported Mandelbrot parameters: " + ", ".join(sorted(unknown)))
        width = _integer(params.get("image_width", 320), "image_width", 64, 1024)
        height = _integer(params.get("image_height", 192), "image_height", 64, 1024)
        tile = _integer(params.get("tile_size", 64), "tile_size", 32, 256)
        max_iter = _integer(params.get("max_iter", 96), "max_iter", 1, 512)
        tile_count = ((width + tile - 1) // tile) * ((height + tile - 1) // tile)
        if tile_count > MAX_TASKS_PER_JOB:
            raise ValueError(f"Mandelbrot job would create {tile_count} tasks; limit is {MAX_TASKS_PER_JOB}")
        return {
            "image_width": width,
            "image_height": height,
            "tile_size": tile,
            "max_iter": max_iter,
        }

    def plan(self, params: dict) -> list[dict]:
        tasks = []
        width = params["image_width"]
        height = params["image_height"]
        tile = params["tile_size"]
        for y0 in range(0, height, tile):
            for x0 in range(0, width, tile):
                tile_width = min(tile, width - x0)
                tile_height = min(tile, height - y0)
                tasks.append({
                    "service": "compute.mandelbrot.tile",
                    "payload": {
                        "image_width": width,
                        "image_height": height,
                        "x0": x0,
                        "y0": y0,
                        "width": tile_width,
                        "height": tile_height,
                        "max_iter": params["max_iter"],
                    },
                })
        return tasks

    def reduce(self, params: dict, task_records: list[dict]) -> dict:
        manifest = []
        worker_counts: dict[str, int] = {}
        total_pixels = total_work_units = 0
        compute_seconds = 0.0
        for ordinal, record in enumerate(task_records):
            task = record["task"]
            if task["status"] != "completed" or not isinstance(task.get("result"), dict):
                raise ComputeFactoryError(f"tile task {record['task_id']} is not complete")
            payload = record["payload"]
            result = task["result"]
            expected = reference_compute_output({
                "capability": "compute.mandelbrot_tile",
                "payload": payload,
            })
            output = result.get("output")
            if result.get("status") != "success" or output != expected:
                raise ComputeFactoryError(f"Mandelbrot tile result validation failed: {record['task_id']}")
            rectangle = [payload["x0"], payload["y0"], payload["width"], payload["height"]]
            if output.get("tile") != rectangle or output.get("pixels") != payload["width"] * payload["height"]:
                raise ComputeFactoryError(f"Mandelbrot tile geometry mismatch: {record['task_id']}")
            if not isinstance(output.get("sha256"), str) or not _SHA256.fullmatch(output["sha256"]):
                raise ComputeFactoryError(f"Mandelbrot tile digest is invalid: {record['task_id']}")
            worker_id = result.get("worker_id") or task.get("worker_id") or "unknown"
            worker_counts[worker_id] = worker_counts.get(worker_id, 0) + 1
            pixels = int(output["pixels"])
            work_units = int(result.get("work_units", 0))
            seconds = float(result.get("compute_seconds", 0.0))
            if work_units < 0 or seconds < 0:
                raise ComputeFactoryError("worker returned negative work or elapsed time")
            total_pixels += pixels
            total_work_units += work_units
            compute_seconds += seconds
            manifest.append({
                "ordinal": ordinal,
                "task_id": record["task_id"],
                "worker_id": worker_id,
                "rectangle": rectangle,
                "pixels": pixels,
                "maximum_iteration": int(output["maximum"]),
                "iteration_sum": int(output["sum"]),
                "tile_sha256": output["sha256"],
                "compute_seconds": seconds,
                "work_units": work_units,
            })

        expected_pixels = params["image_width"] * params["image_height"]
        if total_pixels != expected_pixels:
            raise ComputeFactoryError(
                f"tile coverage mismatch: {total_pixels} pixels for {expected_pixels}-pixel image"
            )
        return {
            "result_type": "mandelbrot_tile_manifest",
            "image_width": params["image_width"],
            "image_height": params["image_height"],
            "max_iter": params["max_iter"],
            "tile_count": len(manifest),
            "pixels_covered": total_pixels,
            "coverage_exact": True,
            "assembled_image": False,
            "tile_manifest_sha256": _digest(manifest),
            "total_work_units": total_work_units,
            "sum_worker_compute_seconds": round(compute_seconds, 6),
            "worker_distribution": dict(sorted(worker_counts.items())),
            "tiles": manifest,
        }


class Fp4LogicFabricWorkload(Workload):
    name = "matrixflow.fp4.logic_fabric"
    description = "Evaluate all 16 two-input Boolean truth-table descriptors across the worker pool."
    services = ("compute.truth_table",)

    def normalize(self, params: dict) -> dict:
        if not isinstance(params, dict) or params:
            raise ValueError("matrixflow.fp4.logic_fabric accepts no parameters")
        return {}

    def plan(self, params: dict) -> list[dict]:
        return [
            {
                "service": "compute.truth_table",
                "payload": {"function_id": function_id, "repeats": 64},
            }
            for function_id in range(16)
        ]

    def reduce(self, params: dict, task_records: list[dict]) -> dict:
        rows = []
        workers: dict[str, int] = {}
        total_evaluations = 0
        seen = set()
        for record in task_records:
            task = record["task"]
            if task["status"] != "completed" or not isinstance(task.get("result"), dict):
                raise ComputeFactoryError(f"FP4 truth-table task is not complete: {record['task_id']}")
            payload = record["payload"]
            function_id = payload["function_id"]
            if function_id in seen:
                raise ComputeFactoryError(f"duplicate FP4 function descriptor: {function_id}")
            seen.add(function_id)
            expected = reference_compute_output({
                "capability": "compute.truth_table",
                "payload": payload,
            })
            result = task["result"]
            if result.get("status") != "success" or result.get("output") != expected:
                raise ComputeFactoryError(f"FP4 truth-table validation failed: {record['task_id']}")
            output = result["output"]
            if output["zero_count"] + output["one_count"] != output["evaluations"]:
                raise ComputeFactoryError(f"FP4 truth-table counts do not balance: {function_id}")
            worker_id = result.get("worker_id") or task.get("worker_id") or "unknown"
            workers[worker_id] = workers.get(worker_id, 0) + 1
            total_evaluations += int(output["evaluations"])
            rows.append({
                "function_id": function_id,
                "task_id": record["task_id"],
                "worker_id": worker_id,
                "evaluations": output["evaluations"],
                "zero_count": output["zero_count"],
                "one_count": output["one_count"],
                "sha256": output["sha256"],
            })
        if seen != set(range(16)):
            raise ComputeFactoryError("FP4 logic fabric did not complete all 16 descriptors")
        rows.sort(key=lambda item: item["function_id"])
        return {
            "result_type": "matrixflow_fp4_logic_fabric_manifest",
            "truth_tables_verified": len(rows),
            "functions": sorted(seen),
            "total_evaluations": total_evaluations,
            "manifest_sha256": _digest(rows),
            "worker_distribution": dict(sorted(workers.items())),
            "tables": rows,
        }


DEFAULT_WORKLOADS: tuple[Workload, ...] = (
    MandelbrotRenderWorkload(),
    Fp4LogicFabricWorkload(),
)


class ComputeFactory:
    """Persistent job fan-out/fan-in facade over HypercloudControlPlane and HardwarePool."""

    def __init__(
        self,
        control_plane: HypercloudControlPlane,
        database: str | Path,
        workloads: tuple[Workload, ...] | list[Workload] = DEFAULT_WORKLOADS,
    ):
        if not hasattr(control_plane, "task_submit") or not hasattr(control_plane, "task_status"):
            raise TypeError("control_plane must expose Hypercloud task submission and status")
        self.control_plane = control_plane
        self.database = str(database)
        self.workloads: dict[str, Workload] = {}
        for workload in workloads:
            self.register_workload(workload)
        Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(FACTORY_SCHEMA)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.database, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
        finally:
            db.close()

    def register_workload(self, workload: Workload) -> None:
        if not isinstance(getattr(workload, "name", None), str) or not workload.name:
            raise ValueError("workload must have a stable non-empty name")
        if workload.name in self.workloads:
            raise ValueError(f"workload is already registered: {workload.name}")
        if not all(callable(getattr(workload, method, None)) for method in ("normalize", "plan", "reduce")):
            raise TypeError("workload must implement normalize, plan and reduce")
        if not isinstance(getattr(workload, "services", None), tuple):
            raise TypeError("workload must declare a tuple of allowed services")
        self.workloads[workload.name] = workload

    def catalog(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "workloads": [
                {
                    "workload": name,
                    "description": workload.description,
                    "services": list(workload.services),
                }
                for name, workload in sorted(self.workloads.items())
            ],
        }

    def _event(self, db, job_id: str, event: str, task_id: str | None = None, detail: dict | None = None):
        db.execute(
            "INSERT INTO job_events(job_id,at,event,task_id,detail_json) VALUES(?,?,?,?,?)",
            (job_id, time.time(), event, task_id, _json(detail or {})),
        )

    def submit(
        self,
        workload_name: str,
        params: dict | None = None,
        *,
        job_id: str | None = None,
        requirements: dict | None = None,
        max_attempts: int = 3,
    ) -> dict:
        if workload_name not in self.workloads:
            raise PermissionError("workload is not registered in this Compute Factory")
        workload = self.workloads[workload_name]
        normalized = workload.normalize(params or {})
        required = _requirements(requirements)
        max_attempts = _integer(max_attempts, "max_attempts", 1, MAX_ATTEMPTS)
        job_id = job_id or "cf-" + uuid.uuid4().hex
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise ValueError("job_id must contain 1..64 safe identifier characters")

        planned = workload.plan(normalized)
        if not isinstance(planned, list) or not planned or len(planned) > MAX_TASKS_PER_JOB:
            raise ValueError(f"workload plan must contain 1..{MAX_TASKS_PER_JOB} tasks")
        task_specs = []
        for ordinal, spec in enumerate(planned):
            if not isinstance(spec, dict) or set(spec) != {"service", "payload"}:
                raise ValueError("workload task specs must contain service and payload only")
            service = spec["service"]
            payload = spec["payload"]
            if service not in workload.services or service not in SERVICE_CATALOG:
                raise PermissionError(f"workload requested a service outside its declared allowlist: {service}")
            if not isinstance(payload, dict) or len(_json(payload).encode("utf-8")) > 65536:
                raise ValueError("task payload must be an object no larger than 64 KiB")
            task_specs.append({
                "ordinal": ordinal,
                "task_id": f"cf-{job_id}-t{ordinal:04d}",
                "service": service,
                "payload": payload,
            })

        with self._connect() as db:
            existing = db.execute("SELECT workload,params_json FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if existing:
                if existing["workload"] == workload_name and existing["params_json"] == _json(normalized):
                    return self.status(job_id)
                raise ValueError("job_id already exists with a different workload or parameter set")
            now = time.time()
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO jobs(job_id,workload,params_json,requirements_json,state,task_count,
                   created_at,updated_at) VALUES(?,?,?,?,'submitting',?,?,?)""",
                (job_id, workload_name, _json(normalized), _json(required), len(task_specs), now, now),
            )
            for spec in task_specs:
                db.execute(
                    """INSERT INTO job_tasks(job_id,ordinal,task_id,service,payload_json,state,updated_at)
                       VALUES(?,?,?,?,?,'pending',?)""",
                    (job_id, spec["ordinal"], spec["task_id"], spec["service"],
                     _json(spec["payload"]), now),
                )
            self._event(db, job_id, "job_submitting", detail={"workload": workload_name, "tasks": len(task_specs)})
            db.commit()

        submitted = 0
        try:
            for spec in task_specs:
                response = self.control_plane.task_submit(
                    spec["service"], spec["payload"], requirements=required,
                    task_id=spec["task_id"], max_attempts=max_attempts,
                )
                child = response["task"]
                with self._connect() as db:
                    db.execute(
                        """UPDATE job_tasks SET state=?,worker_id=?,attempts=?,updated_at=?
                           WHERE job_id=? AND task_id=?""",
                        (child["status"], child.get("worker_id"), child.get("attempts", 0),
                         time.time(), job_id, spec["task_id"]),
                    )
                submitted += 1
        except Exception as exc:
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "UPDATE jobs SET state='submission_failed',error=?,updated_at=?,finished_at=? WHERE job_id=?",
                    (str(exc)[:2048], time.time(), time.time(), job_id),
                )
                self._event(db, job_id, "job_submission_failed", detail={
                    "submitted_tasks": submitted, "planned_tasks": len(task_specs),
                    "error_type": type(exc).__name__,
                })
                db.commit()
            raise ComputeFactoryError(
                f"job {job_id} was only partially submitted ({submitted}/{len(task_specs)} tasks): {exc}"
            ) from exc

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE jobs SET state='queued',updated_at=? WHERE job_id=?", (time.time(), job_id))
            self._event(db, job_id, "job_queued", detail={"submitted_tasks": submitted})
            db.commit()
        return self.refresh(job_id)

    def _load(self, job_id: str) -> dict:
        with self._connect() as db:
            job = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if job is None:
                raise KeyError(job_id)
            tasks = db.execute(
                "SELECT * FROM job_tasks WHERE job_id=? ORDER BY ordinal", (job_id,)
            ).fetchall()
            events = db.execute(
                "SELECT event_id,at,event,task_id,detail_json FROM job_events WHERE job_id=? ORDER BY event_id",
                (job_id,),
            ).fetchall()
        result = dict(job)
        result["params"] = json.loads(result.pop("params_json"))
        result["requirements"] = json.loads(result.pop("requirements_json"))
        result["result"] = json.loads(result["result_json"]) if result.get("result_json") else None
        result.pop("result_json")
        result["tasks"] = []
        for row in tasks:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            item["result"] = json.loads(item["result_json"]) if item.get("result_json") else None
            item.pop("result_json")
            result["tasks"].append(item)
        result["events"] = [{
            "event_id": row["event_id"], "at": row["at"], "event": row["event"],
            "task_id": row["task_id"], "detail": json.loads(row["detail_json"]),
        } for row in events]
        return result

    def refresh(self, job_id: str) -> dict:
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise ValueError("invalid job_id")
        current = self._load(job_id)
        if current["state"] in {"completed", "failed", "submission_failed"}:
            return current

        child_states = []
        for row in current["tasks"]:
            try:
                child = self.control_plane.task_status(row["task_id"])["task"]
            except KeyError:
                child = {
                    "status": "missing", "worker_id": None, "attempts": row["attempts"],
                    "result": None, "error": "child task not found in HardwarePool",
                }
            child_states.append((row, child))

        states = [child["status"] for _, child in child_states]
        if any(state in {"failed", "missing"} for state in states):
            new_state = "failed"
        elif states and all(state == "completed" for state in states):
            new_state = "completed"
        elif any(state == "leased" for state in states):
            new_state = "running"
        else:
            new_state = "queued"

        result = None
        error = None
        if new_state == "completed":
            records = [{
                "task_id": row["task_id"],
                "ordinal": row["ordinal"],
                "payload": row["payload"],
                "task": child,
            } for row, child in child_states]
            try:
                result = self.workloads[current["workload"]].reduce(current["params"], records)
            except Exception as exc:
                new_state = "failed"
                error = f"result_reduction_failed: {type(exc).__name__}: {exc}"[:2048]
        elif new_state == "failed":
            failed = [
                {"task_id": row["task_id"], "status": child["status"], "error": child.get("error")}
                for row, child in child_states if child["status"] in {"failed", "missing"}
            ]
            error = "one or more child tasks failed: " + _json(failed)[:1800]

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            for row, child in child_states:
                db.execute(
                    """UPDATE job_tasks SET state=?,worker_id=?,attempts=?,result_json=?,error=?,updated_at=?
                       WHERE job_id=? AND task_id=?""",
                    (child["status"], child.get("worker_id"), child.get("attempts", 0),
                     _json(child["result"]) if child.get("result") is not None else None,
                     child.get("error"), now, job_id, row["task_id"]),
                )
            previous = current["state"]
            finished = now if new_state in {"completed", "failed"} else None
            db.execute(
                """UPDATE jobs SET state=?,result_json=?,error=?,updated_at=?,
                   finished_at=COALESCE(?,finished_at) WHERE job_id=?""",
                (new_state, _json(result) if result is not None else None, error, now, finished, job_id),
            )
            if new_state != previous:
                self._event(db, job_id, "job_" + new_state, detail={
                    "completed_tasks": states.count("completed"),
                    "total_tasks": len(states),
                    "failed_tasks": states.count("failed") + states.count("missing"),
                })
            db.commit()
        return self._load(job_id)

    def status(self, job_id: str) -> dict:
        return self.refresh(job_id)

    def list_jobs(self, limit: int = 50) -> list[dict]:
        limit = _integer(limit, "limit", 1, 100)
        with self._connect() as db:
            rows = db.execute(
                "SELECT job_id,workload,state,task_count,created_at,updated_at,finished_at,error "
                "FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def wait(self, job_id: str, timeout_seconds: float = 900.0, poll_seconds: float = 0.5) -> dict:
        if timeout_seconds <= 0 or poll_seconds <= 0:
            raise ValueError("timeout and poll intervals must be positive")
        deadline = time.monotonic() + timeout_seconds
        while True:
            state = self.refresh(job_id)
            if state["state"] in {"completed", "failed", "submission_failed"}:
                return state
            if time.monotonic() >= deadline:
                return state
            time.sleep(poll_seconds)


def _factory_from_args(args) -> ComputeFactory:
    pool = HardwarePool(
        args.pool_db,
        active_capacity=args.active_capacity,
        standby_capacity=args.standby_capacity,
    )
    control_plane = HypercloudControlPlane(pool)
    return ComputeFactory(control_plane, args.factory_db)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-db", default=os.environ.get("MATRIXFLOW_POOL_DB", "var/hypercloud/pool.sqlite3"))
    parser.add_argument("--factory-db", default=os.environ.get(
        "MATRIXFLOW_FACTORY_DB", "var/hypercloud/compute_factory.sqlite3"
    ))
    parser.add_argument("--active-capacity", type=int, default=4)
    parser.add_argument("--standby-capacity", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog")
    submit = commands.add_parser("submit")
    submit.add_argument("--workload", required=True)
    submit.add_argument("--params", default="{}")
    submit.add_argument("--job-id")
    submit.add_argument("--max-attempts", type=int, default=3)
    submit.add_argument("--architecture", choices=("x86_64", "aarch64", "arm64"))
    submit.add_argument("--min-l3-cache-bytes", type=int)
    status = commands.add_parser("status")
    status.add_argument("--job-id", required=True)
    wait = commands.add_parser("wait")
    wait.add_argument("--job-id", required=True)
    wait.add_argument("--timeout", type=float, default=900.0)
    listing = commands.add_parser("list")
    listing.add_argument("--limit", type=int, default=50)
    args = parser.parse_args(argv)

    try:
        factory = _factory_from_args(args)
        if args.command == "catalog":
            output = factory.catalog()
        elif args.command == "submit":
            params = json.loads(args.params)
            requirements = {}
            if args.architecture:
                requirements["architecture"] = args.architecture
            if args.min_l3_cache_bytes is not None:
                requirements["min_l3_cache_bytes"] = args.min_l3_cache_bytes
            output = factory.submit(
                args.workload, params, job_id=args.job_id,
                requirements=requirements, max_attempts=args.max_attempts,
            )
        elif args.command == "status":
            output = factory.status(args.job_id)
        elif args.command == "wait":
            output = factory.wait(args.job_id, timeout_seconds=args.timeout)
        else:
            output = {"jobs": factory.list_jobs(args.limit)}
        print(json.dumps(output, indent=2, sort_keys=True, default=str))
        return 1 if isinstance(output, dict) and output.get("state") in {
            "failed", "submission_failed"
        } else 0
    except (ValueError, KeyError, PermissionError, ComputeFactoryError, sqlite3.Error) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
