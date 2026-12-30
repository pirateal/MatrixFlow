#!/usr/bin/env python3
"""Compete, renew, fail over and recover a job from two independent hosted VMs."""
import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

CONTROLLER_DIR = Path(__file__).resolve().parents[1] / "controller"
sys.path.insert(0, str(CONTROLLER_DIR))

from controller_reconciler import ControllerLeaseLost, ControllerReconciler
from models import Job
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore


LEASE_TTL_SECONDS = 12.0
JOB_ID_NAMESPACE = uuid.UUID("b10e42e6-22a4-4c0b-b33f-9092de67af62")


def read_job(sessions, job_id):
    with sessions() as session:
        row = session.scalar(select(Job).where(Job.job_id == job_id))
        if row is None:
            return None
        return {
            "job_id": row.job_id,
            "status": row.status,
            "attempts": row.attempts,
            "controller_generation": row.controller_generation,
            "assigned_worker_id": row.assigned_worker_id,
            "error": row.error,
        }


def seed_generation_job(sessions, job_id: str, generation: int) -> None:
    now = datetime.now(timezone.utc)
    with sessions.begin() as session:
        if session.get(Job, job_id) is not None:
            raise RuntimeError("probe job unexpectedly already exists")
        session.add(Job(
            job_id=job_id,
            job_type="matrixflow.sha256",
            payload={"probe": "cross-runner-controller-failover"},
            resource_file_ids=[],
            status="RUNNING",
            assigned_worker_id="probe-worker-on-old-generation",
            attempts=1,
            max_attempts=3,
            lease_token_hash="a" * 64,
            # Deliberately valid for an hour: recovery must be caused by the
            # controller-generation fence, not by an expired worker lease.
            lease_expires_at=now + timedelta(hours=1),
            controller_generation=generation,
            created_at=now,
            claimed_at=now,
        ))


def wait_for_promotion(store, old_generation: int, timeout: float = 55.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = store.read()
        if current is not None and current.generation > old_generation:
            return current
        time.sleep(0.25)
    raise TimeoutError("standby did not promote to a higher controller generation")


def execute(args) -> dict:
    credential = json.loads(Path(args.credential_file).read_text(encoding="utf-8"))
    if credential.get("version") != 1 or credential.get("run_id") != args.run_id:
        raise ValueError("credential does not belong to this workflow run")
    if credential.get("slot") != args.controller_id:
        raise ValueError("credential does not belong to this controller slot")
    database_url = credential.get("database_url", "")
    if not database_url.startswith("postgresql+psycopg://"):
        raise ValueError("probe requires the TLS-enabled PostgreSQL connection URL")

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=4,
        max_overflow=2,
        connect_args={"connect_timeout": 10},
    )
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    store = SQLAlchemyLeaseStore(sessions)
    manager = ControllerLeaseManager(store, ttl_seconds=LEASE_TTL_SECONDS)
    reconciler = ControllerReconciler(sessions, worker_stale_after_seconds=90, max_batch_size=50)
    owner = f"gha-{args.run_id}-{args.run_attempt}-{args.controller_id}"
    job_id = str(uuid.uuid5(JOB_ID_NAMESPACE, f"{args.run_id}:{args.run_attempt}"))

    try:
        delay = args.race_start_at - time.time()
        if delay > 0:
            time.sleep(delay)

        acquired = manager.acquire(owner, time.time())
        if acquired is not None:
            if acquired.generation != 1:
                raise AssertionError(f"initial winner expected generation 1, got {acquired.generation}")
            seed_generation_job(sessions, job_id, acquired.generation)

            # Keep generation 1 demonstrably live through multiple renewals,
            # then stop renewing abruptly so the other VM must take over by expiry.
            renewal_count = 0
            for _ in range(3):
                time.sleep(2.0)
                renewed = manager.renew(owner, acquired.generation, time.time())
                if renewed is None:
                    raise AssertionError("initial controller lost its lease during the renewal phase")
                acquired = renewed
                renewal_count += 1

            promoted = wait_for_promotion(store, acquired.generation)
            stale_renewal = manager.renew(owner, acquired.generation, time.time())
            if stale_renewal is not None:
                raise AssertionError("old controller unexpectedly renewed after takeover")
            try:
                reconciler.reconcile(owner, acquired.generation, now=time.time())
            except ControllerLeaseLost:
                stale_reconciler_rejected = True
            else:
                raise AssertionError("old controller generation was allowed to reconcile the queue")

            recovered_job = read_job(sessions, job_id)
            if (
                recovered_job is None
                or recovered_job["status"] != "PENDING"
                or recovered_job["controller_generation"] is not None
            ):
                raise AssertionError(f"new generation did not recover the old assignment: {recovered_job}")
            return {
                "status": "PASS",
                "role": "initial-primary",
                "controller_id": args.controller_id,
                "initial_acquired": True,
                "generation_one": acquired.generation,
                "renewals": renewal_count,
                "generation_two": promoted.generation,
                "promoted_owner_is_other_vm": promoted.owner != owner,
                "stale_renewal_rejected": True,
                "stale_reconciler_rejected": stale_reconciler_rejected,
                "recovered_job": recovered_job,
            }

        initial = store.read()
        if initial is None or not initial.owner or initial.generation < 1 or initial.owner == owner:
            raise AssertionError(f"initial loser did not observe the other controller: {initial}")

        deadline = time.monotonic() + 55.0
        promoted = None
        while time.monotonic() < deadline:
            candidate = manager.acquire(owner, time.time())
            if candidate is not None:
                promoted = candidate
                break
            time.sleep(0.25)
        if promoted is None:
            raise TimeoutError("standby controller did not acquire the expired PostgreSQL lease")
        if promoted.generation != 2:
            raise AssertionError(f"standby expected fencing generation 2, got {promoted.generation}")

        recovery = reconciler.reconcile(owner, promoted.generation, now=time.time())
        recovered_job = read_job(sessions, job_id)
        if (
            recovery.get("fenced_jobs") != 1
            or recovery.get("requeued_jobs") != 1
            or recovered_job is None
            or recovered_job["status"] != "PENDING"
            or recovered_job["controller_generation"] is not None
        ):
            raise AssertionError(
                f"standby did not recover generation-1 work: summary={recovery}, job={recovered_job}"
            )
        released = manager.release(owner, promoted.generation, time.time())
        if not released:
            raise AssertionError("promoted controller could not release its own generation")
        return {
            "status": "PASS",
            "role": "standby-promoted",
            "controller_id": args.controller_id,
            "initial_acquired": False,
            "generation_one_observed_owner": initial.owner,
            "generation_two": promoted.generation,
            "fenced_jobs": recovery["fenced_jobs"],
            "requeued_jobs": recovery["requeued_jobs"],
            "recovered_job": recovered_job,
            "released_generation_two": released,
        }
    finally:
        engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller-id", choices=("controller-a", "controller-b"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-attempt", required=True)
    parser.add_argument("--race-start-at", type=float, required=True)
    parser.add_argument("--credential-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = execute(args)
    except Exception as exc:
        result = {
            "status": "FAIL",
            "controller_id": args.controller_id,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
        }
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("MATRIXFLOW_TWO_RUNNER_POSTGRES_FAILOVER_FAIL", args.controller_id, type(exc).__name__)
        return 1
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        "MATRIXFLOW_TWO_RUNNER_POSTGRES_FAILOVER_PASS",
        args.controller_id,
        result["role"],
        "generation=" + str(result.get("generation_two", result.get("generation_one"))),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
