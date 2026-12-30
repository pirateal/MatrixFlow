"""Election/reconciliation controller plus compute worker for ephemeral GitHub runners."""
import argparse
import json
import os
import signal
import socket
import sys
import time
from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore
from runner_cohort_registry import RunnerCohortRegistry, CohortRegistryError
from controller_reconciler import ControllerLeaseLost, ControllerReconciler
from runner_sql_worker import SQLWorkerAgent, load_worker_runtime


class ControllerAgent:
    def __init__(self, manager, owner, *, renew_seconds=15.0):
        if renew_seconds <= 0 or renew_seconds >= manager.ttl_seconds:
            raise ValueError("renew interval must be positive and shorter than lease TTL")
        self.manager, self.owner = manager, owner
        self.renew_seconds = float(renew_seconds)
        self.lease, self.role = None, "standby"

    def tick(self, now):
        if self.lease is None:
            self.lease = self.manager.acquire(self.owner, now)
            self.role = "active" if self.lease else "standby"
            return self.role
        renewed = self.manager.renew(self.owner, self.lease.generation, now)
        if renewed is None:
            self.lease, self.role = None, "fenced"
            return self.role
        self.lease, self.role = renewed, "active"
        return self.role

    def yield_to_successor(self, now):
        if self.lease is None:
            self.role = "standby"
            return False
        released = self.manager.release(self.owner, self.lease.generation, now)
        self.lease, self.role = None, "standby"
        return released

    def shutdown(self, now):
        if self.lease is None:
            return False
        released = self.manager.release(self.owner, self.lease.generation, now)
        self.lease, self.role = None, "stopped"
        return released


def emit(event, **fields):
    print(json.dumps(
        {"event": event, "timestamp": datetime.now(timezone.utc).isoformat(), **fields},
        sort_keys=True,
    ), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-seconds", type=int, default=1800)
    parser.add_argument("--ttl-seconds", type=float, default=45.0)
    parser.add_argument("--renew-seconds", type=float, default=15.0)
    parser.add_argument("--standby-poll-seconds", type=float, default=5.0)
    parser.add_argument("--reconcile-interval-seconds", type=float, default=15.0)
    parser.add_argument("--worker-heartbeat-seconds", type=float, default=20.0)
    parser.add_argument("--worker-poll-seconds", type=float, default=2.0)
    parser.add_argument("--worker-stale-seconds", type=float, default=90.0)
    parser.add_argument("--reconcile-batch-size", type=int, default=250)
    args = parser.parse_args()

    database_url = os.getenv("DATABASE_URL", "")
    if not database_url:
        parser.error("DATABASE_URL must point to the shared MatrixFlow PostgreSQL database")
    if not database_url.startswith(("postgresql://", "postgresql+psycopg://")):
        parser.error("hosted controller/worker agents require PostgreSQL")
    if args.duration_seconds < 1 or args.ttl_seconds < 5:
        parser.error("duration must be positive and lease TTL at least five seconds")
    if args.renew_seconds <= 0 or args.renew_seconds >= args.ttl_seconds:
        parser.error("renew interval must be positive and shorter than TTL")
    if min(
        args.standby_poll_seconds, args.reconcile_interval_seconds,
        args.worker_heartbeat_seconds, args.worker_poll_seconds,
        args.worker_stale_seconds,
    ) <= 0:
        parser.error("poll and heartbeat intervals must be positive")

    run_id = os.getenv("GITHUB_RUN_ID", "local")
    attempt = os.getenv("GITHUB_RUN_ATTEMPT", "1")
    slot = os.getenv("MATRIXFLOW_SLOT", os.getenv("GITHUB_JOB", "controller"))
    runner = os.getenv("RUNNER_NAME", socket.gethostname())
    owner = f"gha-{run_id}-{attempt}-{slot}-{runner}"[:128]
    worker_id = f"gha-{run_id}-{attempt}-{slot}"[:96]

    engine = create_engine(database_url, pool_pre_ping=True)
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    controller = None
    worker = None
    cohort_registry = None
    cohort_id = os.getenv("MATRIXFLOW_COHORT_ID")
    try:
        manager = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=args.ttl_seconds)
        if cohort_id:
            cohort_registry = RunnerCohortRegistry(sessions)
            cohort_registry.register(
                cohort_id, run_id, int(attempt),
                int(os.getenv("MATRIXFLOW_COHORT_EXPECTED_WORKERS", "4")),
                os.getenv("MATRIXFLOW_COHORT_REQUIRED_ARCHES", "x86_64,aarch64").split(","),
            )
        reconciler = ControllerReconciler(
            sessions,
            worker_stale_after_seconds=args.worker_stale_seconds,
            max_batch_size=args.reconcile_batch_size,
        )
        controller = ControllerAgent(manager, owner, renew_seconds=args.renew_seconds)

        runtime = load_worker_runtime()
        architecture, capabilities, telemetry = runtime.inventory()
        expected_arch = os.getenv("MATRIXFLOW_EXPECTED_ARCH")
        expected_arch = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64"}.get(expected_arch, expected_arch)
        if expected_arch and architecture != expected_arch:
            raise RuntimeError(f"runner architecture mismatch: expected {expected_arch}, got {architecture}")
        telemetry.pop("hostname", None)
        cohort_id = os.getenv("MATRIXFLOW_COHORT_ID")
        worker = SQLWorkerAgent(
            sessions, worker_id, slot, architecture, capabilities, telemetry,
            executor=runtime.execute_job, lease_seconds=120, cohort_id=cohort_id,
        )

        stopped = False
        def request_stop(signum, _frame):
            nonlocal stopped
            stopped = True
            emit("shutdown_signal", signal=signum, owner=owner)

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        emit(
            "agent_started", owner=owner, worker_id=worker_id,
            architecture=architecture, native_fp4=bool(capabilities.get("native_fp4_fabric")),
            slot=slot, cohort_id=cohort_id, duration_seconds=args.duration_seconds, ttl_seconds=args.ttl_seconds,
        )

        end_at = time.monotonic() + args.duration_seconds
        next_controller_tick = next_reconcile_at = next_worker_heartbeat = next_job_poll = 0.0
        role = "standby"
        while not stopped and time.monotonic() < end_at:
            current = time.monotonic()
            if current >= next_controller_tick:
                if cohort_registry is not None:
                    cohort_state = cohort_registry.snapshot(cohort_id)["state"]
                    successor = cohort_registry.ready_successor(cohort_id) if cohort_state == "ACTIVE" else None
                    if successor is not None:
                        released = controller.yield_to_successor(time.time())
                        role = "standby"
                        emit("cohort_controller_yield", cohort_id=cohort_id,
                             successor_cohort_id=successor["cohort_id"], released_lease=released)
                    elif cohort_state in {"DRAINING", "RETIRED"}:
                        if controller.lease is not None:
                            controller.yield_to_successor(time.time())
                        role = "standby"
                    else:
                        role = controller.tick(time.time())
                else:
                    role = controller.tick(time.time())
                lease = controller.lease
                emit(
                    "lease_tick", owner=owner, slot=slot, role=role,
                    generation=lease.generation if lease else None,
                    expires_at=lease.expires_at if lease else None,
                )
                next_controller_tick = current + (
                    args.renew_seconds if role == "active" else args.standby_poll_seconds
                )

            lease = controller.lease
            if role == "active" and lease is not None and current >= next_reconcile_at:
                if cohort_registry is not None:
                    try:
                        cohort_state = cohort_registry.snapshot(cohort_id)["state"]
                        if cohort_state == "ACQUIRING":
                            cohort_registry.qualify(cohort_id)
                            cohort_state = "READY"
                        if cohort_state == "READY":
                            promoted = cohort_registry.promote(cohort_id, owner, lease.generation, now=datetime.now(timezone.utc))
                            emit("cohort_promoted", **promoted)
                        retired = cohort_registry.retire_drained()
                        if retired:
                            emit("cohorts_retired", cohort_ids=retired)
                    except CohortRegistryError as exc:
                        emit("cohort_waiting", cohort_id=cohort_id, reason=str(exc))
                try:
                    summary = reconciler.reconcile(owner, lease.generation, now=time.time())
                except ControllerLeaseLost:
                    role = controller.tick(time.time())
                    emit("controller_lease_lost", owner=owner, role=role)
                    next_controller_tick = current + args.standby_poll_seconds
                else:
                    emit("controller_reconcile", owner=owner, generation=lease.generation, **summary)
                next_reconcile_at = current + args.reconcile_interval_seconds

            if current >= next_worker_heartbeat:
                try:
                    heartbeat = worker.heartbeat()
                    emit("worker_heartbeat", worker_id=worker_id, state=heartbeat["state"])
                except Exception as exc:
                    emit("worker_heartbeat_error", worker_id=worker_id, error=type(exc).__name__)
                next_worker_heartbeat = current + args.worker_heartbeat_seconds

            # All cohort members compute under the current controller generation;
            # only one agent at a time performs controller reconciliation.
            if current >= next_job_poll:
                try:
                    outcome = worker.run_once()
                except Exception as exc:
                    emit("worker_poll_error", worker_id=worker_id, error=type(exc).__name__)
                    next_job_poll = current + args.worker_poll_seconds
                else:
                    if outcome is not None:
                        emit("worker_job", worker_id=worker_id, **outcome)
                        next_job_poll = current + 0.25
                    else:
                        next_job_poll = current + args.worker_poll_seconds
            time.sleep(min(0.25, max(0.0, end_at - time.monotonic())))

        return 0
    except Exception as exc:
        emit("agent_error", owner=owner, error=f"{type(exc).__name__}: {exc}")
        return 2
    finally:
        if worker is not None:
            try:
                worker.close()
                emit("worker_stopped", worker_id=worker_id, state="OFFLINE")
            except Exception as exc:
                emit("worker_shutdown_error", worker_id=worker_id, error=type(exc).__name__)
        if controller is not None:
            try:
                emit("controller_stopped", owner=owner, released_lease=controller.shutdown(time.time()))
            except Exception as exc:
                emit("controller_shutdown_error", owner=owner, error=type(exc).__name__)
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
