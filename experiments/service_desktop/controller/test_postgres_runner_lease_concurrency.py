"""Real PostgreSQL race and queue-fencing integration test.

This test is skipped during ordinary pytest discovery. Stage 1 runs it after
Alembic has applied the schema to its disposable PostgreSQL service container.
"""
import os
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import time

from sqlalchemy import create_engine, delete, select, update
from sqlalchemy.orm import sessionmaker

from models import ControllerLease, Job, Worker
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore
from controller_reconciler import ControllerLeaseLost, ControllerReconciler


@unittest.skipUnless(
    os.getenv("MATRIXFLOW_RUN_POSTGRES_LEASE_TESTS") == "1",
    "enabled by the Service Desktop PostgreSQL CI integration step",
)
class PostgreSQLControllerConcurrencyTests(unittest.TestCase):
    def test_independent_controllers_race_and_promoted_controller_recovers_queue(self):
        database_url = os.getenv("DATABASE_URL", "")
        self.assertTrue(
            database_url.startswith(("postgresql://", "postgresql+psycopg://")),
            "DATABASE_URL must point to the PostgreSQL CI service",
        )
        engine = create_engine(database_url, pool_pre_ping=True, pool_size=5, max_overflow=5)
        sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)
        lease_store = SQLAlchemyLeaseStore(sessions)

        suffix = uuid.uuid4().hex
        owners = [f"pg-race-{suffix}-a", f"pg-race-{suffix}-b"]
        worker_id = f"pg-stale-{suffix}"
        job_ids = [str(uuid.uuid4()) for _ in range(3)]
        try:
            with engine.begin() as connection:
                row = connection.execute(
                    select(ControllerLease).where(ControllerLease.lease_id == 1)
                ).first()
                self.assertIsNotNone(row, "Alembic migration 0007 must seed controller lease row")
                connection.execute(
                    update(ControllerLease)
                    .where(ControllerLease.lease_id == 1)
                    .values(owner=None, generation=0, expires_at=0.0)
                )

            now = time.time()
            barrier = threading.Barrier(2)

            def compete(owner):
                manager = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=20)
                barrier.wait(timeout=10)
                return owner, manager.acquire(owner, now)

            with ThreadPoolExecutor(max_workers=2) as executor:
                outcomes = list(executor.map(compete, owners))

            winners = [(owner, lease) for owner, lease in outcomes if lease is not None]
            losers = [(owner, lease) for owner, lease in outcomes if lease is None]
            self.assertEqual(len(winners), 1, outcomes)
            self.assertEqual(len(losers), 1, outcomes)
            old_owner, old_lease = winners[0]
            loser_owner = losers[0][0]

            losing_manager = ControllerLeaseManager(lease_store, ttl_seconds=20)
            self.assertIsNone(losing_manager.acquire(loser_owner, now + 1))

            takeover_at = old_lease.expires_at + 1
            promoted_owner = f"pg-promoted-{suffix}"
            promoted_manager = ControllerLeaseManager(lease_store, ttl_seconds=20)
            promoted = promoted_manager.acquire(promoted_owner, takeover_at)
            self.assertIsNotNone(promoted)
            self.assertEqual(promoted.generation, old_lease.generation + 1)
            self.assertIsNone(
                ControllerLeaseManager(lease_store, ttl_seconds=20).renew(
                    old_owner, old_lease.generation, takeover_at + 1
                )
            )

            reconcile_now = takeover_at + 2
            reconcile_dt = datetime.fromtimestamp(reconcile_now, timezone.utc)
            with sessions.begin() as session:
                session.add(
                    Worker(
                        worker_id=worker_id,
                        display_name=worker_id,
                        architecture="x86_64",
                        state="ONLINE",
                        capabilities={},
                        telemetry={},
                        daemon_version="pg-test",
                        registered_at=reconcile_dt - timedelta(minutes=2),
                        last_seen_at=reconcile_dt - timedelta(minutes=2),
                    )
                )
                session.add_all([
                    Job(
                        job_id=job_ids[0], job_type="matrixflow.sha256",
                        payload={"data": "retry"}, resource_file_ids=[],
                        status="RUNNING", assigned_worker_id=worker_id,
                        attempts=1, max_attempts=3, lease_token_hash="a" * 64,
                        lease_expires_at=reconcile_dt - timedelta(seconds=1),
                        created_at=reconcile_dt - timedelta(minutes=1),
                    ),
                    Job(
                        job_id=job_ids[1], job_type="matrixflow.sha256",
                        payload={"data": "exhausted"}, resource_file_ids=[],
                        status="RUNNING", assigned_worker_id=worker_id,
                        attempts=3, max_attempts=3, lease_token_hash="b" * 64,
                        lease_expires_at=reconcile_dt - timedelta(seconds=2),
                        created_at=reconcile_dt - timedelta(minutes=1),
                    ),
                    Job(
                        job_id=job_ids[2], job_type="matrixflow.sha256",
                        payload={"data": "fenced"}, resource_file_ids=[],
                        status="RUNNING", assigned_worker_id=worker_id,
                        attempts=1, max_attempts=3, lease_token_hash="c" * 64,
                        lease_expires_at=reconcile_dt - timedelta(seconds=3),
                        created_at=reconcile_dt - timedelta(minutes=1),
                    ),
                ])

            reconciler = ControllerReconciler(sessions, worker_stale_after_seconds=90)
            with self.assertRaises(ControllerLeaseLost):
                reconciler.reconcile(old_owner, old_lease.generation, now=reconcile_now)
            with sessions() as session:
                self.assertEqual(session.get(Job, job_ids[0]).status, "RUNNING")

            summary = reconciler.reconcile(promoted_owner, promoted.generation, now=reconcile_now)
            self.assertEqual(summary["offline_workers"], 1)
            self.assertEqual(summary["requeued_jobs"], 2)
            self.assertEqual(summary["failed_jobs"], 1)

            with sessions() as session:
                self.assertEqual(session.get(Worker, worker_id).state, "OFFLINE")
                statuses = {
                    job_id: session.get(Job, job_id).status for job_id in job_ids
                }
            self.assertEqual(statuses[job_ids[0]], "PENDING")
            self.assertEqual(statuses[job_ids[1]], "FAILED")
            self.assertEqual(statuses[job_ids[2]], "PENDING")
        finally:
            with engine.begin() as connection:
                connection.execute(delete(Job).where(Job.job_id.in_(job_ids)))
                connection.execute(delete(Worker).where(Worker.worker_id == worker_id))
                connection.execute(
                    update(ControllerLease)
                    .where(ControllerLease.lease_id == 1)
                    .values(owner=None, expires_at=0.0)
                )
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
