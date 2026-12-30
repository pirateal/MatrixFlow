import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from database import Base
from models import ControllerLease, Job, Worker
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore
from controller_reconciler import ControllerLeaseLost, ControllerReconciler


class ControllerReconcilerTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = self.enterContext(tempfile.TemporaryDirectory())
        self.engine = create_engine(f"sqlite:///{self.tempdir}/reconcile.db")
        self.addCleanup(self.engine.dispose)
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        self.manager = ControllerLeaseManager(
            SQLAlchemyLeaseStore(self.sessions), ttl_seconds=30
        )

    @staticmethod
    def dt(epoch):
        return datetime.fromtimestamp(epoch, timezone.utc)

    def add_worker(self, worker_id, last_seen, state="ONLINE"):
        with self.sessions.begin() as session:
            session.add(
                Worker(
                    worker_id=worker_id,
                    display_name=worker_id,
                    architecture="x86_64",
                    state=state,
                    capabilities={},
                    telemetry={},
                    daemon_version="test",
                    registered_at=self.dt(last_seen),
                    last_seen_at=self.dt(last_seen),
                )
            )

    def add_job(self, job_id, *, attempts, max_attempts, expires_at, generation=1):
        with self.sessions.begin() as session:
            session.add(
                Job(
                    job_id=job_id,
                    job_type="matrixflow.sha256",
                    payload={"data": job_id},
                    resource_file_ids=[],
                    status="RUNNING",
                    assigned_worker_id="worker-lost",
                    attempts=attempts,
                    max_attempts=max_attempts,
                    lease_token_hash="a" * 64,
                    lease_expires_at=self.dt(expires_at),
                    controller_generation=generation,
                    created_at=self.dt(900),
                    claimed_at=self.dt(950),
                )
            )

    def test_active_controller_marks_stale_workers_and_recovers_expired_jobs(self):
        now = 1000.0
        lease = self.manager.acquire("active-controller", now)
        self.assertIsNotNone(lease)
        self.add_worker("stale-worker", 800)
        self.add_worker("fresh-worker", 995)
        self.add_job("retry-job", attempts=1, max_attempts=3, expires_at=999)
        self.add_job("exhausted-job", attempts=3, max_attempts=3, expires_at=998)
        self.add_job("still-running-job", attempts=1, max_attempts=3, expires_at=1100)

        reconciler = ControllerReconciler(self.sessions, worker_stale_after_seconds=90)
        summary = reconciler.reconcile("active-controller", lease.generation, now=now)
        self.assertEqual(summary["offline_workers"], 1)
        self.assertEqual(summary["requeued_jobs"], 1)
        self.assertEqual(summary["failed_jobs"], 1)

        with self.sessions() as session:
            workers = {row.worker_id: row.state for row in session.scalars(select(Worker))}
            jobs = {row.job_id: row for row in session.scalars(select(Job))}
        self.assertEqual(workers["stale-worker"], "OFFLINE")
        self.assertEqual(workers["fresh-worker"], "ONLINE")
        self.assertEqual(jobs["retry-job"].status, "PENDING")
        self.assertIsNone(jobs["retry-job"].assigned_worker_id)
        self.assertIsNone(jobs["retry-job"].lease_token_hash)
        self.assertIsNone(jobs["retry-job"].lease_expires_at)
        self.assertEqual(jobs["exhausted-job"].status, "FAILED")
        self.assertEqual(jobs["still-running-job"].status, "RUNNING")

    def test_standby_cannot_reconcile_until_takeover(self):
        now = 2000.0
        active = self.manager.acquire("active-controller", now)
        standby = ControllerLeaseManager(
            SQLAlchemyLeaseStore(self.sessions), ttl_seconds=30
        )
        self.assertIsNone(standby.acquire("standby-controller", now + 1))
        self.add_job("pending-recovery", attempts=1, max_attempts=2, expires_at=now - 1)
        reconciler = ControllerReconciler(self.sessions)
        with self.assertRaises(ControllerLeaseLost):
            reconciler.reconcile("standby-controller", 1, now=now + 2)
        current = standby.acquire("standby-controller", now + 31)
        self.assertEqual(current.generation, active.generation + 1)
        result = reconciler.reconcile("standby-controller", current.generation, now=now + 32)
        self.assertEqual(result["requeued_jobs"], 1)

    def test_old_generation_is_fenced_from_queue_recovery(self):
        now = 3000.0
        old = self.manager.acquire("primary", now)
        replacement_manager = ControllerLeaseManager(
            SQLAlchemyLeaseStore(self.sessions), ttl_seconds=30
        )
        replacement = replacement_manager.acquire("replacement", now + 31)
        self.assertEqual(replacement.generation, old.generation + 1)
        self.add_job("fenced-job", attempts=1, max_attempts=3, expires_at=now + 100)
        reconciler = ControllerReconciler(self.sessions)
        with self.assertRaises(ControllerLeaseLost):
            reconciler.reconcile("primary", old.generation, now=now + 32)
        with self.sessions() as session:
            self.assertEqual(session.get(Job, "fenced-job").status, "RUNNING")
        recovered = reconciler.reconcile("replacement", replacement.generation, now=now + 32)
        self.assertEqual(recovered["fenced_jobs"], 1)
        self.assertEqual(recovered["requeued_jobs"], 1)
        with self.sessions() as session:
            job = session.get(Job, "fenced-job")
            self.assertEqual(job.status, "PENDING")
            self.assertIsNone(job.controller_generation)

    def test_batch_limit_bounds_each_maintenance_pass(self):
        now = 4000.0
        lease = self.manager.acquire("active-controller", now)
        self.add_job("job-a", attempts=1, max_attempts=2, expires_at=now - 3)
        self.add_job("job-b", attempts=1, max_attempts=2, expires_at=now - 2)
        reconciler = ControllerReconciler(self.sessions, max_batch_size=1)
        first = reconciler.reconcile("active-controller", lease.generation, now=now)
        second = reconciler.reconcile("active-controller", lease.generation, now=now)
        self.assertEqual(first["requeued_jobs"], 1)
        self.assertEqual(second["requeued_jobs"], 1)


if __name__ == "__main__":
    unittest.main()
