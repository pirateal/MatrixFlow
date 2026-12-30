"""PostgreSQL race tests for independent generation-fenced compute workers."""
import os
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from models import ControllerLease, Job, Worker
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore
from runner_sql_worker import SQLWorkerAgent


@unittest.skipUnless(
    os.getenv("MATRIXFLOW_RUN_POSTGRES_WORKER_TESTS") == "1",
    "enabled by the Service Desktop PostgreSQL worker integration step",
)
class PostgreSQLSQLWorkerTests(unittest.TestCase):
    def test_two_workers_claim_once_and_takeover_fences_old_result(self):
        database_url = os.getenv("DATABASE_URL", "")
        self.assertTrue(
            database_url.startswith(("postgresql://", "postgresql+psycopg://")),
            "DATABASE_URL must point to the PostgreSQL CI service",
        )
        engine = create_engine(database_url, pool_pre_ping=True, pool_size=6, max_overflow=6)
        sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)
        suffix = uuid.uuid4().hex
        worker_ids = [f"pg-runner-{suffix}-{i}" for i in range(3)]
        job_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
        manager = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=120)
        workers = []
        try:
            active = manager.acquire(f"pg-worker-controller-{suffix}", time.time())
            self.assertIsNotNone(active)
            with sessions.begin() as session:
                session.add(Job(
                    job_id=job_ids[0], job_type="matrixflow.sha256",
                    payload={"data": "one-time-claim"}, resource_file_ids=[],
                    status="PENDING", attempts=0, max_attempts=2,
                    created_at=datetime.now(timezone.utc),
                ))

            started = threading.Event()
            finish = threading.Event()
            def slow_executor(_job):
                started.set()
                if not finish.wait(timeout=10):
                    raise TimeoutError("test executor release timed out")
                return {"sha256": "verified"}

            first = SQLWorkerAgent(
                sessions, worker_ids[0], "PostgreSQL worker A", "x86_64",
                {"cpu_count": 4}, {}, slow_executor,
            )
            second = SQLWorkerAgent(
                sessions, worker_ids[1], "PostgreSQL worker B", "aarch64",
                {"cpu_count": 4}, {}, lambda _job: {"sha256": "duplicate"},
            )
            workers.extend([first, second])

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(first.run_once)
                self.assertTrue(started.wait(timeout=10), "first worker never claimed the job")
                self.assertIsNone(second.run_once(), "second worker must not claim an already-running job")
                finish.set()
                completed = future.result(timeout=10)
            self.assertTrue(completed["accepted"])
            self.assertEqual(completed["status"], "SUCCEEDED")
            self.assertEqual(completed["controller_generation"], active.generation)

            with sessions.begin() as session:
                session.add(Job(
                    job_id=job_ids[1], job_type="matrixflow.sha256",
                    payload={"data": "stale-generation-result"}, resource_file_ids=[],
                    status="PENDING", attempts=0, max_attempts=2,
                    created_at=datetime.now(timezone.utc),
                ))

            def promote_during_compute(_job):
                promoted = manager.acquire(
                    f"pg-worker-promoted-{suffix}", active.expires_at + 1
                )
                if promoted is None or promoted.generation != active.generation + 1:
                    raise AssertionError("replacement controller did not acquire the next generation")
                return {"must_not_commit": True}

            third = SQLWorkerAgent(
                sessions, worker_ids[2], "PostgreSQL worker C", "x86_64",
                {"cpu_count": 4}, {}, promote_during_compute,
            )
            workers.append(third)
            stale = third.run_once()
            self.assertFalse(stale["accepted"])
            self.assertEqual(stale["status"], "STALE_LEASE")
            with sessions() as session:
                row = session.get(Job, job_ids[1])
                self.assertEqual(row.status, "RUNNING")
                self.assertEqual(row.controller_generation, active.generation)
                self.assertIsNone(row.result)
        finally:
            for worker in workers:
                try:
                    worker.close()
                except Exception:
                    pass
            with sessions.begin() as session:
                session.execute(delete(Job).where(Job.job_id.in_(job_ids)))
                session.execute(delete(Worker).where(Worker.worker_id.in_(worker_ids)))
                lease_row = session.get(ControllerLease, 1)
                if lease_row is not None:
                    lease_row.owner = None
                    lease_row.expires_at = 0.0
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
