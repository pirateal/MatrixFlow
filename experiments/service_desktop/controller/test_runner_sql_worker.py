import tempfile
import time
import unittest
from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
from models import Job, Worker
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore
from runner_sql_worker import SQLWorkerAgent, ControllerUnavailable


class SQLWorkerAgentTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = self.enterContext(tempfile.TemporaryDirectory())
        self.engine = create_engine(f"sqlite:///{self.tempdir}/worker.db")
        self.addCleanup(self.engine.dispose)
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        self.manager = ControllerLeaseManager(SQLAlchemyLeaseStore(self.sessions), ttl_seconds=300)
        self.active = self.manager.acquire("active-controller", time.time())
        self.assertIsNotNone(self.active)
        self.agent = self.make_agent("gha-test-worker", lambda job: {"echo": job["payload"].get("data")})
        self.addCleanup(self.agent.close)

    def make_agent(self, worker_id, executor):
        return SQLWorkerAgent(
            self.sessions, worker_id, "GitHub hosted test worker", "x86_64",
            {"cpu_count": 4, "cache": {"L3_data": "32M"}},
            {"ram_total_mb": 16000}, executor=executor,
        )

    def add_job(self, job_id, *, job_type="matrixflow.sha256", payload=None,
                requested_worker_id=None, max_attempts=3):
        with self.sessions.begin() as session:
            session.add(Job(
                job_id=job_id, job_type=job_type, payload=payload or {"data": job_id},
                resource_file_ids=[], requested_worker_id=requested_worker_id,
                status="PENDING", attempts=0, max_attempts=max_attempts,
                created_at=datetime.now(timezone.utc),
            ))

    def test_registers_heartbeats_claims_and_completes_generation_fenced_job(self):
        self.add_job("sha-job", payload={"data": "matrixflow"})
        self.assertEqual(self.agent.heartbeat()["state"], "ONLINE")
        finished = self.agent.run_once()
        self.assertEqual(finished["status"], "SUCCEEDED")
        self.assertTrue(finished["accepted"])
        self.assertEqual(finished["controller_generation"], self.active.generation)
        with self.sessions() as session:
            worker = session.get(Worker, "gha-test-worker")
            job = session.get(Job, "sha-job")
            self.assertEqual(worker.state, "ONLINE")
            self.assertEqual(worker.daemon_version, "0.3.0-hosted-sql")
            self.assertEqual(len(worker.worker_token_hash), 64)
            self.assertEqual(job.result, {"echo": "matrixflow"})
            self.assertEqual(job.status, "SUCCEEDED")
            self.assertEqual(job.controller_generation, self.active.generation)
            self.assertEqual(job.attempts, 1)

    def test_failed_task_retries_then_stops_at_attempt_limit(self):
        calls = {"count": 0}
        def fail(_job):
            calls["count"] += 1
            raise ValueError("deterministic worker failure")
        self.agent.executor = fail
        self.add_job("retry-job", max_attempts=2)
        self.assertEqual(self.agent.run_once()["status"], "PENDING")
        with self.sessions() as session:
            self.assertIsNone(session.get(Job, "retry-job").assigned_worker_id)
            self.assertIsNone(session.get(Job, "retry-job").controller_generation)
        self.assertEqual(self.agent.run_once()["status"], "FAILED")
        with self.sessions() as session:
            job = session.get(Job, "retry-job")
            self.assertEqual(job.attempts, 2)
            self.assertEqual(job.status, "FAILED")
            self.assertIn("deterministic worker failure", job.error)
        self.assertEqual(calls["count"], 2)

    def test_takeover_during_compute_rejects_old_generation_result(self):
        self.add_job("stale-result-job")
        def takeover_and_compute(_job):
            new_lease = self.manager.acquire("replacement-controller", self.active.expires_at + 1)
            self.assertEqual(new_lease.generation, self.active.generation + 1)
            return {"must_not_commit": True}
        self.agent.executor = takeover_and_compute
        result = self.agent.run_once()
        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"], "STALE_LEASE")
        with self.sessions() as session:
            job = session.get(Job, "stale-result-job")
            self.assertEqual(job.status, "RUNNING")
            self.assertEqual(job.controller_generation, self.active.generation)
            self.assertIsNone(job.result)

    def test_worker_cannot_claim_without_live_controller(self):
        self.manager.release("active-controller", self.active.generation, time.time())
        self.add_job("paused-job")
        with self.assertRaises(ControllerUnavailable):
            self.agent.run_once()
        with self.sessions() as session:
            self.assertEqual(session.get(Job, "paused-job").status, "PENDING")

    def test_unsupported_and_other_workers_jobs_are_not_claimed(self):
        self.add_job("resource-job", job_type="matrixflow.resource_verify")
        self.add_job("targeted-job", requested_worker_id="another-worker")
        self.assertIsNone(self.agent.run_once())
        with self.sessions() as session:
            self.assertEqual(session.get(Job, "resource-job").status, "PENDING")
            self.assertEqual(session.get(Job, "targeted-job").status, "PENDING")

    def test_shutdown_marks_worker_offline_and_revokes_credential(self):
        self.assertTrue(self.agent.close())
        with self.sessions() as session:
            worker = session.get(Worker, "gha-test-worker")
            self.assertEqual(worker.state, "OFFLINE")
            self.assertIsNone(worker.worker_token_hash)


if __name__ == "__main__":
    unittest.main()
