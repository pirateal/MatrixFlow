import json
import os
import platform
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
from models import Job, RunnerCohort, Worker
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore
from runner_sql_worker import SQLWorkerAgent, ControllerUnavailable, load_worker_runtime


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

    def make_agent(self, worker_id, executor, cohort_id=None):
        machine = platform.machine().lower()
        architecture = "aarch64" if machine in ("aarch64", "arm64") else "x86_64"
        return SQLWorkerAgent(
            self.sessions, worker_id, "GitHub hosted test worker", architecture,
            {"cpu_count": 4, "cache": {"L3_data": "32M"}},
            {"ram_total_mb": 16000}, executor=executor, cohort_id=cohort_id,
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

    def test_cohort_worker_waits_for_promotion_and_stops_claiming_when_draining(self):
        now = datetime.now(timezone.utc)
        with self.sessions.begin() as session:
            session.add(RunnerCohort(
                cohort_id="cohort-gated", workflow_run_id="test-run", run_attempt=1,
                state="READY", expected_workers=1, required_architectures=["x86_64", "aarch64"],
                ready_workers=1, created_at=now,
            ))
        cohort_agent = self.make_agent(
            "gha-cohort-worker", lambda job: {"echo": job["payload"].get("data")},
            cohort_id="cohort-gated",
        )
        try:
            self.add_job("cohort-gated-job")
            self.assertIsNone(cohort_agent.run_once())
            with self.sessions.begin() as session:
                session.get(RunnerCohort, "cohort-gated").state = "ACTIVE"
            self.assertEqual(cohort_agent.run_once()["status"], "SUCCEEDED")
            self.add_job("cohort-draining-job")
            with self.sessions.begin() as session:
                session.get(RunnerCohort, "cohort-gated").state = "DRAINING"
            self.assertEqual(cohort_agent.heartbeat()["state"], "DRAINING")
            self.assertIsNone(cohort_agent.run_once())
            with self.sessions() as session:
                self.assertEqual(session.get(Job, "cohort-draining-job").status, "PENDING")
                self.assertEqual(session.get(Worker, "gha-cohort-worker").state, "DRAINING")
        finally:
            cohort_agent.close()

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


    def test_existing_worker_runtime_executes_native_fp4_shard_through_sql_queue(self):
        source = Path(__file__).resolve().parents[3] / "experiments" / "cache_circuits" / "fp4_logic_fabric.c"
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "libmatrixflow_fp4.so"
            subprocess.run(
                ["cc", "-O3", "-std=c11", "-fPIC", "-shared",
                 "-DMATRIXFLOW_FP4_LIBRARY", "-o", str(library), str(source)],
                check=True,
                capture_output=True,
                text=True,
            )
            runtime = load_worker_runtime()
            runtime.load_fp4_library.cache_clear()
            try:
                with patch.dict(os.environ, {"MATRIXFLOW_FP4_LIBRARY": str(library)}):
                    fp4_agent = self.make_agent("gha-fp4-worker", runtime.execute_job)
                    try:
                        self.add_job(
                            "fp4-native-job",
                            job_type="matrixflow.fp4_shard",
                            payload={
                                "start": 0, "count": 262144, "seed": 12345,
                                "repetitions": 16, "mode": "alu4",
                            },
                        )
                        outcome = fp4_agent.run_once()
                    finally:
                        fp4_agent.close()
            finally:
                runtime.load_fp4_library.cache_clear()

        self.assertTrue(outcome["accepted"])
        self.assertEqual(outcome["status"], "SUCCEEDED")
        with self.sessions() as session:
            job = session.get(Job, "fp4-native-job")
            self.assertEqual(job.status, "SUCCEEDED")
            self.assertEqual(job.result["mode"], "alu4")
            self.assertEqual(job.result["output_bytes"], 262144)
            self.assertEqual(len(job.result["output_sha256"]), 64)
            elapsed = job.result["elapsed_seconds"]
        work_units = 262144 * 16
        throughput = work_units / elapsed if elapsed > 0 else 0.0
        print(
            "MATRIXFLOW_HOSTED_FP4_BENCH",
            json.dumps({
                "architecture": self.agent.architecture,
                "mode": "alu4",
                "elements": 262144,
                "repetitions": 16,
                "work_units": work_units,
                "elapsed_seconds": elapsed,
                "work_units_per_second": round(throughput, 2),
                "output_sha256": job.result["output_sha256"],
            }, sort_keys=True),
            flush=True,
        )


    def test_system_inventory_is_executed_without_persisting_runner_hostname(self):
        runtime = load_worker_runtime()
        with patch.object(
            runtime,
            "inventory",
            return_value=(
                "x86_64",
                {"cpu_count": 4, "cache": {"L3_data": "32M"}},
                {"hostname": "ephemeral-host-secret", "ram_total_mb": 16000},
            ),
        ):
            inventory_agent = self.make_agent("gha-inventory-worker", runtime.execute_job)
            try:
                self.add_job("inventory-job", job_type="system.inventory", payload={})
                outcome = inventory_agent.run_once()
            finally:
                inventory_agent.close()
        self.assertTrue(outcome["accepted"])
        self.assertEqual(outcome["status"], "SUCCEEDED")
        with self.sessions() as session:
            result = session.get(Job, "inventory-job").result
        self.assertEqual(result["architecture"], "x86_64")
        self.assertEqual(result["telemetry"]["ram_total_mb"], 16000)
        self.assertNotIn("hostname", result["telemetry"])

    def test_shutdown_marks_worker_offline_and_revokes_credential(self):
        self.assertTrue(self.agent.close())
        with self.sessions() as session:
            worker = session.get(Worker, "gha-test-worker")
            self.assertEqual(worker.state, "OFFLINE")
            self.assertIsNone(worker.worker_token_hash)


if __name__ == "__main__":
    unittest.main()
