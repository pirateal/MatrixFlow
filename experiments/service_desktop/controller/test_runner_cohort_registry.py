import unittest
from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
from models import ControllerLease, Job, RunnerCohort, Worker
from runner_cohort_registry import CohortRegistryError, RunnerCohortRegistry


class RunnerCohortRegistryTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine, expire_on_commit=False)
        with self.sessions.begin() as session:
            session.add(ControllerLease(lease_id=1, owner="controller-1", generation=7,
                                        expires_at=4_000_000_000))
        self.registry = RunnerCohortRegistry(self.sessions)

    def tearDown(self):
        self.engine.dispose()

    def add_workers(self, cohort, count=4):
        specs = [("x86_64", "x86_64"), ("x86_64", "x86_64"),
                 ("aarch64", "aarch64"), ("aarch64", "aarch64")][:count]
        with self.sessions.begin() as session:
            for i, (arch, _) in enumerate(specs):
                session.add(Worker(
                    worker_id=f"{cohort}-worker-{i}", display_name=f"worker-{i}",
                    architecture=arch, state="ONLINE", capabilities={}, telemetry={},
                    daemon_version="test", cohort_id=cohort,
                    registered_at=datetime.now(timezone.utc), last_seen_at=datetime.now(timezone.utc),
                ))

    def register(self, cohort):
        return self.registry.register(cohort, cohort[-4:], 1, 4, ["x86_64", "aarch64"])

    def test_register_is_idempotent_but_identity_is_immutable(self):
        first = self.register("cohort-A-1001")
        second = self.register("cohort-A-1001")
        self.assertEqual(first["state"], "ACQUIRING")
        self.assertEqual(second["cohort_id"], first["cohort_id"])
        with self.assertRaises(CohortRegistryError):
            self.registry.register("cohort-A-1001", "other", 1, 4, ["x86_64", "aarch64"])

    def test_qualification_requires_full_architecture_coverage(self):
        self.register("cohort-A-1001")
        self.add_workers("cohort-A-1001", 2)
        with self.assertRaises(CohortRegistryError):
            self.registry.qualify("cohort-A-1001")

    def test_live_successor_promotes_and_old_cohort_drains(self):
        self.register("cohort-A-1001")
        self.add_workers("cohort-A-1001")
        self.assertEqual(self.registry.qualify("cohort-A-1001")["state"], "READY")
        self.registry.promote("cohort-A-1001", "controller-1", 7)
        self.register("cohort-B-1002")
        self.add_workers("cohort-B-1002")
        self.registry.qualify("cohort-B-1002")
        result = self.registry.promote("cohort-B-1002", "controller-1", 7)
        self.assertEqual(result["state"], "ACTIVE")
        self.assertEqual(self.registry.snapshot("cohort-A-1001")["state"], "DRAINING")

    def test_stale_controller_cannot_promote_successor(self):
        self.register("cohort-A-1001")
        self.add_workers("cohort-A-1001")
        self.registry.qualify("cohort-A-1001")
        with self.assertRaises(CohortRegistryError):
            self.registry.promote("cohort-A-1001", "stale-controller", 6)

    def test_ready_successor_is_discovered_without_mutating_active_cohort(self):
        self.register("cohort-A-1001")
        self.add_workers("cohort-A-1001")
        self.registry.qualify("cohort-A-1001")
        self.registry.promote("cohort-A-1001", "controller-1", 7)
        self.register("cohort-B-1002")
        self.add_workers("cohort-B-1002")
        self.registry.qualify("cohort-B-1002")
        successor = self.registry.ready_successor("cohort-A-1001")
        self.assertEqual(successor["cohort_id"], "cohort-B-1002")
        self.assertEqual(self.registry.snapshot("cohort-A-1001")["state"], "ACTIVE")

    def test_retire_drained_marks_old_cohort_retired(self):
        self.register("cohort-A-1001")
        self.add_workers("cohort-A-1001")
        self.registry.qualify("cohort-A-1001")
        self.registry.promote("cohort-A-1001", "controller-1", 7)
        self.register("cohort-B-1002")
        self.add_workers("cohort-B-1002")
        self.registry.qualify("cohort-B-1002")
        self.registry.promote("cohort-B-1002", "controller-1", 7)
        self.assertEqual(self.registry.retire_drained(), ["cohort-A-1001"])
        self.assertEqual(self.registry.snapshot("cohort-A-1001")["state"], "RETIRED")

    def test_retirement_waits_for_running_jobs(self):
        self.register("cohort-A-1001")
        self.add_workers("cohort-A-1001")
        self.registry.qualify("cohort-A-1001")
        self.registry.promote("cohort-A-1001", "controller-1", 7)
        self.register("cohort-B-1002")
        self.add_workers("cohort-B-1002")
        self.registry.qualify("cohort-B-1002")
        self.registry.promote("cohort-B-1002", "controller-1", 7)
        with self.sessions.begin() as session:
            session.add(Job(job_id="job-1", job_type="matrixflow.sha256", payload={},
                            resource_file_ids=[], status="RUNNING",
                            assigned_worker_id="cohort-A-1001-worker-0",
                            attempts=1, max_attempts=3, created_at=datetime.now(timezone.utc)))
        with self.assertRaises(CohortRegistryError):
            self.registry.retire("cohort-A-1001")
        self.assertEqual(self.registry.snapshot("cohort-A-1001")["state"], "DRAINING")

    def test_retire_marks_workers_offline_after_drain(self):
        self.register("cohort-A-1001")
        self.add_workers("cohort-A-1001")
        self.registry.qualify("cohort-A-1001")
        self.registry.promote("cohort-A-1001", "controller-1", 7)
        self.register("cohort-B-1002")
        self.add_workers("cohort-B-1002")
        self.registry.qualify("cohort-B-1002")
        self.registry.promote("cohort-B-1002", "controller-1", 7)
        result = self.registry.retire("cohort-A-1001")
        self.assertEqual(result["state"], "RETIRED")
        self.assertEqual(result["online_workers"], 0)


if __name__ == "__main__":
    unittest.main()
