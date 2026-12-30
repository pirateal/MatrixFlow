"""Transactional live-cohort registry and fenced successor promotion."""
from datetime import datetime, timezone

from sqlalchemy import func, select, update

from models import ControllerLease, Job, RunnerCohort, Worker


class CohortRegistryError(RuntimeError):
    pass


class RunnerCohortRegistry:
    def __init__(self, session_factory):
        self.sessions = session_factory

    def register(self, cohort_id, workflow_run_id, run_attempt, expected_workers, required_architectures):
        if not cohort_id or len(cohort_id) > 96:
            raise ValueError("cohort_id must contain 1 to 96 characters")
        if not workflow_run_id or len(str(workflow_run_id)) > 32:
            raise ValueError("workflow_run_id must contain 1 to 32 characters")
        if int(run_attempt) < 1 or int(expected_workers) < 1:
            raise ValueError("run_attempt and expected_workers must be positive")
        arches = sorted(set(required_architectures))
        if not arches or not set(arches).issubset({"x86_64", "aarch64"}):
            raise ValueError("required_architectures must contain x86_64 and/or aarch64")
        with self.sessions.begin() as session:
            row = session.get(RunnerCohort, cohort_id)
            if row is not None:
                if (row.workflow_run_id != str(workflow_run_id)
                        or row.run_attempt != int(run_attempt)
                        or row.expected_workers != int(expected_workers)
                        or sorted(row.required_architectures) != arches):
                    raise CohortRegistryError("cohort identity was reused with different parameters")
                return self._snapshot(session, row)
            session.add(RunnerCohort(
                cohort_id=cohort_id, workflow_run_id=str(workflow_run_id),
                run_attempt=int(run_attempt), state="ACQUIRING",
                expected_workers=int(expected_workers), required_architectures=arches,
                ready_workers=0, created_at=datetime.now(timezone.utc),
            ))
            session.flush()
            return self._snapshot(session, session.get(RunnerCohort, cohort_id))

    @staticmethod
    def _snapshot(session, row):
        workers = session.scalars(
            select(Worker).where(Worker.cohort_id == row.cohort_id).order_by(Worker.worker_id)
        ).all()
        return {
            "cohort_id": row.cohort_id, "state": row.state,
            "expected_workers": row.expected_workers, "ready_workers": row.ready_workers,
            "required_architectures": list(row.required_architectures),
            "online_workers": sum(w.state == "ONLINE" for w in workers),
            "online_architectures": sorted({w.architecture for w in workers if w.state == "ONLINE"}),
            "controller_generation": row.controller_generation,
        }

    def snapshot(self, cohort_id):
        with self.sessions() as session:
            row = session.get(RunnerCohort, cohort_id)
            if row is None:
                raise CohortRegistryError("unknown cohort")
            return self._snapshot(session, row)

    def qualify(self, cohort_id):
        with self.sessions.begin() as session:
            row = session.scalar(select(RunnerCohort).where(
                RunnerCohort.cohort_id == cohort_id).with_for_update())
            if row is None or row.state != "ACQUIRING":
                raise CohortRegistryError("cohort is not acquiring")
            workers = session.scalars(select(Worker).where(
                Worker.cohort_id == cohort_id, Worker.state == "ONLINE")).all()
            architectures = {w.architecture for w in workers}
            if len(workers) < row.expected_workers or not set(row.required_architectures).issubset(architectures):
                raise CohortRegistryError("cohort has not met its healthy worker and architecture requirements")
            row.ready_workers = len(workers)
            row.state = "READY"
            row.ready_at = datetime.now(timezone.utc)
            return self._snapshot(session, row)

    def promote(self, cohort_id, controller_owner, controller_generation, now=None):
        stamp = now or datetime.now(timezone.utc)
        with self.sessions.begin() as session:
            # The singleton lease row is the serialization point for concurrent
            # cohort promotions. Promotion is allowed only to its current owner.
            lease = session.scalar(select(ControllerLease).where(
                ControllerLease.lease_id == 1).with_for_update())
            if (lease is None or lease.owner != controller_owner
                    or lease.generation != controller_generation
                    or lease.expires_at <= stamp.timestamp()):
                raise CohortRegistryError("controller lease is stale; cohort promotion fenced")
            candidate = session.scalar(select(RunnerCohort).where(
                RunnerCohort.cohort_id == cohort_id).with_for_update())
            if candidate is None or candidate.state != "READY":
                raise CohortRegistryError("successor cohort is not READY")
            online = session.scalars(select(Worker).where(
                Worker.cohort_id == cohort_id, Worker.state == "ONLINE")).all()
            if (len(online) < candidate.expected_workers
                    or not set(candidate.required_architectures).issubset({w.architecture for w in online})):
                raise CohortRegistryError("successor lost healthy capacity before promotion")
            active = session.scalars(select(RunnerCohort).where(
                RunnerCohort.state == "ACTIVE").with_for_update()).all()
            for old in active:
                old.state = "DRAINING"
            candidate.state = "ACTIVE"
            candidate.controller_generation = controller_generation
            candidate.promoted_at = stamp
            return self._snapshot(session, candidate)

    def ready_successor(self, excluding_cohort_id):
        with self.sessions() as session:
            row = session.scalar(select(RunnerCohort).where(
                RunnerCohort.state == "READY",
                RunnerCohort.cohort_id != excluding_cohort_id,
            ).order_by(RunnerCohort.created_at, RunnerCohort.cohort_id).limit(1))
            return None if row is None else self._snapshot(session, row)

    def retire_drained(self):
        retired = []
        with self.sessions.begin() as session:
            rows = session.scalars(select(RunnerCohort).where(
                RunnerCohort.state == "DRAINING").with_for_update()).all()
            for row in rows:
                worker_ids = select(Worker.worker_id).where(Worker.cohort_id == row.cohort_id)
                running = session.scalar(select(func.count()).select_from(Job).where(
                    Job.status == "RUNNING", Job.assigned_worker_id.in_(worker_ids)))
                if running:
                    continue
                session.execute(update(Worker).where(
                    Worker.cohort_id == row.cohort_id, Worker.state == "ONLINE"
                ).values(state="DRAINING"))
                row.state = "RETIRED"
                row.retired_at = datetime.now(timezone.utc)
                retired.append(row.cohort_id)
        return retired

    def retire(self, cohort_id):
        with self.sessions.begin() as session:
            row = session.scalar(select(RunnerCohort).where(
                RunnerCohort.cohort_id == cohort_id).with_for_update())
            if row is None or row.state != "DRAINING":
                raise CohortRegistryError("only a DRAINING cohort can retire")
            worker_ids = select(Worker.worker_id).where(Worker.cohort_id == cohort_id)
            running = session.scalar(select(func.count()).select_from(Job).where(
                Job.status == "RUNNING", Job.assigned_worker_id.in_(worker_ids)))
            if running:
                raise CohortRegistryError("cohort still owns running jobs")
            session.execute(update(Worker).where(
                Worker.cohort_id == cohort_id, Worker.state == "ONLINE"
            ).values(state="OFFLINE"))
            row.state = "RETIRED"
            row.retired_at = datetime.now(timezone.utc)
            return self._snapshot(session, row)
