"""Generation-fenced SQL worker for MatrixFlow's ephemeral hosted runner fleet."""
import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import or_, select

from models import ControllerLease, Job, RunnerCohort, Worker


SUPPORTED_JOB_TYPES = (
    "matrixflow.sha256",
    "matrixflow.cpu_primes",
    "matrixflow.fp4_truth_table",
    "matrixflow.fp4_shard",
    "system.inventory",
)


class WorkerAgentError(RuntimeError):
    """Worker is no longer authorized to perform an operation."""


class ControllerUnavailable(WorkerAgentError):
    """There is no live controller generation to authorize a queue claim."""


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_worker_runtime():
    """Load the repository's existing bounded worker task executor."""
    import importlib.util
    from pathlib import Path

    worker_path = Path(__file__).resolve().parents[1] / "worker" / "matrixflow_worker.py"
    spec = importlib.util.spec_from_file_location("matrixflow_worker_runtime", worker_path)
    if spec is None or spec.loader is None:
        raise WorkerAgentError("MatrixFlow worker runtime could not be located")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SQLWorkerAgent:
    """A run-scoped compute worker using existing worker/job SQL tables."""

    def __init__(
        self,
        session_factory,
        worker_id: str,
        display_name: str,
        architecture: str,
        capabilities: dict,
        telemetry: dict,
        executor,
        *,
        lease_seconds: float = 120.0,
        supported_job_types=SUPPORTED_JOB_TYPES,
        cohort_id: str | None = None,
    ):
        if not isinstance(worker_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", worker_id):
            raise ValueError("worker_id must be a valid identifier of at most 96 characters")
        if architecture not in ("x86_64", "aarch64"):
            raise ValueError("architecture must be x86_64 or aarch64")
        if not display_name or len(display_name) > 160:
            raise ValueError("display_name must contain 1 to 160 characters")
        if lease_seconds < 10:
            raise ValueError("worker job lease must be at least ten seconds")
        if not callable(executor):
            raise ValueError("executor must be callable")
        if len(capabilities) > 64 or len(telemetry) > 64:
            raise ValueError("worker telemetry and capabilities are limited to 64 fields")
        if not supported_job_types or any(kind not in SUPPORTED_JOB_TYPES for kind in supported_job_types):
            raise ValueError("worker job types must use the bounded built-in allowlist")

        self.session_factory = session_factory
        if cohort_id is not None and (not isinstance(cohort_id, str) or not cohort_id or len(cohort_id) > 96):
            raise ValueError("cohort_id must contain 1 to 96 characters")
        self.worker_id = worker_id
        self.cohort_id = cohort_id
        self.display_name = display_name
        self.architecture = architecture
        self.capabilities = dict(capabilities)
        self.telemetry = dict(telemetry)
        # The random per-process credential is retained only as a hash in SQL.
        self._credential_hash = _hash(secrets.token_urlsafe(48))
        self.executor = executor
        self.lease_seconds = float(lease_seconds)
        self.supported_job_types = tuple(supported_job_types)
        self._register()

    def _register(self):
        now = datetime.now(timezone.utc)
        with self.session_factory.begin() as session:
            row = session.get(Worker, self.worker_id)
            if row is None:
                session.add(Worker(
                    worker_id=self.worker_id,
                    display_name=self.display_name,
                    architecture=self.architecture,
                    state="ONLINE",
                    cohort_id=self.cohort_id,
                    capabilities=self.capabilities,
                    telemetry=self.telemetry,
                    daemon_version="0.3.0-hosted-sql",
                    worker_token_hash=self._credential_hash,
                    registered_at=now,
                    last_seen_at=now,
                ))
            else:
                row.display_name = self.display_name
                row.architecture = self.architecture
                row.state = "ONLINE"
                row.cohort_id = self.cohort_id
                row.capabilities = self.capabilities
                row.telemetry = self.telemetry
                row.daemon_version = "0.3.0-hosted-sql"
                row.worker_token_hash = self._credential_hash
                row.last_seen_at = now

    def heartbeat(self):
        stamp = datetime.now(timezone.utc)
        with self.session_factory.begin() as session:
            row = session.get(Worker, self.worker_id)
            if row is None or not row.worker_token_hash or not hmac.compare_digest(
                row.worker_token_hash, self._credential_hash
            ):
                raise WorkerAgentError("worker registration was replaced or removed")
            cohort = session.get(RunnerCohort, row.cohort_id) if row.cohort_id else None
            row.state = "DRAINING" if cohort is not None and cohort.state in {"DRAINING", "RETIRED"} else "ONLINE"
            row.last_seen_at = stamp
            row.capabilities = self.capabilities
            row.telemetry = self.telemetry
            worker_state = row.state
        return {"worker_id": self.worker_id, "state": worker_state}

    @staticmethod
    def _lock_active_generation(session, now):
        # FOR SHARE permits concurrent workers but blocks controller CAS/update
        # until this short claim/completion transaction commits.
        lease = session.scalar(
            select(ControllerLease)
            .where(ControllerLease.lease_id == 1)
            .with_for_update(read=True)
        )
        if (
            lease is None
            or lease.generation < 1
            or not lease.owner
            or lease.expires_at <= now.timestamp()
        ):
            raise ControllerUnavailable("worker queue is paused: no active controller lease")
        return lease.generation

    def _claim(self):
        stamp = datetime.now(timezone.utc)
        with self.session_factory.begin() as session:
            generation = self._lock_active_generation(session, stamp)
            worker = session.scalar(
                select(Worker)
                .where(Worker.worker_id == self.worker_id)
                .with_for_update()
            )
            if worker is not None and worker.cohort_id:
                cohort = session.get(RunnerCohort, worker.cohort_id)
                if cohort is None or cohort.state != "ACTIVE":
                    return None
            if (
                worker is None
                or worker.state != "ONLINE"
                or not worker.worker_token_hash
                or not hmac.compare_digest(worker.worker_token_hash, self._credential_hash)
            ):
                raise WorkerAgentError("worker is offline or its registration was replaced")

            job = session.scalars(
                select(Job)
                .where(
                    Job.status == "PENDING",
                    Job.attempts < Job.max_attempts,
                    Job.job_type.in_(self.supported_job_types),
                    or_(Job.requested_worker_id.is_(None), Job.requested_worker_id == self.worker_id),
                )
                .order_by(Job.created_at, Job.job_id)
                .with_for_update(skip_locked=True)
                .limit(1)
            ).first()
            if job is None:
                return None

            token = secrets.token_urlsafe(32)
            job.status = "RUNNING"
            job.assigned_worker_id = self.worker_id
            job.attempts += 1
            job.claimed_at = stamp
            job.lease_expires_at = stamp + timedelta(seconds=self.lease_seconds)
            job.lease_token_hash = _hash(token)
            job.controller_generation = generation
            job.error = None
            job.result = None
            return {
                "job_id": job.job_id,
                "job_type": job.job_type,
                "payload": dict(job.payload or {}),
                "attempts": job.attempts,
                "controller_generation": generation,
                "lease_token": token,
            }

    def _complete(self, claimed, success, result=None, error=None):
        now = datetime.now(timezone.utc)
        with self.session_factory.begin() as session:
            generation = self._lock_active_generation(session, now)
            job = session.scalar(
                select(Job)
                .where(Job.job_id == claimed["job_id"])
                .with_for_update()
            )
            expires = job.lease_expires_at if job is not None else None
            if expires is not None and expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if (
                job is None
                or generation != claimed["controller_generation"]
                or job.controller_generation != generation
                or job.status != "RUNNING"
                or job.assigned_worker_id != self.worker_id
                or not job.lease_token_hash
                or not hmac.compare_digest(job.lease_token_hash, _hash(claimed["lease_token"]))
                or expires is None
                or expires <= now
            ):
                return {
                    "job_id": claimed["job_id"],
                    "accepted": False,
                    "status": "STALE_LEASE",
                    "success": False,
                    "controller_generation": generation,
                }

            if success:
                if not isinstance(result, dict):
                    success, error = False, "worker result must be a JSON object"
                else:
                    encoded = json.dumps(result, separators=(",", ":"), ensure_ascii=False)
                    if len(encoded.encode("utf-8")) > 65536:
                        success, error = False, "worker result exceeds 64 KiB"

            if success:
                job.result = result
                job.error = None
                job.status = "SUCCEEDED"
                job.completed_at = now
            else:
                job.result = None
                job.error = (error or "worker reported failure")[:1000]
                if job.attempts < job.max_attempts:
                    job.status = "PENDING"
                    job.assigned_worker_id = None
                    job.controller_generation = None
                    job.completed_at = None
                else:
                    job.status = "FAILED"
                    job.completed_at = now

            job.lease_token_hash = None
            job.lease_expires_at = None
            return {
                "job_id": job.job_id,
                "accepted": True,
                "status": job.status,
                "success": bool(success),
                "controller_generation": generation,
            }

    def run_once(self):
        """Claim one job, execute outside SQL locks, then fenced commit."""
        claimed = self._claim()
        if claimed is None:
            return None
        try:
            result = self.executor({
                "job_type": claimed["job_type"],
                "payload": claimed["payload"],
            })
            # Inventory results may include the local hostname. The durable
            # worker registry and job result deliberately store no hostnames.
            if claimed["job_type"] == "system.inventory" and isinstance(result, dict):
                telemetry = result.get("telemetry")
                if isinstance(telemetry, dict):
                    telemetry.pop("hostname", None)
        except Exception as exc:
            result = None
            error = f"{type(exc).__name__}: {exc}"
            return self._complete(claimed, False, error=error)
        return self._complete(claimed, True, result=result)

    def close(self):
        """Mark this run-scoped worker offline; revoke only its credential."""
        with self.session_factory.begin() as session:
            row = session.get(Worker, self.worker_id)
            if row is None or not row.worker_token_hash or not hmac.compare_digest(
                row.worker_token_hash, self._credential_hash
            ):
                return False
            row.state = "OFFLINE"
            row.worker_token_hash = None
            row.last_seen_at = datetime.now(timezone.utc)
            return True
