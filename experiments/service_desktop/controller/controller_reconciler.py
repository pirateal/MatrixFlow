"""Fenced reconciliation for MatrixFlow's durable worker queue.

Only the controller holding the current SQL lease generation may perform
maintenance. The lease row is locked in the same transaction as queue changes,
so a competing takeover serializes behind an in-flight reconciliation.
"""
from datetime import datetime, timedelta, timezone
import time

from sqlalchemy import or_, select

from models import ControllerLease, Job, Worker


class ControllerLeaseLost(RuntimeError):
    """Raised when an agent attempts maintenance without the live lease."""


class ControllerReconciler:
    def __init__(
        self,
        session_factory,
        *,
        worker_stale_after_seconds: float = 90.0,
        max_batch_size: int = 250,
    ):
        if worker_stale_after_seconds <= 0:
            raise ValueError("worker stale interval must be positive")
        if max_batch_size < 1 or max_batch_size > 5000:
            raise ValueError("max batch size must be between 1 and 5000")
        self.session_factory = session_factory
        self.worker_stale_after_seconds = float(worker_stale_after_seconds)
        self.max_batch_size = int(max_batch_size)

    def reconcile(self, owner: str, generation: int, now: float | None = None) -> dict:
        """Mark stale workers offline and recover expired jobs under a fenced lease."""
        if not owner or len(owner) > 128 or generation < 1:
            raise ValueError("valid controller owner and generation are required")
        now_epoch = time.time() if now is None else float(now)
        now_dt = datetime.fromtimestamp(now_epoch, timezone.utc)
        stale_before = now_dt - timedelta(seconds=self.worker_stale_after_seconds)

        offline_workers = 0
        requeued_jobs = 0
        failed_jobs = 0
        fenced_jobs = 0
        with self.session_factory() as session:
            with session.begin():
                # Lock order is always controller lease, then workers/jobs. A
                # takeover CAS therefore cannot pass an active reconciliation.
                lease = session.scalar(
                    select(ControllerLease)
                    .where(ControllerLease.lease_id == 1)
                    .with_for_update()
                )
                if (
                    lease is None
                    or lease.owner != owner
                    or lease.generation != generation
                    or lease.expires_at <= now_epoch
                ):
                    raise ControllerLeaseLost("controller lease is absent, expired or fenced")

                stale = session.scalars(
                    select(Worker)
                    .where(
                        Worker.state.in_(("ONLINE", "ENROLLED", "REGISTERED")),
                        Worker.last_seen_at < stale_before,
                    )
                    .order_by(Worker.last_seen_at, Worker.worker_id)
                    .limit(self.max_batch_size)
                    .with_for_update(skip_locked=True)
                ).all()
                for worker in stale:
                    worker.state = "OFFLINE"
                    offline_workers += 1

                expired = session.scalars(
                    select(Job)
                    .where(
                        Job.status == "RUNNING",
                        or_(
                            Job.lease_expires_at.is_(None),
                            Job.lease_expires_at <= now_dt,
                            Job.controller_generation.is_(None),
                            Job.controller_generation != generation,
                        ),
                    )
                    .order_by(Job.lease_expires_at, Job.created_at, Job.job_id)
                    .limit(self.max_batch_size)
                    .with_for_update(skip_locked=True)
                ).all()
                for job in expired:
                    generation_stale = job.controller_generation != generation
                    job.assigned_worker_id = None
                    job.lease_token_hash = None
                    job.lease_expires_at = None
                    job.result = None
                    job.error = (
                        "controller generation fenced; recovered by active controller"
                        if generation_stale
                        else "worker lease expired; recovered by active controller"
                    )
                    if job.attempts >= job.max_attempts:
                        job.status = "FAILED"
                        job.completed_at = now_dt
                        failed_jobs += 1
                    else:
                        job.status = "PENDING"
                        job.controller_generation = None
                        job.completed_at = None
                        requeued_jobs += 1
                    if generation_stale:
                        fenced_jobs += 1

        return {
            "offline_workers": offline_workers,
            "requeued_jobs": requeued_jobs,
            "failed_jobs": failed_jobs,
            "fenced_jobs": fenced_jobs,
            "batch_limit": self.max_batch_size,
        }
