from datetime import datetime, timezone

from sqlalchemy import DateTime, Index, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class Worker(Base):
    __tablename__ = "workers"
    __table_args__ = (Index("ix_workers_cohort_state", "cohort_id", "state"),)

    worker_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    architecture: Mapped[str] = mapped_column(String(32), nullable=False)
    state: Mapped[str] = mapped_column(String(24), nullable=False, default="REGISTERED")
    cohort_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    capabilities: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    telemetry: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    daemon_version: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown")
    worker_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True)
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class Job(Base):
    __tablename__ = "desktop_jobs"
    __table_args__ = (
        Index("ix_desktop_jobs_status_created", "status", "created_at"),
        Index("ix_desktop_jobs_requested_worker_status", "requested_worker_id", "status"),
        Index("ix_desktop_jobs_controller_generation_status", "controller_generation", "status"),
    )

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    resource_file_ids: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    requested_worker_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="PENDING")
    assigned_worker_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    lease_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Fences this assignment to the controller epoch that authorised it.
    controller_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ResourceFile(Base):
    __tablename__ = "shared_files"

    file_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    storage_key: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class ControllerLease(Base):
    """Single durable active-controller lease row, updated with SQL CAS."""

    __tablename__ = "controller_leases"

    lease_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner: Mapped[str | None] = mapped_column(String(128), nullable=True)
    generation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    expires_at: Mapped[float] = mapped_column(nullable=False, default=0.0)


class RunnerCohort(Base):
    """Durable lifecycle record for one ephemeral GitHub-hosted runner cohort."""

    __tablename__ = "runner_cohorts"
    __table_args__ = (
        Index("ix_runner_cohorts_state_created", "state", "created_at"),
    )

    cohort_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    workflow_run_id: Mapped[str] = mapped_column(String(32), nullable=False)
    run_attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    state: Mapped[str] = mapped_column(String(24), nullable=False, default="ACQUIRING")
    expected_workers: Mapped[int] = mapped_column(Integer, nullable=False)
    required_architectures: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    ready_workers: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    controller_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
