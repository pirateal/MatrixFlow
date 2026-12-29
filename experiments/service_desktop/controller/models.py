from datetime import datetime, timezone

from sqlalchemy import DateTime, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class Worker(Base):
    __tablename__ = "workers"

    worker_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    architecture: Mapped[str] = mapped_column(String(32), nullable=False)
    state: Mapped[str] = mapped_column(String(24), nullable=False, default="REGISTERED")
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
