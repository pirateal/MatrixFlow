"""Add durable distributed job queue.

Revision ID: 0003_desktop_jobs
"""
from alembic import op
import sqlalchemy as sa

revision = "0003_desktop_jobs"
down_revision = "0002_worker_heartbeat"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "desktop_jobs",
        sa.Column("job_id", sa.String(length=36), primary_key=True),
        sa.Column("job_type", sa.String(length=64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="PENDING"),
        sa.Column("assigned_worker_id", sa.String(length=96), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("lease_token_hash", sa.String(length=64), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_desktop_jobs_status_created", "desktop_jobs", ["status", "created_at"])


def downgrade():
    op.drop_index("ix_desktop_jobs_status_created", table_name="desktop_jobs")
    op.drop_table("desktop_jobs")
