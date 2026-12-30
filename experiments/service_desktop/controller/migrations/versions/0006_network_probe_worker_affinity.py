"""Add requested worker affinity for network and service jobs."""
from alembic import op
import sqlalchemy as sa

revision = "0006_network_probe_worker_affinity"
down_revision = "0005_job_resources"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "desktop_jobs",
        sa.Column("requested_worker_id", sa.String(length=96), nullable=True),
    )
    op.create_index(
        "ix_desktop_jobs_requested_worker_status",
        "desktop_jobs",
        ["requested_worker_id", "status"],
        unique=False,
    )


def downgrade():
    op.drop_index("ix_desktop_jobs_requested_worker_status", table_name="desktop_jobs")
    op.drop_column("desktop_jobs", "requested_worker_id")
