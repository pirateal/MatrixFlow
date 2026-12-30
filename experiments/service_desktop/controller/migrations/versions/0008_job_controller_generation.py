"""Fence worker job assignments by controller generation.

Revision ID: 0008_job_controller_generation
"""
from alembic import op
import sqlalchemy as sa

revision = "0008_job_controller_generation"
down_revision = "0007_controller_lease"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "desktop_jobs",
        sa.Column("controller_generation", sa.Integer(), nullable=True),
    )
    op.create_index(
        "ix_desktop_jobs_controller_generation_status",
        "desktop_jobs",
        ["controller_generation", "status"],
        unique=False,
    )


def downgrade():
    op.drop_index(
        "ix_desktop_jobs_controller_generation_status",
        table_name="desktop_jobs",
    )
    op.drop_column("desktop_jobs", "controller_generation")
