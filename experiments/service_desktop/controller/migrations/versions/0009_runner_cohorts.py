"""Persist live runner cohort membership and overlap lifecycle.

Revision ID: 0009_runner_cohorts
"""
from alembic import op
import sqlalchemy as sa

revision = "0009_runner_cohorts"
down_revision = "0008_job_controller_generation"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "runner_cohorts",
        sa.Column("cohort_id", sa.String(length=96), primary_key=True),
        sa.Column("workflow_run_id", sa.String(length=32), nullable=False),
        sa.Column("run_attempt", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("state", sa.String(length=24), nullable=False, server_default="ACQUIRING"),
        sa.Column("expected_workers", sa.Integer(), nullable=False),
        sa.Column("required_architectures", sa.JSON(), nullable=False),
        sa.Column("ready_workers", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("controller_generation", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ready_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("promoted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("workflow_run_id", "run_attempt", name="uq_runner_cohort_run_attempt"),
    )
    op.create_index("ix_runner_cohorts_state_created", "runner_cohorts", ["state", "created_at"])
    op.add_column("workers", sa.Column("cohort_id", sa.String(length=96), nullable=True))
    op.create_index("ix_workers_cohort_state", "workers", ["cohort_id", "state"])


def downgrade():
    op.drop_index("ix_workers_cohort_state", table_name="workers")
    op.drop_column("workers", "cohort_id")
    op.drop_index("ix_runner_cohorts_state_created", table_name="runner_cohorts")
    op.drop_table("runner_cohorts")
