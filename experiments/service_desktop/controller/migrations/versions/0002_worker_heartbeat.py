"""Add persistent worker heartbeat identity and telemetry.

Revision ID: 0002_worker_heartbeat
"""
from alembic import op
import sqlalchemy as sa

revision = "0002_worker_heartbeat"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("workers", sa.Column("telemetry", sa.JSON(), nullable=False, server_default=sa.text("'{}'")))
    op.add_column("workers", sa.Column("daemon_version", sa.String(length=32), nullable=False, server_default="unknown"))
    op.add_column("workers", sa.Column("worker_token_hash", sa.String(length=64), nullable=True))
    op.create_unique_constraint("uq_workers_worker_token_hash", "workers", ["worker_token_hash"])


def downgrade():
    op.drop_constraint("uq_workers_worker_token_hash", "workers", type_="unique")
    op.drop_column("workers", "worker_token_hash")
    op.drop_column("workers", "daemon_version")
    op.drop_column("workers", "telemetry")
