"""Add persistent fenced controller lease row.

Revision ID: 0007_controller_lease
"""
from alembic import op
import sqlalchemy as sa

revision = "0007_controller_lease"
down_revision = "0006_peer_route_affinity"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "controller_leases",
        sa.Column("lease_id", sa.Integer(), primary_key=True),
        sa.Column("owner", sa.String(length=128), nullable=True),
        sa.Column("generation", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("expires_at", sa.Float(), nullable=False, server_default="0"),
    )
    op.execute(sa.text(
        "INSERT INTO controller_leases (lease_id, owner, generation, expires_at) "
        "VALUES (1, NULL, 0, 0)"
    ))


def downgrade():
    op.drop_table("controller_leases")
