"""Add controller-owned shared-file metadata.

Revision ID: 0004_shared_files
"""
from alembic import op
import sqlalchemy as sa

revision = "0004_shared_files"
down_revision = "0003_desktop_jobs"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "shared_files",
        sa.Column("file_id", sa.String(length=36), primary_key=True),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("storage_key", sa.String(length=32), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_shared_files_sha256", "shared_files", ["sha256"])


def downgrade():
    op.drop_index("ix_shared_files_sha256", table_name="shared_files")
    op.drop_table("shared_files")
