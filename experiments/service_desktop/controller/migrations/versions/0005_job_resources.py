"""Add explicit shared-file references to durable jobs."""
from alembic import op
import sqlalchemy as sa

revision = "0005_job_resources"
down_revision = "0004_shared_files"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "desktop_jobs",
        sa.Column("resource_file_ids", sa.JSON(), nullable=False, server_default=sa.text("'[]'")),
    )
    op.alter_column("desktop_jobs", "resource_file_ids", server_default=None)


def downgrade():
    op.drop_column("desktop_jobs", "resource_file_ids")
