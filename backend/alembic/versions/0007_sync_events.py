"""Add deletion events for delta synchronization."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0007_sync_events"
down_revision = "0006_devices_and_idempotent_messages"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "sync_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("entity_type", sa.String(length=40), nullable=False),
        sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("action", sa.String(length=40), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")
        ),
    )
    op.create_index("ix_sync_events_user_id", "sync_events", ["user_id"])
    op.create_index(
        "ix_sync_events_user_created", "sync_events", ["user_id", "created_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_sync_events_user_created", table_name="sync_events")
    op.drop_index("ix_sync_events_user_id", table_name="sync_events")
    op.drop_table("sync_events")
