"""Scope message idempotency keys to their owning user."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0008_user_scoped_idempotency"
down_revision = "0007_sync_events"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "messages",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.execute(
        """
        UPDATE messages AS message
        SET user_id = conversation.user_id
        FROM conversations AS conversation
        WHERE message.conversation_id = conversation.id
          AND message.user_id IS NULL
        """
    )
    op.alter_column(
        "messages",
        "user_id",
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=False,
    )
    op.create_foreign_key(
        "fk_messages_user_id_users",
        "messages",
        "users",
        ["user_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index("ix_messages_user_id", "messages", ["user_id"])

    # Migration 0006 used a global key. Scope uniqueness to each account.
    op.drop_index("uq_messages_idempotency_key", table_name="messages")
    op.create_index(
        "uq_messages_user_idempotency_role",
        "messages",
        ["user_id", "idempotency_key", "role"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_messages_user_idempotency_role", table_name="messages")
    op.create_index(
        "uq_messages_idempotency_key",
        "messages",
        ["idempotency_key", "role"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )
    op.drop_index("ix_messages_user_id", table_name="messages")
    op.drop_constraint("fk_messages_user_id_users", "messages", type_="foreignkey")
    op.drop_column("messages", "user_id")
