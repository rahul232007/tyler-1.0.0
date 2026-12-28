"""Add paired devices and idempotency metadata to messages."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0006_devices_and_idempotent_messages"
down_revision = "0005_refresh_tokens"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "devices",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("device_type", sa.String(length=40), nullable=False),
        sa.Column("hardware_id", sa.String(length=255), nullable=True),
        sa.Column("firmware_version", sa.String(length=50), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="pending"),
        sa.Column("auth_token_hash", sa.String(length=64), nullable=True),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")
        ),
        sa.UniqueConstraint("auth_token_hash", name="uq_devices_auth_token_hash"),
    )
    op.create_index("ix_devices_user_id", "devices", ["user_id"])
    op.create_index("ix_devices_user_status", "devices", ["user_id", "status"])

    op.create_table(
        "device_pairings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "device_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("devices.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("code_hash", sa.String(length=64), nullable=False),
        sa.Column("claim_secret_hash", sa.String(length=64), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("exchanged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")
        ),
        sa.UniqueConstraint("code_hash", name="uq_device_pairings_code_hash"),
    )
    op.create_index("ix_device_pairings_user_id", "device_pairings", ["user_id"])
    op.create_index(
        "ix_device_pairings_user_expires", "device_pairings", ["user_id", "expires_at"]
    )

    op.add_column(
        "messages",
        sa.Column("device_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_messages_device_id_devices",
        "messages",
        "devices",
        ["device_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.add_column("messages", sa.Column("idempotency_key", sa.String(length=128), nullable=True))
    op.create_index(
        "uq_messages_idempotency_key",
        "messages",
        ["idempotency_key", "role"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_messages_idempotency_key", table_name="messages")
    op.drop_column("messages", "idempotency_key")
    op.drop_constraint("fk_messages_device_id_devices", "messages", type_="foreignkey")
    op.drop_column("messages", "device_id")
    op.drop_index("ix_device_pairings_user_expires", table_name="device_pairings")
    op.drop_index("ix_device_pairings_user_id", table_name="device_pairings")
    op.drop_table("device_pairings")
    op.drop_index("ix_devices_user_status", table_name="devices")
    op.drop_index("ix_devices_user_id", table_name="devices")
    op.drop_table("devices")
