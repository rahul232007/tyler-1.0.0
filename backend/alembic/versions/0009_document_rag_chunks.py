"""Add persisted document RAG chunks and embedding vectors."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0009_document_rag_chunks"
down_revision = "0008_user_scoped_idempotency"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_rag_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_rag_chunks_document_index",
        ),
    )
    op.create_index(
        "ix_document_rag_chunks_document_id",
        "document_rag_chunks",
        ["document_id"],
    )
    op.create_index(
        "ix_document_rag_chunks_user_id",
        "document_rag_chunks",
        ["user_id"],
    )
    op.create_index(
        "ix_document_rag_chunks_user_created",
        "document_rag_chunks",
        ["user_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_rag_chunks_user_created",
        table_name="document_rag_chunks",
    )
    op.drop_index("ix_document_rag_chunks_user_id", table_name="document_rag_chunks")
    op.drop_index(
        "ix_document_rag_chunks_document_id",
        table_name="document_rag_chunks",
    )
    op.drop_table("document_rag_chunks")
