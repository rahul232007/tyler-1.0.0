"""Enable pgvector and add 384-dimensional dense embeddings."""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0010_pgvector_dense_embeddings"
down_revision = "0009_document_rag_chunks"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column(
        "document_rag_chunks",
        sa.Column("dense_embedding", Vector(384), nullable=True),
    )
    op.add_column(
        "personal_memories",
        sa.Column("dense_embedding", Vector(384), nullable=True),
    )
    op.create_index(
        "ix_document_rag_chunks_user_dense",
        "document_rag_chunks",
        ["dense_embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"dense_embedding": "vector_cosine_ops"},
    )
    op.create_index(
        "ix_personal_memories_user_dense",
        "personal_memories",
        ["dense_embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"dense_embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index(
        "ix_personal_memories_user_dense",
        table_name="personal_memories",
    )
    op.drop_index(
        "ix_document_rag_chunks_user_dense",
        table_name="document_rag_chunks",
    )
    op.drop_column("personal_memories", "dense_embedding")
    op.drop_column("document_rag_chunks", "dense_embedding")
