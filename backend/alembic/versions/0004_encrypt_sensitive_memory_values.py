"""Remove legacy sensitive memory plaintext from JSON values and embeddings."""

from alembic import op
from sqlalchemy import String

revision = "0004_encrypt_sensitive_memory_values"
down_revision = "0003_learning_memory_docs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The default Alembic version table uses VARCHAR(32), shorter than this
    # revision identifier. Widen it before Alembic writes the new revision.
    op.alter_column(
        "alembic_version",
        "version_num",
        existing_type=String(length=32),
        type_=String(length=64),
        existing_nullable=False,
    )
    op.execute(
        """
        UPDATE personal_memories
        SET value = jsonb_build_object('__jarvis_encrypted_value__', encrypted_value),
            embedding = NULL
        WHERE is_sensitive AND encrypted_value IS NOT NULL
        """
    )
    op.execute(
        """
        UPDATE personal_memories
        SET value = '{"__jarvis_encrypted_value__": null}'::jsonb,
            embedding = NULL
        WHERE is_sensitive AND encrypted_value IS NULL
        """
    )


def downgrade() -> None:
    # Plaintext cannot be restored without reintroducing the privacy vulnerability.
    op.alter_column(
        "alembic_version",
        "version_num",
        existing_type=String(length=64),
        type_=String(length=32),
        existing_nullable=False,
    )
