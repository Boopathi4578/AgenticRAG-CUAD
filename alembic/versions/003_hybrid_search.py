"""Hybrid search: full-text column on contracts

Revision ID: 003_hybrid_search
Revises: 002_stage_2
Create Date: 2026-12-20 12:00:00.000000

Adds a generated `tsv` tsvector column (English stemming over `text`) and a GIN
index, so contract search can blend keyword ranking with vector ranking.
Postgres fills the column for existing rows and keeps it in sync on insert/update.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "003_hybrid_search"
down_revision: str | None = "002_stage_2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE contracts ADD COLUMN IF NOT EXISTS tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', text)) STORED"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_contracts_tsv ON contracts USING GIN (tsv)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_contracts_tsv")
    op.execute("ALTER TABLE contracts DROP COLUMN IF EXISTS tsv")
