"""add search embeddings

Revision ID: aed10d7f659c
Revises: a136609cde0f
Create Date: 2026-12-19 12:00:00.000000

Fork migration (search by meaning). When an upstream release adds migrations after this one's parent,
point the first of them at this revision, so the chain stays linear and databases already past this
revision still run upstream's.
"""

import sqlalchemy as sa
from alembic import op

import mealie.db.migration_types

# revision identifiers, used by Alembic.
revision = "aed10d7f659c"
down_revision: str | None = "a136609cde0f"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade():
    op.create_table(
        "search_embeddings",
        sa.Column("id", mealie.db.migration_types.GUID(), nullable=False),
        sa.Column("recipe_id", mealie.db.migration_types.GUID(), nullable=True),
        sa.Column("food_id", mealie.db.migration_types.GUID(), nullable=True),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("text_hash", sa.String(), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("vectors", sa.Text(), nullable=False),
        sa.Column("created_at", mealie.db.migration_types.NaiveDateTime(), nullable=True),
        sa.Column("update_at", mealie.db.migration_types.NaiveDateTime(), nullable=True),
        sa.ForeignKeyConstraint(["recipe_id"], ["recipes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["food_id"], ["ingredient_foods.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("recipe_id"),
        sa.UniqueConstraint("food_id"),
    )
    with op.batch_alter_table("search_embeddings", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_search_embeddings_created_at"), ["created_at"], unique=False)


def downgrade():
    with op.batch_alter_table("search_embeddings", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_search_embeddings_created_at"))

    op.drop_table("search_embeddings")
