import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column

from .._model_base import BaseMixins, SqlAlchemyBase
from .._model_utils.guid import GUID

__all__ = ["SearchEmbedding"]


class SearchEmbedding(SqlAlchemyBase, BaseMixins):
    """
    Embedding vectors for search by meaning (`mealie.services.embeddings`): one row per recipe or food.

    `text_hash` is the hash of the exact text that was embedded and `model` the model that embedded it,
    so a changed recipe, food or model marks the row stale. The vectors are a base64 string rather than
    a binary column so that they survive Mealie's JSON backups.
    """

    __tablename__ = "search_embeddings"

    id: Mapped[GUID] = mapped_column(GUID, primary_key=True, default=GUID.generate)
    recipe_id: Mapped[GUID | None] = mapped_column(
        GUID, sa.ForeignKey("recipes.id", ondelete="CASCADE"), unique=True, nullable=True
    )
    food_id: Mapped[GUID | None] = mapped_column(
        GUID, sa.ForeignKey("ingredient_foods.id", ondelete="CASCADE"), unique=True, nullable=True
    )

    model: Mapped[str] = mapped_column(sa.String, nullable=False)
    text_hash: Mapped[str] = mapped_column(sa.String, nullable=False)
    dimensions: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    vectors: Mapped[str] = mapped_column(sa.Text, nullable=False)
    """float32 little-endian, base64: one vector for a recipe, one per name, plural and alias for a food"""
