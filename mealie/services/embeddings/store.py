import base64
from collections.abc import Sequence
from uuid import UUID

import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import Session

from mealie.db.models.recipe.search_embedding import SearchEmbedding


def encode(vectors: Sequence[np.ndarray]) -> tuple[str, int]:
    matrix = np.asarray(vectors, dtype="<f4")
    return base64.b64encode(matrix.tobytes()).decode("ascii"), matrix.shape[-1]


def decode(vectors: str, dimensions: int) -> np.ndarray:
    """A (n, dimensions) float32 matrix: one row for a recipe, one per name form for a food."""
    return np.frombuffer(base64.b64decode(vectors), dtype="<f4").reshape(-1, dimensions)


def stored_hashes(session: Session, column, ids: Sequence[UUID]) -> dict[UUID, tuple[str, str]]:
    """id -> (model, text_hash) for the rows that exist; `column` is SearchEmbedding.recipe_id or .food_id"""
    if not ids:
        return {}
    rows = session.execute(
        sa.select(column, SearchEmbedding.model, SearchEmbedding.text_hash).where(column.in_(ids))
    ).all()
    return {row[0]: (row[1], row[2]) for row in rows}


def save(
    session: Session, *, model: str, recipe_id: UUID | None = None, food_id: UUID | None = None, text_hash: str, vectors
) -> None:
    column = SearchEmbedding.recipe_id if recipe_id else SearchEmbedding.food_id
    row = session.execute(sa.select(SearchEmbedding).where(column == (recipe_id or food_id))).scalar_one_or_none()
    if row is None:
        row = SearchEmbedding(recipe_id=recipe_id, food_id=food_id, model=model, text_hash="", dimensions=0, vectors="")
        session.add(row)
    row.vectors, row.dimensions = encode(vectors)
    row.model = model
    row.text_hash = text_hash
