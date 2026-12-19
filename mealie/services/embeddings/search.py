"""
Recipe search by meaning. `Recipe.filter_search_query` calls `search_recipes` with the query as the filters have
left it (group, household, tags, categories, foods...) and the query keyword search would run; this keeps the
keyword hits, adds recipes whose meaning is close to the search, and orders the lot by a blended score. Filters
stay hard: meaning only ranks what they let through. Any trouble with the embeddings service falls back to keyword
search.

Tuned on a real collection with EmbeddingGemma: cosine similarities for a good match run 0.3-0.6 and for noise
0.1-0.2, so the margin and floor below are in those units.
"""

from collections.abc import Iterable, Mapping
from uuid import UUID

import numpy as np
import sqlalchemy as sa
from slugify import slugify
from sqlalchemy.orm import Session

from mealie.core.root_logger import get_logger
from mealie.db.models.recipe import Category, RecipeModel, Tag
from mealie.db.models.recipe.category import recipes_to_categories
from mealie.db.models.recipe.search_embedding import SearchEmbedding
from mealie.db.models.recipe.tag import recipes_to_tags

from .client import EmbeddingsBackoff, EmbeddingsUnavailable, get_embedder
from .store import decode

logger = get_logger()

MARGIN = 0.15
"""A recipe matches by meaning when its similarity is within this of the best match's..."""
FLOOR = 0.15
"""...and at least this, so a search that nothing fits doesn't return the whole collection"""
NAME_BONUS = 0.1
"""Added when the recipe's name contains the search, or one of its tags or categories is the search"""
KEYWORD_BONUS = 0.05
"""Added when keyword search finds the recipe (name, description or ingredients contain a word)"""
RANKED_LIMIT = 200
"""Recipes ordered by score; keyword hits past these follow in the request's own order, other matches are dropped"""


def rank(
    similarities: Mapping[UUID, float],
    names: Mapping[UUID, str],
    keyword_ids: Iterable[UUID],
    tag_ids: Iterable[UUID],
    search: str,
) -> list[UUID]:
    """
    The matching recipes, best first. An exact name comes first; then the blended score: similarity plus
    NAME_BONUS and KEYWORD_BONUS. `names` and `search` are normalized as keyword search normalizes them.
    """

    keyword_ids, tag_ids = set(keyword_ids), set(tag_ids)
    named = {recipe_id for recipe_id, name in names.items() if name and search in name}
    matches = keyword_ids | tag_ids | named
    if similarities:
        cut = max(FLOOR, max(similarities.values()) - MARGIN)
        matches |= {recipe_id for recipe_id, similarity in similarities.items() if similarity >= cut}

    def key(recipe_id: UUID):
        name = names.get(recipe_id) or ""
        score = similarities.get(recipe_id, 0.0)
        if recipe_id in named or recipe_id in tag_ids:
            score += NAME_BONUS
        if recipe_id in keyword_ids:
            score += KEYWORD_BONUS
        return (name != search, -score, name, str(recipe_id))

    return sorted(matches, key=key)


def search_recipes(session: Session, query: sa.Select, keyword_query: sa.Select, search: str) -> sa.Select:
    """`query` filtered and ordered by meaning, or `keyword_query` (unset, nothing embedded yet, any failure)"""

    embedder = get_embedder()
    if embedder is None or not search.strip():
        return keyword_query

    try:
        query_vector = embedder.embed_query(search)
    except EmbeddingsBackoff:
        return keyword_query
    except EmbeddingsUnavailable as e:
        logger.warning(f"Search by meaning unavailable, using keyword search: {e}")
        return keyword_query

    candidates = query.order_by(None).with_only_columns(RecipeModel.id)
    rows = session.execute(
        sa.select(SearchEmbedding.recipe_id, SearchEmbedding.dimensions, SearchEmbedding.vectors).where(
            SearchEmbedding.recipe_id.in_(candidates), SearchEmbedding.model == embedder.model
        )
    ).all()
    # A row of another size (the same model name now serving another output size) is skipped, not an error
    rows = [row for row in rows if row[1] == len(query_vector)]
    if not rows:
        return keyword_query  # nothing embedded yet (before the first sweep)

    matrix = np.vstack([decode(vectors, dimensions)[:1] for _, dimensions, vectors in rows])
    similarities = dict(zip((row[0] for row in rows), (matrix @ query_vector).tolist(), strict=True))

    keyword_ids = keyword_query.order_by(None).with_only_columns(RecipeModel.id)
    slug = slugify(search)
    tagged = sa.union(
        sa.select(recipes_to_tags.c.recipe_id)
        .join(Tag, Tag.id == recipes_to_tags.c.tag_id)
        .where(Tag.slug == slug, recipes_to_tags.c.recipe_id.in_(candidates)),
        sa.select(recipes_to_categories.c.recipe_id)
        .join(Category, Category.id == recipes_to_categories.c.category_id)
        .where(Category.slug == slug, recipes_to_categories.c.recipe_id.in_(candidates)),
    )
    names: dict[UUID, str] = dict(
        session.execute(
            sa.select(RecipeModel.id, RecipeModel.name_normalized).where(RecipeModel.id.in_(candidates))
        ).all()
    )
    keyword_hits = set(session.scalars(keyword_ids))
    ranked = rank(similarities, names, keyword_hits, session.scalars(tagged), search)[:RANKED_LIMIT]
    if not ranked:
        return keyword_query

    others = [recipe_id for recipe_id in ranked if recipe_id not in keyword_hits]
    matching = RecipeModel.id.in_(keyword_ids)
    if others:
        matching = sa.or_(RecipeModel.id.in_(others), matching)
    position = sa.case({recipe_id: i for i, recipe_id in enumerate(ranked)}, value=RecipeModel.id, else_=len(ranked))
    return query.filter(matching).order_by(position)
