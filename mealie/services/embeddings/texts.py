"""What gets embedded for each recipe and food, read with plain column queries (no ORM objects to load or dirty)."""

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.orm import Session

from mealie.db.models.recipe import (
    Category,
    IngredientFoodAliasModel,
    IngredientFoodModel,
    RecipeIngredientModel,
    RecipeInstruction,
    RecipeModel,
    Tag,
)
from mealie.db.models.recipe.category import recipes_to_categories
from mealie.db.models.recipe.tag import recipes_to_tags

MAX_TEXT_CHARS = 8000
"""About EmbeddingGemma's 2,048-token window; servers truncate too, but not all of them do"""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def compose_recipe_text(name: str, description: str | None, tags: list[str], foods: list[str], steps: list[str]) -> str:
    """Name, description, tags and categories, ingredient foods, then the steps: what was tested for search."""
    parts = [
        name,
        description or "",
        "Tags: " + ", ".join(tags),
        "Ingredients: " + ", ".join(dict.fromkeys(foods)),
        " ".join(s for s in steps if s),
    ]
    return "\n".join(parts)[:MAX_TEXT_CHARS]


def recipe_texts(session: Session, recipe_ids: Iterable[UUID]) -> dict[UUID, str]:
    ids = list(recipe_ids)
    if not ids:
        return {}

    tags: dict[UUID, list[str]] = defaultdict(list)
    for recipe_id, tag in session.execute(
        sa.select(recipes_to_tags.c.recipe_id, Tag.name)
        .join(Tag, Tag.id == recipes_to_tags.c.tag_id)
        .where(recipes_to_tags.c.recipe_id.in_(ids))
        .order_by(Tag.name)
    ):
        tags[recipe_id].append(tag)
    for recipe_id, category in session.execute(
        sa.select(recipes_to_categories.c.recipe_id, Category.name)
        .join(Category, Category.id == recipes_to_categories.c.category_id)
        .where(recipes_to_categories.c.recipe_id.in_(ids))
        .order_by(Category.name)
    ):
        tags[recipe_id].append(category)

    foods: dict[UUID, list[str]] = defaultdict(list)
    for recipe_id, food in session.execute(
        sa.select(RecipeIngredientModel.recipe_id, IngredientFoodModel.name)
        .join(IngredientFoodModel, IngredientFoodModel.id == RecipeIngredientModel.food_id)
        .where(RecipeIngredientModel.recipe_id.in_(ids))
        .order_by(RecipeIngredientModel.position)
    ):
        if food:
            foods[recipe_id].append(food)

    steps: dict[UUID, list[str]] = defaultdict(list)
    for recipe_id, step in session.execute(
        sa.select(RecipeInstruction.recipe_id, RecipeInstruction.text)
        .where(RecipeInstruction.recipe_id.in_(ids))
        .order_by(RecipeInstruction.position)
    ):
        steps[recipe_id].append(step or "")

    return {
        recipe_id: compose_recipe_text(name, description, tags[recipe_id], foods[recipe_id], steps[recipe_id])
        for recipe_id, name, description in session.execute(
            sa.select(RecipeModel.id, RecipeModel.name, RecipeModel.description).where(RecipeModel.id.in_(ids))
        )
    }


def food_forms(session: Session, food_ids: Iterable[UUID]) -> dict[UUID, list[str]]:
    """Each food's name, plural and aliases: one vector each, as the food-matching test used them."""
    ids = list(food_ids)
    if not ids:
        return {}

    aliases: dict[UUID, list[str]] = defaultdict(list)
    for food_id, alias in session.execute(
        sa.select(IngredientFoodAliasModel.food_id, IngredientFoodAliasModel.name)
        .where(IngredientFoodAliasModel.food_id.in_(ids))
        .order_by(IngredientFoodAliasModel.name)
    ):
        aliases[food_id].append(alias)

    forms = {}
    for food_id, name, plural in session.execute(
        sa.select(IngredientFoodModel.id, IngredientFoodModel.name, IngredientFoodModel.plural_name).where(
            IngredientFoodModel.id.in_(ids)
        )
    ):
        names = [n.strip()[:MAX_TEXT_CHARS] for n in [name, plural, *aliases[food_id]] if n and n.strip()]
        if names:
            forms[food_id] = list(dict.fromkeys(names))
    return forms
