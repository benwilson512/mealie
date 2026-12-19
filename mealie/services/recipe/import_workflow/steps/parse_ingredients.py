from mealie.schema.recipe.recipe_ingredient import (
    IngredientFoodOut,
    IngredientFoodSave,
    IngredientUnitOut,
    IngredientUnitSave,
    RecipeIngredient,
)
from mealie.services.parser_services.openai.parser import OpenAIParser

from ..base import WorkflowStep
from ..context import WorkflowContext


class ParseIngredientsStep(WorkflowStep):
    """
    Splits the draft recipe's ingredient lines into quantity, unit, food and note with the AI
    ingredient parser, so an import saves structured ingredients without a trip through the
    parse dialog.

    Foods and units the parser can't match to the group's lists are created, the same as choosing
    "create missing food/unit" in the dialog. Each line keeps its section title, the reference id
    instruction steps link to, and its raw text in `original_text`. Lines that already have a food
    are left alone. The step is optional: if the provider fails, the recipe keeps its raw lines.
    """

    name = "parse-ingredients"
    progress_key = "recipe.create-progress.parsing-ingredients"
    required = False

    @staticmethod
    def _source_text(ingredient: RecipeIngredient) -> str:
        return " ".join((ingredient.original_text or ingredient.display or "").split())

    def _pending(self, ctx: WorkflowContext) -> list[int]:
        recipe = ctx.draft_recipe
        if not recipe:
            return []
        return [
            index
            for index, ingredient in enumerate(recipe.recipe_ingredient)
            if not ingredient.food and self._source_text(ingredient)
        ]

    def should_run(self, ctx: WorkflowContext) -> bool:
        return bool(ctx.repos.scoped_group_id and self._pending(ctx))

    async def run(self, ctx: WorkflowContext) -> None:
        recipe = ctx.draft_recipe
        group_id = ctx.repos.scoped_group_id
        pending = self._pending(ctx)
        if not (recipe and group_id and pending):
            return

        lines = [self._source_text(recipe.recipe_ingredient[index]) for index in pending]
        parser = OpenAIParser(group_id, ctx.repos.session, ctx.translator)
        parsed = await parser.parse(lines)
        if len(parsed) != len(lines):
            raise ValueError("Ingredient parser returned an unexpected number of ingredients")

        # Build every replacement before changing the recipe, so a failure part-way through
        # leaves the raw lines in place.
        foods: dict[str, IngredientFoodOut] = {}
        units: dict[str, IngredientUnitOut] = {}
        replacements: dict[int, RecipeIngredient] = {}
        for index, line, result in zip(pending, lines, parsed, strict=True):
            original = recipe.recipe_ingredient[index]
            ingredient = result.ingredient

            if ingredient.food and not ingredient.food.id:
                key = " ".join(ingredient.food.name.split()).casefold()
                if key not in foods:
                    foods[key] = ctx.repos.ingredient_foods.create(
                        IngredientFoodSave(name=" ".join(ingredient.food.name.split()), group_id=group_id)
                    )
                ingredient.food = foods[key]

            if ingredient.unit and not ingredient.unit.id:
                key = " ".join(ingredient.unit.name.split()).casefold()
                if key not in units:
                    units[key] = ctx.repos.ingredient_units.create(
                        IngredientUnitSave(name=" ".join(ingredient.unit.name.split()), group_id=group_id)
                    )
                ingredient.unit = units[key]

            ingredient.title = original.title
            ingredient.reference_id = original.reference_id
            ingredient.original_text = line
            replacements[index] = ingredient

        recipe.recipe_ingredient = [
            replacements.get(index, ingredient) for index, ingredient in enumerate(recipe.recipe_ingredient)
        ]
