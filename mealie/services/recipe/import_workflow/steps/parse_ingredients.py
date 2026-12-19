from uuid import UUID

from mealie.core.root_logger import get_logger
from mealie.schema.recipe.recipe import RecipeDraft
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
from .ingredient_wording import missing_words


class ParseIngredientsStep(WorkflowStep):
    """
    Splits the draft recipe's ingredient lines into quantity, unit, food and note with the AI
    ingredient parser, so an import saves structured ingredients without a trip through the
    parse dialog.

    Foods and units the parser can't match to the group's lists are created, the same as choosing
    "create missing food/unit" in the dialog. Each line keeps its section title, the reference id
    instruction steps link to, and its raw text in `original_text`. Lines that already have a food
    are left alone. The step is optional: if the provider fails, the recipe keeps its raw lines.

    Unlike the dialog, which maps lines one to one, the step also tidies the list: a line the parser
    calls a section heading becomes the title of the line after it, a line with no letters or digits
    (a lone bullet) is removed, and any word of a line that the parsed ingredient wouldn't show is
    added to its note, so the page never shows less than the source wrote.
    """

    name = "parse-ingredients"
    progress_key = "recipe.create-progress.parsing-ingredients"
    required = False

    @staticmethod
    def _source_text(ingredient: RecipeIngredient) -> str:
        return " ".join((ingredient.original_text or ingredient.display or "").split())

    @staticmethod
    def _is_blank(text: str) -> bool:
        """No letters or digits at all, e.g. a lone "•" or "-" """

        return not any(c.isalnum() for c in text)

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

        blank = {index for index in pending if self._is_blank(self._source_text(recipe.recipe_ingredient[index]))}
        to_parse = [index for index in pending if index not in blank]

        replacements: dict[int, RecipeIngredient] = {}
        headings: dict[int, str] = {}
        if to_parse:
            replacements, headings = await self._parse(ctx, recipe, group_id, to_parse)

        ingredients = [replacements.get(index, ingredient) for index, ingredient in enumerate(recipe.recipe_ingredient)]
        removed = self._lines_to_remove(ingredients, blank, headings)
        recipe.recipe_ingredient = [ingredient for index, ingredient in enumerate(ingredients) if index not in removed]
        self._drop_references(recipe, {ingredients[index].reference_id for index in removed})

    async def _parse(
        self, ctx: WorkflowContext, recipe: RecipeDraft, group_id: UUID, pending: list[int]
    ) -> tuple[dict[int, RecipeIngredient], dict[int, str]]:
        """The parsed replacement for each pending line, and the text of the lines that are headings"""

        lines = [self._source_text(recipe.recipe_ingredient[index]) for index in pending]
        parser = OpenAIParser(group_id, ctx.repos.session, ctx.translator)
        parsed = await parser.parse_with_headings(lines)
        if len(parsed) != len(lines):
            raise ValueError("Ingredient parser returned an unexpected number of ingredients")

        # Build every replacement before changing the recipe, so a failure part-way through
        # leaves the raw lines in place.
        foods: dict[str, IngredientFoodOut] = {}
        units: dict[str, IngredientUnitOut] = {}
        replacements: dict[int, RecipeIngredient] = {}
        headings: dict[int, str] = {}
        for index, line, (result, is_heading) in zip(pending, lines, parsed, strict=True):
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
            if is_heading:
                headings[index] = line
            else:
                self._keep_every_word(ingredient, line, parser)
            replacements[index] = ingredient

        return replacements, headings

    @staticmethod
    def _keep_every_word(ingredient: RecipeIngredient, line: str, parser: OpenAIParser) -> None:
        """Adds the words of the line that the parsed ingredient wouldn't show to the end of its note"""

        displayed: list[str | None] = [ingredient.note]
        foods = [ingredient.food]
        for substitution in ingredient.substitutions:
            displayed.append(substitution.note)
            if substitution.substitute_food_id:
                foods.append(parser.data_matcher.foods_by_id.get(substitution.substitute_food_id))
        for food in foods:
            if food:
                displayed += [food.name, food.plural_name, *(alias.name for alias in food.aliases)]
        if unit := ingredient.unit:
            displayed += [unit.name, unit.plural_name, unit.abbreviation, unit.plural_abbreviation]
            displayed += [alias.name for alias in unit.aliases]

        missing = missing_words(line, displayed)
        if not missing:
            return

        added = " ".join(missing)
        ingredient.note = f"{ingredient.note}; {added}" if ingredient.note else added
        get_logger().info(f"Ingredient parse left out {missing} of {line!r}; note is now {ingredient.note!r}")

    @staticmethod
    def _lines_to_remove(ingredients: list[RecipeIngredient], blank: set[int], headings: dict[int, str]) -> set[int]:
        """The blank and heading lines to remove, moving each one's title onto the line after it.

        A blank line passes on its own title, if it has one; a heading line passes on its text,
        unless it has a title of its own. A line whose title has nowhere to go, because there's no
        next line or that line already has a title, is kept: a heading then stays a note.
        """

        removed: set[int] = set()
        for index, ingredient in enumerate(ingredients):
            if index in blank:
                title = ingredient.title
            elif index in headings and not ingredient.title:
                title = headings[index]
            else:
                continue

            following = ingredients[index + 1] if index + 1 < len(ingredients) else None
            if title:
                if following is None or following.title:
                    continue
                following.title = title
            removed.add(index)

        return removed

    @staticmethod
    def _drop_references(recipe: RecipeDraft, reference_ids: set[UUID]) -> None:
        """Removed lines had no food, but an instruction step may still link to one"""

        if not reference_ids:
            return
        for step in recipe.recipe_instructions or []:
            step.ingredient_references = [
                ref for ref in step.ingredient_references if ref.reference_id not in reference_ids
            ]
