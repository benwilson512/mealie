import json

from rapidfuzz import fuzz

from mealie.core.root_logger import get_logger
from mealie.schema.openai.recipe_ingredient import OpenAIIngredient, OpenAIIngredients
from mealie.schema.recipe.recipe_ingredient import (
    IngredientConfidence,
    IngredientFoodCreate,
    IngredientUnitCreate,
    ParsedIngredient,
    RecipeIngredient,
    RecipeIngredientSubstitution,
)
from mealie.services.openai import OpenAIDataInjection, OpenAIService

from .._base import ABCIngredientParser
from ..parser_utils import extract_quantity_from_string

# Above this many food names and aliases, the list is left out of the prompt
# (food matching then works as it did before) rather than growing the prompt
# without limit.
MAX_FOODS_IN_PROMPT = 5000


class OpenAIParser(ABCIngredientParser):
    @property
    def fuzzy_food_match(self) -> bool:
        """
        The model sees the foods list and answers with a listed name when the line means that food,
        or the food as written when it means another. A fuzzy match after that can only overrule its
        answer ("tamari" became "tamarind"), so only an exact name, plural name or alias match links,
        and anything else becomes a new food.
        """

        return False

    @property
    def fuzzy_unit_match(self) -> bool:
        """
        The same for units: the model sees the units list, and a unit it names that isn't listed
        ("pod", "squirt") is a unit of its own. A fuzzy match would read "8 cardamom pods" as
        8 pounds and "a squirt of oil" as a quart, so only an exact name, plural name,
        abbreviation or alias match links (or the singular of one, as "cups" finds "cup"),
        and anything else becomes a new unit.
        """

        return False

    def _calculate_qty_conf(self, original_text: str, parsed_qty: float | None) -> float:
        """Compares the extracted quantity to a brute-force parsed quantity."""

        expected_qty, _ = extract_quantity_from_string(original_text)
        parsed_qty = parsed_qty or 0
        if parsed_qty == expected_qty:
            return 1
        else:
            return 0

    def _calculate_note_conf(self, original_text: str, note: str | None) -> float:
        """
        Calculate confidence based on how many words in the note are found in the original text.
        Uses alphanumeric filtering and lowercasing to improve matching.
        """

        if not note:
            return 1

        note_words: list[str] = []
        for word in note.strip().lower().split():
            clean_word = "".join(filter(str.isalnum, word))
            if clean_word:
                note_words.append(clean_word)

        if not note_words:
            return 1

        original_words: list[str] = []
        for word in original_text.strip().lower().split():
            clean_word = "".join(filter(str.isalnum, word))
            if clean_word:
                original_words.append(clean_word)

        note_conf_sum = sum(1 for word in note_words if word in original_words)
        return note_conf_sum / len(note_words)

    def _calculate_overall_confidence(self, original_text: str, ing_text: str) -> float:
        """
        Calculate overall confidence based on fuzzy matching between the original text and the ingredient text.
        Uses token sort ratio to account for word order variations.
        """

        ratio = fuzz.token_sort_ratio(original_text, ing_text)
        return ratio / 100.0

    def _calculate_confidence(self, original_text: str, ing: RecipeIngredient) -> IngredientConfidence:
        qty_conf = self._calculate_qty_conf(original_text, ing.quantity)
        note_conf = self._calculate_note_conf(original_text, ing.note)

        # Not all ingredients will have a food and/or unit,
        # so if either is missing we fall back to overall confidence.
        overall_confidence = self._calculate_overall_confidence(original_text, ing.display)
        if ing.food:
            food_conf = 1.0
        else:
            food_conf = overall_confidence

        if ing.unit:
            unit_conf = 1.0
        else:
            unit_conf = overall_confidence

        return IngredientConfidence(
            average=(qty_conf + unit_conf + food_conf + note_conf) / 4,
            quantity=qty_conf,
            unit=unit_conf,
            food=food_conf,
            comment=note_conf,
        )

    def _convert_substitutes(
        self, substitutes: list[str], food: IngredientFoodCreate | None
    ) -> list[RecipeIngredientSubstitution]:
        """
        Resolves each alternative the model extracted to an existing food, keeping the raw text
        as a note when nothing matches.

        Unlike the ingredient's own food, a substitute cannot be invented here: the column holds
        a food id, and an id for a food that does not exist yet is dropped on save. The note
        fallback is what keeps the alternative from being lost either way.

        Only an exact match of a food's name, plural name or alias links: a fuzzy match would turn
        "tamari" into "tamarind", and a link to the wrong food is worse than the note.
        """

        ingredient_food = self.data_matcher.find_food_match(food, fuzzy=self.fuzzy_food_match) if food else None

        substitutions: list[RecipeIngredientSubstitution] = []
        for substitute in substitutes:
            substitute = substitute.strip()
            if not substitute:
                continue

            food_match = self.data_matcher.find_food_match(substitute, fuzzy=False)
            if not food_match:
                substitutions.append(RecipeIngredientSubstitution(note=substitute))
            elif not ingredient_food or food_match.id != ingredient_food.id:
                # an alternative that resolves back to the ingredient's own food says nothing
                substitutions.append(RecipeIngredientSubstitution(substitute_food_id=food_match.id))

        return substitutions

    @staticmethod
    def is_heading(openai_ing: OpenAIIngredient) -> bool:
        """A section heading the model marked as one, and gave nothing an ingredient would have"""

        return bool(
            openai_ing.heading
            and not (openai_ing.food or openai_ing.unit or openai_ing.quantity or openai_ing.substitutes)
        )

    def _convert_ingredient(self, original_text: str, openai_ing: OpenAIIngredient) -> ParsedIngredient:
        if self.is_heading(openai_ing):
            # one line in, one line out: a heading stays the note it always was; only the import
            # workflow turns it into a section title
            openai_ing = OpenAIIngredient(note=original_text)

        food = IngredientFoodCreate(name=openai_ing.food) if openai_ing.food else None
        ingredient = RecipeIngredient(
            original_text=original_text,
            quantity=openai_ing.quantity,
            unit=IngredientUnitCreate(name=openai_ing.unit) if openai_ing.unit else None,
            food=food,
            note=openai_ing.note,
            substitutions=self._convert_substitutes(openai_ing.substitutes, food),
        )

        parsed_ingredient = ParsedIngredient(
            input=original_text,
            confidence=self._calculate_confidence(original_text, ingredient),
            ingredient=ingredient,
        )

        return self.find_ingredient_match(parsed_ingredient)

    def _food_names(self) -> list[str]:
        """Every food's name, plural name and aliases as written (not normalized), for the prompt.

        Each of these resolves back to its food in `find_food_match`, which normalizes before it looks up.
        """
        names: set[str] = set()
        for food in self.data_matcher.foods_by_id.values():
            names.update(n.strip() for n in (food.name, food.plural_name) if n and n.strip())
            names.update(a.name.strip() for a in food.aliases or [] if a.name and a.name.strip())

        return sorted(names, key=str.casefold)

    def _get_prompt(self, service: OpenAIService) -> str:
        data_injections: list[OpenAIDataInjection] = []
        if self.data_matcher.units_by_alias:
            data_injections.append(
                OpenAIDataInjection(
                    description=(
                        "Below is a list of units found in the units database. While parsing, you should "
                        "reference this list when determining which part of the input is the unit. You may "
                        "find a unit in the input that does not exist in this list. This should not prevent "
                        "you from parsing that text as a unit."
                    ),
                    value=sorted(set(self.data_matcher.units_by_alias)),
                )
            )

        food_names = self._food_names()
        if len(food_names) > MAX_FOODS_IN_PROMPT:
            # Matching quietly gets worse without the list, so say so every time it happens.
            get_logger().warning(
                f"Foods list left out of the AI ingredient parser prompt: {len(food_names)} food names and "
                f"aliases exceed MAX_FOODS_IN_PROMPT ({MAX_FOODS_IN_PROMPT}). Foods will match less often."
            )
        elif food_names:
            data_injections.append(
                OpenAIDataInjection(
                    description=(
                        "Below is a list of foods found in the foods database, including plural forms and "
                        "aliases. When the food in the input is in this list, or is a variety, grade or "
                        "preparation of a food in it, use the most specific listed name, exactly as written, "
                        "for the food, and put any remaining descriptive words in the note (e.g., "
                        '"2 tbsp extra-virgin olive oil" with "olive oil" in the list: food "olive oil", '
                        'note "extra-virgin"). If no listed food is the same ingredient, give the food as it '
                        "appears in the input. Never substitute a different ingredient just because it is in "
                        "the list."
                    ),
                    value=food_names,
                )
            )

        return service.get_prompt("recipes.parse-recipe-ingredients", data_injections=data_injections or None)

    async def _parse(self, ingredients: list[str]) -> OpenAIIngredients:
        service = OpenAIService(self.repos)
        prompt = self._get_prompt(service)

        response = await service.get_response(
            prompt, json.dumps(ingredients, separators=(",", ":")), response_schema=OpenAIIngredients
        )

        if not response:
            raise Exception("No response from OpenAI")

        return OpenAIIngredients(ingredients=response.ingredients)

    async def parse_one(self, ingredient_string: str) -> ParsedIngredient:
        items = await self.parse([ingredient_string])
        return items[0]

    async def parse_with_headings(self, ingredients: list[str]) -> list[tuple[ParsedIngredient, bool]]:
        """`parse`, with whether each line is a section heading rather than an ingredient"""

        response = await self._parse(ingredients)
        if len(response.ingredients) != len(ingredients):
            raise ValueError(
                "OpenAI returned an unexpected number of ingredients. "
                f"Expected {len(ingredients)}, got {len(response.ingredients)}"
            )

        return [
            (self._convert_ingredient(original_text, ing), self.is_heading(ing))
            for original_text, ing in zip(ingredients, response.ingredients, strict=True)
        ]

    async def parse(self, ingredients: list[str]) -> list[ParsedIngredient]:
        return [parsed for parsed, _ in await self.parse_with_headings(ingredients)]
