from abc import ABC, abstractmethod

from pydantic import UUID4, BaseModel
from sqlalchemy.orm import Session

from mealie.db.models.recipe.ingredient import IngredientFoodModel, IngredientUnitModel
from mealie.lang.providers import Translator
from mealie.repos.all_repositories import get_repositories
from mealie.repos.repository_factory import AllRepositories
from mealie.schema.recipe.recipe_ingredient import (
    IngredientFoodCreate,
    IngredientFoodOut,
    IngredientUnitCreate,
    IngredientUnitOut,
    ParsedIngredient,
)
from mealie.schema.response.pagination import PaginationQuery
from mealie.services.matching import find_match

# Many recipes write "t" for teaspoon and "T" for tablespoon. Unit matching ignores case, so a bare
# letter has to be resolved by its case before the lookup, or both would land on the same unit.
# Each letter maps to the names tried in order: the full name first, then the usual abbreviation.
UNIT_LETTERS: dict[str, tuple[str, ...]] = {
    "t": ("teaspoon", "tsp"),
    "T": ("tablespoon", "tbsp"),
}


def expand_unit_letter(unit_name: str) -> str:
    """Returns the full unit name for a bare "t" or "T" (with or without a period), else the name unchanged."""

    names = UNIT_LETTERS.get(unit_name.strip().removesuffix("."))
    return names[0] if names else unit_name


def unit_singulars(unit_name: str) -> list[str]:
    """
    A normalized unit name and the singulars its last word could have, in order: as written,
    then without "s", without "es", "ies" as "y" and "ves" as "f" ("pinches" gives "pinch").

    A unit created from a parse has no plural name, so "cups" must still find "cup" when only the
    singular is stored. A candidate shorter than two letters is left out: "cs" must not become "c".
    """

    collapsed = " ".join(unit_name.split())
    candidates = [unit_name, collapsed]

    head, _, last = collapsed.rpartition(" ")
    if last.endswith("s") and not last.endswith("ss"):
        prefix = f"{head} " if head else ""
        singulars = [last[:-1]]
        if last.endswith("es"):
            singulars.append(last[:-2])
        if last.endswith("ies"):
            singulars.append(last[:-3] + "y")
        if last.endswith("ves"):
            singulars.append(last[:-3] + "f")
        candidates += [prefix + singular for singular in singulars if len(singular) >= 2]

    return list(dict.fromkeys(candidates))


class DataMatcher:
    def __init__(
        self,
        repos: AllRepositories,
        food_fuzzy_match_threshold: int = 85,
        unit_fuzzy_match_threshold: int = 70,
    ) -> None:
        self.repos = repos

        self._food_fuzzy_match_threshold = food_fuzzy_match_threshold
        self._unit_fuzzy_match_threshold = unit_fuzzy_match_threshold

        self._foods_by_id: dict[UUID4, IngredientFoodOut] | None = None
        self._units_by_id: dict[UUID4, IngredientUnitOut] | None = None

        self._foods_by_alias: dict[str, IngredientFoodOut] | None = None
        self._units_by_alias: dict[str, IngredientUnitOut] | None = None

    @property
    def foods_by_id(self) -> dict[UUID4, IngredientFoodOut]:
        if self._foods_by_id is None:
            foods_repo = self.repos.ingredient_foods
            query = PaginationQuery(page=1, per_page=-1)
            all_foods = foods_repo.page_all(query).items
            self._foods_by_id = {food.id: food for food in all_foods}

        return self._foods_by_id

    @property
    def units_by_id(self) -> dict[UUID4, IngredientUnitOut]:
        if self._units_by_id is None:
            units_repo = self.repos.ingredient_units
            query = PaginationQuery(page=1, per_page=-1)
            all_units = units_repo.page_all(query).items
            self._units_by_id = {unit.id: unit for unit in all_units}

        return self._units_by_id

    @property
    def foods_by_alias(self) -> dict[str, IngredientFoodOut]:
        if self._foods_by_alias is None:
            foods_by_alias: dict[str, IngredientFoodOut] = {}
            for food in self.foods_by_id.values():
                if food.name:
                    foods_by_alias[IngredientFoodModel.normalize(food.name)] = food
                if food.plural_name:
                    foods_by_alias[IngredientFoodModel.normalize(food.plural_name)] = food

                for alias in food.aliases or []:
                    if alias.name:
                        foods_by_alias[IngredientFoodModel.normalize(alias.name)] = food

            self._foods_by_alias = foods_by_alias

        return self._foods_by_alias

    @property
    def units_by_alias(self) -> dict[str, IngredientUnitOut]:
        if self._units_by_alias is None:
            units_by_alias: dict[str, IngredientUnitOut] = {}
            for unit in self.units_by_id.values():
                if unit.name:
                    units_by_alias[IngredientUnitModel.normalize(unit.name)] = unit
                if unit.plural_name:
                    units_by_alias[IngredientUnitModel.normalize(unit.plural_name)] = unit
                if unit.abbreviation:
                    units_by_alias[IngredientUnitModel.normalize(unit.abbreviation)] = unit
                if unit.plural_abbreviation:
                    units_by_alias[IngredientUnitModel.normalize(unit.plural_abbreviation)] = unit

                for alias in unit.aliases or []:
                    if alias.name:
                        units_by_alias[IngredientUnitModel.normalize(alias.name)] = unit

            self._units_by_alias = units_by_alias

        return self._units_by_alias

    @classmethod
    def find_match[T: BaseModel](
        cls, match_value: str, *, store_map: dict[str, T], fuzzy_match_threshold: int = 0
    ) -> T | None:
        return find_match(match_value, store_map=store_map, fuzzy_match_threshold=fuzzy_match_threshold)

    def find_food_match(
        self, food: IngredientFoodOut | IngredientFoodCreate | str, *, fuzzy: bool = True
    ) -> IngredientFoodOut | None:
        if isinstance(food, IngredientFoodOut):
            return food

        food_name = food if isinstance(food, str) else food.name
        match_value = IngredientFoodModel.normalize(food_name)
        if not fuzzy:
            return self.foods_by_alias.get(match_value)

        return self.find_match(
            match_value,
            store_map=self.foods_by_alias,
            fuzzy_match_threshold=self._food_fuzzy_match_threshold,
        )

    def find_unit_match(
        self, unit: IngredientUnitOut | IngredientUnitCreate | str, *, fuzzy: bool = True
    ) -> IngredientUnitOut | None:
        if isinstance(unit, IngredientUnitOut):
            return unit

        unit_name = unit if isinstance(unit, str) else unit.name
        if letter_names := UNIT_LETTERS.get(unit_name.strip().removesuffix(".")):
            # Exact matches only: "teaspoon" is close enough to "tablespoon" to fuzzy match.
            for name in letter_names:
                if letter_match := self.units_by_alias.get(IngredientUnitModel.normalize(name)):
                    return letter_match
            return None

        match_value = IngredientUnitModel.normalize(unit_name)
        if not fuzzy:
            # an exact name, plural name, abbreviation or alias, or the singular of one; never a
            # near spelling: "pod" scores above the cutoff against "pound"
            for candidate in unit_singulars(match_value):
                if unit_match := self.units_by_alias.get(candidate):
                    return unit_match
            return None

        return self.find_match(
            match_value,
            store_map=self.units_by_alias,
            fuzzy_match_threshold=self._unit_fuzzy_match_threshold,
        )


class ABCIngredientParser(ABC):
    """
    Abstract class for ingredient parsers.
    """

    def __init__(self, group_id: UUID4, session: Session, translator: Translator) -> None:
        self.group_id = group_id
        self.session = session
        self.data_matcher = DataMatcher(self.repos, self.food_fuzzy_match_threshold, self.unit_fuzzy_match_threshold)

        self.translator = translator
        self.t = self.translator.t

    @property
    def repos(self) -> AllRepositories:
        return get_repositories(self.session, group_id=self.group_id)

    @property
    def food_fuzzy_match_threshold(self) -> int:
        """Minimum threshold to fuzzy match against a database food search"""

        return 85

    @property
    def unit_fuzzy_match_threshold(self) -> int:
        """Minimum threshold to fuzzy match against a database unit search"""

        return 70

    @property
    def fuzzy_food_match(self) -> bool:
        """Whether a parsed food may resolve to an existing food by fuzzy match, not only exactly"""

        return True

    @property
    def fuzzy_unit_match(self) -> bool:
        """Whether a parsed unit may resolve to an existing unit by fuzzy match, not only exactly"""

        return True

    @abstractmethod
    async def parse_one(self, ingredient_string: str) -> ParsedIngredient: ...

    @abstractmethod
    async def parse(self, ingredients: list[str]) -> list[ParsedIngredient]: ...

    def find_ingredient_match(self, ingredient: ParsedIngredient) -> ParsedIngredient:
        # Matching replaces the food with the database object, so keep the parsed name
        parsed_food_name = ingredient.ingredient.food.name if ingredient.ingredient.food else ""

        if ingredient.ingredient.food and (
            food_match := self.data_matcher.find_food_match(ingredient.ingredient.food, fuzzy=self.fuzzy_food_match)
        ):
            ingredient.ingredient.food = food_match

        if ingredient.ingredient.unit and (
            unit_match := self.data_matcher.find_unit_match(ingredient.ingredient.unit, fuzzy=self.fuzzy_unit_match)
        ):
            ingredient.ingredient.unit = unit_match
        elif ingredient.ingredient.unit:
            # an unmatched "t" or "T" is created under its full name, never as the letter
            ingredient.ingredient.unit.name = expand_unit_letter(ingredient.ingredient.unit.name)

        # Parser might have wrongly split a food into a unit and food.
        food_is_matched = bool(ingredient.ingredient.food and ingredient.ingredient.food.id)
        unit_is_matched = bool(ingredient.ingredient.unit and ingredient.ingredient.unit.id)
        unit_name = ingredient.ingredient.unit.name if ingredient.ingredient.unit else ""

        if not unit_is_matched and parsed_food_name and unit_name:
            whole_food_name = f"{unit_name} {parsed_food_name}"
            if food_is_matched:
                # e.g. "white wine" split into "white" + "wine": only an exact match may replace "wine"
                food_match = self.data_matcher.foods_by_alias.get(IngredientFoodModel.normalize(whole_food_name))
            else:
                food_match = self.data_matcher.find_food_match(whole_food_name, fuzzy=self.fuzzy_food_match)

            if food_match:
                ingredient.ingredient.food = food_match
                ingredient.ingredient.unit = None

        # A single letter that matches no unit is too ambiguous to become one ("c" could be a cup or
        # Celsius), so it stays in the note instead, where nothing will create it as a unit.
        unit = ingredient.ingredient.unit
        if unit and not unit.id and len(unit.name.strip().removesuffix(".")) == 1:
            ingredient.ingredient.note = " ".join(filter(None, [unit.name.strip(), ingredient.ingredient.note]))
            ingredient.ingredient.unit = None

        # Make sure empty foods/units are set to None
        if ingredient.ingredient.food and not ingredient.ingredient.food.name:
            ingredient.ingredient.food = None
        if ingredient.ingredient.unit and not ingredient.ingredient.unit.name:
            ingredient.ingredient.unit = None

        return ingredient
