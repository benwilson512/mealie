import asyncio
import json
from contextlib import asynccontextmanager
from typing import cast
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from pydantic import UUID4

from mealie.db.db_setup import session_context
from mealie.lang.providers import get_locale_provider
from mealie.repos.repository_factory import AllRepositories
from mealie.schema.openai.recipe_ingredient import OpenAIIngredient, OpenAIIngredients
from mealie.schema.recipe.recipe import RecipeDraft
from mealie.schema.recipe.recipe_ingredient import (
    IngredientFoodCreate,
    IngredientFoodOut,
    IngredientFoodSave,
    IngredientUnitCreate,
    IngredientUnitOut,
    ParsedIngredient,
    RecipeIngredient,
)
from mealie.services.openai import OpenAIService
from mealie.services.parser_services import RegisteredParser, get_parser
from mealie.services.seeder.seeder_service import SeederService
from tests.utils.factories import random_int, random_string
from tests.utils.fixture_schemas import TestUser


def test_openai_parser(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[
        list[IngredientFoodOut], list[IngredientUnitOut]
    ],  # required so database is populated
    monkeypatch: pytest.MonkeyPatch,
):
    ingredient_count = random_int(10, 20)

    async def mock_get_response(self, prompt: str, message: str, *args, **kwargs) -> OpenAIIngredients | None:
        inputs = json.loads(message)
        data = OpenAIIngredients(
            ingredients=[
                OpenAIIngredient(
                    quantity=random_int(0, 10),
                    unit=random_string(),
                    food=random_string(),
                    note=random_string(),
                )
                for _ in inputs
            ]
        )
        return data

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)

    def mock_openai_init(self, repos):
        self.repos = repos

    monkeypatch.setattr(OpenAIService, "__init__", mock_openai_init)

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())

        inputs = [random_string() for _ in range(ingredient_count)]
        parsed = asyncio.run(parser.parse(inputs))

        # since OpenAI is mocked, we don't need to validate the data, we just need to make sure parsing works
        # and that it preserves order
        assert len(parsed) == ingredient_count
        for input, output in zip(inputs, parsed, strict=True):
            assert output.input == input


def test_openai_parser_rejects_extra(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[
        list[IngredientFoodOut], list[IngredientUnitOut]
    ],  # required so database is populated
    monkeypatch: pytest.MonkeyPatch,
):
    async def mock_get_response(self, prompt: str, message: str, *args, **kwargs) -> OpenAIIngredients:
        return OpenAIIngredients(
            ingredients=[
                OpenAIIngredient(
                    quantity=1,
                    unit="tablespoon",
                    food="fresh lemon juice",
                    note="",
                ),
                OpenAIIngredient(
                    quantity=2,
                    unit="teaspoon",
                    food="zest",
                    note="",
                ),
            ]
        )

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)

    def mock_openai_init(self, repos):
        self.repos = repos

    monkeypatch.setattr(OpenAIService, "__init__", mock_openai_init)

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())

        with pytest.raises(ValueError, match="Expected 1, got 2"):
            asyncio.run(parser.parse(["1 tablespoon fresh lemon juice, plus 2 teaspoons zest"]))


def test_openai_parser_sanitize_output(
    unique_local_group_id: UUID4,
    unique_user: TestUser,
    parsed_ingredient_data: tuple[
        list[IngredientFoodOut], list[IngredientUnitOut]
    ],  # required so database is populated
    monkeypatch: pytest.MonkeyPatch,
):
    # Create data with null character in JSON to test preprocessing
    data = OpenAIIngredients(
        ingredients=[
            OpenAIIngredient(
                quantity=random_int(0, 10),
                unit="",
                food="there is a null character here: \x00",
                note="",
            )
        ]
    )

    # Create a mock raw response which matches the OpenAI chat response format
    body = json.dumps(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"content": data.model_dump_json(), "role": "assistant"},
                    "finish_reason": "stop",
                }
            ],
        }
    )

    def mock_get_client(self, provider) -> MagicMock:
        client = MagicMock()

        @asynccontextmanager
        async def _raw_response(*args, **kwargs):
            yield MagicMock(text=AsyncMock(return_value=body))

        client.chat.completions.with_streaming_response.parse = MagicMock(side_effect=_raw_response)
        return client

    # Mock the client here since we want to make sure our service executes processing before loading the model
    monkeypatch.setattr(OpenAIService, "get_client", mock_get_client)

    def mock_openai_init(self, repos):
        from unittest.mock import MagicMock

        self.repos = repos
        self.default_provider = MagicMock()
        self.audio_provider = None
        self.image_provider = None

    monkeypatch.setattr(OpenAIService, "__init__", mock_openai_init)

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())

        parsed = asyncio.run(parser.parse([""]))

        assert len(parsed) == 1
        parsed_ing = cast(ParsedIngredient, parsed[0])
        assert parsed_ing.ingredient.food
        assert parsed_ing.ingredient.food.name == "there is a null character here: "

        # Make sure we can create a recipe with this ingredient
        assert isinstance(parsed_ing.ingredient.food, IngredientFoodCreate)
        food = unique_user.repos.ingredient_foods.create(
            parsed_ing.ingredient.food.cast(IngredientFoodSave, group_id=unique_user.group_id)
        )
        parsed_ing.ingredient.food = food
        unique_user.repos.recipes.create(
            RecipeDraft(
                user_id=unique_user.user_id,
                group_id=unique_user.group_id,
                name=random_string(),
                recipe_ingredient=[parsed_ing.ingredient],
            )
        )


def test_openai_parser_substitutes(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[
        list[IngredientFoodOut], list[IngredientUnitOut]
    ],  # required so database is populated
):
    """
    An extracted alternative that resolves to an existing food becomes a food substitution, and
    one that resolves to nothing is kept as a note, so the alternative survives either way.
    """

    unknown = "unobtainium extract"

    with session_context() as session:
        from mealie.services.parser_services.openai.parser import OpenAIParser

        parser = cast(
            OpenAIParser, get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        )

        substitutions = parser._convert_substitutes(
            ["onion", "thisismyalias", "   ", unknown, "potatoes"],
            IngredientFoodCreate(name="potatoes"),
        )

        onion = parser.data_matcher.find_food_match("onion")
        aliased = parser.data_matcher.find_food_match("thisismyalias")
        assert onion and aliased

    # the blank is dropped, and "potatoes" resolves back to the ingredient's own food
    assert [(sub.substitute_food_id, sub.note) for sub in substitutions] == [
        (onion.id, None),
        (aliased.id, None),
        (None, unknown),
    ]


def test_openai_parser_substitutes_match_exactly(
    unique_local_group_id: UUID4,
    unique_db: AllRepositories,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
):
    """
    A substitute links to a food only when it names that food exactly, by name, plural name or
    alias. A near miss stays a note: "tamari" is close enough to "tamarind" to fuzzy match, but
    it is a different ingredient, and a wrong link is worse than none.
    """

    foods, _ = parsed_ingredient_data
    plural = next(food for food in foods if food.name == "PluralFoodTest")
    aliased = next(food for food in foods if food.name == "IHaveAnAlias")
    tamarind = unique_db.ingredient_foods.create(IngredientFoodSave(name="tamarind", group_id=unique_local_group_id))

    with session_context() as session:
        from mealie.services.parser_services.openai.parser import OpenAIParser

        parser = cast(
            OpenAIParser, get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        )

        substitutions = parser._convert_substitutes(
            ["tamari", "Tamarind", "myfoodisplural", "thisismyalias", "onion"],
            IngredientFoodCreate(name="onion"),
        )

    # "onion" resolves back to the ingredient's own food and is dropped
    assert [(sub.substitute_food_id, sub.note) for sub in substitutions] == [
        (None, "tamari"),
        (tamarind.id, None),
        (plural.id, None),
        (aliased.id, None),
    ]


@pytest.mark.parametrize(
    "original_text,quantity,unit,food,note,qty_range,unit_range,food_range,note_range",
    [
        pytest.param(
            "2 cups flour",
            2.0,
            "Cups",
            "flour",
            "",
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            id="perfect_match_all_components",
        ),
        pytest.param(
            "2 cups flour",
            3.0,
            "Cups",
            "flour",
            "",
            (0.0, 0.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            id="quantity_mismatch",
        ),
        pytest.param(
            "2 cups flour",
            2.0,
            None,
            "flour",
            "",
            (1.0, 1.0),
            (0.4, 0.9),
            (1.0, 1.0),
            (1.0, 1.0),
            id="missing_unit_fallback",
        ),
        pytest.param(
            "2 cups flour",
            2.0,
            "Cups",
            None,
            "",
            (1.0, 1.0),
            (1.0, 1.0),
            (0.4, 0.9),
            (1.0, 1.0),
            id="missing_food_fallback",
        ),
        pytest.param(
            "2 cups flour sifted fresh",
            2.0,
            "Cups",
            "flour",
            "sifted fresh",
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (0.8, 1.0),
            id="note_full_match",
        ),
        pytest.param(
            "2 cups flour sifted",
            2.0,
            "Cups",
            "flour",
            "sifted chopped",
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (0.4, 0.6),
            id="note_partial_match",
        ),
        pytest.param(
            "2 cups flour",
            2.0,
            "Cups",
            "flour",
            "chopped minced",
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (0.0, 0.0),
            id="note_no_match",
        ),
        pytest.param(
            "1.5 tsp salt kosher",
            1.0,
            None,
            None,
            "kosher fine",
            (0.0, 0.0),
            (0.3, 0.7),
            (0.3, 0.7),
            (0.4, 0.6),
            id="multiple_issues",
        ),
        pytest.param(
            "",
            1.0,
            "Cups",
            "flour",
            "fresh",
            (0.0, 0.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (0.0, 0.0),
            id="empty_original_text",
        ),
        pytest.param(
            "salt",
            0.0,
            None,
            "salt",
            "",
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            id="zero_quantity_match",
        ),
    ],
)
def test_openai_parser_confidence(
    original_text: str,
    quantity: float | None,
    unit: str | None,
    food: str | None,
    note: str,
    qty_range: tuple[float, float],
    unit_range: tuple[float, float],
    food_range: tuple[float, float],
    note_range: tuple[float, float],
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[
        list[IngredientFoodOut], list[IngredientUnitOut]
    ],  # required so database is populated
):
    """Test the _calculate_confidence method of OpenAIParser with various input scenarios."""

    with session_context() as session:
        from mealie.services.parser_services.openai.parser import OpenAIParser

        parser = cast(
            OpenAIParser, get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        )

        # Create test ingredient
        ingredient = RecipeIngredient(
            original_text=original_text,
            quantity=quantity,
            unit=IngredientUnitCreate(name=unit) if unit else None,
            food=IngredientFoodCreate(name=food) if food else None,
            note=note if note else None,
        )

        # Calculate confidence
        confidence = parser._calculate_confidence(original_text, ingredient)

        # All confidence values should be populated (not None) by the method
        assert confidence.quantity is not None, "Quantity confidence should not be None"
        assert confidence.unit is not None, "Unit confidence should not be None"
        assert confidence.food is not None, "Food confidence should not be None"
        assert confidence.comment is not None, "Comment confidence should not be None"
        assert confidence.average is not None, "Average confidence should not be None"

        # Range-based assertions to handle fuzzy matching variability
        qty_min, qty_max = qty_range
        assert qty_min <= confidence.quantity <= qty_max, (
            f"Quantity confidence out of range: expected {qty_range}, got {confidence.quantity}"
        )

        unit_min, unit_max = unit_range
        assert unit_min <= confidence.unit <= unit_max, (
            f"Unit confidence out of range: expected {unit_range}, got {confidence.unit}"
        )

        food_min, food_max = food_range
        assert food_min <= confidence.food <= food_max, (
            f"Food confidence out of range: expected {food_range}, got {confidence.food}"
        )

        note_min, note_max = note_range
        assert note_min <= confidence.comment <= note_max, (
            f"Note confidence out of range: expected {note_range}, got {confidence.comment}"
        )

        # Check that average is calculated correctly
        expected_avg = (confidence.quantity + confidence.unit + confidence.food + confidence.comment) / 4
        assert abs(confidence.average - expected_avg) < 0.001, (
            f"Average confidence mismatch: expected {expected_avg}, got {confidence.average}"
        )


class _PromptCapture:
    """Stands in for OpenAIService in `_get_prompt`, keeping the data injections it is given"""

    def __init__(self):
        self.data_injections = None

    def get_prompt(self, name: str, data_injections=None) -> str:
        self.data_injections = data_injections
        return name


def _food_injection(capture: _PromptCapture) -> list[str] | None:
    for injection in capture.data_injections or []:
        if "foods database" in injection.description:
            return json.loads(injection.value)
    return None


def test_openai_parser_prompt_includes_foods(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
):
    from mealie.services.parser_services.openai.parser import OpenAIParser

    foods, _ = parsed_ingredient_data
    with session_context() as session:
        parser = cast(
            OpenAIParser, get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        )
        capture = _PromptCapture()
        parser._get_prompt(cast(OpenAIService, capture))

    food_names = _food_injection(capture)
    assert food_names is not None
    # names as written, not normalized, plus plural names and aliases
    for expected in ["green onion", "ñör̃m̈ãl̈ĩz̈ẽm̈ẽ", "PluralFoodTest", "myfoodisplural", "thisismyalias"]:
        assert expected in food_names
    assert {food.name for food in foods} <= set(food_names)
    assert food_names == sorted(food_names, key=str.casefold)
    # the units list is still sent alongside
    assert any("units database" in i.description for i in capture.data_injections)


def test_openai_parser_prompt_omits_foods_over_limit(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
    monkeypatch: pytest.MonkeyPatch,
):
    from mealie.services.parser_services.openai import parser as parser_module

    monkeypatch.setattr(parser_module, "MAX_FOODS_IN_PROMPT", 1)
    warnings: list[str] = []
    monkeypatch.setattr(parser_module, "get_logger", lambda: MagicMock(warning=warnings.append))
    with session_context() as session:
        parser = cast(
            parser_module.OpenAIParser,
            get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider()),
        )
        capture = _PromptCapture()
        parser._get_prompt(cast(OpenAIService, capture))

    assert _food_injection(capture) is None
    assert any("units database" in i.description for i in capture.data_injections)
    assert len(warnings) == 1 and "MAX_FOODS_IN_PROMPT" in warnings[0]


def test_openai_parser_listed_food_name_matches(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
    monkeypatch: pytest.MonkeyPatch,
):
    """A food name the model copies from the injected list resolves to that food"""

    foods, _ = parsed_ingredient_data
    green_onion = next(food for food in foods if food.name == "green onion")
    aliased = next(food for food in foods if food.name == "IHaveAnAlias")

    async def mock_get_response(self, prompt: str, message: str, *args, **kwargs) -> OpenAIIngredients | None:
        return OpenAIIngredients(
            ingredients=[
                OpenAIIngredient(quantity=2, unit=None, food="green onion", note="thinly sliced"),
                OpenAIIngredient(quantity=1, unit=None, food="thisismyalias", note=None),
            ]
        )

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)

    def mock_openai_init(self, repos):
        self.repos = repos

    monkeypatch.setattr(OpenAIService, "__init__", mock_openai_init)

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parsed = asyncio.run(parser.parse(["2 green onions, thinly sliced", "1 thisismyalias"]))

    assert isinstance(parsed[0].ingredient.food, IngredientFoodOut)
    assert parsed[0].ingredient.food.id == green_onion.id
    assert isinstance(parsed[1].ingredient.food, IngredientFoodOut)
    assert parsed[1].ingredient.food.id == aliased.id


def test_openai_parser_food_matches_exactly(
    unique_local_group_id: UUID4,
    unique_db: AllRepositories,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
    monkeypatch: pytest.MonkeyPatch,
):
    """
    The model's food resolves to an existing food only on an exact name, plural name or alias
    match. "tamari" is close enough to "tamarind" to fuzzy match, but the model answered with a
    food that isn't in the list, so it stays a new food rather than being turned into another one.
    """

    foods, _ = parsed_ingredient_data
    plural = next(food for food in foods if food.name == "PluralFoodTest")
    aliased = next(food for food in foods if food.name == "IHaveAnAlias")
    tamarind = unique_db.ingredient_foods.create(IngredientFoodSave(name="tamarind", group_id=unique_local_group_id))

    async def mock_get_response(self, prompt: str, message: str, *args, **kwargs) -> OpenAIIngredients | None:
        return OpenAIIngredients(
            ingredients=[
                OpenAIIngredient(quantity=2, unit=None, food=food, note=None)
                for food in ["tamari", "Tamarind", "myfoodisplural", "thisismyalias"]
            ]
        )

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)

    def mock_openai_init(self, repos):
        self.repos = repos

    monkeypatch.setattr(OpenAIService, "__init__", mock_openai_init)

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parsed = asyncio.run(parser.parse(["2 tbsp tamari", "2 tamarind", "2 myfoodisplural", "2 thisismyalias"]))

    new_food = parsed[0].ingredient.food
    assert new_food is not None and not isinstance(new_food, IngredientFoodOut)
    assert new_food.name == "tamari"
    assert [p.ingredient.food.id for p in parsed[1:] if isinstance(p.ingredient.food, IngredientFoodOut)] == [
        tamarind.id,
        plural.id,
        aliased.id,
    ]


def _mock_openai(monkeypatch: pytest.MonkeyPatch, ingredients: list[OpenAIIngredient]) -> None:
    async def mock_get_response(self, prompt: str, message: str, *args, **kwargs) -> OpenAIIngredients | None:
        return OpenAIIngredients(ingredients=ingredients)

    def mock_openai_init(self, repos):
        self.repos = repos

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)
    monkeypatch.setattr(OpenAIService, "__init__", mock_openai_init)


@pytest.mark.parametrize(
    "unit_name,expected",
    [
        pytest.param("t", "Teaspoon", id="lowercase_t"),
        pytest.param("t.", "Teaspoon", id="lowercase_t_period"),
        pytest.param(" t ", "Teaspoon", id="lowercase_t_padded"),
        pytest.param("T", "Tablespoon", id="uppercase_t"),
        pytest.param("T.", "Tablespoon", id="uppercase_t_period"),
        pytest.param("tsp", "Teaspoon", id="tsp_unchanged"),
        pytest.param("TBSP", "Tablespoon", id="tbsp_unchanged"),
    ],
)
def test_unit_letter_matches_by_case(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
    unit_name: str,
    expected: str,
):
    """
    Recipes that write "t" for teaspoon and "T" for tablespoon: the bare letter resolves by its
    case, even though every other unit lookup ignores case.
    """

    # the fixture's padding "units" are foods; keep the units, and give the spoons their abbreviations
    abbreviations = {"Teaspoon": "tsp", "Tablespoon": "tbsp"}
    units = [
        unit.model_copy(update={"abbreviation": abbreviations.get(unit.name, unit.abbreviation)})
        for unit in parsed_ingredient_data[1]
        if isinstance(unit, IngredientUnitOut)
    ]
    by_name = {unit.name: unit for unit in units}

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parser.data_matcher._units_by_id = {unit.id: unit for unit in units}

        match = parser.data_matcher.find_unit_match(unit_name)

    assert match is not None and match.id == by_name[expected].id


def test_unit_letter_never_fuzzy_matches_the_other_spoon(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
):
    """With no teaspoon unit, "t" matches nothing rather than fuzzy matching "tablespoon"."""

    _, units = parsed_ingredient_data
    tablespoon = next(unit for unit in units if unit.name == "Tablespoon")

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parser.data_matcher._units_by_id = {tablespoon.id: tablespoon}

        assert parser.data_matcher.find_unit_match("t") is None
        assert parser.data_matcher.find_unit_match(IngredientUnitCreate(name="t")) is None
        assert parser.data_matcher.find_unit_match("T") == tablespoon


def test_openai_parser_unit_letters(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
    monkeypatch: pytest.MonkeyPatch,
):
    """
    A "t" or "T" the model returns as the unit links to teaspoon or tablespoon, and any other
    single letter that matches no unit stays in the note instead of becoming a new unit.
    """

    _, units = parsed_ingredient_data
    teaspoon = next(unit for unit in units if unit.name == "Teaspoon")
    tablespoon = next(unit for unit in units if unit.name == "Tablespoon")

    _mock_openai(
        monkeypatch,
        [
            OpenAIIngredient(quantity=2, unit="t", food="salt", note=None),
            OpenAIIngredient(quantity=1, unit="T", food="butter", note="softened"),
            OpenAIIngredient(quantity=3, unit="x", food="flour", note="sifted"),
        ],
    )

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parsed = asyncio.run(parser.parse(["2 t salt", "1 T butter, softened", "3 x flour, sifted"]))

    salt, butter, flour = (p.ingredient for p in parsed)
    assert isinstance(salt.unit, IngredientUnitOut) and salt.unit.id == teaspoon.id
    assert isinstance(butter.unit, IngredientUnitOut) and butter.unit.id == tablespoon.id
    assert butter.note == "softened"
    assert flour.unit is None
    assert flour.note == "x sifted"


def test_openai_parser_unmatched_unit_letter_gets_full_name(
    unique_local_group_id: UUID4,
    parsed_ingredient_data: tuple[list[IngredientFoodOut], list[IngredientUnitOut]],
    monkeypatch: pytest.MonkeyPatch,
):
    """When no teaspoon unit exists, "t" comes back as a new unit named "teaspoon", not "t"."""

    _, units = parsed_ingredient_data
    tablespoon = next(unit for unit in units if unit.name == "Tablespoon")

    _mock_openai(monkeypatch, [OpenAIIngredient(quantity=2, unit="t", food="salt", note=None)])

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parser.data_matcher._units_by_id = {tablespoon.id: tablespoon}
        parsed = asyncio.run(parser.parse(["2 t salt"]))

    unit = parsed[0].ingredient.unit
    assert unit is not None and unit.id is None
    assert unit.name == "teaspoon"


@pytest.fixture()
def seeded_units(unique_db: AllRepositories) -> dict[str, IngredientUnitOut]:
    """The group's units as seeded for en-US, by name"""

    SeederService(unique_db).seed_units("en-US")
    return {unit.name: unit for unit in unique_db.ingredient_units.get_all()}


SEEDED_UNIT_SPELLINGS = [
    ("cups", "cup"),
    ("Cups", "cup"),
    ("cup", "cup"),
    ("c", "cup"),
    ("tablespoons", "tablespoon"),
    ("Tbsp.", "tablespoon"),
    ("tbsps", "tablespoon"),
    ("tsp", "teaspoon"),
    ("tsps", "teaspoon"),
    ("teaspoons", "teaspoon"),
    ("cloves", "clove"),
    ("ounces", "ounce"),
    ("oz.", "ounce"),
    ("lbs", "pound"),
    ("lbs.", "pound"),
    ("pounds", "pound"),
    ("pinches", "pinch"),
    ("dashes", "dash"),
    ("splashes", "splash"),
    ("slices", "slice"),
    ("cans", "can"),
    ("bunches", "bunch"),
    ("quarts", "quart"),
    ("qts", "quart"),
    ("liters", "liter"),
    ("grams", "gram"),
    ("fluid ounces", "fluid ounce"),
    ("fl. oz.", "fluid ounce"),
    ("sprigs", "sprig"),
    ("heads", "head"),
]

NOT_SEEDED_UNITS = ["pod", "pods", "squirt", "squirts", "packet", "packets", "bundle", "bundles", "inch", "stick"]


@pytest.mark.parametrize("unit_name,expected", SEEDED_UNIT_SPELLINGS)
def test_openai_unit_matches_seeded_unit_exactly(
    unique_local_group_id: UUID4, seeded_units: dict[str, IngredientUnitOut], unit_name: str, expected: str
):
    """Every common spelling of a seeded unit finds it without fuzzy matching"""

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        assert parser.fuzzy_unit_match is False
        match = parser.data_matcher.find_unit_match(unit_name, fuzzy=False)

    assert match is not None and match.id == seeded_units[expected].id


@pytest.mark.parametrize("unit_name", NOT_SEEDED_UNITS)
def test_openai_unit_does_not_fuzzy_match_a_seeded_unit(
    unique_local_group_id: UUID4, seeded_units: dict[str, IngredientUnitOut], unit_name: str
):
    """ "pod" scores above the fuzzy cutoff against "pound", "squirt" against "quart"; exactly, they match nothing"""

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        assert parser.data_matcher.find_unit_match(unit_name, fuzzy=False) is None


@pytest.mark.parametrize(
    "unit_name,expected",
    [
        *SEEDED_UNIT_SPELLINGS,
        ("inches", "inch"),
        ("sticks", "stick"),
        ("pods", "pod"),
        ("leaves", "leaf"),
        ("berries", "berry"),
    ],
)
def test_openai_unit_plural_finds_unit_without_a_plural_name(
    unique_local_group_id: UUID4, seeded_units: dict[str, IngredientUnitOut], unit_name: str, expected: str
):
    """
    A unit created from an earlier parse has only a name. A plural or abbreviated plural must still
    find it, rather than create a second unit called "cups".
    """

    units = [unit.model_copy(update={"plural_name": None}) for unit in seeded_units.values()]
    units += [
        IngredientUnitOut(id=uuid4(), group_id=unique_local_group_id, name=name)
        for name in ["inch", "stick", "pod", "leaf", "berry"]
    ]
    by_name = {unit.name: unit for unit in units}

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parser.data_matcher._units_by_id = {unit.id: unit for unit in units}
        match = parser.data_matcher.find_unit_match(unit_name, fuzzy=False)

    assert match is not None and match.id == by_name[expected].id


def test_openai_unit_singular_needs_two_letters(unique_local_group_id: UUID4, seeded_units):
    """ "cs" isn't the plural of the cup's abbreviation "c"; a one-letter singular is never tried"""

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        assert parser.data_matcher.find_unit_match("cs", fuzzy=False) is None
        assert parser.data_matcher.find_unit_match("gs", fuzzy=False) is None


def _parse_with_unit(parser, unit: str, food: str) -> ParsedIngredient:
    return parser.find_ingredient_match(
        ParsedIngredient(
            input=f"8 {food} {unit}",
            ingredient=RecipeIngredient(
                quantity=8, unit=IngredientUnitCreate(name=unit), food=IngredientFoodCreate(name=food)
            ),
        )
    )


def test_openai_parser_unlisted_unit_stays_new(
    unique_local_group_id: UUID4, seeded_units: dict[str, IngredientUnitOut], monkeypatch: pytest.MonkeyPatch
):
    """
    "8 cardamom pods" was saved as 8 pounds and "Squirt of olive oil" as a quart: the model named
    the unit correctly, and the fuzzy match overruled it. Now the unit comes back unmatched under
    the model's name, to be created, and a listed unit in another spelling still links.
    """

    _mock_openai(
        monkeypatch,
        [
            OpenAIIngredient(quantity=8, unit="pod", food="cardamom", note=None),
            OpenAIIngredient(quantity=1, unit="squirt", food="olive oil", note=None),
            OpenAIIngredient(quantity=2, unit="cups", food="sugar", note=None),
            OpenAIIngredient(quantity=3, unit="Tbsp.", food="butter", note=None),
        ],
    )

    with session_context() as session:
        parser = get_parser(RegisteredParser.openai, unique_local_group_id, session, get_locale_provider())
        parsed = asyncio.run(parser.parse(["8 cardamom pods", "Squirt of olive oil", "2 cups sugar", "3 Tbsp. butter"]))

    cardamom, oil, sugar, butter = (p.ingredient for p in parsed)
    for ingredient, name in [(cardamom, "pod"), (oil, "squirt")]:
        assert ingredient.unit is not None and not isinstance(ingredient.unit, IngredientUnitOut)
        assert ingredient.unit.name == name
    assert isinstance(sugar.unit, IngredientUnitOut) and sugar.unit.id == seeded_units["cup"].id
    assert isinstance(butter.unit, IngredientUnitOut) and butter.unit.id == seeded_units["tablespoon"].id


def test_nlp_parser_still_fuzzy_matches_units(unique_local_group_id: UUID4, seeded_units: dict[str, IngredientUnitOut]):
    """The NLP parser passes raw text, so it keeps fuzzy matching: unchanged by the AI parser's exact rule"""

    with session_context() as session:
        parser = get_parser(RegisteredParser.nlp, unique_local_group_id, session, get_locale_provider())
        assert parser.fuzzy_unit_match is True

        pod = _parse_with_unit(parser, "pod", "cardamom").ingredient.unit
        squirt = _parse_with_unit(parser, "squirt", "olive oil").ingredient.unit
        assert parser.data_matcher.find_unit_match("tablespoonz") == seeded_units["tablespoon"]

    assert isinstance(pod, IngredientUnitOut) and pod.id == seeded_units["pound"].id
    assert isinstance(squirt, IngredientUnitOut) and squirt.id == seeded_units["quart"].id
