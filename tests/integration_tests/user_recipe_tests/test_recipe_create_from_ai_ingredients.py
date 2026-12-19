"""Recipes built by the AI import routes save with their ingredient lines parsed, as URL imports do."""

import json
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

import mealie.services.scraper.recipe_scraper as recipe_scraper_module
from mealie.lang import get_locale_provider
from mealie.schema.group.ai_providers import AIProviderCreate, AIProviderSettingsUpdate
from mealie.schema.openai.compiled_source import OpenAICompiledSource
from mealie.schema.openai.recipe import (
    OpenAIInstructionEnrichment,
    OpenAIInstructionEnrichments,
    OpenAIRecipe,
    OpenAIRecipeIngredient,
    OpenAIRecipeInstruction,
)
from mealie.schema.openai.recipe_ingredient import OpenAIIngredient, OpenAIIngredients
from mealie.schema.recipe.recipe_ingredient import IngredientFoodSave
from mealie.services.openai import OpenAIService
from mealie.services.recipe.import_workflow import AI_IMPORT_WORKFLOW_STEPS, DEFAULT_WORKFLOW_STEPS
from mealie.services.recipe.import_workflow.steps import ParseIngredientsStep, TranslateRecipeStep
from mealie.services.recipe.recipe_data_service import RecipeDataService
from mealie.services.scraper.scraper_strategies import RecipeScraperOpenAI
from tests.utils import api_routes
from tests.utils.factories import random_string
from tests.utils.fixture_schemas import TestUser
from tests.utils.helpers import parse_sse_events

# the deprecated image route is left out of the schema, so it has no generated route helper
RECIPES_CREATE_IMAGE = "/api/recipes/create/image"

LINES = ["1 cup flour", "2 eggs", "1 tbsp flour, sifted"]

PARSED_LINES = {
    "1 cup flour": OpenAIIngredient(quantity=1, unit="cup", food="flour", note=None),
    "2 eggs": OpenAIIngredient(quantity=2, unit=None, food="egg", note=None),
    "1 tbsp flour, sifted": OpenAIIngredient(quantity=1, unit="tbsp", food="Flour", note="sifted"),
}


def set_providers(user: TestUser, *, image: bool = True, enrich: bool = False) -> None:
    provider_id = user.repos.group_ai_providers.create(
        AIProviderCreate(name=random_string(), model="gpt-4o", api_key="test-key")
    ).id
    user.repos.group_ai_provider_settings.update(
        user.repos.group_id,
        AIProviderSettingsUpdate(
            default_provider_id=provider_id,
            audio_provider_id=None,
            image_provider_id=provider_id if image else None,
            enrich_non_ai_imports=enrich,
        ),
    )


@pytest.fixture()
def user(unique_user_fn_scoped: TestUser) -> Generator[TestUser]:
    """A user in a fresh group with a default and an image provider, and an existing food "egg"."""

    set_providers(unique_user_fn_scoped)
    unique_user_fn_scoped.repos.ingredient_foods.create(
        IngredientFoodSave(name="egg", plural_name="eggs", group_id=unique_user_fn_scoped.group_id)
    )
    yield unique_user_fn_scoped


@pytest.fixture(autouse=True)
def no_image_downloads(monkeypatch: pytest.MonkeyPatch):
    async def mock_scrape_image(*_, **__) -> str:
        return "TEST_IMAGE"

    monkeypatch.setattr(RecipeDataService, "scrape_image", mock_scrape_image)


def openai_recipe(lines: list[str] = LINES) -> OpenAIRecipe:
    return OpenAIRecipe(
        name=random_string(),
        ingredients=[
            OpenAIRecipeIngredient(title="For the batter" if index == 0 else None, text=line)
            for index, line in enumerate(lines)
        ],
        instructions=[OpenAIRecipeInstruction(text="Mix the flour and eggs.")],
    )


def mock_ai(
    monkeypatch: pytest.MonkeyPatch,
    recipe: OpenAIRecipe | None,
    ingredients: dict[str, OpenAIIngredient] | None = PARSED_LINES,
    fail_parse: bool = False,
) -> list[str]:
    """Installs a stand-in provider, returning the list of schemas it was asked for, in order."""

    requested_schemas: list[str] = []

    async def mock_get_response(self, prompt, message, *args, response_schema=None, **kwargs):
        requested_schemas.append(response_schema.__name__)

        if response_schema is OpenAICompiledSource:
            return OpenAICompiledSource(contains_recipe=True, content=random_string(), language=None, image_url=None)
        if response_schema is OpenAIRecipe:
            return recipe
        if response_schema is OpenAIInstructionEnrichments:
            return OpenAIInstructionEnrichments(instructions=[OpenAIInstructionEnrichment(step=1, ingredients=[1])])
        if response_schema is OpenAIIngredients:
            if fail_parse:
                raise RuntimeError("provider unavailable")
            if ingredients is not None:
                return OpenAIIngredients(ingredients=[ingredients[line] for line in json.loads(message)])

        return None

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)
    return requested_schemas


def get_recipe(api_client: TestClient, user: TestUser, slug: str) -> dict:
    return api_client.get(api_routes.recipes_slug(slug), headers=user.token).json()


def assert_parsed(recipe: dict, user: TestUser) -> None:
    ingredients = recipe["recipeIngredient"]
    assert [i["originalText"] for i in ingredients] == LINES
    assert [i["quantity"] for i in ingredients] == [1, 2, 1]
    assert ingredients[2]["note"] == "sifted"
    # the section title survives the parse
    assert [i["title"] for i in ingredients] == ["For the batter", None, None]

    # an existing food is matched, and a missing one is created once and shared by both lines
    egg = next(f for f in user.repos.ingredient_foods.get_all() if f.name == "egg")
    assert ingredients[1]["food"]["id"] == str(egg.id)
    assert ingredients[0]["food"]["id"] and ingredients[0]["food"]["id"] == ingredients[2]["food"]["id"]
    flour_foods = [f for f in user.repos.ingredient_foods.get_all() if f.name.casefold() == "flour"]
    assert len(flour_foods) == 1
    assert ingredients[0]["unit"]["id"] and ingredients[0]["unit"]["name"] == "cup"


def test_ai_import_steps_are_the_default_steps_with_parsing():
    """Guards against the default steps changing upstream without the AI import's list following them"""

    without_parsing = [step for step in AI_IMPORT_WORKFLOW_STEPS if not isinstance(step, ParseIngredientsStep)]
    assert [type(step) for step in without_parsing] == [type(step) for step in DEFAULT_WORKFLOW_STEPS]
    assert not any(isinstance(step, ParseIngredientsStep) for step in DEFAULT_WORKFLOW_STEPS)

    # parsing runs once, straight after translation, so foods are named in the recipe's final language
    step_types = [type(step) for step in AI_IMPORT_WORKFLOW_STEPS]
    assert step_types.count(ParseIngredientsStep) == 1
    assert step_types.index(ParseIngredientsStep) == step_types.index(TranslateRecipeStep) + 1


def test_create_from_content_parses_ingredients(
    api_client: TestClient, user: TestUser, monkeypatch: pytest.MonkeyPatch
):
    requested_schemas = mock_ai(monkeypatch, openai_recipe())

    r = api_client.post(api_routes.recipes_create_ai, data={"content": random_string()}, headers=user.token)
    assert r.status_code == 201

    recipe = get_recipe(api_client, user, json.loads(r.text))
    assert_parsed(recipe, user)

    # parsed once, after the build and before the instruction steps are linked to it
    assert requested_schemas.count("OpenAIIngredients") == 1
    assert (
        requested_schemas.index("OpenAIRecipe")
        < requested_schemas.index("OpenAIIngredients")
        < requested_schemas.index("OpenAIInstructionEnrichments")
    )
    # and the step links point at the parsed ingredient
    assert recipe["recipeInstructions"][0]["ingredientReferences"] == [
        {"referenceId": recipe["recipeIngredient"][0]["referenceId"]}
    ]


def test_create_from_photo_stream_parses_ingredients_and_keeps_the_cover(
    api_client: TestClient, user: TestUser, monkeypatch: pytest.MonkeyPatch, test_image_jpg: str
):
    mock_ai(monkeypatch, openai_recipe())

    with open(test_image_jpg, "rb") as f:
        r = api_client.post(
            api_routes.recipes_create_ai_stream,
            data={"createNewOrganizers": "true"},
            files=[("images", ("recipe.jpg", f, "image/jpeg"))],
            headers=user.token,
        )

    assert r.status_code == 200
    events = parse_sse_events(r.text)
    assert events[-1]["event"] == "done"

    parsing_message = get_locale_provider("en-US").t("recipe.create-progress.parsing-ingredients")
    assert any(e["event"] == "progress" and e["data"]["message"] == parsing_message for e in events)

    recipe = get_recipe(api_client, user, events[-1]["data"]["slug"])
    assert_parsed(recipe, user)

    # the photo is still the recipe's cover
    assert recipe["image"]
    r = api_client.get(
        api_routes.media_recipes_recipe_id_images_file_name(recipe["id"], "original.webp"), headers=user.token
    )
    assert r.status_code == 200


def test_create_from_deprecated_image_route_parses_ingredients(
    api_client: TestClient, user: TestUser, monkeypatch: pytest.MonkeyPatch, test_image_jpg: str
):
    mock_ai(monkeypatch, openai_recipe())

    with open(test_image_jpg, "rb") as f:
        r = api_client.post(
            RECIPES_CREATE_IMAGE, files=[("images", ("recipe.jpg", f, "image/jpeg"))], headers=user.token
        )

    assert r.status_code == 201
    assert_parsed(get_recipe(api_client, user, json.loads(r.text)), user)


@pytest.mark.parametrize("fail_parse", [True, False], ids=["provider-error", "no-response"])
def test_failed_parse_keeps_the_raw_lines(
    api_client: TestClient, user: TestUser, monkeypatch: pytest.MonkeyPatch, fail_parse: bool
):
    requested_schemas = mock_ai(monkeypatch, openai_recipe(), ingredients=None, fail_parse=fail_parse)
    foods_before = {food.id for food in user.repos.ingredient_foods.get_all()}

    r = api_client.post(api_routes.recipes_create_ai, data={"content": random_string()}, headers=user.token)
    assert r.status_code == 201

    assert "OpenAIIngredients" in requested_schemas
    ingredients = get_recipe(api_client, user, json.loads(r.text))["recipeIngredient"]
    assert [i["note"] for i in ingredients] == LINES
    assert [i["title"] for i in ingredients] == ["For the batter", None, None]
    assert all(i["food"] is None and i["unit"] is None for i in ingredients)
    # nothing was created for the group either
    assert {food.id for food in user.repos.ingredient_foods.get_all()} == foods_before


@pytest.mark.parametrize("enrich", [True, False])
def test_url_import_ai_fallback_is_parsed_once(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch, enrich: bool
):
    """The URL importer's AI strategy keeps the default steps; the scraper parses its recipe once"""

    monkeypatch.setattr(recipe_scraper_module, "DEFAULT_SCRAPER_STRATEGIES", [RecipeScraperOpenAI])
    set_providers(unique_user_fn_scoped, image=False, enrich=enrich)
    requested_schemas = mock_ai(monkeypatch, openai_recipe())

    r = api_client.post(
        api_routes.recipes_create_html_or_json,
        json={"data": f"<html><body><p>{random_string()}</p></body></html>"},
        headers=unique_user_fn_scoped.token,
    )
    assert r.status_code == 201

    assert requested_schemas.count("OpenAIRecipe") == 1
    assert requested_schemas.count("OpenAIIngredients") == 1
    ingredients = get_recipe(api_client, unique_user_fn_scoped, json.loads(r.text))["recipeIngredient"]
    assert [i["originalText"] for i in ingredients] == LINES
    assert all(i["food"] for i in ingredients)
