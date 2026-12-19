import json

import pytest
from fastapi.testclient import TestClient

import mealie.services.scraper.recipe_scraper as recipe_scraper_module
from mealie.schema.group.ai_providers import AIProviderCreate, AIProviderSettingsUpdate
from mealie.schema.openai.compiled_source import OpenAICompiledSource
from mealie.schema.openai.organizers import OpenAIOrganizers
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
from mealie.services.recipe.import_workflow import RecipeImportWorkflow
from mealie.services.recipe.recipe_data_service import RecipeDataService
from mealie.services.scraper.scraper_strategies import RecipeScraperOpenAI
from tests.utils import api_routes
from tests.utils.factories import random_string
from tests.utils.fixture_schemas import TestUser


def set_enrichment(user: TestUser, enabled: bool, with_provider: bool = True) -> None:
    provider_id = None
    if with_provider:
        provider_id = user.repos.group_ai_providers.create(
            AIProviderCreate(name=random_string(), model="gpt-4o", api_key="test-key")
        ).id

    user.repos.group_ai_provider_settings.update(
        user.repos.group_id,
        AIProviderSettingsUpdate(
            default_provider_id=provider_id,
            audio_provider_id=None,
            image_provider_id=None,
            enrich_non_ai_imports=enabled,
        ),
    )


def mock_ai(
    monkeypatch: pytest.MonkeyPatch,
    organizers: OpenAIOrganizers | None = None,
    openai_recipe: OpenAIRecipe | None = None,
    ingredients: dict[str, OpenAIIngredient] | None = None,
) -> list[str]:
    """Installs a stand-in provider, returning the list of schemas it was asked for."""

    requested_schemas: list[str] = []

    async def mock_get_response(self, prompt, message, *args, response_schema=None, **kwargs):
        requested_schemas.append(response_schema.__name__)

        if response_schema is OpenAIInstructionEnrichments:
            return OpenAIInstructionEnrichments(instructions=[OpenAIInstructionEnrichment(step=1, ingredients=[1])])
        if response_schema is OpenAIOrganizers:
            return organizers
        if response_schema is OpenAICompiledSource:
            return OpenAICompiledSource(contains_recipe=True, content=random_string(), language=None, image_url=None)
        if response_schema is OpenAIRecipe:
            return openai_recipe
        if response_schema is OpenAIIngredients and ingredients is not None:
            return OpenAIIngredients(ingredients=[ingredients[line] for line in json.loads(message)])

        return None

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)
    return requested_schemas


def schema_recipe(name: str, keywords: str = "", category: str = "") -> str:
    return json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "Recipe",
            "name": name,
            "keywords": keywords,
            "recipeCategory": category,
            "recipeIngredient": ["1 cup flour", "2 eggs"],
            "recipeInstructions": [{"@type": "HowToStep", "text": "Mix the flour and eggs."}],
        }
    )


def import_recipe(
    api_client: TestClient, user: TestUser, data: str, include_tags: bool = False, include_categories: bool = False
) -> dict:
    response = api_client.post(
        api_routes.recipes_create_html_or_json,
        json={"data": data, "include_tags": include_tags, "include_categories": include_categories},
        headers=user.token,
    )
    assert response.status_code == 201

    slug = json.loads(response.text)
    return api_client.get(api_routes.recipes_slug(slug), headers=user.token).json()


@pytest.fixture(autouse=True)
def no_image_downloads(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(RecipeDataService, "scrape_image", lambda *_: "TEST_IMAGE")


def test_scraped_recipe_is_enriched_when_enabled(
    api_client: TestClient, unique_user: TestUser, monkeypatch: pytest.MonkeyPatch
):
    set_enrichment(unique_user, enabled=True)
    requested_schemas = mock_ai(monkeypatch)

    recipe = import_recipe(api_client, unique_user, schema_recipe(random_string()))

    assert requested_schemas == ["OpenAIIngredients", "OpenAIInstructionEnrichments"]
    first_ingredient = recipe["recipeIngredient"][0]["referenceId"]
    assert recipe["recipeInstructions"][0]["ingredientReferences"] == [{"referenceId": first_ingredient}]


@pytest.mark.parametrize("with_provider", [True, False])
def test_scraped_recipe_is_not_enriched_when_disabled(
    api_client: TestClient, unique_user: TestUser, monkeypatch: pytest.MonkeyPatch, with_provider: bool
):
    # without a default provider the setting has no effect, even if it's switched on
    set_enrichment(unique_user, enabled=not with_provider, with_provider=with_provider)
    requested_schemas = mock_ai(monkeypatch)

    recipe = import_recipe(api_client, unique_user, schema_recipe(random_string()))

    # with a provider, the ingredient lines are still parsed; the stand-in returns nothing, so they stay as text
    assert requested_schemas == (["OpenAIIngredients"] if with_provider else [])
    assert recipe["recipeInstructions"][0]["ingredientReferences"] == []
    assert [i["note"] for i in recipe["recipeIngredient"]] == ["1 cup flour", "2 eggs"]
    assert all(i["food"] is None for i in recipe["recipeIngredient"])


def test_ai_organizers_replace_the_pages_own(
    api_client: TestClient, unique_user: TestUser, monkeypatch: pytest.MonkeyPatch
):
    set_enrichment(unique_user, enabled=True)
    tag_name = random_string()
    requested_schemas = mock_ai(monkeypatch, OpenAIOrganizers(tags=[tag_name]))

    recipe = import_recipe(api_client, unique_user, schema_recipe(random_string(), keywords="page-tag"), True)

    assert "OpenAIOrganizers" in requested_schemas
    assert [tag["name"] for tag in recipe["tags"]] == [tag_name.title()]


# a page whose keywords and categories are filled with tracking fields rather than anything about the recipe
TRACKING_KEYWORDS = "contentId: 1a2b3c, sponsored: false, totalTime: 01:00:00"
TRACKING_CATEGORIES = "pageType: recipe, section: food"


def test_ai_organizers_replace_the_pages_categories(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch
):
    set_enrichment(unique_user_fn_scoped, enabled=True)
    category_name = random_string()
    mock_ai(monkeypatch, OpenAIOrganizers(categories=[category_name]))

    data = schema_recipe(random_string(), keywords=TRACKING_KEYWORDS, category=TRACKING_CATEGORIES)
    recipe = import_recipe(api_client, unique_user_fn_scoped, data, include_tags=True, include_categories=True)

    assert recipe["tags"] == []
    assert [category["name"] for category in recipe["recipeCategory"]] == [category_name.title()]


@pytest.mark.parametrize("organizers", [None, OpenAIOrganizers()], ids=["no-response", "empty-lists"])
def test_pages_organizers_are_dropped_when_ai_assigns_none(
    api_client: TestClient,
    unique_user_fn_scoped: TestUser,
    monkeypatch: pytest.MonkeyPatch,
    organizers: OpenAIOrganizers | None,
):
    set_enrichment(unique_user_fn_scoped, enabled=True)
    requested_schemas = mock_ai(monkeypatch, organizers=organizers)

    data = schema_recipe(random_string(), keywords=TRACKING_KEYWORDS, category=TRACKING_CATEGORIES)
    recipe = import_recipe(api_client, unique_user_fn_scoped, data, include_tags=True, include_categories=True)

    assert "OpenAIOrganizers" in requested_schemas
    assert recipe["tags"] == []
    assert recipe["recipeCategory"] == []
    # nothing from the page was created for the group either
    assert unique_user_fn_scoped.repos.tags.get_all() == []
    assert unique_user_fn_scoped.repos.categories.get_all() == []


def test_pages_organizers_are_dropped_when_enrichment_fails(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch
):
    set_enrichment(unique_user_fn_scoped, enabled=True)
    mock_ai(monkeypatch)

    async def fail(*_, **__):
        raise RuntimeError("enrichment failed")

    monkeypatch.setattr(RecipeImportWorkflow, "run", fail)

    data = schema_recipe(random_string(), keywords=TRACKING_KEYWORDS, category=TRACKING_CATEGORIES)
    recipe = import_recipe(api_client, unique_user_fn_scoped, data, include_tags=True, include_categories=True)

    assert len(recipe["recipeIngredient"]) == 2
    assert recipe["tags"] == []
    assert recipe["recipeCategory"] == []


@pytest.mark.parametrize("with_provider", [True, False])
def test_pages_organizers_are_kept_without_ai_organizers(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch, with_provider: bool
):
    # without enrichment the provider is never asked for organizers, so the page's are all there is
    set_enrichment(unique_user_fn_scoped, enabled=False, with_provider=with_provider)
    requested_schemas = mock_ai(monkeypatch)

    data = schema_recipe(random_string(), keywords="page-tag", category="page-category")
    recipe = import_recipe(api_client, unique_user_fn_scoped, data, include_tags=True, include_categories=True)

    assert "OpenAIOrganizers" not in requested_schemas
    assert [tag["name"] for tag in recipe["tags"]] == ["Page-Tag"]
    assert [category["name"] for category in recipe["recipeCategory"]] == ["Page-Category"]


def test_failed_enrichment_keeps_the_scraped_recipe(
    api_client: TestClient, unique_user: TestUser, monkeypatch: pytest.MonkeyPatch
):
    set_enrichment(unique_user, enabled=True)
    mock_ai(monkeypatch)

    async def fail(*_, **__):
        raise RuntimeError("enrichment failed")

    monkeypatch.setattr(RecipeImportWorkflow, "run", fail)
    name = random_string()

    recipe = import_recipe(api_client, unique_user, schema_recipe(name))

    assert recipe["name"] == name
    assert len(recipe["recipeIngredient"]) == 2


def test_ai_scraped_recipe_is_not_enriched_twice(
    api_client: TestClient, unique_user: TestUser, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(recipe_scraper_module, "DEFAULT_SCRAPER_STRATEGIES", [RecipeScraperOpenAI])
    set_enrichment(unique_user, enabled=True)
    requested_schemas = mock_ai(
        monkeypatch,
        openai_recipe=OpenAIRecipe(
            name=random_string(),
            ingredients=[OpenAIRecipeIngredient(text=random_string())],
            instructions=[OpenAIRecipeInstruction(text=random_string())],
        ),
    )

    import_recipe(api_client, unique_user, f"<html><body><p>{random_string()}</p></body></html>")

    assert requested_schemas.count("OpenAIInstructionEnrichments") == 1


PARSED_LINES = {
    "1 cup flour": OpenAIIngredient(quantity=1, unit="cup", food="flour", note=None),
    "2 eggs": OpenAIIngredient(quantity=2, unit=None, food="egg", note=None),
    "1 tbsp flour, sifted": OpenAIIngredient(quantity=1, unit="tbsp", food="Flour", note="sifted"),
}


def parsed_recipe(name: str, lines: list[str]) -> str:
    return json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "Recipe",
            "name": name,
            "recipeIngredient": lines,
            "recipeInstructions": [{"@type": "HowToStep", "text": "Mix the flour and eggs."}],
        }
    )


@pytest.mark.parametrize("enrich", [True, False])
def test_scraped_ingredients_are_parsed(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch, enrich: bool
):
    set_enrichment(unique_user_fn_scoped, enabled=enrich)
    existing_egg = unique_user_fn_scoped.repos.ingredient_foods.create(
        IngredientFoodSave(name="egg", plural_name="eggs", group_id=unique_user_fn_scoped.group_id)
    )
    requested_schemas = mock_ai(monkeypatch, ingredients=PARSED_LINES)

    lines = ["1 cup flour", "2 eggs", "1 tbsp flour, sifted"]
    recipe = import_recipe(api_client, unique_user_fn_scoped, parsed_recipe(random_string(), lines))

    assert requested_schemas[0] == "OpenAIIngredients"
    ingredients = recipe["recipeIngredient"]
    assert [i["originalText"] for i in ingredients] == lines
    assert [i["quantity"] for i in ingredients] == [1, 2, 1]
    assert ingredients[2]["note"] == "sifted"

    # an existing food is matched, and a missing one is created once and shared by both lines
    assert ingredients[1]["food"]["id"] == str(existing_egg.id)
    assert ingredients[0]["food"]["id"] and ingredients[0]["food"]["id"] == ingredients[2]["food"]["id"]
    flour_foods = [f for f in unique_user_fn_scoped.repos.ingredient_foods.get_all() if f.name.casefold() == "flour"]
    assert len(flour_foods) == 1
    assert ingredients[0]["unit"]["id"] and ingredients[0]["unit"]["name"] == "cup"

    if enrich:
        # step links made by the enrichment still point at the parsed ingredient
        assert recipe["recipeInstructions"][0]["ingredientReferences"] == [
            {"referenceId": ingredients[0]["referenceId"]}
        ]


def test_ai_built_recipe_ingredients_are_parsed(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch
):
    """A page without recipe data falls back to the AI strategy; its lines are parsed after cleaning flattens them"""

    set_enrichment(unique_user_fn_scoped, enabled=True)
    requested_schemas = mock_ai(
        monkeypatch,
        openai_recipe=OpenAIRecipe(
            name=random_string(),
            ingredients=[OpenAIRecipeIngredient(text="2 eggs")],
            instructions=[OpenAIRecipeInstruction(text="Whisk.")],
        ),
        ingredients=PARSED_LINES,
    )

    recipe = import_recipe(api_client, unique_user_fn_scoped, f"<html><body><p>{random_string()}</p></body></html>")

    assert "OpenAIRecipe" in requested_schemas
    assert requested_schemas.count("OpenAIIngredients") == 1
    ingredient = recipe["recipeIngredient"][0]
    assert ingredient["originalText"] == "2 eggs"
    assert ingredient["quantity"] == 2
    assert ingredient["food"]["name"] == "egg"
