import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import mealie.services.scraper.recipe_scraper as recipe_scraper_module
from mealie.schema.openai.organizers import OpenAIOrganizers
from mealie.schema.openai.recipe import OpenAIRecipe, OpenAIRecipeIngredient, OpenAIRecipeInstruction
from mealie.schema.recipe.recipe import RecipeDraft
from mealie.services.recipe.recipe_data_service import RecipeDataService
from mealie.services.scraper.scraper_strategies import RecipeScraperOpenAI
from mealie.services.scraper.source_snapshot import SourceSnapshot, read_snapshot, snapshot_path, write_snapshot
from tests.integration_tests.user_recipe_tests.test_recipe_create_enriched import (
    PARSED_LINES,
    import_recipe,
    mock_ai,
    set_enrichment,
)
from tests.utils import api_routes
from tests.utils.factories import random_string
from tests.utils.fixture_schemas import TestUser


@pytest.fixture(autouse=True)
def no_image_downloads(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(RecipeDataService, "scrape_image", lambda *_: "TEST_IMAGE")


def page_recipe(name: str, lines: list[str], keywords: str) -> str:
    return json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "Recipe",
            "name": name,
            "keywords": keywords,
            "recipeIngredient": lines,
            "recipeInstructions": [{"@type": "HowToStep", "text": "Mix the flour and eggs."}],
        }
    )


def test_import_keeps_the_source_as_scraped(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch
):
    """The snapshot holds the page's data and the recipe before ingredient parsing, enrichment or organizers"""

    user = unique_user_fn_scoped
    set_enrichment(user, enabled=True)
    mock_ai(monkeypatch, ingredients=PARSED_LINES, organizers=OpenAIOrganizers(tags=["Baking"], categories=[]))

    lines = ["1 cup flour", "2 eggs"]
    recipe = import_recipe(
        api_client, user, page_recipe(random_string(), lines, "Contentid: 123, Sponsored: False"), include_tags=True
    )

    # the stored recipe is refined...
    assert [i["food"]["name"] for i in recipe["recipeIngredient"]] == ["flour", "egg"]
    assert [t["name"] for t in recipe["tags"]] == ["Baking"]

    # ...and the snapshot is not
    snapshot = read_snapshot(recipe["id"])
    assert snapshot is not None
    assert snapshot.strategy == "RecipeScraperPackage"
    assert snapshot.schema_recipe is not None
    assert snapshot.schema_recipe["keywords"] == "Contentid: 123, Sponsored: False"
    assert snapshot.schema_recipe["recipeIngredient"] == lines
    assert snapshot.source_text is None

    scraped = snapshot.scraped_recipe
    assert [i["note"] for i in scraped["recipeIngredient"]] == lines
    assert all(i["food"] is None for i in scraped["recipeIngredient"])
    assert scraped["recipeInstructions"][0]["ingredientReferences"] == []
    assert scraped["tags"] == []

    # the file is plain JSON in the API's casing, for tools that read it without Mealie
    raw = json.loads(snapshot_path(recipe["id"]).read_text())
    assert raw["version"] == 1
    assert "scrapedRecipe" in raw and "schemaRecipe" in raw


def test_ai_built_recipe_keeps_the_text_it_was_built_from(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch
):
    user = unique_user_fn_scoped
    monkeypatch.setattr(recipe_scraper_module, "DEFAULT_SCRAPER_STRATEGIES", [RecipeScraperOpenAI])
    set_enrichment(user, enabled=True)
    mock_ai(
        monkeypatch,
        openai_recipe=OpenAIRecipe(
            name=random_string(),
            ingredients=[OpenAIRecipeIngredient(text="2 eggs")],
            instructions=[OpenAIRecipeInstruction(text="Whisk.")],
        ),
        ingredients=PARSED_LINES,
    )

    recipe = import_recipe(api_client, user, f"<html><body><p>{random_string()}</p></body></html>")

    snapshot = read_snapshot(recipe["id"])
    assert snapshot is not None
    assert snapshot.strategy == "RecipeScraperOpenAI"
    assert snapshot.schema_recipe is None
    assert snapshot.source_text
    assert [i["note"] for i in snapshot.scraped_recipe["recipeIngredient"]] == ["2 eggs"]


def test_snapshot_follows_the_recipe(api_client: TestClient, unique_user_fn_scoped: TestUser):
    """A duplicate carries its own copy; deleting a recipe deletes its snapshot"""

    user = unique_user_fn_scoped
    set_enrichment(user, enabled=False, with_provider=False)
    recipe = import_recipe(api_client, user, page_recipe(random_string(), ["1 cup flour"], ""))
    assert snapshot_path(recipe["id"]).exists()

    response = api_client.post(api_routes.recipes_slug_duplicate(recipe["slug"]), json={}, headers=user.token)
    assert response.status_code == 201
    duplicate = response.json()
    assert read_snapshot(duplicate["id"]) == read_snapshot(recipe["id"])

    response = api_client.delete(api_routes.recipes_slug(recipe["slug"]), headers=user.token)
    assert response.status_code == 200
    assert not snapshot_path(recipe["id"]).exists()


def test_snapshot_is_never_rewritten():
    recipe_id = uuid4()
    first = SourceSnapshot.capture("First", RecipeDraft(name="one", slug=""))
    second = SourceSnapshot.capture("Second", RecipeDraft(name="two", slug=""))

    try:
        assert write_snapshot(recipe_id, first) is not None
        assert write_snapshot(recipe_id, second) is None

        stored = read_snapshot(recipe_id)
        assert stored is not None and stored.strategy == "First"
    finally:
        RecipeDataService(recipe_id).delete_all_data()


def test_unwritable_snapshot_does_not_raise(monkeypatch: pytest.MonkeyPatch):
    recipe_id = uuid4()

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("pathlib.Path.write_text", fail)
    try:
        assert write_snapshot(recipe_id, SourceSnapshot.capture("Any", RecipeDraft(name="x", slug=""))) is None
    finally:
        monkeypatch.undo()
        RecipeDataService(recipe_id).delete_all_data()


def test_structured_data_that_is_not_plain_json_is_kept_as_text():
    snapshot = SourceSnapshot.capture("Any", RecipeDraft(name="x", slug=""), schema_recipe={"when": uuid4()})
    assert isinstance(snapshot.schema_recipe["when"], str)


def test_failed_capture_still_imports(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch: pytest.MonkeyPatch
):
    user = unique_user_fn_scoped
    set_enrichment(user, enabled=False, with_provider=False)

    def fail(*_args, **_kwargs):
        raise ValueError("unexpected page data")

    monkeypatch.setattr(SourceSnapshot, "capture", fail)
    recipe = import_recipe(api_client, user, page_recipe(random_string(), ["1 cup flour"], ""))

    assert [i["note"] for i in recipe["recipeIngredient"]] == ["1 cup flour"]
    assert not snapshot_path(recipe["id"]).exists()
