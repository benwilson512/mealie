import json

import pytest
from fastapi.testclient import TestClient

from mealie.schema.openai.organizers import OpenAIOrganizers
from mealie.schema.openai.recipe_ingredient import OpenAIIngredient, OpenAIIngredients
from mealie.schema.recipe.recipe_organizers import TagSave
from mealie.services.openai import OpenAIService
from mealie.services.recipe.recipe_data_service import RecipeDataService
from mealie.services.scraper.source_snapshot import snapshot_path
from tests.integration_tests.user_recipe_tests.test_recipe_create_enriched import import_recipe, set_enrichment
from tests.utils.factories import random_string
from tests.utils.fixture_schemas import TestUser

LINES = ["1 cup flour", "2 eggs"]
PARSED = {
    "1 cup flour": OpenAIIngredient(quantity=1, unit="cup", food="flour", note=None),
    "2 eggs": OpenAIIngredient(quantity=2, unit=None, food="egg", note=None),
}


@pytest.fixture(autouse=True)
def no_image_downloads(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(RecipeDataService, "scrape_image", lambda *_: "TEST_IMAGE")


def mock_ai(monkeypatch: pytest.MonkeyPatch, organizers: OpenAIOrganizers | None) -> list[str]:
    """Parses ingredients at import and answers organizer requests, returning the organizer messages"""

    organizer_messages: list[str] = []

    async def mock_get_response(self, prompt, message, *args, response_schema=None, **kwargs):
        if response_schema is OpenAIIngredients:
            return OpenAIIngredients(ingredients=[PARSED[line] for line in json.loads(message)])
        if response_schema is OpenAIOrganizers:
            organizer_messages.append(message)
            return organizers
        return None

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)
    return organizer_messages


def page_recipe(name: str) -> str:
    return json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "Recipe",
            "name": name,
            "recipeIngredient": LINES,
            "recipeInstructions": [{"@type": "HowToStep", "text": "Mix the flour and eggs."}],
        }
    )


def suggest(api_client: TestClient, user: TestUser, slug: str):
    return api_client.post(f"/api/recipes/{slug}/organizers/suggest", headers=user.token)


def test_suggestions_change_nothing(api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch):
    user = unique_user_fn_scoped
    set_enrichment(user, enabled=False)
    existing = user.repos.tags.create(TagSave(name="Baking", group_id=user.group_id))
    messages = mock_ai(monkeypatch, None)
    recipe = import_recipe(api_client, user, page_recipe(random_string()))
    assert recipe["tags"] == []

    messages = mock_ai(
        monkeypatch, OpenAIOrganizers(tags=["baking", "Weeknight", "Baking"], categories=["Bread"], tools=[])
    )
    response = suggest(api_client, user, recipe["slug"])
    assert response.status_code == 200
    body = response.json()

    assert body["source"] == "snapshot"
    # matched the way an import matches, and repeats dropped
    assert [(t["name"], t["existing"] and t["existing"]["id"]) for t in body["tags"]] == [
        ("baking", str(existing.id)),
        ("Weeknight", None),
    ]
    assert [(c["name"], c["existing"]) for c in body["categories"]] == [("Bread", None)]

    # read from the snapshot: the lines as scraped
    assert all(line in messages[0] for line in LINES)

    # nothing created, nothing attached
    assert [t.name for t in user.repos.tags.get_all()] == ["Baking"]
    assert user.repos.categories.get_all() == []
    after = api_client.get(f"/api/recipes/{recipe['slug']}", headers=user.token).json()
    assert after["tags"] == [] and after["recipeCategory"] == []


def test_recipe_without_snapshot_uses_its_saved_lines(
    api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch
):
    user = unique_user_fn_scoped
    set_enrichment(user, enabled=False)
    mock_ai(monkeypatch, None)
    recipe = import_recipe(api_client, user, page_recipe(random_string()))
    snapshot_path(recipe["id"]).unlink()

    # parsed lines keep only the note in `note`; the whole line has to reach the provider
    assert [i["food"]["name"] for i in recipe["recipeIngredient"]] == ["flour", "egg"]

    messages = mock_ai(monkeypatch, OpenAIOrganizers(tags=["Baking"]))
    response = suggest(api_client, user, recipe["slug"])
    assert response.status_code == 200
    assert response.json()["source"] == "recipe"
    assert all(line in messages[0] for line in LINES)


def test_unanswered_request_suggests_nothing(api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch):
    user = unique_user_fn_scoped
    set_enrichment(user, enabled=False)
    mock_ai(monkeypatch, None)
    recipe = import_recipe(api_client, user, page_recipe(random_string()))

    response = suggest(api_client, user, recipe["slug"])
    assert response.status_code == 200
    assert response.json() == {"source": "snapshot", "tags": [], "categories": [], "tools": []}


def test_without_a_provider(api_client: TestClient, unique_user_fn_scoped: TestUser):
    user = unique_user_fn_scoped
    set_enrichment(user, enabled=False, with_provider=False)
    recipe = import_recipe(api_client, user, page_recipe(random_string()))

    assert suggest(api_client, user, recipe["slug"]).status_code == 400


def test_unknown_recipe(api_client: TestClient, unique_user_fn_scoped: TestUser):
    assert suggest(api_client, unique_user_fn_scoped, random_string()).status_code == 404


def test_provider_failure(api_client: TestClient, unique_user_fn_scoped: TestUser, monkeypatch):
    user = unique_user_fn_scoped
    set_enrichment(user, enabled=False)
    mock_ai(monkeypatch, None)
    recipe = import_recipe(api_client, user, page_recipe(random_string()))

    async def failing(*_args, **_kwargs):
        raise Exception("OpenAI Request Failed. APIConnectionError: unreachable")

    monkeypatch.setattr(OpenAIService, "get_response", failing)
    assert suggest(api_client, user, recipe["slug"]).status_code == 502
