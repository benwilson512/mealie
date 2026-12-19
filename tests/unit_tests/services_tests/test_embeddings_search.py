"""Search by meaning (mealie/services/embeddings), with a fake embedder: no network."""

import json
import re
from collections.abc import Generator, Sequence
from uuid import uuid4

import httpx
import numpy as np
import pytest
import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.orm import Session

from mealie.core.config import get_app_settings
from mealie.core.settings.embeddings import EmbeddingsSettings
from mealie.db.models.recipe.search_embedding import SearchEmbedding
from mealie.schema.recipe.recipe import RecipeDraft
from mealie.schema.recipe.recipe import RecipeOut as Recipe
from mealie.schema.recipe.recipe_ingredient import IngredientFoodAlias, IngredientFoodSave
from mealie.schema.recipe.recipe_organizers import TagSave
from mealie.schema.recipe.recipe_step import RecipeStep
from mealie.schema.response.pagination import OrderDirection, PaginationQuery
from mealie.services.backups_v2.alchemy_exporter import AlchemyExporter
from mealie.services.embeddings import refresh
from mealie.services.embeddings.client import (
    EmbeddingsBackoff,
    EmbeddingsUnavailable,
    OpenAIEmbedder,
    get_embedder,
    set_embedder,
)
from mealie.services.embeddings.search import FLOOR, NAME_BONUS, rank
from mealie.services.embeddings.store import decode
from tests.utils.factories import random_string
from tests.utils.fixture_schemas import TestUser

# Each concept is one axis; a text's vector counts its words per concept, plus a constant "anything else" axis
CONCEPTS = {
    "warm": {"stew", "soup", "cozy", "comforting", "hearty", "warming", "simmer"},
    "fresh": {"salad", "cucumber", "fresh", "refreshing", "crisp", "light"},
    "morning": {"granola", "oats", "breakfast", "morning"},
    "bake": {"bake", "oven", "toast", "toasty"},
}


class FakeEmbedder:
    def __init__(self, model: str = "fake-embed") -> None:
        self.model = model
        self.document_prefix = "doc: "
        self.fail = False
        self.queries: list[str] = []
        self.documents: list[str] = []

    @staticmethod
    def vector(text: str) -> np.ndarray:
        words = re.findall(r"[a-z]+", text.lower())
        v = np.array([sum(w in members for w in words) for members in CONCEPTS.values()] + [0.1], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_query(self, text: str) -> np.ndarray:
        if self.fail:
            raise EmbeddingsUnavailable("down")
        self.queries.append(text)
        return self.vector(text)

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        if self.fail:
            raise EmbeddingsUnavailable("down")
        self.documents.extend(texts)
        return [self.vector(t) for t in texts]


@pytest.fixture()
def user(unique_user_fn_scoped: TestUser) -> TestUser:
    """A group of its own for each test, so no other test's recipes show up in a search"""
    return unique_user_fn_scoped


@pytest.fixture()
def save_hook() -> Generator[None]:
    refresh.register_save_hook()
    yield
    refresh.wait_for_background()
    for name, fn in refresh._LISTENERS:
        event.remove(Session, name, fn)


@pytest.fixture()
def fake() -> Generator[FakeEmbedder]:
    embedder = FakeEmbedder()
    set_embedder(embedder)
    yield embedder
    refresh.wait_for_background()
    set_embedder(None)


def create(user: TestUser, name: str, description: str = "", steps: Sequence[str] = (), tags=None) -> Recipe:
    return user.repos.recipes.create(
        RecipeDraft(
            name=name,
            description=description,
            group_id=user.group_id,
            user_id=user.user_id,
            recipe_instructions=[RecipeStep(text=s) for s in steps],
            tags=tags or [],
        )
    )


def search(user: TestUser, text: str, per_page: int = -1, page: int = 1, order_by: str = "name", **filters):
    pagination = PaginationQuery(
        page=page, per_page=per_page, order_by=order_by, order_direction=OrderDirection.asc, pagination_seed="seed"
    )
    return [r.name for r in user.repos.recipes.page_all(pagination, search=text, **filters).items]


def embed_all(session: Session, embedder: FakeEmbedder, recipes: Sequence[Recipe]) -> int:
    return refresh.refresh_recipes(session, embedder, [r.id for r in recipes])  # type: ignore[misc]


def stored(session: Session, recipe_id) -> tuple[str, str] | None:
    row = session.execute(
        sa.select(SearchEmbedding.model, SearchEmbedding.text_hash).where(SearchEmbedding.recipe_id == recipe_id)
    ).first()
    return (row[0], row[1]) if row else None


@pytest.fixture()
def kitchen(user: TestUser) -> list[Recipe]:
    # None of them contains "comforting": keyword search finds nothing for it
    return [
        create(user, "Zesty Lentil Stew", "A hearty stew, warming and cozy", ["Simmer the stew for an hour"]),
        create(user, "Beef Stew", "Hearty, with a crisp side", ["Simmer until tender"]),
        create(user, "Cucumber Salad", "Crisp, light and fresh", ["Slice the cucumber"]),
        create(user, "Granola", "", ["Bake in the oven until toasty"]),
    ]


def test_settings_unset_means_off():
    settings = EmbeddingsSettings()
    assert not settings.EMBEDDINGS_ENABLED
    assert EmbeddingsSettings(EMBEDDINGS_BASE_URL="http://embed:11434/v1", EMBEDDINGS_MODEL="m").EMBEDDINGS_ENABLED
    assert EmbeddingsSettings(EMBEDDINGS_API_KEY="secret").model_dump()["EMBEDDINGS_API_KEY"] == "*****"
    assert not get_app_settings().EMBEDDINGS_ENABLED and get_embedder() is None


def test_unconfigured_search_is_keyword_search(user: TestUser, kitchen: list[Recipe]):
    assert search(user, "comforting") == []
    assert search(user, "lentil") == ["Zesty Lentil Stew"]


def test_unconfigured_saves_embed_nothing(user: TestUser, save_hook):
    recipe = create(user, random_string(), "A hearty stew")
    refresh.wait_for_background()
    assert stored(user.repos.session, recipe.id) is None


def test_vibe_query_ranks_by_meaning(user: TestUser, kitchen: list[Recipe], fake: FakeEmbedder):
    assert embed_all(user.repos.session, fake, kitchen) == 4

    # the closest stew first, though it sorts last by name; the salad and granola are too far to match
    assert search(user, "comforting") == ["Zesty Lentil Stew", "Beef Stew"]
    assert fake.queries == ["comforting"]


def test_keyword_hits_are_kept(user: TestUser, kitchen: list[Recipe], fake: FakeEmbedder):
    embed_all(user.repos.session, fake, kitchen)
    # the beef stew is far from "crisp" by meaning, but its description has the word: keyword hits stay
    assert search(user, "crisp") == ["Cucumber Salad", "Beef Stew"]
    # "toasty" is only in the steps, which keyword search doesn't read: found by meaning
    assert search(user, "toasty") == ["Granola"]


def test_exact_name_comes_first():
    a, b, c = uuid4(), uuid4(), uuid4()
    names = {a: "granola", b: "overnight oats", c: "granola bars"}
    # the exact name wins even against a recipe far closer in meaning
    order = rank({a: 0.2, b: 0.9, c: 0.5}, names, keyword_ids=[], tag_ids=[], search="granola")
    assert order[0] == a
    # then the blended score: the name containing the search earns NAME_BONUS
    assert rank({b: 0.5, c: 0.5 - NAME_BONUS / 2}, {b: names[b], c: names[c]}, [], [], "granola") == [c, b]
    # and a name containing the search always matches, however far its meaning (keyword search would find it too)
    assert a in rank({b: 0.9}, names, [], [], "granola")


def test_rank_thresholds():
    a, b, c, d = uuid4(), uuid4(), uuid4(), uuid4()
    names = {a: "a", b: "b", c: "c", d: "d"}
    # within MARGIN of the best: kept; further: dropped unless keyword search or a tag found it
    assert rank({a: 0.6, b: 0.5, c: 0.3}, names, [], [], "x") == [a, b]
    assert rank({a: 0.6, b: 0.5, c: 0.3}, names, [c], [], "x") == [a, b, c]
    assert rank({a: 0.6, b: 0.5, c: 0.3}, names, [], [d], "x") == [a, b, d]
    # nothing reaches FLOOR: nothing matches by meaning
    assert rank({a: FLOOR - 0.01, b: FLOOR - 0.05}, names, [], [], "x") == []


def test_tag_named_by_the_search_matches(user: TestUser, fake: FakeEmbedder):
    vegetarian = user.repos.tags.create(TagSave(name="Vegetarian", group_id=user.group_id))
    recipes = [create(user, "Cucumber Salad", "Crisp", tags=[vegetarian]), create(user, "Beef Stew")]
    embed_all(user.repos.session, fake, recipes)
    assert search(user, "vegetarian") == ["Cucumber Salad"]


def test_filters_stay_hard(user: TestUser, fake: FakeEmbedder):
    vegetarian = user.repos.tags.create(TagSave(name=random_string(), group_id=user.group_id))
    recipes = [
        create(user, "Lentil Stew", "Hearty and cozy", tags=[vegetarian]),
        create(user, "Beef Stew", "Hearty and cozy"),
        create(user, "Cucumber Salad", "Crisp", tags=[vegetarian]),
    ]
    embed_all(user.repos.session, fake, recipes)

    assert search(user, "comforting") == ["Beef Stew", "Lentil Stew"]
    assert search(user, "comforting", tags=[vegetarian.id]) == ["Lentil Stew"]


def test_pagination_and_order_options(user: TestUser, fake: FakeEmbedder):
    recipes = [create(user, f"Stew {i}", "cozy " * i) for i in range(1, 6)]
    embed_all(user.repos.session, fake, recipes)

    everything = search(user, "comforting")
    assert len(everything) == 5
    pages = [search(user, "comforting", per_page=2, page=p) for p in (1, 2, 3)]
    assert sum(pages, []) == everything

    for order_by in ("created_at", "random", "name"):
        assert sorted(search(user, "comforting", order_by=order_by)) == sorted(everything)


def test_failure_falls_back_to_keyword_search(user: TestUser, kitchen: list[Recipe], fake: FakeEmbedder):
    embed_all(user.repos.session, fake, kitchen)
    fake.fail = True
    assert search(user, "comforting") == []
    assert search(user, "lentil") == ["Zesty Lentil Stew"]


def test_nothing_embedded_yet_is_keyword_search(user: TestUser, kitchen: list[Recipe], fake: FakeEmbedder):
    assert search(user, "comforting") == []


def test_staleness(user: TestUser, fake: FakeEmbedder):
    session = user.repos.session
    recipe = create(user, random_string(), "Hearty")
    assert refresh.refresh_recipes(session, fake, [recipe.id]) == 1
    first = stored(session, recipe.id)

    fake.documents.clear()
    assert refresh.refresh_recipes(session, fake, [recipe.id]) == 0
    assert fake.documents == []  # fresh: the service isn't called

    user.repos.recipes.patch(recipe.slug, {"description": "Crisp and fresh"})
    assert refresh.refresh_recipes(session, fake, [recipe.id]) == 1
    assert stored(session, recipe.id) != first

    other_model = FakeEmbedder(model="another-model")
    assert refresh.refresh_recipes(session, other_model, [recipe.id]) == 1
    assert stored(session, recipe.id)[0] == "another-model"  # type: ignore[index]


def test_saving_re_embeds_in_the_background(user: TestUser, fake: FakeEmbedder, save_hook):
    recipe = create(user, random_string(), "Hearty")
    refresh.wait_for_background()
    first = stored(user.repos.session, recipe.id)
    assert first is not None

    user.repos.recipes.patch(recipe.slug, {"description": "Crisp, refreshing cucumber"})
    refresh.wait_for_background()
    assert stored(user.repos.session, recipe.id) != first
    assert search(user, "fresh")[0] == recipe.name


def test_save_never_fails_when_the_service_is_down(user: TestUser, fake: FakeEmbedder, save_hook):
    fake.fail = True
    recipe = create(user, random_string(), "Hearty")
    refresh.wait_for_background()
    assert user.repos.recipes.get_one(recipe.slug) is not None
    assert stored(user.repos.session, recipe.id) is None


def test_foods_embed_each_name(user: TestUser, fake: FakeEmbedder):
    session = user.repos.session
    food = user.repos.ingredient_foods.create(
        IngredientFoodSave(
            name=random_string(),
            plural_name=random_string(),
            aliases=[IngredientFoodAlias(name=random_string())],
            group_id=user.group_id,
        )
    )
    assert refresh.refresh_foods(session, fake, [food.id]) == 1
    dimensions, vectors = session.execute(
        sa.select(SearchEmbedding.dimensions, SearchEmbedding.vectors).where(SearchEmbedding.food_id == food.id)
    ).one()
    assert decode(vectors, dimensions).shape == (3, len(CONCEPTS) + 1)
    assert refresh.refresh_foods(session, fake, [food.id]) == 0


def test_sweep_removes_rows_of_deleted_recipes(user: TestUser, fake: FakeEmbedder):
    session = user.repos.session
    recipe = create(user, random_string(), "Hearty")
    refresh.refresh_recipes(session, fake, [recipe.id])
    user.repos.recipes.delete(recipe.slug)
    refresh.sweep(session, fake)
    assert stored(session, recipe.id) is None


def test_vectors_survive_a_json_backup(user: TestUser, fake: FakeEmbedder):
    recipe = create(user, random_string(), "Hearty")
    refresh.refresh_recipes(user.repos.session, fake, [recipe.id])
    exporter = AlchemyExporter(get_app_settings().DB_URL)
    try:
        data = json.loads(json.dumps(exporter.dump()))
    finally:
        exporter.engine.dispose()
    row = next(r for r in data["search_embeddings"] if (r["recipe_id"] or "").replace("-", "") == recipe.id.hex)
    vector = decode(row["vectors"], row["dimensions"])[0]
    assert np.allclose(vector, FakeEmbedder.vector(fake.documents[-1]))


def test_openai_embedder_request_cache_and_backoff():
    requests: list[dict] = []
    status = {"code": 200}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if status["code"] != 200:
            return httpx.Response(status["code"], json={"error": "down"})
        data = [
            {"object": "embedding", "index": i, "embedding": [3.0, 4.0]} for i, _ in enumerate(requests[-1]["input"])
        ]
        return httpx.Response(
            200, json={"object": "list", "model": "m", "data": data, "usage": {"prompt_tokens": 1, "total_tokens": 1}}
        )

    embedder = OpenAIEmbedder(
        "http://embeddings.test/v1", "embeddinggemma", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert np.allclose(embedder.embed_query("cozy"), [0.6, 0.8])  # normalized
    assert requests == [
        {"model": "embeddinggemma", "input": ["task: search result | query: cozy"], "encoding_format": "float"}
    ]
    embedder.embed_query("cozy")
    assert len(requests) == 1  # cached

    assert len(embedder.embed_documents(["title: none | text: a"] * 40)) == 40
    assert [len(r["input"]) for r in requests[1:]] == [32, 8]  # batched

    status["code"] = 503
    with pytest.raises(EmbeddingsUnavailable):
        embedder.embed_query("hearty")
    count = len(requests)
    with pytest.raises(EmbeddingsBackoff):
        embedder.embed_query("light")
    assert len(requests) == count  # backing off: not even tried
