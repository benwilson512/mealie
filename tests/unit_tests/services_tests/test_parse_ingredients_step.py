import json

import pytest

from mealie.lang import get_locale_provider
from mealie.schema.openai.recipe_ingredient import OpenAIIngredient, OpenAIIngredients
from mealie.schema.recipe.recipe import RecipeDraft
from mealie.schema.recipe.recipe_ingredient import RecipeIngredient
from mealie.schema.recipe.recipe_step import IngredientReferences, RecipeStep
from mealie.services.openai import OpenAIService
from mealie.services.parser_services.openai.parser import OpenAIParser
from mealie.services.recipe.import_workflow import WorkflowContext, WorkflowInput, WorkflowOptions
from mealie.services.recipe.import_workflow.steps import ParseIngredientsStep
from mealie.services.seeder.seeder_service import SeederService
from tests.utils.fixture_schemas import TestUser

translator = get_locale_provider("en-US")


def heading() -> OpenAIIngredient:
    return OpenAIIngredient(heading=True)


@pytest.fixture()
def parsed_lines(monkeypatch: pytest.MonkeyPatch) -> dict[str, OpenAIIngredient]:
    """Lines the stand-in provider knows how to parse; add to it before running the step"""

    lines: dict[str, OpenAIIngredient] = {}

    async def mock_get_response(self, prompt, message, *args, **kwargs) -> OpenAIIngredients:
        return OpenAIIngredients(ingredients=[lines[line] for line in json.loads(message)])

    def mock_init(self, repos):
        self.repos = repos

    monkeypatch.setattr(OpenAIService, "get_response", mock_get_response)
    monkeypatch.setattr(OpenAIService, "__init__", mock_init)
    return lines


def context(user: TestUser, recipe: RecipeDraft) -> WorkflowContext:
    return WorkflowContext(
        input=WorkflowInput(content="recipe"),
        options=WorkflowOptions(),
        repos=user.repos,
        translator=translator,
        ai=OpenAIService.__new__(OpenAIService),
        draft_recipe=recipe,
    )


async def run_step(user: TestUser, recipe: RecipeDraft) -> RecipeDraft:
    ctx = context(user, recipe)
    step = ParseIngredientsStep()
    assert step.should_run(ctx)
    await step.run(ctx)
    assert ctx.draft_recipe
    return ctx.draft_recipe


def lines_of(recipe: RecipeDraft) -> list[tuple[str | None, str | None]]:
    """Each ingredient as (title, original text)"""

    return [(i.title, i.original_text or i.note) for i in recipe.recipe_ingredient]


@pytest.mark.asyncio
async def test_headings_become_the_next_lines_title(unique_user_fn_scoped: TestUser, parsed_lines):
    parsed_lines.update(
        {
            "Lemon Dill Sauce": heading(),
            "1 cup yogurt": OpenAIIngredient(quantity=1, unit="cup", food="yogurt"),
            "For the filling (3 cakes)": heading(),
            "2 cups sugar": OpenAIIngredient(quantity=2, unit="cup", food="sugar"),
            "Garnish": heading(),
        }
    )
    lines = ["Lemon Dill Sauce", "1 cup yogurt", "•", "For the filling (3 cakes)", "▪", "2 cups sugar", "Garnish"]
    recipe = RecipeDraft(name="Test", recipe_ingredient=[RecipeIngredient(note=line) for line in lines])
    ids = [i.reference_id for i in recipe.recipe_ingredient]
    recipe.recipe_instructions = [
        RecipeStep(text="Stir", ingredient_references=[IngredientReferences(reference_id=ref) for ref in ids])
    ]

    recipe = await run_step(unique_user_fn_scoped, recipe)

    assert lines_of(recipe) == [
        ("Lemon Dill Sauce", "1 cup yogurt"),
        ("For the filling (3 cakes)", "2 cups sugar"),
        # a heading with nothing after it stays, as a note
        (None, "Garnish"),
    ]
    garnish = recipe.recipe_ingredient[2]
    assert garnish.note == "Garnish" and garnish.food is None

    # the kept lines keep their ids, and the steps link only to them
    kept = [ids[1], ids[5], ids[6]]
    assert [i.reference_id for i in recipe.recipe_ingredient] == kept
    assert [ref.reference_id for ref in recipe.recipe_instructions[0].ingredient_references] == kept


@pytest.mark.asyncio
async def test_a_heading_before_a_titled_line_stays_a_note(unique_user_fn_scoped: TestUser, parsed_lines):
    parsed_lines.update(
        {"Frosting": heading(), "1 cup butter": OpenAIIngredient(quantity=1, unit="cup", food="butter")}
    )
    recipe = RecipeDraft(
        name="Test",
        recipe_ingredient=[RecipeIngredient(note="Frosting"), RecipeIngredient(title="Icing", note="1 cup butter")],
    )

    recipe = await run_step(unique_user_fn_scoped, recipe)

    assert lines_of(recipe) == [(None, "Frosting"), ("Icing", "1 cup butter")]
    assert recipe.recipe_ingredient[0].note == "Frosting"


@pytest.mark.asyncio
async def test_a_blank_lines_title_moves_on_without_a_parse(unique_user_fn_scoped: TestUser, parsed_lines):
    recipe = RecipeDraft(
        name="Test",
        recipe_ingredient=[RecipeIngredient(title="Sauce", note="•"), RecipeIngredient(note="-")],
    )

    recipe = await run_step(unique_user_fn_scoped, recipe)

    # the title had nowhere to go but the other blank line, which then had nowhere to pass it
    assert lines_of(recipe) == [("Sauce", "-")]
    assert not parsed_lines  # nothing was sent to the provider


@pytest.mark.asyncio
async def test_words_the_parse_left_out_are_added_to_the_note(unique_user_fn_scoped: TestUser, parsed_lines):
    parsed_lines.update(
        {
            "8 cardamom pods": OpenAIIngredient(quantity=8, food="cardamom"),
            "4 packets powdered gelatin": OpenAIIngredient(quantity=4, food="gelatin", note="powdered"),
            "3 Tbsp. hot chili paste (such as sambal oelek)": OpenAIIngredient(
                quantity=3, unit="tablespoon", food="hot chili paste"
            ),
            "2 tbsp cocao powder": OpenAIIngredient(quantity=2, unit="tablespoon", food="cocoa powder"),
            "2 dozen eggs": OpenAIIngredient(quantity=24, food="eggs"),
        }
    )
    recipe = RecipeDraft(name="Test", recipe_ingredient=[RecipeIngredient(note=line) for line in parsed_lines])

    recipe = await run_step(unique_user_fn_scoped, recipe)

    assert [i.note for i in recipe.recipe_ingredient] == [
        "pods",
        "powdered; packets",
        "sambal oelek",
        None,
        None,
    ]
    assert [i.original_text for i in recipe.recipe_ingredient] == list(parsed_lines)


@pytest.mark.asyncio
async def test_an_unlisted_unit_is_created_not_fuzzy_matched(unique_user_fn_scoped: TestUser, parsed_lines):
    """The model's "pod" and "squirt" become units of their own, not a pound and a quart"""

    SeederService(unique_user_fn_scoped.repos).seed_units("en-US")
    seeded = {unit.name: unit.id for unit in unique_user_fn_scoped.repos.ingredient_units.get_all()}
    parsed_lines.update(
        {
            "8 cardamom pods": OpenAIIngredient(quantity=8, unit="pod", food="cardamom"),
            "Squirt of olive oil": OpenAIIngredient(quantity=1, unit="squirt", food="olive oil"),
            "2 cups sugar": OpenAIIngredient(quantity=2, unit="cups", food="sugar"),
        }
    )
    recipe = RecipeDraft(name="Test", recipe_ingredient=[RecipeIngredient(note=line) for line in parsed_lines])

    recipe = await run_step(unique_user_fn_scoped, recipe)

    units = [i.unit for i in recipe.recipe_ingredient]
    assert all(unit and unit.id for unit in units)
    assert [unit.name for unit in units if unit] == ["pod", "squirt", "cup"]
    assert units[0] and units[0].id not in seeded.values()
    assert units[1] and units[1].id not in seeded.values()
    assert units[2] and units[2].id == seeded["cup"]
    # the unit shows every word, so nothing is added to the notes
    assert [i.note for i in recipe.recipe_ingredient] == [None, None, None]


@pytest.mark.asyncio
async def test_substitutes_count_as_shown(unique_user_fn_scoped: TestUser, parsed_lines):
    parsed_lines["1 cup chicken stock (or vegetable broth)"] = OpenAIIngredient(
        quantity=1, unit="cup", food="chicken stock", substitutes=["vegetable broth"]
    )
    recipe = RecipeDraft(name="Test", recipe_ingredient=[RecipeIngredient(note=line) for line in parsed_lines])

    recipe = await run_step(unique_user_fn_scoped, recipe)

    assert recipe.recipe_ingredient[0].note is None


@pytest.mark.asyncio
async def test_the_parse_dialog_keeps_a_heading_as_its_own_line(unique_user_fn_scoped: TestUser, parsed_lines):
    """The dialog maps lines one to one, so a heading stays a line, with its text as the note"""

    parsed_lines.update(
        {"Frosting": heading(), "1 cup butter": OpenAIIngredient(quantity=1, unit="cup", food="butter")}
    )
    parser = OpenAIParser(unique_user_fn_scoped.group_id, unique_user_fn_scoped.repos.session, translator)

    parsed = await parser.parse(["Frosting", "1 cup butter"])

    assert [p.ingredient.note for p in parsed] == ["Frosting", None]
    assert parsed[0].ingredient.food is None and parsed[0].ingredient.unit is None


def test_a_heading_with_ingredient_fields_is_an_ingredient():
    assert OpenAIParser.is_heading(OpenAIIngredient(heading=True))
    assert not OpenAIParser.is_heading(OpenAIIngredient(heading=True, food="salt"))
    assert not OpenAIParser.is_heading(OpenAIIngredient(heading=True, quantity=2))
