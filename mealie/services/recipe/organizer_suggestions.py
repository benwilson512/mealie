"""
Asks the AI provider which tags, categories and tools a saved recipe should have, the same way an
import does, without changing the recipe or creating anything. Applying the answer, in full or in
part, is left to the caller, so the suggestions can be reviewed first.
"""

from slugify import slugify

from mealie.core.root_logger import get_logger
from mealie.lang.providers import Translator
from mealie.repos.repository_factory import AllRepositories
from mealie.schema.openai.compiled_source import OpenAICompiledSource
from mealie.schema.recipe.recipe import RecipeDraft, RecipeOut
from mealie.schema.recipe.recipe_ingredient import RecipeIngredient
from mealie.schema.recipe.recipe_organizer_suggestions import (
    OrganizerSuggestion,
    OrganizerSuggestions,
    SuggestionSource,
)
from mealie.schema.recipe.recipe_organizers import OrganizerOut
from mealie.services.openai import OpenAINotEnabledException, OpenAIService
from mealie.services.recipe.import_workflow import WorkflowContext, WorkflowInput, WorkflowOptions
from mealie.services.recipe.import_workflow.steps import ResolveOrganizersStep
from mealie.services.recipe.organizer_resolver import OrganizerResolver
from mealie.services.scraper import cleaner
from mealie.services.scraper.source_snapshot import read_snapshot


def _from_snapshot(recipe: RecipeOut) -> tuple[RecipeDraft, str | None] | None:
    """The recipe as scraped, and the text an AI strategy built it from, if it was"""

    try:
        snapshot = read_snapshot(recipe.id)
        if snapshot is None:
            return None

        return RecipeDraft.model_validate(snapshot.scraped_recipe), snapshot.source_text
    except Exception:
        get_logger().exception(f"Unreadable source snapshot for recipe {recipe.id}, using the saved recipe")
        return None


def _draft_from_recipe(recipe: RecipeOut) -> RecipeDraft:
    # the organizer step reads each ingredient's note as its whole line, which is how a scraped
    # recipe holds them; a parsed one keeps only the note there, so rebuild the lines
    lines = [i.original_text or i.display or i.note for i in recipe.recipe_ingredient]
    return RecipeDraft(
        name=recipe.name,
        slug="",
        description=recipe.description,
        recipe_ingredient=[RecipeIngredient(note=line) for line in lines if line],
        recipe_instructions=recipe.recipe_instructions,
    )


async def suggest_organizers(repos: AllRepositories, translator: Translator, recipe: RecipeOut) -> OrganizerSuggestions:
    """Raises `OpenAINotEnabledException` when the group has no AI provider"""

    settings = repos.group_ai_provider_settings.get_one(repos.scoped_group_id) if repos.scoped_group_id else None
    if not (settings and settings.ai_enabled):
        raise OpenAINotEnabledException("No default provider set")

    source, source_text = SuggestionSource.snapshot, None
    if (from_snapshot := _from_snapshot(recipe)) is not None:
        draft, source_text = from_snapshot
    else:
        source, draft = SuggestionSource.recipe, _draft_from_recipe(recipe)

    ctx = WorkflowContext(
        input=WorkflowInput(url=recipe.org_url),
        options=WorkflowOptions(resolve_organizers=True, attach_organizers=False),
        repos=repos,
        translator=translator,
        ai=OpenAIService(repos),
        draft_recipe=draft,
        # an AI-built recipe was tagged from the page it was built from, as the step prefers
        compiled_source=OpenAICompiledSource(contains_recipe=True, content=source_text) if source_text else None,
    )
    await ResolveOrganizersStep().run(ctx)

    suggestions = OrganizerSuggestions(source=source)
    if not ctx.organizer_names:
        return suggestions

    resolver = OrganizerResolver(repos)

    def suggest(names: list[str], match) -> list[OrganizerSuggestion]:
        result: list[OrganizerSuggestion] = []
        seen: set[str] = set()
        for name in (n.strip() for n in names):
            if not name or slugify(name) in seen:
                continue
            seen.add(slugify(name))
            found = match([name], False)
            existing = OrganizerOut.model_validate(found[0], from_attributes=True) if found else None
            result.append(OrganizerSuggestion(name=name, existing=existing))
        return result

    # normalized as an import normalizes them before creating any
    suggestions.tags = suggest(cleaner.clean_tags(ctx.organizer_names.tags), resolver.resolve_tags)
    categories = cleaner.clean_categories(ctx.organizer_names.categories)
    suggestions.categories = suggest(categories, resolver.resolve_categories)
    suggestions.tools = suggest(ctx.organizer_names.tools, resolver.resolve_tools)
    return suggestions
