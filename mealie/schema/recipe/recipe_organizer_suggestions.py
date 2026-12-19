from enum import StrEnum

from mealie.schema._mealie import MealieModel
from mealie.schema.recipe.recipe_organizers import OrganizerOut


class SuggestionSource(StrEnum):
    snapshot = "snapshot"
    """The recipe as scraped at import, from its source snapshot"""

    recipe = "recipe"
    """The saved recipe, for recipes without a snapshot"""


class OrganizerSuggestion(MealieModel):
    name: str
    """The name as the AI provider wrote it"""

    existing: OrganizerOut | None = None
    """The organizer it matches, the way an import would match it; empty if it would be new"""


class OrganizerSuggestions(MealieModel):
    source: SuggestionSource
    tags: list[OrganizerSuggestion] = []
    categories: list[OrganizerSuggestion] = []
    tools: list[OrganizerSuggestion] = []
