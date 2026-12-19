from fastapi import HTTPException, Path

from mealie.core import exceptions
from mealie.routes._base import controller
from mealie.routes._base.permissions import not_found
from mealie.routes._base.routers import MealieCrudRoute, UserAPIRouter
from mealie.schema.recipe.recipe_organizer_suggestions import OrganizerSuggestions
from mealie.schema.response.responses import ErrorResponse
from mealie.services.openai import OpenAINotEnabledException
from mealie.services.recipe.organizer_suggestions import suggest_organizers

from ._base import BaseRecipeController

router = UserAPIRouter(prefix="/recipes", route_class=MealieCrudRoute)


@controller(router)
class RecipeOrganizerSuggestionController(BaseRecipeController):
    @router.post("/{slug}/organizers/suggest", response_model=OrganizerSuggestions)
    async def suggest_organizers(self, slug: str = Path(..., description="A recipe's slug or id")):
        """
        Asks the AI provider for a saved recipe's tags, categories and tools, with the same prompt
        as an import, and returns them without changing anything. Each suggestion names the
        existing organizer it matches, or none if applying it would create a new one.

        Reads the recipe as it was scraped, from its source snapshot, when it has one; otherwise
        the saved recipe.
        """
        try:
            recipe = self.service.get_one(slug)
        except exceptions.NoEntryFound as e:
            raise not_found("No Entry Found") from e

        try:
            return await suggest_organizers(self.repos, self.translator, recipe)
        except OpenAINotEnabledException as e:
            raise HTTPException(
                status_code=400, detail=ErrorResponse.respond(message=self.t("recipe.import-errors.ai-not-enabled"))
            ) from e
        except exceptions.RateLimitError as e:
            raise HTTPException(
                status_code=429, detail=ErrorResponse.respond(message=self.t("exceptions.rate-limit-error"))
            ) from e
        except Exception as e:
            # the provider client wraps every failure in a bare Exception
            self.logger.exception("Failed to suggest organizers")
            raise HTTPException(
                status_code=502, detail=ErrorResponse.respond(message=self.t("recipe.import-errors.ai-request-failed"))
            ) from e
