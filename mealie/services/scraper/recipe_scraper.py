from collections.abc import Awaitable, Callable

from mealie.core.root_logger import get_logger
from mealie.lang.providers import Translator
from mealie.pkgs.safehttp import fetch_via_flaresolverr, resilient_fetch
from mealie.repos.repository_factory import AllRepositories
from mealie.schema.recipe.recipe import RecipeDraft
from mealie.services.openai import OpenAIService
from mealie.services.recipe.import_workflow import (
    ENRICHMENT_WORKFLOW_STEPS,
    PARSE_INGREDIENTS_WORKFLOW_STEPS,
    RecipeImportWorkflow,
    WorkflowContext,
    WorkflowInput,
    WorkflowOptions,
)
from mealie.services.recipe.import_workflow.base import WorkflowStep
from mealie.services.scraper import cleaner
from mealie.services.scraper.scraped_extras import ScrapedExtras
from mealie.services.scraper.source_snapshot import SourceSnapshot

from .scraper_strategies import (
    ABCScraperStrategy,
    RecipeScraperOpenAI,
    RecipeScraperOpenAITranscription,
    RecipeScraperOpenGraph,
    RecipeScraperPackage,
)

DEFAULT_SCRAPER_STRATEGIES: list[type[ABCScraperStrategy]] = [
    RecipeScraperPackage,
    RecipeScraperOpenAITranscription,
    RecipeScraperOpenAI,
    RecipeScraperOpenGraph,
]


class RecipeScraper:
    """
    Scrapes recipes from the web.
    """

    # List of recipe scrapers. Note that order matters
    scrapers: list[type[ABCScraperStrategy]]

    def __init__(
        self, repos: AllRepositories, translator: Translator, scrapers: list[type[ABCScraperStrategy]] | None = None
    ) -> None:
        if scrapers is None:
            scrapers = DEFAULT_SCRAPER_STRATEGIES

        self.scrapers = scrapers
        self.repos = repos
        self.translator = translator
        self.logger = get_logger()

    async def scrape(
        self,
        url: str,
        html: str | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
        include_tags: bool = False,
        include_categories: bool = False,
    ) -> tuple[RecipeDraft, ScrapedExtras] | tuple[None, None]:
        """
        Scrapes a recipe from the web.
        Skips the network request if `html` is provided.
        Optionally reports progress back via `on_progress`.

        `include_tags` and `include_categories` tell strategies whether the caller intends to use
        organizers, so that strategies which have to ask a provider for them can skip the request.
        """

        resolved_url: str | None = None
        can_escalate = False
        if not html:
            if on_progress:
                await on_progress(self.translator.t("recipe.create-progress.fetching-webpage"))

            fetched = await resilient_fetch(url)
            if not fetched or not fetched.text:
                return None, None
            html = fetched.text
            resolved_url = fetched.url
            can_escalate = not fetched.via_flaresolverr

        async def run(
            strategies: list[type[ABCScraperStrategy]], page_html: str, page_url: str | None
        ) -> tuple[RecipeDraft, ScrapedExtras] | tuple[None, None]:
            return await self._scrape_with_strategies(
                strategies,
                url,
                page_html,
                page_url,
                on_progress=on_progress,
                include_tags=include_tags,
                include_categories=include_categories,
            )

        primary = [scraper for scraper in self.scrapers if not scraper.is_fallback]
        fallbacks = [scraper for scraper in self.scrapers if scraper.is_fallback]

        result = await run(primary, html, resolved_url)
        if result[0] is not None:
            return result

        # A page with no recipe is often a JavaScript bot wall served with a 200 status, which the
        # fetch-level challenge detection cannot recognize. FlareSolverr drives a real browser, so
        # retry through it before the fallback strategies accept the bot wall as a recipe.
        if can_escalate:
            solved = await fetch_via_flaresolverr(url)
            if solved is not None and solved.text and solved.text != html:
                html, resolved_url = solved.text, solved.url
                result = await run(primary, html, resolved_url)
                if result[0] is not None:
                    return result

        return await run(fallbacks, html, resolved_url)

    async def _scrape_with_strategies(
        self,
        strategies: list[type[ABCScraperStrategy]],
        url: str,
        html: str,
        resolved_url: str | None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
        include_tags: bool = False,
        include_categories: bool = False,
    ) -> tuple[RecipeDraft, ScrapedExtras] | tuple[None, None]:
        for ScraperClass in strategies:
            scraper = ScraperClass(
                url,
                self.translator,
                self.repos,
                raw_html=html,
                include_tags=include_tags,
                include_categories=include_categories,
                resolved_url=resolved_url,
            )
            if not scraper.can_scrape():
                self.logger.debug(f"Skipping {scraper.__class__.__name__}")
                continue

            try:
                result = await scraper.parse(on_progress=on_progress)
            except Exception:
                self.logger.exception(f"Failed to scrape HTML with {scraper.__class__.__name__}")
                result = None

            if result is None or result[0] is None:
                continue

            recipe_result, extras = result[0], result[1] or ScrapedExtras()
            try:
                recipe = cleaner.clean(recipe_result, self.translator)
            except Exception:
                self.logger.exception(f"Failed to clean recipe data from {scraper.__class__.__name__}")
                continue

            extras.snapshot = self._capture_snapshot(ScraperClass, recipe, extras, url, resolved_url)

            if not ScraperClass.uses_ai and self._should_enrich():
                await self._enrich(
                    recipe,
                    extras,
                    url,
                    resolved_url,
                    on_progress=on_progress,
                    resolve_organizers=include_tags or include_categories,
                )
            elif self._ai_enabled():
                # Not enriched, or built by the AI strategy, whose structured ingredients the
                # cleaner has just flattened back to text: parse the ingredient lines only.
                await self._enrich(
                    recipe,
                    extras,
                    url,
                    resolved_url,
                    on_progress=on_progress,
                    steps=PARSE_INGREDIENTS_WORKFLOW_STEPS,
                )

            return recipe, extras

        return None, None

    def _capture_snapshot(
        self,
        strategy: type[ABCScraperStrategy],
        recipe: RecipeDraft,
        extras: ScrapedExtras,
        url: str,
        resolved_url: str | None,
    ) -> SourceSnapshot | None:
        """Records the source as scraped, before any step refines the recipe in place"""

        try:
            return SourceSnapshot.capture(
                strategy.__name__,
                recipe,
                url=url,
                resolved_url=resolved_url,
                schema_recipe=extras.source_schema,
                source_text=extras.source_text,
            )
        except Exception:
            self.logger.exception("Failed to capture the source snapshot, importing without one")
            return None

    def _should_enrich(self) -> bool:
        group_id = self.repos.scoped_group_id
        settings = self.repos.group_ai_provider_settings.get_one(group_id) if group_id else None
        return bool(settings and settings.enrich_non_ai_imports_enabled)

    def _ai_enabled(self) -> bool:
        group_id = self.repos.scoped_group_id
        settings = self.repos.group_ai_provider_settings.get_one(group_id) if group_id else None
        return bool(settings and settings.ai_enabled)

    async def _enrich(
        self,
        recipe: RecipeDraft,
        extras: ScrapedExtras,
        url: str,
        resolved_url: str | None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
        resolve_organizers: bool = False,
        steps: list[WorkflowStep] | None = None,
    ) -> None:
        """
        Runs the import workflow's enrichment steps (or `steps`) over a scraped recipe.

        The recipe is refined in place. When `resolve_organizers` is set, the provider's tags and
        categories are reported back through `extras` in place of the page's own, so the caller applies
        them the same way as with every other strategy. The page's are dropped even when the provider
        assigns none or the step fails: pages often fill their keywords with tracking and SEO fields
        that would otherwise become tags and categories for the whole group.
        """

        if resolve_organizers:
            extras.set_tags([])
            extras.set_categories([])

        ctx = WorkflowContext(
            input=WorkflowInput(url=url),
            resolved_url=resolved_url,
            options=WorkflowOptions(resolve_organizers=resolve_organizers, attach_organizers=False),
            repos=self.repos,
            translator=self.translator,
            ai=OpenAIService(self.repos),
            on_progress=on_progress,
            draft_recipe=recipe,
        )

        try:
            await RecipeImportWorkflow(ENRICHMENT_WORKFLOW_STEPS if steps is None else steps).run(ctx)
        except Exception:
            # an unenriched recipe is still a successful import
            self.logger.exception("Failed to enrich scraped recipe, keeping it as scraped")
            return

        if not ctx.organizer_names:
            return

        extras.set_tags(cleaner.clean_tags(ctx.organizer_names.tags))
        extras.set_categories(cleaner.clean_categories(ctx.organizer_names.categories))
