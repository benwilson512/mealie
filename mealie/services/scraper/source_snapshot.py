"""
A record of what an imported recipe's source said, kept beside the recipe and never rewritten.

The stored recipe is derived data: ingredient parsing links foods and units, enrichment can
rewrite step text, and organizers are assigned by the AI provider. None of that can be redone
or checked later without the source, and the page itself may change or disappear. So each
import writes the source once, as it stood before any of those steps ran.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import UUID4, BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from mealie import __version__
from mealie.core.root_logger import get_logger
from mealie.schema.recipe.recipe import RecipeDraft, RecipeOut

if TYPE_CHECKING:
    from mealie.services.scraper.scraped_extras import ScrapedExtras

SNAPSHOT_VERSION = 1
SOURCE_DIR_NAME = "source"
SNAPSHOT_FILE_NAME = "snapshot.json"


class SourceSnapshot(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    version: int = SNAPSHOT_VERSION
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    mealie_version: str = __version__

    url: str | None = None
    """The URL the import was asked for"""

    resolved_url: str | None = None
    """Where that URL landed after redirects, when the page was fetched"""

    strategy: str
    """The scraper strategy that produced the recipe"""

    schema_recipe: dict[str, Any] | None = None
    """The page's schema.org Recipe object as the scraper read it, keywords and all"""

    source_text: str | None = None
    """The text an AI strategy built the recipe from: the compiled page, or a video's transcript"""

    scraped_recipe: dict[str, Any]
    """The recipe as scraped and cleaned, before translation, ingredient parsing or enrichment"""

    @classmethod
    def capture(
        cls,
        strategy: str,
        recipe: RecipeDraft,
        url: str | None = None,
        resolved_url: str | None = None,
        schema_recipe: Any = None,
        source_text: str | None = None,
    ) -> SourceSnapshot:
        return cls(
            url=url or None,
            resolved_url=resolved_url,
            strategy=strategy,
            schema_recipe=_plain_json(schema_recipe) if isinstance(schema_recipe, dict) else None,
            source_text=source_text or None,
            # dumped now, because the later steps refine the draft in place
            scraped_recipe=recipe.model_dump(mode="json", by_alias=True, exclude={"id", "slug"}),
        )


def capture_snapshot(
    strategy: str,
    recipe: RecipeDraft,
    extras: ScrapedExtras,
    url: str | None,
    resolved_url: str | None,
) -> SourceSnapshot | None:
    """Records the source as scraped, before any step refines the recipe in place. A failure is
    logged and the import goes ahead without a snapshot."""

    try:
        return SourceSnapshot.capture(
            strategy,
            recipe,
            url=url,
            resolved_url=resolved_url,
            schema_recipe=extras.source_schema,
            source_text=extras.source_text,
        )
    except Exception:
        get_logger().exception("Failed to capture the source snapshot, importing without one")
        return None


def _plain_json(value: dict[str, Any]) -> dict[str, Any]:
    """Structured data comes from arbitrary pages; anything that isn't plain JSON is kept as text."""
    return json.loads(json.dumps(value, default=str))


def snapshot_path(recipe_id: UUID4) -> Path:
    return RecipeOut.directory_from_id(recipe_id) / SOURCE_DIR_NAME / SNAPSHOT_FILE_NAME


def write_snapshot(recipe_id: UUID4, snapshot: SourceSnapshot) -> Path | None:
    """Writes the snapshot unless the recipe already has one. A failure is logged, never raised:
    losing the record of the source is not a reason to fail the import."""

    path = snapshot_path(recipe_id)
    try:
        if path.exists():
            return None

        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(".tmp")
        staged.write_text(
            json.dumps(snapshot.model_dump(mode="json", by_alias=True), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        staged.replace(path)
    except Exception:
        get_logger().exception(f"Failed to write the source snapshot for recipe {recipe_id}")
        return None

    return path


def read_snapshot(recipe_id: UUID4) -> SourceSnapshot | None:
    path = snapshot_path(recipe_id)
    if not path.exists():
        return None

    return SourceSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
