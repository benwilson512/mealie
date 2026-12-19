"""
Search by meaning (fork): recipes and foods are embedded through an OpenAI-compatible embeddings endpoint
(settings `EMBEDDINGS_*`), vectors are kept in the `search_embeddings` table, and recipe search ranks by them.
Unconfigured, none of this runs.
"""

from mealie.services.scheduler import SchedulerRegistry

from .refresh import register_save_hook, sweep_if_due


def start() -> None:
    """Called once at app start-up: the save hook and the periodic sweep."""
    register_save_hook()
    if sweep_if_due not in SchedulerRegistry._minutely:
        SchedulerRegistry.register_minutely(sweep_if_due)
