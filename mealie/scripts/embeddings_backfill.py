"""
Embeds every recipe and food that has no vector yet or a stale one, now, instead of waiting for the hourly sweep.
Safe to run at any time and to re-run; a run with nothing to do calls nothing.

    python -m mealie.scripts.embeddings_backfill
"""

import sys
import time

import mealie.db.models._all_models  # noqa: F401 (every model, so the ORM's mappers can be configured)
from mealie.core.root_logger import get_logger
from mealie.db.db_setup import session_context
from mealie.services.embeddings.client import EmbeddingsUnavailable, get_embedder
from mealie.services.embeddings.refresh import sweep


def main() -> int:
    logger = get_logger()
    embedder = get_embedder()
    if embedder is None:
        logger.error("EMBEDDINGS_BASE_URL and EMBEDDINGS_MODEL are not set; nothing to do")
        return 1

    started = time.monotonic()
    try:
        with session_context() as session:
            result = sweep(session, embedder)
    except EmbeddingsUnavailable as e:
        logger.error(f"The embeddings service failed; what was embedded before it did is kept: {e}")
        return 1

    logger.info(
        f"{result['recipes']} recipes and {result['foods']} foods embedded with {embedder.model}, "
        f"{result['removed']} stale rows removed, in {time.monotonic() - started:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
