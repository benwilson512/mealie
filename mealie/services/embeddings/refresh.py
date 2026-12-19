"""
Keeping the vectors fresh, best effort: a save never waits for the embeddings service or fails because of it.

- On save: a session hook notes the recipes and foods each commit touched, and a background thread re-embeds
  them a moment later.
- The sweep embeds anything missing or stale (changed text, model or prefix) and drops rows whose recipe or food
  is gone. It runs 5 minutes after start-up and then hourly, catching what the save hook can't see (a renamed
  food or tag changes the text of every recipe that uses it) and anything saved while the service was down.
  It is also the backfill: `python -m mealie.scripts.embeddings_backfill`.

Everything that writes vectors runs on one worker thread, so a save and the sweep never race for a row.
"""

import itertools
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.orm import Session

from mealie.core.root_logger import get_logger
from mealie.db.db_setup import session_context
from mealie.db.models.recipe import (
    IngredientFoodAliasModel,
    IngredientFoodModel,
    RecipeIngredientModel,
    RecipeInstruction,
    RecipeModel,
)
from mealie.db.models.recipe.search_embedding import SearchEmbedding

from . import store, texts
from .client import Embedder, EmbeddingsUnavailable, get_embedder

logger = get_logger()

SWEEP_INTERVAL_SECONDS = 3600
CHUNK = 128
"""Recipes or foods read and embedded per step; each step commits, so an interrupted sweep keeps its progress"""

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embeddings")
_last_sweep: float | None = None
_PENDING = "embeddings_pending"


def refresh_recipes(session: Session, embedder: Embedder, recipe_ids: Sequence[UUID]) -> int:
    """Embeds the recipes whose vector is missing or stale. Returns how many were embedded."""
    count = 0
    for start in range(0, len(recipe_ids), CHUNK):
        chunk = recipe_ids[start : start + CHUNK]
        docs = {i: embedder.document_prefix + text for i, text in texts.recipe_texts(session, chunk).items()}
        hashes = {i: texts.text_hash(doc) for i, doc in docs.items()}
        stored = store.stored_hashes(session, SearchEmbedding.recipe_id, list(docs))
        stale = [i for i in docs if stored.get(i) != (embedder.model, hashes[i])]
        if not stale:
            continue
        vectors = embedder.embed_documents([docs[i] for i in stale])
        for recipe_id, vector in zip(stale, vectors, strict=True):
            store.save(
                session, model=embedder.model, recipe_id=recipe_id, text_hash=hashes[recipe_id], vectors=[vector]
            )
        session.commit()
        count += len(stale)
    return count


def refresh_foods(session: Session, embedder: Embedder, food_ids: Sequence[UUID]) -> int:
    """Embeds each stale food's name, plural and aliases, one vector each. Returns how many foods were embedded."""
    count = 0
    for start in range(0, len(food_ids), CHUNK):
        chunk = food_ids[start : start + CHUNK]
        docs = {
            i: [embedder.document_prefix + form for form in forms]
            for i, forms in texts.food_forms(session, chunk).items()
        }
        hashes = {i: texts.text_hash("\n".join(forms)) for i, forms in docs.items()}
        stored = store.stored_hashes(session, SearchEmbedding.food_id, list(docs))
        stale = [i for i in docs if stored.get(i) != (embedder.model, hashes[i])]
        if not stale:
            continue
        vectors = iter(embedder.embed_documents([form for i in stale for form in docs[i]]))
        for food_id in stale:
            forms = list(itertools.islice(vectors, len(docs[food_id])))
            store.save(session, model=embedder.model, food_id=food_id, text_hash=hashes[food_id], vectors=forms)
        session.commit()
        count += len(stale)
    return count


def sweep(session: Session, embedder: Embedder) -> dict[str, int]:
    """Embeds every missing or stale recipe and food, and deletes rows whose recipe or food is gone."""
    recipe_ids = list(session.scalars(sa.select(RecipeModel.id).order_by(RecipeModel.id)))
    food_ids = list(session.scalars(sa.select(IngredientFoodModel.id).order_by(IngredientFoodModel.id)))
    result = {
        "recipes": refresh_recipes(session, embedder, recipe_ids),
        "foods": refresh_foods(session, embedder, food_ids),
    }

    # Postgres deletes these with their recipe or food (ON DELETE CASCADE); SQLite doesn't enforce foreign keys
    orphans = session.execute(
        sa.delete(SearchEmbedding).where(
            sa.or_(
                sa.and_(SearchEmbedding.recipe_id.is_(None), SearchEmbedding.food_id.is_(None)),
                SearchEmbedding.recipe_id.not_in(sa.select(RecipeModel.id)),
                SearchEmbedding.food_id.not_in(sa.select(IngredientFoodModel.id)),
            )
        )
    )
    session.commit()
    result["removed"] = orphans.rowcount  # type: ignore[attr-defined]
    return result


def _run_sweep() -> None:
    embedder = get_embedder()
    if embedder is None:
        return
    started = time.monotonic()
    try:
        with session_context() as session:
            result = sweep(session, embedder)
    except EmbeddingsUnavailable as e:
        logger.warning(f"Embeddings sweep stopped, will retry next hour: {e}")
        return
    except Exception:
        logger.exception("Embeddings sweep failed")
        return
    if any(result.values()):
        logger.info(
            f"Embeddings sweep: {result['recipes']} recipes and {result['foods']} foods embedded, "
            f"{result['removed']} removed, in {time.monotonic() - started:.1f}s"
        )


def sweep_if_due() -> None:
    """Scheduled every 5 minutes: queues a sweep 5 minutes after start-up, then hourly."""
    global _last_sweep
    if get_embedder() is None:
        return
    now = time.monotonic()
    if _last_sweep is not None and now - _last_sweep < SWEEP_INTERVAL_SECONDS:
        return
    _last_sweep = now
    _executor.submit(_run_sweep)


def _refresh_saved(recipe_ids: Iterable[UUID], food_ids: Iterable[UUID]) -> None:
    embedder = get_embedder()
    if embedder is None:
        return
    try:
        with session_context() as session:
            refresh_recipes(session, embedder, list(recipe_ids))
            refresh_foods(session, embedder, list(food_ids))
    except EmbeddingsUnavailable as e:
        logger.warning(f"Couldn't re-embed after a save, the sweep will: {e}")
    except Exception:
        logger.exception("Re-embedding after a save failed; the sweep will retry")


def _note_changes(session: Session, _flush_context) -> None:
    if get_embedder() is None:
        return
    recipes, foods = session.info.setdefault(_PENDING, (set(), set()))
    for obj in itertools.chain(session.new, session.dirty):
        if isinstance(obj, RecipeModel):
            recipes.add(obj.id)
        elif isinstance(obj, RecipeIngredientModel | RecipeInstruction) and obj.recipe_id:
            recipes.add(obj.recipe_id)
        elif isinstance(obj, IngredientFoodModel):
            foods.add(obj.id)
        elif isinstance(obj, IngredientFoodAliasModel) and obj.food_id:
            foods.add(obj.food_id)


def _queue_changes(session: Session) -> None:
    pending = session.info.pop(_PENDING, None)
    if pending and (pending[0] or pending[1]):
        _executor.submit(_refresh_saved, *pending)


def _drop_changes(session: Session) -> None:
    session.info.pop(_PENDING, None)


_LISTENERS = (("after_flush", _note_changes), ("after_commit", _queue_changes), ("after_rollback", _drop_changes))


def register_save_hook() -> None:
    """Re-embed what each commit saved. Listens on every Session; does nothing while embeddings are unset."""
    for name, fn in _LISTENERS:
        if not event.contains(Session, name, fn):
            event.listen(Session, name, fn)


def wait_for_background() -> None:
    """Blocks until queued re-embedding and sweeps have finished (tests, the backfill script)."""
    done: Future = _executor.submit(lambda: None)
    done.result()
