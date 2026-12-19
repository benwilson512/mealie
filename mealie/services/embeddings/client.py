import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import Protocol

# numpy is not a direct dependency: it comes with ingredient-parser-nlp, which Mealie's NLP parser needs
import numpy as np
from openai import OpenAI

from mealie.core.config import get_app_settings
from mealie.core.root_logger import get_logger

logger = get_logger()

# Each model was trained with its own prefixes, and results depend on them; settings can override these.
KNOWN_PREFIXES: dict[str, tuple[str, str]] = {
    # model name contains: (query prefix, document prefix)
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
}

BATCH_SIZE = 32
"""Texts per request when embedding recipes and foods"""

DOCUMENT_TIMEOUT = 120.0
"""Seconds one batch may take; saves and sweeps run in the background, so this only bounds a stuck call"""

BACKOFF_SECONDS = 30.0
"""After a failure, searches skip the service this long, so a service that is down costs each keystroke nothing"""

QUERY_CACHE_SIZE = 512


class EmbeddingsUnavailable(Exception):
    pass


class EmbeddingsBackoff(EmbeddingsUnavailable):
    """Not tried: the service failed less than BACKOFF_SECONDS ago (already logged)"""


class Embedder(Protocol):
    model: str
    document_prefix: str

    def embed_query(self, text: str) -> np.ndarray: ...

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]: ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class OpenAIEmbedder:
    """Embeds through an OpenAI-compatible `/embeddings` endpoint. Vectors come back L2-normalized."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 3.0,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        http_client=None,
    ) -> None:
        known = next((p for name, p in KNOWN_PREFIXES.items() if name in model.lower()), ("", ""))
        self.model = model
        self.query_prefix = known[0] if query_prefix is None else query_prefix
        self.document_prefix = known[1] if document_prefix is None else document_prefix
        self.timeout = timeout
        self._client = OpenAI(
            base_url=base_url, api_key=api_key or "none", max_retries=0, timeout=timeout, http_client=http_client
        )
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._unavailable_until = 0.0

    def _embed(self, texts: Sequence[str], timeout: float) -> list[np.ndarray]:
        try:
            response = self._client.embeddings.create(
                model=self.model, input=list(texts), encoding_format="float", timeout=timeout
            )
            vectors = normalize(np.array([d.embedding for d in response.data], dtype=np.float32))
        except Exception as e:
            raise EmbeddingsUnavailable(f"{type(e).__name__}: {e}") from e
        if len(vectors) != len(texts):
            raise EmbeddingsUnavailable(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        return list(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        """One search query, cached: the quick-search dialog searches as the person types."""
        with self._lock:
            if text in self._cache:
                self._cache.move_to_end(text)
                return self._cache[text]
            if time.monotonic() < self._unavailable_until:
                raise EmbeddingsBackoff("the embeddings service failed moments ago")
        try:
            vector = self._embed([self.query_prefix + text], self.timeout)[0]
        except EmbeddingsUnavailable:
            with self._lock:
                self._unavailable_until = time.monotonic() + BACKOFF_SECONDS
            raise
        with self._lock:
            self._cache[text] = vector
            while len(self._cache) > QUERY_CACHE_SIZE:
                self._cache.popitem(last=False)
        return vector

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Texts as given: callers add `document_prefix`, so that it is part of the hash of what was embedded."""
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed(texts[start : start + BATCH_SIZE], DOCUMENT_TIMEOUT))
        return vectors


_embedder: Embedder | None = None
_embedder_key: tuple | None = None
_embedder_lock = threading.Lock()
_override: Embedder | None = None


def get_embedder() -> Embedder | None:
    """The configured embedder, or None when search by meaning is off (the settings are unset)."""
    global _embedder, _embedder_key
    if _override is not None:
        return _override

    settings = get_app_settings()
    if not settings.EMBEDDINGS_ENABLED:
        return None

    kwargs = {
        "base_url": settings.EMBEDDINGS_BASE_URL or "",
        "model": settings.EMBEDDINGS_MODEL or "",
        "api_key": settings.EMBEDDINGS_API_KEY,
        "timeout": settings.EMBEDDINGS_TIMEOUT,
        "query_prefix": settings.EMBEDDINGS_QUERY_PREFIX,
        "document_prefix": settings.EMBEDDINGS_DOCUMENT_PREFIX,
    }
    key = tuple(kwargs.values())
    with _embedder_lock:
        if _embedder is None or key != _embedder_key:
            _embedder = OpenAIEmbedder(**kwargs)  # type: ignore[arg-type]
            _embedder_key = key
        return _embedder


def set_embedder(embedder: Embedder | None) -> None:
    """Use this embedder instead of the settings' (tests); None goes back to the settings."""
    global _override
    _override = embedder
