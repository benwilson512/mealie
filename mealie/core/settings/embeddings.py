from typing import Annotated

from pydantic import BaseModel, PlainSerializer

_Masked = Annotated[str | None, PlainSerializer(lambda x: None if x is None else "*****", return_type=str | None)]


class EmbeddingsSettings(BaseModel):
    """
    Search by meaning, through an OpenAI-compatible embeddings endpoint (for example Ollama serving
    EmbeddingGemma). Unset, Mealie behaves exactly as before: nothing is called and search is keyword-only.
    """

    EMBEDDINGS_BASE_URL: str | None = None
    """Base URL of an OpenAI-compatible API, including its version path (ex. `http://ollama:11434/v1`)."""

    EMBEDDINGS_MODEL: str | None = None
    """Embedding model name as the endpoint knows it (ex. `embeddinggemma`)."""

    EMBEDDINGS_API_KEY: _Masked = None
    """Sent as a bearer token; most self-hosted servers need none."""

    EMBEDDINGS_TIMEOUT: float = 3.0
    """Seconds a search waits for its query's embedding before falling back to keyword search."""

    EMBEDDINGS_QUERY_PREFIX: str | None = None
    """Text put before each search query. Unset: the model's documented prefix, if Mealie knows the model."""

    EMBEDDINGS_DOCUMENT_PREFIX: str | None = None
    """Text put before each recipe or food that is embedded. Unset: as above. Changing it re-embeds everything."""

    @property
    def EMBEDDINGS_ENABLED(self) -> bool:
        return bool(self.EMBEDDINGS_BASE_URL and self.EMBEDDINGS_MODEL)
