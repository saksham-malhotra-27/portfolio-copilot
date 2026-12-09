"""Embeddings for chunks and questions, with batching, retries and a dimension check."""

from functools import cache
from typing import Protocol

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential

from portfolio_copilot.config import get_settings
from portfolio_copilot.constants import EmbedderType

# Gemini tunes vectors differently for stored text and for search questions.
DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

MAX_ATTEMPTS = 5
MIN_WAIT_SECONDS = 2
MAX_WAIT_SECONDS = 60

# Embedding APIs rate limit, so retry with growing waits and re-raise the last error.
retry_with_backoff = retry(
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential(min=MIN_WAIT_SECONDS, max=MAX_WAIT_SECONDS),
    reraise=True,
)


class Embedder(Protocol):
    """Anything that turns text into vectors."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    """Gemini embeddings, tuned separately for stored chunks and for search questions."""

    def __init__(
        self, model_name: str, dimensions: int, batch_size: int, api_key: str
    ) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._document_model = GoogleGenerativeAIEmbeddings(
            model=model_name, task_type=DOCUMENT_TASK_TYPE, google_api_key=api_key
        )
        self._query_model = GoogleGenerativeAIEmbeddings(
            model=model_name, task_type=QUERY_TASK_TYPE, google_api_key=api_key
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks in batches of batch_size, one API call per batch."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch))
        self._check_dimensions(vectors)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one search question."""
        vector = self._embed_question(text)
        self._check_dimensions([vector])
        return vector

    # Only the API calls are retried; a dimension mismatch fails at once.
    @retry_with_backoff
    def _embed_question(self, text: str) -> list[float]:
        return self._query_model.embed_query(
            text, output_dimensionality=self.dimensions
        )

    @retry_with_backoff
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._document_model.embed_documents(
            texts, batch_size=self.batch_size, output_dimensionality=self.dimensions
        )

    def _check_dimensions(self, vectors: list[list[float]]) -> None:
        for vector in vectors:
            if len(vector) != self.dimensions:
                raise ValueError(
                    f"Embedding has {len(vector)} dimensions, expected {self.dimensions}. "
                    "Check embedding_dimensions in settings matches the model."
                )


@cache
def get_embedder(embedder_type: EmbedderType = EmbedderType.GEMINI) -> Embedder:
    """One embedder per type for the whole app, built from settings on first use."""
    settings = get_settings()
    match embedder_type:
        case EmbedderType.GEMINI:
            if settings.google_api_key is None:
                raise ValueError("Set GOOGLE_API_KEY in .env to create embeddings")
            return GeminiEmbedder(
                model_name=settings.embedding_model,
                dimensions=settings.embedding_dimensions,
                batch_size=settings.embedding_batch_size,
                api_key=settings.google_api_key.get_secret_value(),
            )
        case _:
            raise ValueError(f"Unsupported embedder type: {embedder_type}")
