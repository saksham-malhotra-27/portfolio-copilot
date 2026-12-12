"""Embeddings for chunks and questions, with batching, retries and a dimension check."""

from functools import cache
from typing import Protocol

import httpx
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr
from tenacity import retry, stop_after_attempt, wait_exponential

from portfolio_copilot.config import EmbeddingSettings, get_settings
from portfolio_copilot.constants import EmbedderType
from portfolio_copilot.data.http import get_http_client

DEFAULT_MODELS = {
    EmbedderType.GEMINI: "gemini-embedding-001",
    EmbedderType.OLLAMA: "nomic-embed-text",
}

# Gemini tunes vectors differently for stored text and for search questions.
DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

# nomic-embed-text gets the same tuning from a prefix on the text itself.
NOMIC_DOCUMENT_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "
OLLAMA_EMBED_PATH = "/api/embed"
OLLAMA_MODEL_KEY = "model"
OLLAMA_INPUT_KEY = "input"
OLLAMA_EMBEDDINGS_KEY = "embeddings"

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
        _check_dimensions(vectors, self.dimensions)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one search question."""
        vector = self._embed_question(text)
        _check_dimensions([vector], self.dimensions)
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


class OllamaEmbedder:
    """Local embeddings from an Ollama server, with nomic style task prefixes."""

    def __init__(
        self,
        model_name: str,
        dimensions: int,
        batch_size: int,
        base_url: str,
        timeout_seconds: float,
        client: httpx.Client | None = None,
    ) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._embed_url = httpx.URL(base_url).join(OLLAMA_EMBED_PATH)
        self._timeout_seconds = timeout_seconds
        self._client = client or get_http_client()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks in batches of batch_size, one request per batch."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(
                self._embed_batch([NOMIC_DOCUMENT_PREFIX + text for text in batch])
            )
        _check_dimensions(vectors, self.dimensions)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one search question."""
        vector = self._embed_batch([NOMIC_QUERY_PREFIX + text])[0]
        _check_dimensions([vector], self.dimensions)
        return vector

    @retry_with_backoff
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post(
            self._embed_url,
            json={OLLAMA_MODEL_KEY: self.model_name, OLLAMA_INPUT_KEY: texts},
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()
        return response.json()[OLLAMA_EMBEDDINGS_KEY]


def _check_dimensions(vectors: list[list[float]], dimensions: int) -> None:
    """Fail if any vector does not have the size the chunks.embedding column expects."""
    for vector in vectors:
        if len(vector) != dimensions:
            raise ValueError(
                f"Embedding has {len(vector)} dimensions, expected {dimensions}. "
                "Check EMBEDDING__DIMENSIONS in settings matches the model."
            )


@cache
def get_embedder() -> Embedder:
    """One embedder for the whole app, chosen by the embedding settings on first use."""
    settings = get_settings()
    return build_embedder(settings.embedding, settings.google_api_key)


def build_embedder(
    embedding_settings: EmbeddingSettings, google_api_key: SecretStr | None = None
) -> Embedder:
    """The embedder for these settings; takes only its own settings group and the key it may need."""
    model_name = embedding_settings.model or DEFAULT_MODELS[embedding_settings.type]
    match embedding_settings.type:
        case EmbedderType.GEMINI:
            if google_api_key is None:
                raise ValueError("Set GOOGLE_API_KEY in .env to create embeddings")
            return GeminiEmbedder(
                model_name=model_name,
                dimensions=embedding_settings.dimensions,
                batch_size=embedding_settings.batch_size,
                api_key=google_api_key.get_secret_value(),
            )
        case EmbedderType.OLLAMA:
            return OllamaEmbedder(
                model_name=model_name,
                dimensions=embedding_settings.dimensions,
                batch_size=embedding_settings.batch_size,
                base_url=embedding_settings.ollama.base_url,
                timeout_seconds=embedding_settings.ollama.timeout_seconds,
            )
        case _:
            raise ValueError(f"Unsupported embedder type: {embedding_settings.type}")
