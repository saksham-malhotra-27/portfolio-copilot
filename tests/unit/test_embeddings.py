"""Unit tests for the Gemini and Ollama embedders, with their APIs faked."""

import json

import httpx
import pytest
from tenacity import wait_none

from portfolio_copilot.clients.llm import embeddings
from portfolio_copilot.clients.llm.embeddings import (
    NOMIC_DOCUMENT_PREFIX,
    NOMIC_QUERY_PREFIX,
    GeminiEmbedder,
    OllamaEmbedder,
)
from portfolio_copilot.config import EmbeddingSettings
from portfolio_copilot.constants import EmbedderType

DIMENSIONS = 4
BATCH_SIZE = 2


class FakeGoogleModel:
    """Stand in for GoogleGenerativeAIEmbeddings that records its calls."""

    def __init__(self, dimensions: int = DIMENSIONS, failures: int = 0):
        self.dimensions = dimensions
        self.failures = failures
        self.batches: list[list[str]] = []

    def embed_documents(self, texts, **_):
        self._maybe_fail()
        self.batches.append(list(texts))
        return [[0.0] * self.dimensions for _ in texts]

    def embed_query(self, text, **_):
        self._maybe_fail()
        return [0.0] * self.dimensions

    def _maybe_fail(self):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("rate limited")


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    for method in (
        GeminiEmbedder._embed_batch,
        GeminiEmbedder._embed_question,
        OllamaEmbedder._embed_batch,
    ):
        monkeypatch.setattr(method.retry, "wait", wait_none())


def _make_embedder(model: FakeGoogleModel) -> GeminiEmbedder:
    embedder = GeminiEmbedder(
        model_name="fake", dimensions=DIMENSIONS, batch_size=BATCH_SIZE, api_key="key"
    )
    embedder._document_model = model
    embedder._query_model = model
    return embedder


def test_documents_are_sent_in_batches():
    model = FakeGoogleModel()
    vectors = _make_embedder(model).embed_documents(["a", "b", "c", "d", "e"])

    assert model.batches == [["a", "b"], ["c", "d"], ["e"]]
    assert len(vectors) == 5


def test_no_texts_makes_no_calls():
    model = FakeGoogleModel()
    assert _make_embedder(model).embed_documents([]) == []
    assert model.batches == []


def test_query_returns_one_vector():
    assert len(_make_embedder(FakeGoogleModel()).embed_query("q")) == DIMENSIONS


def test_wrong_dimensions_are_rejected():
    embedder = _make_embedder(FakeGoogleModel(dimensions=DIMENSIONS + 1))
    with pytest.raises(ValueError, match="dimensions"):
        embedder.embed_documents(["a"])
    with pytest.raises(ValueError, match="dimensions"):
        embedder.embed_query("q")


def test_api_errors_are_retried():
    model = FakeGoogleModel(failures=2)
    assert len(_make_embedder(model).embed_documents(["a"])) == 1


def test_api_errors_are_raised_after_max_attempts():
    model = FakeGoogleModel(failures=embeddings.MAX_ATTEMPTS)
    with pytest.raises(ConnectionError):
        _make_embedder(model).embed_query("q")


def test_gemini_needs_an_api_key():
    gemini_settings = EmbeddingSettings(type=EmbedderType.GEMINI)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        embeddings.build_embedder(gemini_settings, google_api_key=None)


def test_build_embedder_follows_the_type_with_its_default_model():
    embedder = embeddings.build_embedder(EmbeddingSettings(type=EmbedderType.OLLAMA))

    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.model_name == embeddings.DEFAULT_MODELS[EmbedderType.OLLAMA]


def test_build_embedder_uses_a_configured_model():
    embedding_settings = EmbeddingSettings(
        type=EmbedderType.OLLAMA, model="embeddinggemma"
    )
    assert embeddings.build_embedder(embedding_settings).model_name == "embeddinggemma"


# Ollama


class FakeOllamaServer:
    """Answers /api/embed like Ollama does and records every request body."""

    def __init__(self, dimensions: int = DIMENSIONS, failures: int = 0):
        self.dimensions = dimensions
        self.failures = failures
        self.requests: list[dict] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.failures:
            self.failures -= 1
            return httpx.Response(503)
        body = json.loads(request.content)
        self.requests.append({"url": str(request.url), **body})
        vectors = [[0.0] * self.dimensions for _ in body["input"]]
        return httpx.Response(200, json={"embeddings": vectors})


def _make_ollama_embedder(server: FakeOllamaServer) -> OllamaEmbedder:
    return OllamaEmbedder(
        model_name="nomic-embed-text",
        dimensions=DIMENSIONS,
        batch_size=BATCH_SIZE,
        base_url="http://localhost:11434",
        timeout_seconds=1,
        client=httpx.Client(transport=httpx.MockTransport(server.handle)),
    )


def test_ollama_sends_batches_to_the_embed_endpoint():
    server = FakeOllamaServer()
    vectors = _make_ollama_embedder(server).embed_documents(["a", "b", "c"])

    assert len(vectors) == 3
    assert [len(request["input"]) for request in server.requests] == [2, 1]
    assert server.requests[0]["url"] == "http://localhost:11434/api/embed"
    assert server.requests[0]["model"] == "nomic-embed-text"


def test_ollama_prefixes_documents_and_queries_differently():
    server = FakeOllamaServer()
    embedder = _make_ollama_embedder(server)

    embedder.embed_documents(["chunk text"])
    embedder.embed_query("what is NAV?")

    assert server.requests[0]["input"] == [NOMIC_DOCUMENT_PREFIX + "chunk text"]
    assert server.requests[1]["input"] == [NOMIC_QUERY_PREFIX + "what is NAV?"]


def test_ollama_query_returns_one_vector():
    assert len(_make_ollama_embedder(FakeOllamaServer()).embed_query("q")) == DIMENSIONS


def test_ollama_wrong_dimensions_are_rejected():
    embedder = _make_ollama_embedder(FakeOllamaServer(dimensions=DIMENSIONS + 1))
    with pytest.raises(ValueError, match="dimensions"):
        embedder.embed_documents(["a"])


def test_ollama_server_errors_are_retried():
    server = FakeOllamaServer(failures=2)
    assert len(_make_ollama_embedder(server).embed_documents(["a"])) == 1


def test_ollama_server_errors_are_raised_after_max_attempts():
    server = FakeOllamaServer(failures=embeddings.MAX_ATTEMPTS)
    with pytest.raises(httpx.HTTPStatusError):
        _make_ollama_embedder(server).embed_query("q")
