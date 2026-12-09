"""Unit tests for the Gemini embedder, with the Google client faked."""

import pytest
from tenacity import wait_none

from portfolio_copilot.constants import EmbedderType
from portfolio_copilot.rag import embeddings
from portfolio_copilot.rag.embeddings import GeminiEmbedder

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
    for method in (GeminiEmbedder._embed_batch, GeminiEmbedder._embed_question):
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


def test_get_embedder_needs_an_api_key(monkeypatch):
    settings = embeddings.get_settings().model_copy(update={"google_api_key": None})
    monkeypatch.setattr(embeddings, "get_settings", lambda: settings)
    embeddings.get_embedder.cache_clear()
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        embeddings.get_embedder(EmbedderType.GEMINI)
