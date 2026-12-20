"""Unit tests for the provider model lists: canned API responses, no network."""

import pytest
from pydantic import SecretStr

from portfolio_copilot.clients.llm import model_catalogs

API_KEY = SecretStr("test-key")


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self.payload


class FakeHttpClient:
    """Returns one canned payload and records the request."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.requests = []

    def get(self, url, headers=None, params=None):
        self.requests.append({"url": url, "headers": headers, "params": params})
        return FakeResponse(self.payload)


@pytest.fixture
def use_payload(monkeypatch):
    def install(payload: dict) -> FakeHttpClient:
        client = FakeHttpClient(payload)
        monkeypatch.setattr(model_catalogs, "get_http_client", lambda: client)
        return client

    return install


def test_openai_drops_non_chat_models_and_sorts_newest_first(use_payload):
    client = use_payload(
        {
            "data": [
                {"id": "gpt-5.4-mini", "created": 100},
                {"id": "text-embedding-3-small", "created": 300},
                {"id": "gpt-6-luna", "created": 200},
                {"id": "gpt-realtime", "created": 250},
                {"id": "whisper-1", "created": 50},
            ]
        }
    )

    models = model_catalogs.list_openai_models(API_KEY)

    assert [model.model_id for model in models] == ["gpt-6-luna", "gpt-5.4-mini"]
    assert client.requests[0]["headers"] == {"Authorization": "Bearer test-key"}


def test_xai_uses_its_own_url(use_payload):
    client = use_payload({"data": [{"id": "grok-4.3"}, {"id": "grok-imagine-image"}]})

    models = model_catalogs.list_xai_models(API_KEY)

    assert [model.model_id for model in models] == ["grok-4.3"]
    assert client.requests[0]["url"] == model_catalogs.XAI_MODELS_URL


def test_anthropic_sends_key_and_version_headers(use_payload):
    client = use_payload(
        {"data": [{"id": "claude-haiku-5-5", "display_name": "Claude Haiku 5.5"}]}
    )

    models = model_catalogs.list_anthropic_models(API_KEY)

    assert models[0].model_id == "claude-haiku-5-5"
    assert models[0].display_name == "Claude Haiku 5.5"
    assert client.requests[0]["headers"]["x-api-key"] == "test-key"
    assert "anthropic-version" in client.requests[0]["headers"]


def test_gemini_keeps_text_models_and_strips_prefix(use_payload):
    use_payload(
        {
            "models": [
                {
                    "name": "models/gemini-3.5-flash-lite",
                    "displayName": "Gemini 3.5 Flash-Lite",
                    "inputTokenLimit": 1048576,
                    "supportedGenerationMethods": ["generateContent", "countTokens"],
                },
                {
                    "name": "models/gemini-embedding-001",
                    "supportedGenerationMethods": ["embedContent"],
                },
                {
                    "name": "models/gemini-3-pro-image",
                    "supportedGenerationMethods": ["generateContent"],
                },
            ]
        }
    )

    models = model_catalogs.list_gemini_models(API_KEY)

    assert len(models) == 1
    assert models[0].model_id == "gemini-3.5-flash-lite"
    assert models[0].context_length == 1048576


def test_openrouter_converts_prices_and_asks_for_tool_models(use_payload):
    client = use_payload(
        {
            "data": [
                {
                    "id": "google/gemini-3.5-flash-lite",
                    "name": "Google: Gemini 3.5 Flash Lite",
                    "context_length": 1048576,
                    "pricing": {"prompt": "0.00000015", "completion": "0.00000125"},
                },
                {
                    "id": "openrouter/auto",
                    "pricing": {"prompt": "-1", "completion": "-1"},
                },
            ]
        }
    )

    models = model_catalogs.list_openrouter_models(API_KEY)

    assert models[0].input_price_per_million == pytest.approx(0.15)
    assert models[0].output_price_per_million == pytest.approx(1.25)
    assert models[1].input_price_per_million is None
    assert "tools" in client.requests[0]["params"]["supported_parameters"]
