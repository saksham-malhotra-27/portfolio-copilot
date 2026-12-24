"""Unit tests for the LLM factory: checks the arguments, never creates a real model."""

import pytest

from portfolio_copilot.clients.llm import chat_models as llm_factory
from portfolio_copilot.clients.llm.chat_models import (
    PROVIDERS,
    MissingApiKeyError,
    create_llm,
)
from portfolio_copilot.config import LLMProvider, Settings


@pytest.fixture
def captured_init(monkeypatch):
    """Replace init_chat_model and record what it was called with."""
    calls = {}

    def fake_init_chat_model(model, **kwargs):
        calls.update(model=model, **kwargs)
        return "fake-llm"

    monkeypatch.setattr(llm_factory, "init_chat_model", fake_init_chat_model)
    return calls


@pytest.fixture
def use_settings(monkeypatch):
    """Make the factory see these settings instead of the real .env."""

    def install(**overrides) -> None:
        settings = Settings(
            database_url="postgresql://test", _env_file=None, **overrides
        )
        monkeypatch.setattr(llm_factory, "get_settings", lambda: settings)

    return install


def test_uses_default_model_for_provider(use_settings, captured_init):
    use_settings(google_api_key="google-test-key")

    assert create_llm(LLMProvider.GOOGLE) == "fake-llm"
    assert captured_init["model"] == PROVIDERS[LLMProvider.GOOGLE].default_model
    assert captured_init["model_provider"] == "google_genai"
    assert captured_init["api_key"] == "google-test-key"


def test_explicit_model_overrides_default(use_settings, captured_init):
    use_settings(anthropic_api_key="anthropic-test-key")

    create_llm(LLMProvider.ANTHROPIC, "claude-sonnet-5-5")
    assert captured_init["model"] == "claude-sonnet-5-5"
    assert captured_init["model_provider"] == "anthropic"


def test_missing_api_key_raises(use_settings, captured_init):
    use_settings(google_api_key="google-test-key", anthropic_api_key=None)

    with pytest.raises(MissingApiKeyError, match="ANTHROPIC_API_KEY"):
        create_llm(LLMProvider.ANTHROPIC)
    assert captured_init == {}  # never tried to build the model


def test_every_provider_has_a_spec():
    assert set(PROVIDERS) == set(LLMProvider)


@pytest.mark.parametrize(
    ("provider", "key_setting"),
    [
        (LLMProvider.OPENAI, "openai_api_key"),
        (LLMProvider.XAI, "xai_api_key"),
        (LLMProvider.OPENROUTER, "openrouter_api_key"),
    ],
)
def test_new_providers_pass_their_key(
    use_settings, captured_init, provider, key_setting
):
    use_settings(**{key_setting: "new-provider-key"})

    create_llm(provider)
    assert captured_init["model_provider"] == provider.value
    assert captured_init["api_key"] == "new-provider-key"


def test_only_openrouter_is_beta():
    beta_providers = [provider for provider, spec in PROVIDERS.items() if spec.is_beta]
    assert beta_providers == [LLMProvider.OPENROUTER]


def test_create_llm_passes_the_timeout_and_retries(captured_init, use_settings):
    use_settings(google_api_key="google-test-key")

    create_llm(LLMProvider.GOOGLE)

    assert captured_init["timeout"] == 60.0
    assert captured_init["max_retries"] == 2
