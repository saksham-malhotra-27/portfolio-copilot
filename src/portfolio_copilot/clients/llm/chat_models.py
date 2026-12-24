"""Build the chat model for the chosen provider."""

from collections.abc import Callable
from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from portfolio_copilot.clients.llm import model_catalogs
from portfolio_copilot.config import LLMProvider, get_settings
from portfolio_copilot.models.llm.model_options import ModelOption

MISSING_KEY_MESSAGE = "Set {env_name} in .env to use {provider}, then rerun."


@dataclass(frozen=True)
class ProviderSpec:
    """What the app needs to know about one LLM provider."""

    display_name: str
    default_model: str
    # Name of the Settings field that holds the provider's API key.
    api_key_setting: str
    # Fetches the provider's live chat model list with its API key.
    list_models: Callable[[SecretStr], list[ModelOption]]
    # Beta integrations are labelled wherever the provider is shown.
    is_beta: bool = False

    @property
    def api_key_env_name(self) -> str:
        return self.api_key_setting.upper()


PROVIDERS = {
    LLMProvider.GOOGLE: ProviderSpec(
        display_name="Google Gemini",
        default_model="gemini-3.5-flash-lite",
        api_key_setting="google_api_key",
        list_models=model_catalogs.list_gemini_models,
    ),
    LLMProvider.ANTHROPIC: ProviderSpec(
        display_name="Anthropic Claude",
        default_model="claude-haiku-5-5",
        api_key_setting="anthropic_api_key",
        list_models=model_catalogs.list_anthropic_models,
    ),
    LLMProvider.OPENAI: ProviderSpec(
        display_name="OpenAI",
        default_model="gpt-6-luna",
        api_key_setting="openai_api_key",
        list_models=model_catalogs.list_openai_models,
    ),
    LLMProvider.XAI: ProviderSpec(
        display_name="xAI Grok",
        default_model="grok-4.3",
        api_key_setting="xai_api_key",
        list_models=model_catalogs.list_xai_models,
    ),
    # langchain-openrouter is still a beta package.
    LLMProvider.OPENROUTER: ProviderSpec(
        display_name="OpenRouter",
        default_model="google/gemini-3.5-flash-lite",
        api_key_setting="openrouter_api_key",
        list_models=model_catalogs.list_openrouter_models,
        is_beta=True,
    ),
}


class MissingApiKeyError(ValueError):
    """The chosen provider has no API key in the settings."""

    def __init__(self, provider: LLMProvider) -> None:
        spec = PROVIDERS[provider]
        super().__init__(
            MISSING_KEY_MESSAGE.format(
                env_name=spec.api_key_env_name, provider=spec.display_name
            )
        )


def get_api_key(provider: LLMProvider) -> SecretStr | None:
    """The provider's API key from the settings, or None when it isn't set."""
    return getattr(get_settings(), PROVIDERS[provider].api_key_setting)


def require_api_key(provider: LLMProvider) -> SecretStr:
    """The provider's API key, raising MissingApiKeyError when it isn't set."""
    api_key = get_api_key(provider)
    if api_key is None:
        raise MissingApiKeyError(provider)
    return api_key


def resolve_model_name(provider: LLMProvider, model: str | None) -> str:
    """The given model, or the provider's default when none is given."""
    return model or PROVIDERS[provider].default_model


def create_llm(provider: LLMProvider, model: str | None = None) -> BaseChatModel:
    """Chat model for a provider, using its default model when none is given."""
    api_key = require_api_key(provider)
    llm_settings = get_settings().llm
    # Every supported provider's chat class accepts timeout and max_retries.
    return init_chat_model(
        resolve_model_name(provider, model),
        model_provider=provider.value,
        api_key=api_key.get_secret_value(),
        timeout=llm_settings.timeout_seconds,
        max_retries=llm_settings.max_retries,
    )
