"""Build the chat model for the chosen provider."""

from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from portfolio_copilot.config import LLMProvider, get_settings


@dataclass(frozen=True)
class ProviderSpec:
    """What the factory needs to know about one LLM provider."""

    default_model: str
    # Name of the Settings field that holds the provider's API key.
    api_key_setting: str


PROVIDERS = {
    LLMProvider.GOOGLE: ProviderSpec(
        default_model="gemini-3.5-flash-lite", api_key_setting="google_api_key"
    ),
    LLMProvider.ANTHROPIC: ProviderSpec(
        default_model="claude-haiku-5-5", api_key_setting="anthropic_api_key"
    ),
}


def create_llm(provider: LLMProvider, model: str | None = None) -> BaseChatModel:
    """Chat model for a provider, using its default model when none is given."""
    spec = PROVIDERS[provider]
    api_key = getattr(get_settings(), spec.api_key_setting)
    if api_key is None:
        raise ValueError(
            f"Set {spec.api_key_setting.upper()} in .env to use {provider.name}"
        )

    return init_chat_model(
        model or spec.default_model,
        model_provider=provider.value,
        api_key=api_key.get_secret_value(),
    )
