"""Which providers the user can pick and which models each one offers."""

from portfolio_copilot.clients.llm.chat_models import (
    PROVIDERS,
    get_api_key,
    require_api_key,
)
from portfolio_copilot.config import LLMProvider
from portfolio_copilot.models.llm.model_options import ModelOption

BETA_LABEL_TEMPLATE = "{name} (beta)"
SEARCH_TEXT_SEPARATOR = " "


def list_configured_providers() -> list[LLMProvider]:
    """Providers whose API key is set, in registry order."""
    return [provider for provider in PROVIDERS if get_api_key(provider) is not None]


def build_provider_label(provider: LLMProvider) -> str:
    """Display name, marked as beta when the integration is beta."""
    spec = PROVIDERS[provider]
    if spec.is_beta:
        return BETA_LABEL_TEMPLATE.format(name=spec.display_name)
    return spec.display_name


def fetch_provider_models(provider: LLMProvider) -> list[ModelOption]:
    """The provider's live chat model list, fetched with its API key."""
    return PROVIDERS[provider].list_models(require_api_key(provider))


def find_model_by_id(models: list[ModelOption], model_id: str) -> ModelOption | None:
    """The model whose id equals model_id, ignoring case, or None."""
    lowered_id = model_id.lower()
    return next(
        (model for model in models if model.model_id.lower() == lowered_id), None
    )


def _build_search_text(model: ModelOption) -> str:
    names = [model.model_id, model.display_name]
    return SEARCH_TEXT_SEPARATOR.join(name for name in names if name).lower()


def filter_models(models: list[ModelOption], query: str) -> list[ModelOption]:
    """Models whose id or name contains every word of the query, ignoring case."""
    query_words = query.lower().split()
    return [
        model
        for model in models
        if all(word in _build_search_text(model) for word in query_words)
    ]
