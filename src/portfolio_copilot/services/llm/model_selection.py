"""Which providers the user can pick and which models each one offers."""

from langchain_core.language_models import BaseChatModel

from portfolio_copilot.clients.llm.chat_models import (
    PROVIDERS,
    create_llm,
    get_api_key,
    require_api_key,
    resolve_model_name,
)
from portfolio_copilot.config import LLMProvider
from portfolio_copilot.models.llm.model_options import ModelChoice, ModelOption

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


def build_model_choice(provider: LLMProvider, model: str | None) -> ModelChoice:
    """The provider with the given model, or its default model when none is given."""
    return ModelChoice(provider=provider, model=resolve_model_name(provider, model))


def resolve_router_choice(
    main_choice: ModelChoice,
    router_provider: LLMProvider | None,
    router_model: str | None,
) -> ModelChoice:
    """The router's model: the agents' model unless a router provider or model is set."""
    if router_provider is None and router_model is None:
        return main_choice
    return build_model_choice(router_provider or main_choice.provider, router_model)


def create_chat_model(choice: ModelChoice) -> BaseChatModel:
    """The chat model for a choice. Raises MissingApiKeyError without its key."""
    return create_llm(choice.provider, choice.model)


def create_router_llm(
    main_llm: BaseChatModel, main_choice: ModelChoice, router_choice: ModelChoice
) -> BaseChatModel:
    """The agents' model when the router uses the same one, otherwise a new chat model."""
    if router_choice == main_choice:
        return main_llm
    return create_chat_model(router_choice)
