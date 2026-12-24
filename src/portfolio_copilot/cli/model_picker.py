"""Interactive provider and model choice from the providers' live model lists, for the agents and the router."""

import sys

from portfolio_copilot.clients.llm.chat_models import PROVIDERS
from portfolio_copilot.clients.llm.model_catalogs import MODEL_LIST_ERRORS
from portfolio_copilot.config import LLMProvider
from portfolio_copilot.models.llm.model_options import ModelChoice, ModelOption
from portfolio_copilot.services.llm.model_selection import (
    build_model_choice,
    build_provider_label,
    fetch_provider_models,
    filter_models,
    find_model_by_id,
    list_configured_providers,
)

MAX_LISTED_MODELS = 25
ENV_NAMES_SEPARATOR = ", "
DETAILS_SEPARATOR = "  "

NO_PROVIDERS_MESSAGE = (
    "No LLM API key found. Set one of {env_names} in .env, then rerun."
)
PROVIDERS_HEADER = "Providers with an API key:"
PROVIDER_LINE = "  {number}. {label}"
PROVIDER_PROMPT = "Pick a provider [1-{count}]: "
INVALID_NUMBER_NOTE = "  Enter a number from 1 to {count}."
FETCHING_NOTE = "Fetching {label} models..."
FETCH_FAILED_MESSAGE = "Couldn't fetch {label} models: {error}"
NO_MODELS_MESSAGE = "{label} returned no chat models."
MODEL_LINE = "  {number:>3}. {model_id}"
CONTEXT_DETAIL = "{context_length:,} ctx"
PRICE_DETAIL = "${input_price:.2f} in / ${output_price:.2f} out per 1M"
NO_MATCH_NOTE = "  No models match '{query}'."
MORE_MODELS_NOTE = "  ...and {hidden_count} more. Type words to narrow the list."
MODEL_PROMPT = (
    "Model number, exact model id, words to filter, or Enter for {default_model}: "
)
ROUTER_PROMPT = "Route questions with {model} too? Enter for yes, n to pick another: "
ROUTER_HEADER = "Router model, which picks the agents for each question:"
PICK_ANOTHER_ANSWERS = {"n", "no"}


def _read_number(prompt: str, count: int) -> int:
    """Asks until the answer is a number from 1 to count, returned as a 0 based index."""
    while True:
        answer = input(prompt).strip()
        if answer.isdigit() and 1 <= int(answer) <= count:
            return int(answer) - 1
        print(INVALID_NUMBER_NOTE.format(count=count))


def _pick_provider() -> LLMProvider:
    providers = list_configured_providers()
    if not providers:
        env_names = ENV_NAMES_SEPARATOR.join(
            spec.api_key_env_name for spec in PROVIDERS.values()
        )
        sys.exit(NO_PROVIDERS_MESSAGE.format(env_names=env_names))

    print(PROVIDERS_HEADER)
    for number, provider in enumerate(providers, start=1):
        print(PROVIDER_LINE.format(number=number, label=build_provider_label(provider)))
    index = _read_number(PROVIDER_PROMPT.format(count=len(providers)), len(providers))
    return providers[index]


def format_model_line(number: int, model: ModelOption) -> str:
    """One numbered model with its name, context size and price when known."""
    details = []
    if model.display_name:
        details.append(model.display_name)
    if model.context_length:
        details.append(CONTEXT_DETAIL.format(context_length=model.context_length))
    if (
        model.input_price_per_million is not None
        and model.output_price_per_million is not None
    ):
        details.append(
            PRICE_DETAIL.format(
                input_price=model.input_price_per_million,
                output_price=model.output_price_per_million,
            )
        )
    line = MODEL_LINE.format(number=number, model_id=model.model_id)
    return DETAILS_SEPARATOR.join([line, *details])


def _print_models(models: list[ModelOption], query: str) -> None:
    if not models:
        print(NO_MATCH_NOTE.format(query=query))
        return
    for number, model in enumerate(models[:MAX_LISTED_MODELS], start=1):
        print(format_model_line(number, model))
    hidden_count = len(models) - MAX_LISTED_MODELS
    if hidden_count > 0:
        print(MORE_MODELS_NOTE.format(hidden_count=hidden_count))


def _pick_model_id(models: list[ModelOption], default_model: str) -> str:
    listed_models = models
    query = ""
    _print_models(listed_models, query)
    while True:
        answer = input(MODEL_PROMPT.format(default_model=default_model)).strip()
        if not answer:
            return default_model

        listed_count = min(len(listed_models), MAX_LISTED_MODELS)
        if answer.isdigit():
            if 1 <= int(answer) <= listed_count:
                return listed_models[int(answer) - 1].model_id
            print(INVALID_NUMBER_NOTE.format(count=listed_count))
            continue

        exact_model = find_model_by_id(models, answer)
        if exact_model is not None:
            return exact_model.model_id

        query = answer
        listed_models = filter_models(models, query)
        _print_models(listed_models, query)


def pick_model() -> ModelChoice:
    """Asks for a provider with a key, then for one of its live models."""
    provider = _pick_provider()
    label = build_provider_label(provider)
    print(FETCHING_NOTE.format(label=label))
    try:
        models = fetch_provider_models(provider)
    except MODEL_LIST_ERRORS as error:
        sys.exit(FETCH_FAILED_MESSAGE.format(label=label, error=error))
    if not models:
        sys.exit(NO_MODELS_MESSAGE.format(label=label))

    model = _pick_model_id(models, PROVIDERS[provider].default_model)
    return build_model_choice(provider, model)


def pick_router_model(main_choice: ModelChoice) -> ModelChoice:
    """Asks whether the router uses the agents' model, and picks another one if not."""
    answer = input(ROUTER_PROMPT.format(model=main_choice.model)).strip().lower()
    if answer not in PICK_ANOTHER_ANSWERS:
        return main_choice
    print(ROUTER_HEADER)
    return pick_model()
