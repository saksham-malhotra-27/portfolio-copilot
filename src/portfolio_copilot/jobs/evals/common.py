"""Pieces every LLM eval job shares: model flags, run ids, tracing config and case files."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from portfolio_copilot.clients.llm.chat_models import MissingApiKeyError, create_llm
from portfolio_copilot.clients.tracing import (
    SESSION_ID_METADATA_KEY,
    TAGS_METADATA_KEY,
    TRACE_NAME_METADATA_KEY,
    build_tracing_callbacks,
)
from portfolio_copilot.config import LLMProvider, Settings
from portfolio_copilot.constants import CALLBACKS_KEY, METADATA_KEY
from portfolio_copilot.models.agents.token_usage import TokenTotals
from portfolio_copilot.models.llm.model_options import ModelChoice
from portfolio_copilot.services.llm.model_selection import (
    build_model_choice,
    create_chat_model,
    create_router_llm,
    resolve_router_choice,
)

RUN_ID_FORMAT = "%Y%m%d-%H%M%S"
CASES_FILE_ENCODING = "utf-8"
TRACING_NOTE = "Langfuse session: {run_id}"
NO_CASES_NOTE = "No cases match tag {tag!r}."
ROUTER_NOTE = "Router: {provider} {model}"
# Router call plus an agent call before and after one round of tools.
ESTIMATED_LLM_CALLS_PER_TURN = 3
CASE_TOKENS_NOTE = (
    " ({tokens[input_tokens]:,} in / {tokens[output_tokens]:,} out tokens)"
)
RUN_TOKENS_NOTE = (
    "Agent tokens for the run: {tokens[input_tokens]:,} in / "
    "{tokens[output_tokens]:,} out, across {case_count} cases. Judge calls not counted."
)


def format_case_tokens(tokens: TokenTotals) -> str:
    """One case's tokens, to append to its progress line."""
    return CASE_TOKENS_NOTE.format(tokens=tokens)


def format_run_tokens(tokens: TokenTotals, case_count: int) -> str:
    """The whole run's tokens, for the end of the report."""
    return RUN_TOKENS_NOTE.format(tokens=tokens, case_count=case_count)


def add_model_arguments(parser: argparse.ArgumentParser, settings: Settings) -> None:
    """The --provider and --model flags for the model under test."""
    parser.add_argument(
        "--provider",
        type=LLMProvider,
        choices=list(LLMProvider),
        default=settings.llm.provider,
    )
    parser.add_argument(
        "--model",
        default=settings.llm.model,
        help="Defaults to the provider's default model",
    )


def add_router_arguments(parser: argparse.ArgumentParser, settings: Settings) -> None:
    """The --router-provider and --router-model flags for evals that run the whole graph."""
    parser.add_argument(
        "--router-provider",
        type=LLMProvider,
        choices=list(LLMProvider),
        default=settings.llm.router_provider,
        help="Defaults to --provider",
    )
    parser.add_argument(
        "--router-model",
        default=settings.llm.router_model,
        help="Defaults to the agents' model",
    )


def resolve_graph_choices(args: argparse.Namespace) -> tuple[ModelChoice, ModelChoice]:
    """The agents' model and the router's model from the parsed flags."""
    main_choice = build_model_choice(args.provider, args.model)
    router_choice = resolve_router_choice(
        main_choice, args.router_provider, args.router_model
    )
    return main_choice, router_choice


def print_router_note(main_choice: ModelChoice, router_choice: ModelChoice) -> None:
    """Names the router's model when it differs from the agents' model."""
    if router_choice != main_choice:
        print(
            ROUTER_NOTE.format(
                provider=router_choice.provider.value, model=router_choice.model
            )
        )


def create_graph_llms_or_exit(
    main_choice: ModelChoice, router_choice: ModelChoice
) -> tuple[BaseChatModel, BaseChatModel]:
    """The agents' and the router's chat models, or a clean exit naming a missing key."""
    try:
        llm = create_chat_model(main_choice)
        return llm, create_router_llm(llm, main_choice, router_choice)
    except MissingApiKeyError as error:
        sys.exit(str(error))


def build_run_id(eval_name: str) -> str:
    """A run id like routing-eval-20261220-091008, used as the Langfuse session."""
    return f"{eval_name}-{datetime.now().strftime(RUN_ID_FORMAT)}"


def build_tracing_config(eval_name: str, run_id: str) -> RunnableConfig:
    """Callbacks and metadata that put every call of one run in one Langfuse session."""
    return {
        CALLBACKS_KEY: build_tracing_callbacks(),
        METADATA_KEY: {
            SESSION_ID_METADATA_KEY: run_id,
            TRACE_NAME_METADATA_KEY: eval_name,
            TAGS_METADATA_KEY: [eval_name],
        },
    }


def load_case_file(cases_path: Path) -> object:
    """The raw data in a YAML case file, validated later by the eval's parser."""
    return yaml.safe_load(cases_path.read_text(encoding=CASES_FILE_ENCODING))


def create_llm_or_exit(provider: LLMProvider, model: str) -> BaseChatModel:
    """The chat model, or a clean exit naming the missing API key."""
    try:
        return create_llm(provider, model)
    except MissingApiKeyError as error:
        sys.exit(str(error))


def add_selection_arguments(
    parser: argparse.ArgumentParser, cases_path: Path, interval_seconds: float
) -> None:
    """The --tag, --limit, --interval and --cases flags every turn based eval takes."""
    parser.add_argument("--tag", default=None, help="Only run cases with this tag")
    parser.add_argument(
        "--limit", type=int, default=None, help="Run at most this many cases"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=interval_seconds,
        help="Minimum seconds between turns, to stay within rate limits",
    )
    parser.add_argument("--cases", type=Path, default=cases_path)
