"""Command line entry point: pick a model, then chat with the agent in the terminal."""

import argparse
import sys
import uuid

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from portfolio_copilot.agents.graph import (
    ROUTE_KEY,
    ROUTE_REASON_KEY,
    build_graph,
    get_pending_question,
    get_thread_token_usage,
)
from portfolio_copilot.agents.token_usage import subtract_token_totals
from portfolio_copilot.cli.memory_commands import forget_memory, show_memory
from portfolio_copilot.cli.model_picker import pick_model, pick_router_model
from portfolio_copilot.clients.llm.chat_models import MissingApiKeyError
from portfolio_copilot.clients.tracing import (
    SESSION_ID_METADATA_KEY,
    build_tracing_callbacks,
    is_tracing_enabled,
)
from portfolio_copilot.config import ConversationSettings, LLMProvider, get_settings
from portfolio_copilot.constants import (
    AGENT_NODE,
    CALLBACKS_KEY,
    CONFIGURABLE_KEY,
    MESSAGES_KEY,
    METADATA_KEY,
    RECURSION_LIMIT,
    RECURSION_LIMIT_KEY,
    SUMMARIZE_NODE,
    SUPERVISOR_NODE,
    THREAD_ID_KEY,
    USER_ID_KEY,
)
from portfolio_copilot.lifecycle import close_resources
from portfolio_copilot.models.agents.token_usage import TokenTotals
from portfolio_copilot.models.llm.model_options import ModelChoice
from portfolio_copilot.repositories.conversations.checkpoints import get_checkpointer
from portfolio_copilot.repositories.market.tables import init_market_tables
from portfolio_copilot.repositories.memory.store import get_memory_store
from portfolio_copilot.services.llm.model_selection import (
    build_model_choice,
    build_provider_label,
    create_chat_model,
    create_router_llm,
    resolve_router_choice,
)

EXIT_COMMANDS = {"exit", "quit"}

MESSAGES_STREAM = "messages"
UPDATES_STREAM = "updates"
STREAM_MODES = [MESSAGES_STREAM, UPDATES_STREAM]
STREAM_VERSION = "v2"
PART_TYPE_KEY = "type"
PART_DATA_KEY = "data"
NODE_METADATA_KEY = "langgraph_node"


AI_PREFIX = "AI: "
USER_PROMPT = "\nYou: "
TOOL_CALL_NOTE = "  [calling {name}]"
ROUTE_NOTE = "  [route: {route}. {reason}]"
MODEL_NOTE = "Model: {provider} {model}"
ROUTER_NOTE = "Router: {provider} {model}"
THREAD_NOTE = "Thread: {thread_id}\n"
TRACING_NOTE = "Tracing: {base_url}"
SAVED_NOTE = "\nConversation saved. Continue with --thread {thread_id}"
SUMMARY_NOTE = "  [summarised {count} earlier messages to keep the thread short]"
TOKEN_NOTE = (
    "  [tokens: this turn {turn[input_tokens]:,} in / {turn[output_tokens]:,} out, "
    "thread {thread[input_tokens]:,} in / {thread[output_tokens]:,} out]"
)


def _parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Portfolio research copilot")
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
    parser.add_argument(
        "--router-provider",
        type=LLMProvider,
        choices=list(LLMProvider),
        default=settings.llm.router_provider,
        help="Provider for the supervisor's routing. Defaults to --provider",
    )
    parser.add_argument(
        "--router-model",
        default=settings.llm.router_model,
        help="Model for the supervisor's routing. Defaults to the agents' model",
    )
    parser.add_argument(
        "--pick-model",
        action="store_true",
        help="Choose the agents' and the router's models from the providers' live lists",
    )
    parser.add_argument(
        "--summary-trigger-tokens",
        type=int,
        default=settings.conversation.summary_trigger_tokens,
        help="Summarise older messages once the thread passes this many tokens",
    )
    parser.add_argument(
        "--summary-keep-messages",
        type=int,
        default=settings.conversation.summary_keep_messages,
        help="Newest messages kept word for word when summarising",
    )
    parser.add_argument(
        "--thread",
        default=None,
        help="Conversation id to continue. Omit to start a new one",
    )
    parser.add_argument(
        "--user",
        default=settings.memory.user_id,
        help="Whose memories to use. Facts saved for a user are shared by all their threads",
    )
    memory_commands = parser.add_mutually_exclusive_group()
    memory_commands.add_argument(
        "--show-memory",
        action="store_true",
        help="Print what is saved for --user, then exit",
    )
    memory_commands.add_argument(
        "--forget-memory",
        action="store_true",
        help="Delete what is saved for --user, then exit",
    )
    return parser.parse_args()


def _build_config(
    thread_id: str, user_id: str, recursion_limit: int = RECURSION_LIMIT
) -> RunnableConfig:
    return {
        CONFIGURABLE_KEY: {THREAD_ID_KEY: thread_id, USER_ID_KEY: user_id},
        RECURSION_LIMIT_KEY: recursion_limit,
        CALLBACKS_KEY: build_tracing_callbacks(),
        # One Langfuse session per thread, so a conversation reads in order.
        METADATA_KEY: {SESSION_ID_METADATA_KEY: thread_id},
    }


def _stream_turn(app: CompiledStateGraph, graph_input, config: RunnableConfig) -> str:
    """Run the graph until it pauses, printing AI text and tool calls live. Returns the last AI text."""
    last_ai_text = ""
    current_message_id = None

    # Subgraphs on, so tool calls inside the agent subgraphs show up too.
    for part in app.stream(
        graph_input,
        config,
        stream_mode=STREAM_MODES,
        version=STREAM_VERSION,
        subgraphs=True,
    ):
        if part[PART_TYPE_KEY] == MESSAGES_STREAM:
            message, metadata = part[PART_DATA_KEY]
            if metadata.get(NODE_METADATA_KEY) != AGENT_NODE or not message.text:
                continue
            if message.id != current_message_id:
                if current_message_id is not None:
                    print()
                current_message_id, last_ai_text = message.id, ""
                print(AI_PREFIX, end="")
            print(message.text, end="", flush=True)
            last_ai_text += message.text

        elif part[PART_TYPE_KEY] == UPDATES_STREAM:
            summarize_update = part[PART_DATA_KEY].get(SUMMARIZE_NODE)
            if summarize_update:
                print(SUMMARY_NOTE.format(count=len(summarize_update[MESSAGES_KEY])))
                continue
            supervisor_update = part[PART_DATA_KEY].get(SUPERVISOR_NODE)
            if supervisor_update:
                print(
                    ROUTE_NOTE.format(
                        route=supervisor_update[ROUTE_KEY],
                        reason=supervisor_update[ROUTE_REASON_KEY],
                    )
                )
                continue
            agent_update = part[PART_DATA_KEY].get(AGENT_NODE)
            if not agent_update:
                continue
            for message in agent_update[MESSAGES_KEY]:
                for tool_call in getattr(message, "tool_calls", []):
                    # End the streamed line before the tool note.
                    if current_message_id is not None:
                        print()
                        current_message_id = None
                    print(TOOL_CALL_NOTE.format(name=tool_call["name"]))

    if current_message_id is not None:
        print()
    return last_ai_text


def _print_token_usage(before: TokenTotals, after: TokenTotals) -> None:
    """This turn's tokens and the thread's running total."""
    print(TOKEN_NOTE.format(turn=subtract_token_totals(after, before), thread=after))


def _stream_turn_with_usage(
    app: CompiledStateGraph, graph_input, config: RunnableConfig
) -> str:
    """Stream one turn, then print the tokens it used."""
    tokens_before = get_thread_token_usage(app, config)
    streamed_text = _stream_turn(app, graph_input, config)
    _print_token_usage(tokens_before, get_thread_token_usage(app, config))
    return streamed_text


def _print_models(main_choice: ModelChoice, router_choice: ModelChoice) -> None:
    """The agents' model, plus the router's when it is a different one."""
    print(
        MODEL_NOTE.format(
            provider=build_provider_label(main_choice.provider), model=main_choice.model
        )
    )
    if router_choice != main_choice:
        print(
            ROUTER_NOTE.format(
                provider=build_provider_label(router_choice.provider),
                model=router_choice.model,
            )
        )


def _run_memory_command(args: argparse.Namespace) -> None:
    try:
        if args.show_memory:
            show_memory(args.user)
        else:
            forget_memory(args.user)
    finally:
        close_resources()


def main() -> None:
    args = _parse_args()
    if args.show_memory or args.forget_memory:
        _run_memory_command(args)
        return

    try:
        if args.pick_model:
            main_choice = pick_model()
            router_choice = pick_router_model(main_choice)
        else:
            main_choice = build_model_choice(args.provider, args.model)
            router_choice = resolve_router_choice(
                main_choice, args.router_provider, args.router_model
            )
        llm = create_chat_model(main_choice)
        router_llm = create_router_llm(llm, main_choice, router_choice)
    except MissingApiKeyError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit()

    init_market_tables()
    checkpointer = get_checkpointer()
    conversation = ConversationSettings(
        summary_trigger_tokens=args.summary_trigger_tokens,
        summary_keep_messages=args.summary_keep_messages,
    )
    app = build_graph(llm, checkpointer, get_memory_store(), router_llm, conversation)

    thread_id = args.thread or str(uuid.uuid4())
    config = _build_config(thread_id, args.user)
    if is_tracing_enabled():
        print(TRACING_NOTE.format(base_url=get_settings().langfuse_base_url))
    _print_models(main_choice, router_choice)
    print(THREAD_NOTE.format(thread_id=thread_id))

    try:
        streamed_text = ""
        if get_pending_question(app, config) is None:
            # Not waiting for the user, so start a new thread or finish an interrupted turn.
            graph_input = None if app.get_state(config).next else {MESSAGES_KEY: []}
            streamed_text = _stream_turn_with_usage(app, graph_input, config)

        while (question := get_pending_question(app, config)) is not None:
            if question.strip() != streamed_text.strip():
                print(f"{AI_PREFIX}{question}")

            user_input = input(USER_PROMPT).strip()
            if user_input.lower() in EXIT_COMMANDS:
                break
            if not user_input:
                # Don't print the same question again.
                streamed_text = question
                continue

            print()
            streamed_text = _stream_turn_with_usage(
                app, Command(resume=user_input), config
            )

    except KeyboardInterrupt:
        print()
    finally:
        print(SAVED_NOTE.format(thread_id=thread_id))
        close_resources()
