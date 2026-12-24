"""The app graph: a supervisor routes each question to specialist agent subgraphs."""

from collections.abc import Callable
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command, interrupt

from portfolio_copilot.agents.prompts import FIRST_QUESTION, OUT_OF_SCOPE_REPLY
from portfolio_copilot.agents.summarizer import NO_SUMMARY, build_summarizer
from portfolio_copilot.agents.supervisor import (
    FALLBACK_PLAN,
    FALLBACK_REASON,
    FALLBACK_ROUTE,
    ROUTE_PLANS,
    build_router_call,
)
from portfolio_copilot.agents.token_usage import add_token_totals
from portfolio_copilot.agents.workers import AGENT_SPECS, AgentRun, build_agent_runner
from portfolio_copilot.config import ConversationSettings, get_settings
from portfolio_copilot.constants import (
    HUMAN_NODE,
    MESSAGES_KEY,
    OUT_OF_SCOPE_NODE,
    QUESTION_KEY,
    SUMMARIZE_NODE,
    SUMMARY_KEY,
    SUPERVISOR_NODE,
    TOKEN_USAGE_KEY,
)
from portfolio_copilot.models.agents.token_usage import TokenTotals

ROUTE_KEY = "route"
ROUTE_REASON_KEY = "route_reason"
PENDING_AGENTS_KEY = "pending_agents"

# Every agent order a turn can follow.
ALL_PLANS = [*ROUTE_PLANS.values(), FALLBACK_PLAN]


class CopilotState(MessagesState):
    """Shared state: the conversation, its running summary, this turn's routing and tokens."""

    # Older messages folded into prose once the thread grew long.
    summary: str
    # Tokens every LLM call in the thread used, summed by the reducer.
    token_usage: Annotated[TokenTotals, add_token_totals]
    route: str
    # The supervisor's one line reason, kept for debugging and routing evals.
    route_reason: str
    # Agents still to run this turn, in order.
    pending_agents: list[str]


def get_pending_question(app: CompiledStateGraph, config: RunnableConfig) -> str | None:
    """The question the thread is paused on, or None if it isn't waiting for the user."""
    for task in app.get_state(config).tasks:
        for interrupt_item in task.interrupts:
            return interrupt_item.value[QUESTION_KEY]
    return None


def get_thread_token_usage(
    app: CompiledStateGraph, config: RunnableConfig
) -> TokenTotals:
    """Tokens the thread has used so far, zero for a new thread."""
    usage = app.get_state(config).values.get(TOKEN_USAGE_KEY)
    return add_token_totals(usage, None)


def build_next_nodes(plans: list[list[str]]) -> dict[str, tuple[str, ...]]:
    """For each worker node, the nodes that can follow it in some plan."""
    next_nodes: dict[str, set[str]] = {}
    for plan in plans:
        for current_node, following_node in zip(plan, [*plan[1:], HUMAN_NODE]):
            next_nodes.setdefault(current_node, set()).add(following_node)
    return {node: tuple(sorted(nodes)) for node, nodes in next_nodes.items()}


def _go_to_next(pending_agents: list[str], update: dict) -> Command:
    """Run the next pending agent, or hand back to the user when none are left."""
    next_node, *remaining_agents = pending_agents or [HUMAN_NODE]
    return Command(
        goto=next_node, update={**update, PENDING_AGENTS_KEY: remaining_agents}
    )


def _build_worker_node(
    run_agent: Callable[[list[AnyMessage], str], AgentRun],
) -> Callable[[CopilotState], Command]:
    """A node that runs one agent and writes only its final answer to the shared messages."""

    def _run_worker(state: CopilotState) -> Command:
        run = run_agent(state[MESSAGES_KEY], state.get(SUMMARY_KEY) or NO_SUMMARY)
        return _go_to_next(
            state.get(PENDING_AGENTS_KEY, []),
            {MESSAGES_KEY: [run.answer], TOKEN_USAGE_KEY: run.token_usage},
        )

    return _run_worker


def build_graph(
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver,
    store: BaseStore | None = None,
    router_llm: BaseChatModel | None = None,
    conversation: ConversationSettings | None = None,
) -> CompiledStateGraph:
    """Compile the app graph for this model, saving every step with the checkpointer.

    With a store, the agents remember user facts across threads. Without a router_llm,
    the supervisor routes and summarises with the agents' model. Conversation settings
    default to the configured ones.
    """
    helper_llm = router_llm or llm
    call_router = build_router_call(helper_llm)
    summarize = build_summarizer(
        helper_llm, conversation or get_settings().conversation
    )

    def _ask_human(state: CopilotState) -> dict:
        """Pause and wait for the user, showing the AI's last reply as the prompt."""
        messages = state[MESSAGES_KEY]
        question = messages[-1].text if messages else FIRST_QUESTION
        answer = interrupt({QUESTION_KEY: question})
        return {MESSAGES_KEY: [HumanMessage(content=answer)]}

    def _supervise(state: CopilotState) -> Command:
        """Pick the route for the user's question and start its first agent."""
        router_call = call_router(
            state[MESSAGES_KEY], state.get(SUMMARY_KEY) or NO_SUMMARY
        )
        decision = router_call.decision
        token_update = {TOKEN_USAGE_KEY: router_call.token_usage}
        if decision is None:
            return _go_to_next(
                FALLBACK_PLAN,
                {
                    ROUTE_KEY: FALLBACK_ROUTE,
                    ROUTE_REASON_KEY: FALLBACK_REASON,
                    **token_update,
                },
            )
        return _go_to_next(
            ROUTE_PLANS[decision.route],
            {
                ROUTE_KEY: decision.route.value,
                ROUTE_REASON_KEY: decision.reason,
                **token_update,
            },
        )

    def _decline(state: CopilotState) -> Command:
        """Explain what the assistant covers, without calling the LLM."""
        return _go_to_next(
            state.get(PENDING_AGENTS_KEY, []),
            {MESSAGES_KEY: [AIMessage(content=OUT_OF_SCOPE_REPLY)]},
        )

    next_nodes = build_next_nodes(ALL_PLANS)
    first_nodes = tuple(sorted({plan[0] for plan in ALL_PLANS}))

    graph = StateGraph(CopilotState)
    graph.add_node(HUMAN_NODE, _ask_human)
    graph.add_node(SUMMARIZE_NODE, summarize)
    graph.add_node(SUPERVISOR_NODE, _supervise, destinations=first_nodes)
    graph.add_node(
        OUT_OF_SCOPE_NODE, _decline, destinations=next_nodes[OUT_OF_SCOPE_NODE]
    )
    for agent_node, spec in AGENT_SPECS.items():
        graph.add_node(
            agent_node,
            _build_worker_node(build_agent_runner(llm, spec)),
            destinations=next_nodes[agent_node],
        )
    graph.add_edge(START, HUMAN_NODE)
    graph.add_edge(HUMAN_NODE, SUMMARIZE_NODE)
    graph.add_edge(SUMMARIZE_NODE, SUPERVISOR_NODE)

    return graph.compile(checkpointer=checkpointer, store=store)
