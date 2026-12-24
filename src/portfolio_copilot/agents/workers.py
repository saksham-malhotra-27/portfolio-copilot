"""The specialist agents: each is a tool loop subgraph with its own prompt and tools."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from portfolio_copilot.agents.prompts import (
    ANALYSIS_RULES,
    BASE_PROMPT,
    HANDOFF_PROMPT,
    MEMORY_RULES,
    PROFILE_PROMPT,
    REGULATION_RULES,
)
from portfolio_copilot.agents.summarizer import NO_SUMMARY, format_summary_note
from portfolio_copilot.agents.token_usage import count_message_tokens
from portfolio_copilot.constants import (
    AGENT_NODE,
    ANALYSIS_AGENT_NODE,
    GENERAL_AGENT_NODE,
    MESSAGES_KEY,
    RULES_AGENT_NODE,
    SUMMARY_KEY,
    TOOLS_NODE,
)
from portfolio_copilot.models.agents.token_usage import TokenTotals
from portfolio_copilot.services.memory.profile import (
    format_profile,
    get_user_id,
    load_profile,
)
from portfolio_copilot.tools.toolsets import (
    MARKET_TOOLS,
    MEMORY_TOOLS,
    RULES_TOOLS,
    TOOLS,
)

NO_PROFILE_PROMPT = ""


class AgentState(MessagesState):
    """An agent's private tool loop, plus the thread summary for its system prompt."""

    summary: str


@dataclass(frozen=True)
class AgentRun:
    """One agent run: its final answer and the tokens all its LLM calls used."""

    answer: AIMessage
    token_usage: TokenTotals


@dataclass(frozen=True)
class AgentSpec:
    """What makes one specialist agent different: its prompt and its tools."""

    prompt: str
    tools: list[BaseTool]


AGENT_SPECS = {
    ANALYSIS_AGENT_NODE: AgentSpec(
        prompt=BASE_PROMPT + ANALYSIS_RULES + MEMORY_RULES,
        tools=[*MARKET_TOOLS, *MEMORY_TOOLS],
    ),
    RULES_AGENT_NODE: AgentSpec(
        prompt=BASE_PROMPT + REGULATION_RULES + MEMORY_RULES,
        tools=[*RULES_TOOLS, *MEMORY_TOOLS],
    ),
    # Fallback when routing fails, so it can do everything.
    GENERAL_AGENT_NODE: AgentSpec(
        prompt=BASE_PROMPT + ANALYSIS_RULES + REGULATION_RULES + MEMORY_RULES,
        tools=TOOLS,
    ),
}


def select_conversation(messages: list[AnyMessage]) -> list[AnyMessage]:
    """User questions and final answers only, without tool calls and tool results."""
    return [
        message
        for message in messages
        if isinstance(message, HumanMessage)
        or (isinstance(message, AIMessage) and not message.tool_calls and message.text)
    ]


def build_agent_input(messages: list[AnyMessage]) -> list[AnyMessage]:
    """The conversation an agent starts from, ending on a user turn."""
    conversation = select_conversation(messages)
    if conversation and not isinstance(conversation[-1], HumanMessage):
        return [*conversation, HumanMessage(content=HANDOFF_PROMPT)]
    return conversation


def build_profile_prompt(store: BaseStore | None, config: RunnableConfig) -> str:
    """The saved user profile for the system prompt, or nothing when memory is off or empty."""
    if store is None:
        return NO_PROFILE_PROMPT
    profile = load_profile(store, get_user_id(config))
    if profile.is_empty:
        return NO_PROFILE_PROMPT
    return PROFILE_PROMPT.format(profile=format_profile(profile))


def build_agent_subgraph(llm: BaseChatModel, spec: AgentSpec) -> CompiledStateGraph:
    """A private tool loop: the agent calls tools until it can answer."""
    llm_with_tools = llm.bind_tools(spec.tools)

    def _call_agent(
        state: AgentState, config: RunnableConfig, runtime: Runtime
    ) -> dict:
        """Ask the LLM what to do next: answer, or call tools."""
        system_prompt = spec.prompt.format(today=date.today().isoformat())
        system_message = SystemMessage(
            system_prompt
            + build_profile_prompt(runtime.store, config)
            + format_summary_note(state.get(SUMMARY_KEY) or NO_SUMMARY)
        )
        response = llm_with_tools.invoke([system_message, *state[MESSAGES_KEY]])
        return {MESSAGES_KEY: [response]}

    def _route_after_agent(state: AgentState) -> str:
        """Run tools if the LLM asked for any, otherwise finish."""
        return TOOLS_NODE if state[MESSAGES_KEY][-1].tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node(AGENT_NODE, _call_agent)
    graph.add_node(TOOLS_NODE, ToolNode(spec.tools, handle_tool_errors=True))
    graph.add_edge(START, AGENT_NODE)
    graph.add_conditional_edges(AGENT_NODE, _route_after_agent, [TOOLS_NODE, END])
    graph.add_edge(TOOLS_NODE, AGENT_NODE)
    return graph.compile()


def build_agent_runner(
    llm: BaseChatModel, spec: AgentSpec
) -> Callable[[list[AnyMessage], str], AgentRun]:
    """Run an agent on the shared messages and the thread summary, keeping its final answer."""
    subgraph = build_agent_subgraph(llm, spec)

    def _run_agent(messages: list[AnyMessage], summary: str) -> AgentRun:
        agent_input = build_agent_input(messages)
        result = subgraph.invoke({MESSAGES_KEY: agent_input, SUMMARY_KEY: summary})
        loop_messages = result[MESSAGES_KEY][len(agent_input) :]
        return AgentRun(
            answer=result[MESSAGES_KEY][-1],
            token_usage=count_message_tokens(loop_messages),
        )

    return _run_agent
