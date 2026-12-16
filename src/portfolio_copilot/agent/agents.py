"""The specialist agents: each is a tool loop subgraph with its own prompt and tools."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from portfolio_copilot.agent.tools import MARKET_TOOLS, RULES_TOOLS, TOOLS
from portfolio_copilot.constants import (
    AGENT_NODE,
    ANALYSIS_AGENT_NODE,
    GENERAL_AGENT_NODE,
    MESSAGES_KEY,
    RULES_AGENT_NODE,
    TOOLS_NODE,
)

BASE_PROMPT = """You are a research assistant for Indian mutual funds, stocks and SEBI mutual fund rules.
Today's date is {today}.

How you work:
- Never recommend buying, selling or holding anything. Explain the numbers and the
  trade offs clearly, and leave the decision to the user.
- If a tool returns an error, tell the user briefly what went wrong and what they
  could try instead.
- Account for everything the user asked about. If you couldn't find or analyse a
  fund, stock or rule, name it and say why. Never drop it silently.
- Keep answers short and concrete."""

ANALYSIS_RULES = """
- Never calculate returns, risk or any other figure yourself. Always get numbers from
  the tools and quote them as returned. Lead with the key numbers, then explain them.
- When the user names a mutual fund, call search_mutual_funds first to get its scheme
  code. Prefer Direct Growth plans unless asked otherwise, and say which scheme you used.
- Stocks use Yahoo Finance tickers: NSE stocks end in .NS (e.g. TCS.NS), US tickers
  have no suffix (e.g. VOO).
- When comparing investments, use the same period (years) for each so the comparison
  is fair, and say which period you used.
- Explain terms like CAGR, volatility, max drawdown and rolling returns in plain
  language the first time they come up.
- For "top", "best" or "least risky" funds in a category, call rank_mutual_funds
  instead of picking well known names. Say which metric and period the ranking used,
  how many funds were skipped, and that past performance doesn't predict returns."""

REGULATION_RULES = """
- For any question about SEBI rules, circulars or mutual fund regulations, call
  search_sebi_circulars first. Never answer regulatory questions from memory.
- Answer regulatory questions only from the returned passages, and cite the circular
  number and clause for every rule you state.
- Prefer circulars in force today. For questions about past rules, search with
  current_only set to false and say that the rule may since have been replaced.
- If the passages don't answer the question, say you couldn't find it in the
  circulars instead of guessing.
- If an earlier answer in the conversation gave fund numbers, check them against the
  rules you found."""

# Sent privately to an agent that runs after another agent in the same turn.
HANDOFF_PROMPT = (
    "Using the conversation above, answer the part of my last question "
    "that falls in your area."
)


@dataclass(frozen=True)
class AgentSpec:
    """What makes one specialist agent different: its prompt and its tools."""

    prompt: str
    tools: list[BaseTool]


AGENT_SPECS = {
    ANALYSIS_AGENT_NODE: AgentSpec(
        prompt=BASE_PROMPT + ANALYSIS_RULES, tools=MARKET_TOOLS
    ),
    RULES_AGENT_NODE: AgentSpec(
        prompt=BASE_PROMPT + REGULATION_RULES, tools=RULES_TOOLS
    ),
    # Fallback when routing fails, so it can do everything.
    GENERAL_AGENT_NODE: AgentSpec(
        prompt=BASE_PROMPT + ANALYSIS_RULES + REGULATION_RULES, tools=TOOLS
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


def build_agent_subgraph(llm: BaseChatModel, spec: AgentSpec) -> CompiledStateGraph:
    """A private tool loop: the agent calls tools until it can answer."""
    llm_with_tools = llm.bind_tools(spec.tools)

    def _call_agent(state: MessagesState) -> dict:
        """Ask the LLM what to do next: answer, or call tools."""
        system_message = SystemMessage(
            spec.prompt.format(today=date.today().isoformat())
        )
        response = llm_with_tools.invoke([system_message, *state[MESSAGES_KEY]])
        return {MESSAGES_KEY: [response]}

    def _route_after_agent(state: MessagesState) -> str:
        """Run tools if the LLM asked for any, otherwise finish."""
        return TOOLS_NODE if state[MESSAGES_KEY][-1].tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node(AGENT_NODE, _call_agent)
    graph.add_node(TOOLS_NODE, ToolNode(spec.tools, handle_tool_errors=True))
    graph.add_edge(START, AGENT_NODE)
    graph.add_conditional_edges(AGENT_NODE, _route_after_agent, [TOOLS_NODE, END])
    graph.add_edge(TOOLS_NODE, AGENT_NODE)
    return graph.compile()


def build_agent_runner(
    llm: BaseChatModel, spec: AgentSpec
) -> Callable[[list[AnyMessage]], AIMessage]:
    """Run an agent on the shared messages and return only its final answer."""
    subgraph = build_agent_subgraph(llm, spec)

    def _run_agent(messages: list[AnyMessage]) -> AIMessage:
        result = subgraph.invoke({MESSAGES_KEY: build_agent_input(messages)})
        return result[MESSAGES_KEY][-1]

    return _run_agent
