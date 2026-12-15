"""The agent graph: a loop of human, agent and tools nodes, saved by the checkpointer."""

from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from portfolio_copilot.agent.tools import TOOLS
from portfolio_copilot.constants import (
    AGENT_NODE,
    HUMAN_NODE,
    MESSAGES_KEY,
    QUESTION_KEY,
    TOOLS_NODE,
)

SYSTEM_PROMPT = """You are a research assistant for Indian mutual funds, stocks and SEBI mutual fund rules.
Today's date is {today}.

How you work:
- Never recommend buying, selling or holding anything. Explain the numbers and the
  trade offs clearly, and leave the decision to the user.
- Never calculate returns, risk or any other figure yourself. Always get numbers from
  the tools and quote them as returned.
- When the user names a mutual fund, call search_mutual_funds first to get its scheme
  code. Prefer Direct Growth plans unless asked otherwise, and say which scheme you used.
- Stocks use Yahoo Finance tickers: NSE stocks end in .NS (e.g. TCS.NS), US tickers
  have no suffix (e.g. VOO).
- When comparing investments, use the same period (years) for each so the comparison
  is fair, and say which period you used.
- Explain terms like CAGR, volatility, max drawdown and rolling returns in plain
  language the first time they come up.
- For any question about SEBI rules, circulars or mutual fund regulations, call
  search_sebi_circulars first. Never answer regulatory questions from memory.
- Answer regulatory questions only from the returned passages, and cite the circular
  number and clause for every rule you state.
- Prefer circulars in force today. For questions about past rules, search with
  current_only set to false and say that the rule may since have been replaced.
- If the passages don't answer the question, say you couldn't find it in the
  circulars instead of guessing.
- If a tool returns an error, tell the user briefly what went wrong and what they
  could try instead.
- Keep answers short and concrete. Lead with the key numbers, then explain them."""

FIRST_QUESTION = "What would you like to research?"


def build_graph(
    llm: BaseChatModel, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """Compile the agent graph for this model, saving every step with the checkpointer."""
    llm_with_tools = llm.bind_tools(TOOLS)

    def _ask_human(state: MessagesState) -> dict:
        """Pause and wait for the user, showing the AI's last reply as the prompt."""
        messages = state[MESSAGES_KEY]
        question = messages[-1].text if messages else FIRST_QUESTION
        answer = interrupt({QUESTION_KEY: question})
        return {MESSAGES_KEY: [HumanMessage(content=answer)]}

    def _call_agent(state: MessagesState) -> dict:
        """Ask the LLM what to do next: answer, or call tools."""
        system_message = SystemMessage(
            SYSTEM_PROMPT.format(today=date.today().isoformat())
        )
        response = llm_with_tools.invoke([system_message, *state[MESSAGES_KEY]])
        return {MESSAGES_KEY: [response]}

    def _route_after_agent(state: MessagesState) -> str:
        """Run tools if the LLM asked for any, otherwise hand back to the user."""
        return TOOLS_NODE if state[MESSAGES_KEY][-1].tool_calls else HUMAN_NODE

    graph = StateGraph(MessagesState)
    graph.add_node(HUMAN_NODE, _ask_human)
    graph.add_node(AGENT_NODE, _call_agent)
    graph.add_node(TOOLS_NODE, ToolNode(TOOLS, handle_tool_errors=True))
    graph.add_edge(START, HUMAN_NODE)
    graph.add_edge(HUMAN_NODE, AGENT_NODE)
    graph.add_conditional_edges(
        AGENT_NODE, _route_after_agent, [TOOLS_NODE, HUMAN_NODE]
    )
    graph.add_edge(TOOLS_NODE, AGENT_NODE)

    return graph.compile(checkpointer=checkpointer)
