"""Unit tests for the memory tools, run through a ToolNode with an in-memory store."""

import time

from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from portfolio_copilot.models.memory.profile import RiskAppetite
from portfolio_copilot.services.memory.profile import load_profile
from portfolio_copilot.tools import memory as tools_memory
from portfolio_copilot.tools.memory import MEMORY_UNAVAILABLE_MESSAGE
from portfolio_copilot.tools.toolsets import MEMORY_TOOLS

USER_ID = "asha"
# Long enough that parallel calls overlap between loading and saving.
SLOW_LOAD_SECONDS = 0.05


def _run_tool_calls(store, tool_calls: list[dict]) -> list:
    """Send tool calls in one AI message, the way an agent would, and return the tool messages."""
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode(MEMORY_TOOLS, handle_tool_errors=True))
    graph.add_edge(START, "tools")
    app = graph.compile(store=store)
    call = AIMessage(content="", tool_calls=tool_calls)
    result = app.invoke({"messages": [call]}, {"configurable": {"user_id": USER_ID}})
    return result["messages"][1:]


def _run_tool(store, name: str, args: dict):
    """Call one memory tool and return its tool message."""
    return _run_tool_calls(store, [{"name": name, "args": args, "id": "call_1"}])[0]


def test_save_details_and_holding_reach_the_store():
    store = InMemoryStore()

    _run_tool(store, "save_user_details", {"name": "Asha", "risk_appetite": "low"})
    _run_tool(
        store,
        "save_holding",
        {"name": "TCS", "kind": "stock", "identifier": "TCS.NS"},
    )

    profile = load_profile(store, USER_ID)
    assert profile.name == "Asha"
    assert profile.risk_appetite == RiskAppetite.LOW
    assert [holding.identifier for holding in profile.holdings] == ["TCS.NS"]


def test_remove_unknown_holding_returns_an_error_to_the_agent():
    message = _run_tool(InMemoryStore(), "remove_holding", {"query": "infosys"})

    assert message.status == "error"
    assert "No saved holding" in message.content


def test_preference_tools_add_and_remove():
    store = InMemoryStore()

    _run_tool(store, "save_preference", {"preference": "Use tables for comparisons"})
    assert load_profile(store, USER_ID).preferences == ["Use tables for comparisons"]

    _run_tool(store, "remove_preference", {"query": "tables"})
    assert load_profile(store, USER_ID).preferences == []


def test_tools_fail_cleanly_without_a_store():
    message = _run_tool(None, "save_preference", {"preference": "short"})

    assert message.status == "error"
    assert MEMORY_UNAVAILABLE_MESSAGE in message.content


def test_parallel_tool_calls_keep_every_change(monkeypatch):
    """Agents send several memory calls in one step, and ToolNode runs them in parallel."""
    load_slowly = tools_memory.load_profile

    def _slow_load(store, user_id):
        profile = load_slowly(store, user_id)
        time.sleep(SLOW_LOAD_SECONDS)
        return profile

    monkeypatch.setattr(tools_memory, "load_profile", _slow_load)
    store = InMemoryStore()
    calls = [
        {"name": "save_holding", "args": {"name": name, "kind": "stock"}, "id": name}
        for name in ["TCS", "Infosys", "HDFC Bank"]
    ]
    calls.append(
        {"name": "save_preference", "args": {"preference": "short"}, "id": "pref"}
    )

    _run_tool_calls(store, calls)

    profile = load_profile(store, USER_ID)
    assert sorted(holding.name for holding in profile.holdings) == [
        "HDFC Bank",
        "Infosys",
        "TCS",
    ]
    assert profile.preferences == ["short"]
