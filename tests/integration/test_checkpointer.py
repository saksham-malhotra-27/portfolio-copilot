"""Integration test: conversations survive a restart with the real Postgres checkpointer."""

import uuid

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from portfolio_copilot.agents.graph import build_graph
from portfolio_copilot.agents.supervisor import Route, RouteDecision
from portfolio_copilot.repositories.conversations.checkpoints import get_checkpointer
from portfolio_copilot.repositories.pool import get_pool
from tests.fakes import FakeToolModel

pytestmark = pytest.mark.integration

LANGGRAPH_TABLES = {
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoint_migrations",
}


def test_setup_creates_langgraph_tables():
    get_checkpointer()
    with get_pool().connection() as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        ).fetchall()
    assert LANGGRAPH_TABLES <= {name for (name,) in rows}


def test_conversation_survives_restart():
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}

    first_run = build_graph(
        FakeToolModel(
            messages=iter([AIMessage(content="first answer")]),
            route_decisions=iter(
                [RouteDecision(route=Route.ANALYSIS, reason="Asks about a fund.")]
            ),
        ),
        get_checkpointer(),
    )
    first_run.invoke({"messages": []}, config)
    first_run.invoke(Command(resume="first question"), config)

    # a new app object, like restarting the program, with the same thread id
    second_run = build_graph(FakeToolModel(messages=iter([])), get_checkpointer())
    state = second_run.get_state(config)

    assert [message.content for message in state.values["messages"]] == [
        "first question",
        "first answer",
    ]
    assert state.next == ("human",)  # paused, waiting for the next message
