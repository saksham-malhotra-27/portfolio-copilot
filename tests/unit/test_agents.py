"""Unit tests for the agent subgraphs and the router, with fake LLMs."""

from datetime import date, timedelta

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from portfolio_copilot.agents.prompts import HANDOFF_PROMPT
from portfolio_copilot.agents.supervisor import ROUTE_PLANS, Route, build_router
from portfolio_copilot.agents.workers import (
    AGENT_SPECS,
    build_agent_input,
    build_agent_subgraph,
    select_conversation,
)
from portfolio_copilot.constants import ANALYSIS_AGENT_NODE, RULES_AGENT_NODE
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.tools import market
from portfolio_copilot.tools.toolsets import (
    MARKET_TOOLS,
    MEMORY_TOOLS,
    RULES_TOOLS,
    TOOLS,
)
from tests.constants import PARAG_PARIKH_FLEXI_CAP_DIRECT
from tests.fakes import FakeToolModel


class FakeRouterModel(GenericFakeChatModel):
    """Structured output that returns a fixed parse result."""

    parsed: object = None

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _messages: {"parsed": self.parsed})


def _tool_call_message() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "mutual_fund_performance",
                "args": {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT},
                "id": "call_1",
            }
        ],
    )


def test_select_conversation_drops_tool_calls_and_results():
    messages = [
        HumanMessage(content="how did it do?"),
        _tool_call_message(),
        ToolMessage(content="{}", tool_call_id="call_1"),
        AIMessage(content="It did well"),
    ]

    assert select_conversation(messages) == [messages[0], messages[3]]


def test_agent_input_adds_handoff_after_another_agent_answered():
    messages = [HumanMessage(content="question"), AIMessage(content="numbers")]

    agent_input = build_agent_input(messages)

    assert agent_input[:2] == messages
    assert agent_input[-1].content == HANDOFF_PROMPT


def test_agent_input_ends_on_the_user_question():
    messages = [HumanMessage(content="question")]

    assert build_agent_input(messages) == messages


def test_tool_error_is_sent_back_to_the_llm(monkeypatch):
    two_points = [
        PricePoint(price_date=date(2020, 1, 1) + timedelta(days=day), price=100)
        for day in range(2)
    ]
    monkeypatch.setattr(market, "get_mf_history", lambda _code: two_points)
    llm = FakeToolModel(
        messages=iter([_tool_call_message(), AIMessage(content="Not enough data")])
    )
    subgraph = build_agent_subgraph(llm, AGENT_SPECS[ANALYSIS_AGENT_NODE])

    result = subgraph.invoke({"messages": [HumanMessage(content="how did it do?")]})

    tool_message = next(
        message for message in result["messages"] if isinstance(message, ToolMessage)
    )
    assert tool_message.status == "error"
    assert "Not enough price history" in tool_message.content
    assert result["messages"][-1].content == "Not enough data"


def test_each_agent_gets_its_tools_plus_memory():
    assert AGENT_SPECS[ANALYSIS_AGENT_NODE].tools == [*MARKET_TOOLS, *MEMORY_TOOLS]
    assert AGENT_SPECS[RULES_AGENT_NODE].tools == [*RULES_TOOLS, *MEMORY_TOOLS]
    assert TOOLS == [*MARKET_TOOLS, *RULES_TOOLS, *MEMORY_TOOLS]


def test_every_route_has_a_plan_of_known_nodes():
    assert set(ROUTE_PLANS) == set(Route)


def test_router_returns_none_when_output_cannot_be_parsed():
    decide_route = build_router(FakeRouterModel(messages=iter([])))

    assert decide_route([HumanMessage(content="hi")]) is None
