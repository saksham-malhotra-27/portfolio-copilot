"""Unit tests for the supervisor graph, with a fake LLM and an in-memory checkpointer."""

import uuid
from datetime import date, timedelta

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import Field

from portfolio_copilot.agents.graph import build_graph, build_next_nodes
from portfolio_copilot.agents.prompts import FIRST_QUESTION, OUT_OF_SCOPE_REPLY
from portfolio_copilot.agents.supervisor import FALLBACK_REASON, Route, RouteDecision
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.tools import market
from tests.constants import PARAG_PARIKH_FLEXI_CAP_DIRECT
from tests.fakes import FakeToolModel


def _fake_llm(routes: list[RouteDecision | None], *replies: AIMessage) -> FakeToolModel:
    return FakeToolModel(messages=iter(replies), route_decisions=iter(routes))


def _decision(route: Route) -> RouteDecision:
    return RouteDecision(route=route, reason=f"Looks like a {route} question.")


def _new_config() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def _tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def _growth_series(days: int = 800) -> list[PricePoint]:
    start = date(2020, 1, 1)
    return [
        PricePoint(
            price_date=start + timedelta(days=day), price=100 * 1.1 ** (day / 365.25)
        )
        for day in range(days)
    ]


def _ask(app, question: str) -> tuple[dict, dict]:
    """Start a thread, ask one question, and return the result and the config."""
    config = _new_config()
    app.invoke({"messages": []}, config)
    return app.invoke(Command(resume=question), config), config


def test_first_turn_asks_the_first_question():
    app = build_graph(_fake_llm([]), InMemorySaver())
    result = app.invoke({"messages": []}, _new_config())

    assert result["__interrupt__"][0].value["question"] == FIRST_QUESTION


def test_analysis_route_keeps_tool_messages_out_of_shared_state(monkeypatch):
    monkeypatch.setattr(market, "get_mf_history", lambda _code: _growth_series())
    llm = _fake_llm(
        [_decision(Route.ANALYSIS)],
        _tool_call(
            "mutual_fund_performance", {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
        ),
        AIMessage(content="The CAGR is about 10%"),
    )
    app = build_graph(llm, InMemorySaver())

    result, config = _ask(app, "how did this fund do?")

    assert result["__interrupt__"][0].value["question"] == "The CAGR is about 10%"
    state = app.get_state(config).values
    assert state["route"] == Route.ANALYSIS
    assert state["route_reason"] == "Looks like a analysis question."
    assert [type(message) for message in state["messages"]] == [
        HumanMessage,
        AIMessage,
    ]
    assert not any(isinstance(message, ToolMessage) for message in state["messages"])


def test_rules_route_answers_with_the_rules_agent():
    llm = _fake_llm(
        [_decision(Route.RULES)], AIMessage(content="No entry load, clause 10.4")
    )
    app = build_graph(llm, InMemorySaver())

    result, config = _ask(app, "is there an entry load?")

    assert result["__interrupt__"][0].value["question"] == "No entry load, clause 10.4"
    assert app.get_state(config).values["route"] == Route.RULES


def test_both_route_runs_analysis_then_rules():
    llm = _fake_llm(
        [_decision(Route.BOTH)],
        AIMessage(content="Expense ratio is 0.6%"),
        AIMessage(content="That is within the SEBI limit"),
    )
    app = build_graph(llm, InMemorySaver())

    result, config = _ask(app, "is this fund's expense ratio within SEBI limits?")

    assert (
        result["__interrupt__"][0].value["question"] == "That is within the SEBI limit"
    )
    answers = [message.text for message in app.get_state(config).values["messages"]]
    assert answers[1:] == ["Expense ratio is 0.6%", "That is within the SEBI limit"]
    assert app.get_state(config).values["pending_agents"] == []


def test_out_of_scope_replies_without_calling_an_agent():
    # No replies queued, so any agent call would fail.
    app = build_graph(_fake_llm([_decision(Route.OUT_OF_SCOPE)]), InMemorySaver())

    result, _config = _ask(app, "write me a poem")

    assert result["__interrupt__"][0].value["question"] == OUT_OF_SCOPE_REPLY


def test_unreadable_route_falls_back_to_the_general_agent():
    llm = _fake_llm([None], AIMessage(content="General answer"))
    app = build_graph(llm, InMemorySaver())

    result, config = _ask(app, "something odd")

    assert result["__interrupt__"][0].value["question"] == "General answer"
    assert app.get_state(config).values["route"] == "fallback"
    assert app.get_state(config).values["route_reason"] == FALLBACK_REASON


def test_threads_are_kept_separate():
    llm = _fake_llm([_decision(Route.RULES)], AIMessage(content="Answer for thread A"))
    app = build_graph(llm, InMemorySaver())

    _result, thread_a = _ask(app, "question in thread A")
    thread_b = _new_config()

    assert len(app.get_state(thread_a).values["messages"]) == 2
    assert app.get_state(thread_b).values == {}


def test_next_nodes_follow_the_plans():
    next_nodes = build_next_nodes([["analysis_agent", "rules_agent"], ["rules_agent"]])

    assert next_nodes == {"analysis_agent": ("rules_agent",), "rules_agent": ("human",)}


def test_drawn_graph_has_only_real_handoffs():
    edges = {
        (edge.source, edge.target)
        for edge in build_graph(_fake_llm([]), InMemorySaver()).get_graph().edges
    }

    assert ("analysis_agent", "rules_agent") in edges
    assert ("analysis_agent", "human") in edges
    assert ("rules_agent", "analysis_agent") not in edges
    assert ("general_agent", "general_agent") not in edges


class RecordingToolModel(FakeToolModel):
    """Fake model that also keeps every system prompt it was sent."""

    system_prompts: list[str] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.system_prompts.append(messages[0].content)
        return super()._generate(messages, stop, run_manager, **kwargs)


def test_holding_saved_in_one_thread_is_known_in_the_next():
    store = InMemoryStore()
    llm = RecordingToolModel(
        messages=iter(
            [
                _tool_call(
                    "save_holding",
                    {"name": "TCS", "kind": "stock", "identifier": "TCS.NS"},
                ),
                AIMessage(content="Noted: you hold TCS."),
                AIMessage(content="Here is how TCS did."),
            ]
        ),
        route_decisions=iter([_decision(Route.ANALYSIS), _decision(Route.ANALYSIS)]),
    )
    app = build_graph(llm, InMemorySaver(), store)

    first_result, _ = _ask(app, "I own TCS shares")
    second_result, _ = _ask(app, "how are my stocks doing?")

    assert first_result["__interrupt__"][0].value["question"] == "Noted: you hold TCS."
    saved_holding = '"identifier":"TCS.NS"'
    assert saved_holding not in llm.system_prompts[0]
    assert saved_holding in llm.system_prompts[-1]
    assert second_result["__interrupt__"][0].value["question"] == "Here is how TCS did."


def test_separate_router_model_routes_and_agents_model_answers():
    router_llm = _fake_llm([_decision(Route.RULES)])
    agents_llm = _fake_llm([], AIMessage(content="Rule answer."))
    app = build_graph(agents_llm, InMemorySaver(), router_llm=router_llm)

    result, config = _ask(app, "what does SEBI say about expense ratios?")

    assert app.get_state(config).values["route"] == Route.RULES
    assert result["__interrupt__"][0].value["question"] == "Rule answer."
