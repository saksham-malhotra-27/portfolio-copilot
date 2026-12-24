"""Unit tests for folding long threads into a summary, and for counting tokens, with fakes."""

import uuid

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from portfolio_copilot.agents.graph import build_graph, get_thread_token_usage
from portfolio_copilot.agents.summarizer import (
    build_summarizer,
    find_fold_point,
    format_summary_note,
)
from portfolio_copilot.agents.supervisor import build_router_call
from portfolio_copilot.agents.token_usage import (
    add_token_totals,
    count_message_tokens,
    subtract_token_totals,
)
from portfolio_copilot.config import ConversationSettings
from portfolio_copilot.models.agents.routing import Route, RouteDecision
from tests.fakes import FakeToolModel

ANALYSIS = RouteDecision(route=Route.ANALYSIS, reason="Fund numbers.")
SUMMARISE_EVERYTHING = ConversationSettings(
    summary_trigger_tokens=1, summary_keep_messages=1
)


def _usage(input_tokens: int, output_tokens: int) -> dict:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _answer(text: str, input_tokens: int = 0, output_tokens: int = 0) -> AIMessage:
    return AIMessage(content=text, usage_metadata=_usage(input_tokens, output_tokens))


def _thread(*texts: str) -> list:
    """Alternating user and assistant messages with ids, as the graph stores them."""
    message_types = [HumanMessage, AIMessage]
    return [
        message_types[index % 2](content=text, id=f"m{index}")
        for index, text in enumerate(texts)
    ]


# token counting


def test_token_totals_add_and_subtract_and_treat_empty_as_zero():
    total = add_token_totals({}, {"input_tokens": 10, "output_tokens": 2})
    total = add_token_totals(total, None)

    assert total == {"input_tokens": 10, "output_tokens": 2}
    assert subtract_token_totals(total, {}) == total


def test_messages_without_usage_count_as_zero():
    messages = [HumanMessage("hi"), _answer("a", 100, 20), AIMessage("b"), None]

    assert count_message_tokens(messages) == {"input_tokens": 100, "output_tokens": 20}


def test_router_call_counts_the_raw_message_tokens():
    class FakeRouterModel(GenericFakeChatModel):
        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(
                lambda _messages: {"parsed": ANALYSIS, "raw": _answer("", 300, 15)}
            )

    call = build_router_call(FakeRouterModel(messages=iter([])))(
        [HumanMessage("q")], ""
    )

    assert call.decision == ANALYSIS
    assert call.token_usage == {"input_tokens": 300, "output_tokens": 15}


# summarising


def test_fold_point_backs_up_so_kept_messages_start_with_the_user():
    messages = _thread("q1", "a1", "q2", "a2", "q3", "a3")

    # Keeping 3 would start on "a2", so "q2" is kept too.
    assert find_fold_point(messages, keep_messages=3) == 2
    assert find_fold_point(messages, keep_messages=10) == 0


def test_short_thread_is_left_alone():
    summarize = build_summarizer(
        GenericFakeChatModel(messages=iter([])), ConversationSettings()
    )

    assert summarize({"messages": _thread("q1", "a1", "q2")}) == {}


def test_long_thread_folds_old_messages_into_the_summary():
    llm = GenericFakeChatModel(messages=iter([_answer("User asked about q1.", 50, 8)]))
    summarize = build_summarizer(llm, SUMMARISE_EVERYTHING)

    update = summarize({"messages": _thread("q1", "a1", "q2"), "summary": ""})

    assert update["summary"] == "User asked about q1."
    assert [type(message) for message in update["messages"]] == [RemoveMessage] * 2
    assert [message.id for message in update["messages"]] == ["m0", "m1"]
    assert update["token_usage"] == {"input_tokens": 50, "output_tokens": 8}


def test_summary_note_is_empty_without_a_summary():
    assert format_summary_note("") == ""
    assert "Earlier facts." in format_summary_note("Earlier facts.")


# the whole graph


def _ask(app, config: dict, question: str) -> dict:
    return app.invoke(Command(resume=question), config)


def test_graph_sums_tokens_across_turns_and_summarises_long_threads():
    llm = FakeToolModel(
        messages=iter(
            [
                _answer("First answer", 100, 20),
                _answer("Summary of the first turn.", 40, 6),
                _answer("Second answer", 120, 25),
            ]
        ),
        route_decisions=iter([ANALYSIS, ANALYSIS]),
    )
    app = build_graph(llm, InMemorySaver(), conversation=SUMMARISE_EVERYTHING)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    app.invoke({"messages": []}, config)

    _ask(app, config, "first question")
    assert get_thread_token_usage(app, config) == {
        "input_tokens": 100,
        "output_tokens": 20,
    }

    _ask(app, config, "second question")
    state = app.get_state(config).values
    assert state["summary"] == "Summary of the first turn."
    assert [message.text for message in state["messages"]] == [
        "second question",
        "Second answer",
    ]
    assert get_thread_token_usage(app, config) == {
        "input_tokens": 260,
        "output_tokens": 51,
    }


def test_new_thread_has_no_tokens():
    app = build_graph(FakeToolModel(messages=iter([])), InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    assert get_thread_token_usage(app, config) == {
        "input_tokens": 0,
        "output_tokens": 0,
    }
