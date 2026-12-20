"""Unit tests for the routing eval: scoring with a fake router, and the cases file."""

from itertools import cycle

import pytest
import yaml
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from portfolio_copilot.config import RoutingEvalSettings
from portfolio_copilot.jobs.evals import common as eval_job_common
from portfolio_copilot.jobs.evals import routing as routing_job
from portfolio_copilot.models.agents.routing import Route, RouteDecision
from portfolio_copilot.models.evals.routing import (
    RoutingCase,
    RoutingResult,
    Speaker,
    Turn,
)
from portfolio_copilot.services.evals import common as eval_common
from portfolio_copilot.services.evals.routing import (
    OVERALL_LABEL,
    UNREADABLE_LABEL,
    build_case_messages,
    build_confusion,
    evaluate_cases,
    find_misses,
    parse_routing_cases,
    select_cases,
    summarize_routing,
)
from tests.fakes import FakeToolModel

ANALYSIS_CASE = RoutingCase(
    case_id="funds",
    question="top small cap funds",
    accepted_routes=(Route.ANALYSIS,),
    tags=("single",),
)
GREETING_CASE = RoutingCase(
    case_id="greeting",
    question="hi",
    accepted_routes=(Route.OUT_OF_SCOPE,),
    tags=("out-of-scope",),
)
AMBIGUOUS_CASE = RoutingCase(
    case_id="ambiguous",
    question="exit load of HDFC Flexi Cap",
    accepted_routes=(Route.RULES, Route.BOTH),
)


def _decide(route: Route) -> RouteDecision:
    return RouteDecision(route=route, reason=f"chose {route}")


def _result(case: RoutingCase, *routes: Route | None) -> RoutingResult:
    return RoutingResult(
        case=case,
        decisions=tuple(_decide(route) if route else None for route in routes),
    )


def test_cases_file_is_valid():
    raw_cases = yaml.safe_load(
        RoutingEvalSettings().cases_path.read_text(encoding="utf-8")
    )

    cases = parse_routing_cases(raw_cases)

    assert cases
    for case in cases:
        if case.history:
            assert case.history[-1].speaker == Speaker.ASSISTANT


def test_parse_rejects_repeated_ids():
    raw_case = {"case_id": "same", "question": "q", "accepted_routes": ["rules"]}

    with pytest.raises(ValueError, match="same"):
        parse_routing_cases([raw_case, raw_case])


def test_parse_rejects_unknown_route():
    with pytest.raises(ValidationError):
        parse_routing_cases(
            [{"case_id": "x", "question": "q", "accepted_routes": ["stocks"]}]
        )


def test_parse_rejects_case_without_routes():
    with pytest.raises(ValidationError):
        parse_routing_cases([{"case_id": "x", "question": "q", "accepted_routes": []}])


def test_select_cases_filters_by_tag():
    cases = [ANALYSIS_CASE, GREETING_CASE]

    assert select_cases(cases, None) == cases
    assert select_cases(cases, "single") == [ANALYSIS_CASE]
    assert select_cases(cases, "missing") == []


def test_case_messages_put_history_before_question():
    case = RoutingCase(
        case_id="follow-up",
        question="what about its rolling returns?",
        accepted_routes=(Route.ANALYSIS,),
        history=(
            Turn(speaker=Speaker.USER, text="how did PPFAS do?"),
            Turn(speaker=Speaker.ASSISTANT, text="Here are its numbers."),
        ),
    )

    messages = build_case_messages(case)

    assert [type(message) for message in messages] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
    ]
    assert messages[-1].content == case.question


def test_evaluate_routes_each_case_repeats_times():
    routes = cycle([Route.ANALYSIS, Route.RULES])
    received_questions = []

    def fake_decide_route(messages):
        received_questions.append(messages[-1].content)
        return _decide(next(routes))

    results = evaluate_cases([ANALYSIS_CASE], fake_decide_route, repeats=2)

    assert received_questions == [ANALYSIS_CASE.question] * 2
    assert results[0].correct_count == 1
    assert results[0].is_unstable


def test_any_accepted_route_counts_as_correct():
    result = _result(AMBIGUOUS_CASE, Route.BOTH)

    assert result.is_correct
    assert result.correct_count == 1


def test_false_refusal_only_for_in_scope_cases():
    assert _result(ANALYSIS_CASE, Route.OUT_OF_SCOPE).false_refusal_count == 1
    assert _result(GREETING_CASE, Route.OUT_OF_SCOPE).false_refusal_count == 0


def test_unreadable_output_is_wrong_and_counted():
    result = _result(ANALYSIS_CASE, None)

    assert result.unreadable_count == 1
    assert not result.is_correct


def test_summary_has_overall_then_tags():
    results = [
        _result(ANALYSIS_CASE, Route.OUT_OF_SCOPE),
        _result(GREETING_CASE, Route.OUT_OF_SCOPE),
    ]

    summaries = summarize_routing(results)

    assert [summary.label for summary in summaries] == [
        OVERALL_LABEL,
        "out-of-scope",
        "single",
    ]
    overall = summaries[0]
    assert overall.case_count == 2
    assert overall.accuracy == 0.5
    assert overall.false_refusals == 1
    assert summarize_routing([]) == []


def test_confusion_counts_chosen_routes_per_expected_route():
    results = [
        _result(ANALYSIS_CASE, Route.ANALYSIS, Route.OUT_OF_SCOPE, None),
        _result(GREETING_CASE, Route.OUT_OF_SCOPE),
    ]

    confusion = build_confusion(results)

    assert confusion[Route.ANALYSIS] == {
        Route.ANALYSIS: 1,
        Route.OUT_OF_SCOPE: 1,
        UNREADABLE_LABEL: 1,
    }
    assert confusion[Route.OUT_OF_SCOPE] == {Route.OUT_OF_SCOPE: 1}


def test_misses_include_partly_wrong_cases():
    right = _result(GREETING_CASE, Route.OUT_OF_SCOPE)
    partly_wrong = _result(ANALYSIS_CASE, Route.ANALYSIS, Route.RULES)

    assert find_misses([right, partly_wrong]) == [partly_wrong]


def test_report_shows_misses_with_reasons():
    results = [_result(ANALYSIS_CASE, Route.OUT_OF_SCOPE)]

    summary_text = routing_job.format_summary(summarize_routing(results))
    confusion_text = routing_job.format_confusion(build_confusion(results))
    misses_text = routing_job.format_misses(find_misses(results))

    assert OVERALL_LABEL in summary_text
    assert UNREADABLE_LABEL in confusion_text
    assert ANALYSIS_CASE.case_id in misses_text
    assert f"chose {Route.OUT_OF_SCOPE}" in misses_text
    assert routing_job.format_misses([]) == ""


def test_router_waits_between_calls_not_before_the_first(monkeypatch):
    sleeps = []
    monkeypatch.setattr(eval_common.time, "sleep", sleeps.append)
    monkeypatch.setattr(eval_job_common, "build_tracing_callbacks", list)
    llm = FakeToolModel(
        messages=iter([]),
        route_decisions=cycle([_decide(Route.ANALYSIS)]),
    )
    decide_route = routing_job._build_traced_router(
        llm, run_id="test-run", interval_seconds=5.0
    )

    first = decide_route([HumanMessage(content="q1")])
    decide_route([HumanMessage(content="q2")])

    assert first.route == Route.ANALYSIS
    assert len(sleeps) == 1
    assert 0 < sleeps[0] <= 5.0
