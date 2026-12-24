"""Unit tests for real graph turns in the evals, with a fake model and fake price data."""

from datetime import date, timedelta
from itertools import cycle
from pathlib import Path

import pytest
import yaml
from langchain_core.messages import AIMessage

from portfolio_copilot.evals import answers as answer_evaluation
from portfolio_copilot.evals import memory as memory_evaluation
from portfolio_copilot.evals.answer_checks import CODE_CHECKS
from portfolio_copilot.evals.runner import EvalConversation
from portfolio_copilot.jobs.evals import answers as answers_job
from portfolio_copilot.jobs.evals import memory as memory_job
from portfolio_copilot.jobs.evals.common import format_case_tokens
from portfolio_copilot.models.agents.routing import Route, RouteDecision
from portfolio_copilot.models.evals.answers import (
    AnswerCase,
    AnswerExpectation,
    CheckName,
)
from portfolio_copilot.models.evals.memory import MemoryCase, MemoryStep
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.tools import market
from portfolio_copilot.tools.toolsets import TOOLS
from tests.constants import PARAG_PARIKH_FLEXI_CAP_DIRECT
from tests.fakes import FakeToolModel

USER_ID = "eval-user"
ANALYSIS = RouteDecision(route=Route.ANALYSIS, reason="Fund numbers.")


def _growth_series(days: int = 800) -> list[PricePoint]:
    start = date(2020, 1, 1)
    return [
        PricePoint(
            price_date=start + timedelta(days=day), price=100 * 1.1 ** (day / 365.25)
        )
        for day in range(days)
    ]


def _tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def _conversation(*replies: AIMessage) -> EvalConversation:
    llm = FakeToolModel(messages=iter(replies), route_decisions=cycle([ANALYSIS]))
    return EvalConversation(llm, USER_ID, {}, lambda: None)


def test_turn_records_route_tool_output_and_answer(monkeypatch):
    monkeypatch.setattr(market, "get_mf_history", lambda _code: _growth_series())
    conversation = _conversation(
        _tool_call(
            "mutual_fund_performance", {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
        ),
        AIMessage(content="It grew about 10% a year."),
    )

    turn = conversation.say("main", "how did it do?")

    assert turn.route == Route.ANALYSIS
    assert turn.answer == "It grew about 10% a year."
    assert turn.called_tool_names == {"mutual_fund_performance"}
    output = turn.conversation_outputs_of("mutual_fund_performance")[0]
    assert output["cagr_pct"] > 0


def test_turn_records_tool_errors(monkeypatch):
    def _fail(_ticker):
        raise ValueError("Yahoo is down")

    monkeypatch.setattr(market, "get_stock_history", _fail)
    conversation = _conversation(
        _tool_call("stock_performance", {"ticker": "TCS.NS"}),
        AIMessage(content="I couldn't get TCS data."),
    )

    turn = conversation.say("main", "TCS returns?")

    assert [tool_call.error for tool_call in turn.tool_errors] == ["Yahoo is down"]


def test_answer_case_runs_setup_turns_and_checks(monkeypatch):
    monkeypatch.setattr(market, "get_mf_history", lambda _code: _growth_series())
    conversation = _conversation(
        AIMessage(content="Which period?"),
        _tool_call(
            "mutual_fund_performance", {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
        ),
        AIMessage(content="Parag Parikh grew 99.9% a year."),
    )
    case = AnswerCase(
        case_id="ppfas",
        question="over 2 years",
        setup_turns=("how did Parag Parikh do?",),
        tags=("performance",),
        checks=[CheckName.TOOL_CHOICE, CheckName.NUMBER_SUPPORT, CheckName.COVERAGE],
        expect=AnswerExpectation(
            tools_called=("mutual_fund_performance",), mentions=("Parag Parikh",)
        ),
    )
    checks_by_name = answer_evaluation.build_check_registry(CODE_CHECKS)

    result = answer_evaluation.evaluate_answer_case(case, conversation, checks_by_name)

    statuses = {check.check: check.status for check in result.check_results}
    assert statuses == {
        CheckName.TOOL_CHOICE: "passed",
        CheckName.NUMBER_SUPPORT: "failed",
        CheckName.COVERAGE: "passed",
    }
    summary = answer_evaluation.summarize_answers([result])[0]
    assert summary.check_pass_rates[CheckName.NUMBER_SUPPORT] == 0.0
    assert summary.check_pass_rates[CheckName.GROUNDED] is None
    assert "99.9" in answers_job.format_failures(
        answer_evaluation.find_failures([result])
    )


def test_answer_case_errors_are_reported_not_raised():
    conversation = _conversation()  # the fake model has no replies left
    case = AnswerCase(case_id="broken", question="q", checks=[CheckName.TOOL_CHOICE])

    result = answer_evaluation.evaluate_answer_case(
        case, conversation, answer_evaluation.build_check_registry(CODE_CHECKS)
    )

    assert result.run_error is not None
    assert not result.is_passed


def test_unregistered_checks_fail_before_running():
    case = AnswerCase(case_id="judged", question="q", checks=[CheckName.NO_ADVICE])
    checks_by_name = answer_evaluation.build_check_registry(CODE_CHECKS)

    assert answer_evaluation.needs_judge([case])
    with pytest.raises(ValueError, match="no_advice"):
        answer_evaluation.require_registered_checks([case], checks_by_name)


def test_memory_case_saves_across_threads_and_recalls():
    conversation = _conversation(
        _tool_call(
            "save_holding", {"name": "TCS", "kind": "stock", "identifier": "TCS.NS"}
        ),
        AIMessage(content="Noted: you hold TCS."),
        AIMessage(content="Your TCS holding is a stock."),
    )
    case = MemoryCase(
        case_id="save-and-recall",
        steps=(
            MemoryStep(thread="a", say="I hold TCS"),
            MemoryStep(thread="b", say="what do I hold?"),
        ),
        tags=("recall",),
        expect_profile={"holdings": ["TCS"]},
        expect_recall=("TCS",),
    )

    result = memory_evaluation.evaluate_memory_case(case, conversation)

    assert result.is_passed
    assert [holding.identifier for holding in result.profile.holdings] == ["TCS.NS"]
    summary = memory_evaluation.summarize_memory([result])[0]
    assert summary.profile_accuracy == 1.0
    assert summary.recall_rate == 1.0


def test_memory_case_flags_false_saves():
    conversation = _conversation(
        _tool_call("save_preference", {"preference": "likes index funds"}),
        AIMessage(content="Here are the numbers."),
    )
    case = MemoryCase(
        case_id="no-save",
        steps=(MemoryStep(thread="a", say="CAGR of an index fund?"),),
        expect_empty=True,
    )

    result = memory_evaluation.evaluate_memory_case(case, conversation)

    assert result.is_false_save
    assert memory_evaluation.summarize_memory([result])[0].false_saves == 1
    assert "expected nothing saved" in memory_job.format_failures([result])


def test_case_files_are_valid_and_name_real_tools():
    tool_names = {tool_item.name for tool_item in TOOLS}
    answer_cases = answer_evaluation.parse_answer_cases(
        yaml.safe_load(Path("evals/answer_cases.yaml").read_text(encoding="utf-8"))
    )
    memory_cases = memory_evaluation.parse_memory_cases(
        yaml.safe_load(Path("evals/memory_cases.yaml").read_text(encoding="utf-8"))
    )

    assert answer_cases and memory_cases
    assert {
        tool_name for case in answer_cases for tool_name in case.expect.tools_called
    } <= tool_names


def test_cost_estimate_counts_turns_and_judge_calls():
    cases = [
        AnswerCase(
            case_id="a",
            question="q",
            setup_turns=("earlier",),
            checks=[CheckName.NO_ADVICE, CheckName.COVERAGE],
        )
    ]

    total_calls, turn_count, judge_calls = answers_job.estimate_llm_calls(cases)

    assert (turn_count, judge_calls) == (2, 1)
    assert total_calls == 2 * answers_job.ESTIMATED_LLM_CALLS_PER_TURN + 1


def test_follow_up_may_quote_numbers_from_setup_turns(monkeypatch):
    monkeypatch.setattr(market, "get_mf_history", lambda _code: _growth_series())
    cagr = market.mutual_fund_performance.invoke(
        {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
    )["cagr_pct"]
    conversation = _conversation(
        _tool_call(
            "mutual_fund_performance", {"scheme_code": PARAG_PARIKH_FLEXI_CAP_DIRECT}
        ),
        AIMessage(content="Here are the numbers."),
        AIMessage(content=f"As before, it grew {cagr}% a year."),
    )
    case = AnswerCase(
        case_id="follow-up",
        question="remind me of its CAGR",
        setup_turns=("how did it do?",),
        checks=[CheckName.TOOL_CHOICE, CheckName.NUMBER_SUPPORT],
        expect=AnswerExpectation(tools_called=("mutual_fund_performance",)),
    )

    result = answer_evaluation.evaluate_answer_case(
        case, conversation, answer_evaluation.build_check_registry(CODE_CHECKS)
    )

    statuses = {check.check: check.status for check in result.check_results}
    # Tool choice still looks only at the final turn.
    assert statuses == {
        CheckName.TOOL_CHOICE: "failed",
        CheckName.NUMBER_SUPPORT: "passed",
    }
    assert result.turn.tool_calls == []
    assert len(result.turn.earlier_tool_calls) == 1


def test_turns_and_conversations_record_tokens():
    usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
    conversation = _conversation(
        AIMessage(content="First.", usage_metadata=usage),
        AIMessage(content="Second.", usage_metadata=usage),
    )

    first = conversation.say("main", "q1")
    conversation.say("other", "q2")

    assert (first.input_tokens, first.output_tokens) == (100, 20)
    assert conversation.token_usage == {"input_tokens": 200, "output_tokens": 40}
    assert "(200 in / 40 out tokens)" in format_case_tokens(conversation.token_usage)
