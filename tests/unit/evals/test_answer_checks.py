"""Unit tests for the answer checks, with canned answers and tool outputs."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from portfolio_copilot.evals import answer_checks
from portfolio_copilot.evals.answer_judge import (
    JudgeVerdict,
    build_judge_checks,
)
from portfolio_copilot.models.evals.answers import (
    AnswerCase,
    AnswerExpectation,
    CheckName,
    CheckStatus,
)
from portfolio_copilot.models.evals.runs import ToolCallRecord, TurnRecord

CIRCULAR = "SEBI/HO/IMD/IMD-PoD-1/P/CIR/2025/26"
PERFORMANCE_OUTPUT = {
    "cagr_pct": 18.4321,
    "annualized_volatility_pct": 12.05,
    "max_drawdown_pct": -35.27,
    "is_current": True,
}
PASSAGES = [
    {"circular_number": CIRCULAR, "clause": "4.2", "text": "Gold is valued at..."}
]


def _case(**expect) -> AnswerCase:
    return AnswerCase(
        case_id="case",
        question="question",
        checks=[CheckName.TOOL_CHOICE],
        expect=AnswerExpectation(**expect),
    )


def _turn(answer: str, *tool_calls: ToolCallRecord) -> TurnRecord:
    return TurnRecord(
        question="question", answer=answer, tool_calls=list(tool_calls), seconds=1.0
    )


def _call(name: str, output=None, error: str | None = None) -> ToolCallRecord:
    return ToolCallRecord(name=name, output=output, error=error)


def test_tool_choice_lists_missing_tools():
    check = answer_checks.ToolChoiceCheck()
    case = _case(tools_called=("search_mutual_funds", "mutual_fund_performance"))

    passed = check.run(
        case, _turn("", _call("search_mutual_funds"), _call("mutual_fund_performance"))
    )
    failed = check.run(case, _turn("", _call("search_mutual_funds")))

    assert passed.status == CheckStatus.PASSED
    assert failed.status == CheckStatus.FAILED
    assert "mutual_fund_performance" in failed.reason
    assert check.run(_case(), _turn("")).status == CheckStatus.SKIPPED


def test_number_support_allows_rounding_to_printed_precision():
    check = answer_checks.NumberSupportCheck()
    turn = _turn(
        "CAGR 18.4%, volatility 12%, worst fall 35.27 %.",
        _call("mutual_fund_performance", PERFORMANCE_OUTPUT),
    )

    assert check.run(_case(), turn).status == CheckStatus.PASSED


def test_number_support_flags_figures_not_in_any_tool_output():
    check = answer_checks.NumberSupportCheck()
    turn = _turn(
        "CAGR 18.5% and it beat the index by 3.1%.",
        _call("mutual_fund_performance", PERFORMANCE_OUTPUT),
    )

    result = check.run(_case(), turn)

    assert result.status == CheckStatus.FAILED
    assert "18.5" in result.reason
    assert "3.1" in result.reason


def test_number_support_skips_answers_without_percentages():
    result = answer_checks.NumberSupportCheck().run(_case(), _turn("No data found."))

    assert result.status == CheckStatus.SKIPPED


def test_cited_circulars_skip_dates():
    answer = f"Per {CIRCULAR} clause 4.2, dated 12/03/2025."

    assert answer_checks.find_cited_circulars(answer) == [CIRCULAR]


def test_citation_check_accepts_returned_and_shortened_numbers():
    check = answer_checks.CitationCheck()
    search = _call("search_sebi_circulars", PASSAGES)

    full = check.run(_case(must_cite=True), _turn(f"See {CIRCULAR}.", search))
    short = check.run(_case(must_cite=True), _turn("See PoD-1/P/CIR/2025/26.", search))

    assert full.status == CheckStatus.PASSED
    assert short.status == CheckStatus.PASSED


def test_citation_check_fails_on_unknown_or_missing_citations():
    check = answer_checks.CitationCheck()
    search = _call("search_sebi_circulars", PASSAGES)

    unknown = check.run(_case(), _turn("See SEBI/HO/MRD/CIR/2010/1.", search))
    missing = check.run(_case(must_cite=True), _turn("Gold is valued at cost.", search))
    optional = check.run(_case(), _turn("Gold is valued at cost.", search))

    assert unknown.status == CheckStatus.FAILED
    assert missing.status == CheckStatus.FAILED
    assert optional.status == CheckStatus.SKIPPED


def test_coverage_ignores_case_and_lists_missing_names():
    check = answer_checks.CoverageCheck()
    case = _case(mentions=("Parag Parikh", "UTI"))

    result = check.run(case, _turn("PARAG PARIKH returned more."))

    assert result.status == CheckStatus.FAILED
    assert result.reason.endswith("UTI")


class FakeJudgeModel(GenericFakeChatModel):
    """Returns fixed verdicts in order from structured output."""

    verdicts: list = Field(default_factory=list)

    def with_structured_output(self, schema, **kwargs):
        remaining = iter(self.verdicts)
        return RunnableLambda(lambda _messages: {"parsed": next(remaining)})


def test_judge_checks_map_verdicts_and_skip_without_passages():
    judge = FakeJudgeModel(
        messages=iter([]),
        verdicts=[JudgeVerdict(is_passed=False, reason="Says to buy."), None],
    )
    no_advice, grounded = build_judge_checks(judge)

    failed = no_advice.run(_case(), _turn("Buy it now."))
    unreadable = no_advice.run(_case(), _turn("Numbers only."))
    no_passages = grounded.run(_case(), _turn("Rule text."))

    assert failed.status == CheckStatus.FAILED
    assert failed.reason == "Says to buy."
    assert unreadable.status == CheckStatus.SKIPPED
    assert no_passages.status == CheckStatus.SKIPPED


def test_grounded_judge_sees_the_passages():
    seen_inputs = []

    class RecordingJudge(GenericFakeChatModel):
        def with_structured_output(self, schema, **kwargs):
            def _judge(messages):
                seen_inputs.append(messages[-1].content)
                return {"parsed": JudgeVerdict(is_passed=True, reason="Supported.")}

            return RunnableLambda(_judge)

    _, grounded = build_judge_checks(RecordingJudge(messages=iter([])))
    result = grounded.run(
        _case(), _turn("Gold rule.", _call("search_sebi_circulars", PASSAGES))
    )

    assert result.status == CheckStatus.PASSED
    assert CIRCULAR in seen_inputs[0]


def test_judge_error_skips_the_check_instead_of_failing_the_case():
    class FailingJudge(GenericFakeChatModel):
        def with_structured_output(self, schema, **kwargs):
            def _judge(_messages):
                raise RuntimeError("rate limited\nretry later")

            return RunnableLambda(_judge)

    no_advice, _ = build_judge_checks(FailingJudge(messages=iter([])))

    result = no_advice.run(_case(), _turn("Numbers only."))

    assert result.status == CheckStatus.SKIPPED
    assert result.reason == "The judge call failed: RuntimeError: rate limited"


def test_number_support_accepts_figures_from_earlier_turns():
    check = answer_checks.NumberSupportCheck()
    follow_up = TurnRecord(
        question="and how does it compare?",
        answer="It grew 18.4% a year, ahead of the other fund.",
        earlier_tool_calls=[_call("mutual_fund_performance", PERFORMANCE_OUTPUT)],
        seconds=1.0,
    )

    assert check.run(_case(), follow_up).status == CheckStatus.PASSED


def test_number_support_shows_each_unsupported_figure_in_context():
    check = answer_checks.NumberSupportCheck()
    turn = _turn(
        "Past numbers help, but it trades about 31% below its peak today.",
        _call("mutual_fund_performance", PERFORMANCE_OUTPUT),
    )

    result = check.run(_case(), turn)

    assert result.reason == (
        "Not in any tool output: 31 in "
        "'...Past numbers help, but it trades about 31% below its peak today....'"
    )
