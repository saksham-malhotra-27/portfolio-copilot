"""Score real answers on labelled cases with the registered checks."""

from pydantic import TypeAdapter

from portfolio_copilot.evals.answer_checks import AnswerCheck
from portfolio_copilot.evals.common import (
    describe_run_error,
    parse_cases,
    summarize_by_group,
)
from portfolio_copilot.evals.runner import EvalConversation
from portfolio_copilot.models.evals.answers import (
    AnswerCase,
    AnswerResult,
    AnswerSummary,
    CheckName,
    CheckStatus,
)

# The single thread every answer case runs in.
ANSWER_THREAD = "main"
EARLIER_TOOL_CALLS_FIELD = "earlier_tool_calls"
JUDGE_CHECKS = frozenset({CheckName.NO_ADVICE, CheckName.GROUNDED})
UNREGISTERED_CHECKS_MESSAGE = (
    "Cases use checks with no registered implementation: {names}"
)

_CASES_ADAPTER = TypeAdapter(list[AnswerCase])


def parse_answer_cases(raw_cases: object) -> list[AnswerCase]:
    """Validate loaded case data. Unknown check names fail here, not mid run."""
    return parse_cases(_CASES_ADAPTER, raw_cases)


def needs_judge(cases: list[AnswerCase]) -> bool:
    """Whether any case asks for a check that needs the judge model."""
    return any(check in JUDGE_CHECKS for case in cases for check in case.checks)


def build_check_registry(checks: list[AnswerCheck]) -> dict[CheckName, AnswerCheck]:
    """Checks by name, so the runner looks them up instead of branching on them."""
    return {check.name: check for check in checks}


def require_registered_checks(
    cases: list[AnswerCase], checks_by_name: dict[CheckName, AnswerCheck]
) -> None:
    """Fail before any LLM call when a case needs a check that isn't registered."""
    missing_names = sorted(
        {check for case in cases for check in case.checks} - checks_by_name.keys()
    )
    if missing_names:
        raise ValueError(UNREGISTERED_CHECKS_MESSAGE.format(names=missing_names))


def evaluate_answer_case(
    case: AnswerCase,
    conversation: EvalConversation,
    checks_by_name: dict[CheckName, AnswerCheck],
) -> AnswerResult:
    """Run the case's turns, then every check it lists on the final answer."""
    try:
        earlier_tool_calls = [
            tool_call
            for setup_turn in case.setup_turns
            for tool_call in conversation.say(ANSWER_THREAD, setup_turn).tool_calls
        ]
        turn = conversation.say(ANSWER_THREAD, case.question).model_copy(
            update={EARLIER_TOOL_CALLS_FIELD: earlier_tool_calls}
        )
        check_results = [
            checks_by_name[check_name].run(case, turn) for check_name in case.checks
        ]
    # One broken case is reported and the rest of the run continues.
    except Exception as error:  # noqa: BLE001
        return AnswerResult(case=case, run_error=describe_run_error(error))
    return AnswerResult(case=case, turn=turn, check_results=check_results)


def _summarize_group(label: str, results: list[AnswerResult]) -> AnswerSummary:
    check_pass_rates: dict[CheckName, float | None] = {}
    for check_name in CheckName:
        statuses = [
            check_result.status
            for result in results
            for check_result in result.check_results
            if check_result.check == check_name
            and check_result.status != CheckStatus.SKIPPED
        ]
        check_pass_rates[check_name] = (
            statuses.count(CheckStatus.PASSED) / len(statuses) if statuses else None
        )
    return AnswerSummary(
        label=label,
        case_count=len(results),
        passed_cases=sum(result.is_passed for result in results),
        check_pass_rates=check_pass_rates,
        tool_error_cases=sum(result.has_tool_errors for result in results),
        run_errors=sum(result.run_error is not None for result in results),
    )


def summarize_answers(results: list[AnswerResult]) -> list[AnswerSummary]:
    """Metrics for all cases first, then for each tag."""
    return summarize_by_group(
        results, lambda result: result.case.tags, _summarize_group
    )


def find_failures(results: list[AnswerResult]) -> list[AnswerResult]:
    """Cases with a failed check or a run error."""
    return [result for result in results if not result.is_passed]
