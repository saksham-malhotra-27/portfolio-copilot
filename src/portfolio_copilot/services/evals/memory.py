"""Score long term memory: what scripted conversations save, update, remove and recall."""

from pydantic import TypeAdapter

from portfolio_copilot.models.evals.memory import (
    ExpectedProfile,
    MemoryCase,
    MemoryResult,
    MemorySummary,
)
from portfolio_copilot.models.memory.profile import Holding, UserProfile
from portfolio_copilot.services.evals.common import (
    describe_run_error,
    parse_cases,
    summarize_by_group,
)
from portfolio_copilot.services.evals.runner import EvalConversation

LIST_SEPARATOR = ", "
NONE_SAVED = "none"
FIELD_MISMATCH = "{field}: expected {expected}, saved {saved}"
HOLDING_MATCH_COUNT = "holding '{expected}' matches {count} saved holdings ({saved})"
HOLDING_COUNT = "holdings: expected {expected_count}, saved {saved_count} ({saved})"
MISSING_PREFERENCE = "no saved preference contains '{expected}' ({saved})"
PREFERENCE_COUNT = "preferences: expected {expected_count}, saved {saved_count}"
NOT_EMPTY = "expected nothing saved, saved {profile}"
MISSING_RECALL = "last answer doesn't mention '{expected}'"
NAME_FIELD = "name"
RISK_FIELD = "risk_appetite"
HORIZON_FIELD = "horizon_years"

_CASES_ADAPTER = TypeAdapter(list[MemoryCase])


def parse_memory_cases(raw_cases: object) -> list[MemoryCase]:
    """Validate loaded case data, rejecting repeated case ids."""
    return parse_cases(_CASES_ADAPTER, raw_cases)


def _matches_holding(holding: Holding, expected: str) -> bool:
    folded_expected = expected.casefold()
    is_identifier_match = (
        holding.identifier is not None
        and holding.identifier.casefold() == folded_expected
    )
    return is_identifier_match or folded_expected in holding.name.casefold()


def _describe_holdings(holdings: list[Holding]) -> str:
    return LIST_SEPARATOR.join(holding.name for holding in holdings) or NONE_SAVED


def _compare_field(field: str, expected: object, saved: object) -> list[str]:
    if expected is None:
        return []
    is_same = (
        expected.casefold() == saved.casefold()
        if isinstance(expected, str) and isinstance(saved, str)
        else expected == saved
    )
    if is_same:
        return []
    return [FIELD_MISMATCH.format(field=field, expected=expected, saved=saved)]


def _compare_holdings(expected: tuple[str, ...], holdings: list[Holding]) -> list[str]:
    saved = _describe_holdings(holdings)
    problems = []
    for expected_holding in expected:
        match_count = sum(
            _matches_holding(holding, expected_holding) for holding in holdings
        )
        if match_count != 1:
            problems.append(
                HOLDING_MATCH_COUNT.format(
                    expected=expected_holding, count=match_count, saved=saved
                )
            )
    if len(holdings) != len(expected):
        problems.append(
            HOLDING_COUNT.format(
                expected_count=len(expected), saved_count=len(holdings), saved=saved
            )
        )
    return problems


def _compare_preferences(
    expected: tuple[str, ...], preferences: list[str]
) -> list[str]:
    saved = LIST_SEPARATOR.join(preferences) or NONE_SAVED
    problems = [
        MISSING_PREFERENCE.format(expected=expected_word, saved=saved)
        for expected_word in expected
        if not any(
            expected_word.casefold() in preference.casefold()
            for preference in preferences
        )
    ]
    if len(preferences) != len(expected):
        problems.append(
            PREFERENCE_COUNT.format(
                expected_count=len(expected), saved_count=len(preferences)
            )
        )
    return problems


def compare_profile(expected: ExpectedProfile, profile: UserProfile) -> list[str]:
    """Every way the saved profile differs from the expected one; empty when it matches."""
    problems = [
        *_compare_field(NAME_FIELD, expected.name, profile.name),
        *_compare_field(RISK_FIELD, expected.risk_appetite, profile.risk_appetite),
        *_compare_field(HORIZON_FIELD, expected.horizon_years, profile.horizon_years),
    ]
    if expected.holdings is not None:
        problems.extend(_compare_holdings(expected.holdings, profile.holdings))
    if expected.preferences is not None:
        problems.extend(_compare_preferences(expected.preferences, profile.preferences))
    return problems


def check_recall(expected_texts: tuple[str, ...], answer: str) -> list[str]:
    """Expected texts missing from the last answer."""
    folded_answer = answer.casefold()
    return [
        MISSING_RECALL.format(expected=expected_text)
        for expected_text in expected_texts
        if expected_text.casefold() not in folded_answer
    ]


def _find_profile_problems(case: MemoryCase, profile: UserProfile) -> list[str]:
    problems = []
    if case.expect_empty and not profile.is_empty:
        problems.append(
            NOT_EMPTY.format(profile=profile.model_dump_json(exclude_defaults=True))
        )
    if case.expect_profile is not None:
        problems.extend(compare_profile(case.expect_profile, profile))
    return problems


def evaluate_memory_case(
    case: MemoryCase, conversation: EvalConversation
) -> MemoryResult:
    """Run the scripted steps, then compare memory and the last answer with the case."""
    try:
        turns = [conversation.say(step.thread, step.say) for step in case.steps]
        profile = conversation.load_profile()
    # One broken case is reported and the rest of the run continues.
    except Exception as error:  # noqa: BLE001
        return MemoryResult(case=case, run_error=describe_run_error(error))
    return MemoryResult(
        case=case,
        profile=profile,
        turns=turns,
        profile_problems=_find_profile_problems(case, profile),
        recall_problems=check_recall(case.expect_recall, turns[-1].answer),
    )


def _has_profile_expectation(result: MemoryResult) -> bool:
    return result.case.expect_profile is not None or result.case.expect_empty


def _share(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _summarize_group(label: str, results: list[MemoryResult]) -> MemorySummary:
    return MemorySummary(
        label=label,
        case_count=len(results),
        passed_cases=sum(result.is_passed for result in results),
        profile_accuracy=_share(
            [
                result.is_profile_correct
                for result in results
                if _has_profile_expectation(result)
            ]
        ),
        recall_rate=_share(
            [
                result.is_recall_correct
                for result in results
                if result.case.expect_recall
            ]
        ),
        false_saves=sum(result.is_false_save for result in results),
        run_errors=sum(result.run_error is not None for result in results),
    )


def summarize_memory(results: list[MemoryResult]) -> list[MemorySummary]:
    """Metrics for all cases first, then for each tag."""
    return summarize_by_group(
        results, lambda result: result.case.tags, _summarize_group
    )


def find_memory_failures(results: list[MemoryResult]) -> list[MemoryResult]:
    """Cases whose memory or recall didn't match, or that failed to run."""
    return [result for result in results if not result.is_passed]
