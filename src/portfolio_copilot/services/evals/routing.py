"""Score the supervisor's routing on labelled cases, with the router passed in."""

from collections import Counter
from collections.abc import Callable, Iterable

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import TypeAdapter

from portfolio_copilot.models.agents.routing import RouteDecision
from portfolio_copilot.models.evals.routing import (
    RoutingCase,
    RoutingResult,
    RoutingSummary,
    Speaker,
    Turn,
)
from portfolio_copilot.services.evals.common import (
    OVERALL_LABEL,
    parse_cases,
    select_cases,
    summarize_by_group,
)

__all__ = ["OVERALL_LABEL", "select_cases"]

# Confusion table column for answers the router couldn't produce.
UNREADABLE_LABEL = "unreadable"

MESSAGE_TYPES = {Speaker.USER: HumanMessage, Speaker.ASSISTANT: AIMessage}

RouteDecider = Callable[[list[AnyMessage]], RouteDecision | None]

_CASES_ADAPTER = TypeAdapter(list[RoutingCase])


def parse_routing_cases(raw_cases: object) -> list[RoutingCase]:
    """Validate loaded case data, rejecting repeated case ids."""
    return parse_cases(_CASES_ADAPTER, raw_cases)


def build_case_messages(case: RoutingCase) -> list[AnyMessage]:
    """The conversation the router sees: earlier turns, then the question."""
    return [
        *(_to_message(turn) for turn in case.history),
        HumanMessage(content=case.question),
    ]


def _to_message(turn: Turn) -> AnyMessage:
    return MESSAGE_TYPES[turn.speaker](content=turn.text)


def evaluate_cases(
    cases: Iterable[RoutingCase], decide_route: RouteDecider, repeats: int = 1
) -> list[RoutingResult]:
    """Route every case, repeats times each, and keep each decision."""
    return [
        RoutingResult(
            case=case,
            decisions=tuple(
                decide_route(build_case_messages(case)) for _ in range(repeats)
            ),
        )
        for case in cases
    ]


def summarize_routing(results: list[RoutingResult]) -> list[RoutingSummary]:
    """Metrics for all cases first, then for each tag."""
    return summarize_by_group(
        results, lambda result: result.case.tags, _summarize_group
    )


def _summarize_group(label: str, results: list[RoutingResult]) -> RoutingSummary:
    attempt_count = sum(result.attempt_count for result in results)
    return RoutingSummary(
        label=label,
        case_count=len(results),
        accuracy=sum(result.correct_count for result in results) / attempt_count,
        false_refusals=sum(result.false_refusal_count for result in results),
        unreadable=sum(result.unreadable_count for result in results),
        unstable_cases=sum(result.is_unstable for result in results),
    )


def build_confusion(results: list[RoutingResult]) -> dict[str, Counter[str]]:
    """For each expected route, how often each route was chosen."""
    confusion: dict[str, Counter[str]] = {}
    for result in results:
        chosen_counts = confusion.setdefault(result.case.expected_route, Counter())
        for decision in result.decisions:
            chosen_counts[decision.route if decision else UNREADABLE_LABEL] += 1
    return confusion


def find_misses(results: list[RoutingResult]) -> list[RoutingResult]:
    """Cases where at least one attempt picked a route that isn't accepted."""
    return [result for result in results if not result.is_correct]
