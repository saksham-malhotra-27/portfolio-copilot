"""Helpers every evaluation shares: case parsing, tag selection, grouped summaries and call pacing."""

import time
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Protocol

from pydantic import TypeAdapter

OVERALL_LABEL = "overall"
REPEATED_IDS_MESSAGE = "Repeated case ids: {case_ids}"
RUN_ERROR_TEMPLATE = "{error_type}: {message}"
# Long enough to name the problem, short enough to keep the report readable.
MAX_RUN_ERROR_CHARS = 200
EMPTY_MESSAGE = ""


class TaggedCase(Protocol):
    tags: tuple[str, ...]


class IdentifiedCase(Protocol):
    case_id: str


def parse_cases[CaseT: IdentifiedCase](
    adapter: TypeAdapter[list[CaseT]], raw_cases: object
) -> list[CaseT]:
    """Validate loaded case data, rejecting repeated case ids."""
    cases = adapter.validate_python(raw_cases)
    case_id_counts = Counter(case.case_id for case in cases)
    repeated_ids = sorted(
        case_id for case_id, count in case_id_counts.items() if count > 1
    )
    if repeated_ids:
        raise ValueError(REPEATED_IDS_MESSAGE.format(case_ids=repeated_ids))
    return cases


def describe_run_error(error: Exception) -> str:
    """The error's type and the first line of its message, cut to a readable length."""
    first_line = next(iter(str(error).splitlines()), EMPTY_MESSAGE)
    description = RUN_ERROR_TEMPLATE.format(
        error_type=type(error).__name__, message=first_line
    )
    return description[:MAX_RUN_ERROR_CHARS]


def select_cases[CaseT: TaggedCase](cases: list[CaseT], tag: str | None) -> list[CaseT]:
    """All cases, or only those with the tag."""
    if tag is None:
        return cases
    return [case for case in cases if tag in case.tags]


def summarize_by_group[ResultT, SummaryT](
    results: list[ResultT],
    get_groups: Callable[[ResultT], Iterable[str]],
    summarize: Callable[[str, list[ResultT]], SummaryT],
) -> list[SummaryT]:
    """A summary of all results first, then one per group in name order."""
    if not results:
        return []
    results_by_group: dict[str, list[ResultT]] = {}
    for result in results:
        for group in get_groups(result):
            results_by_group.setdefault(group, []).append(result)
    return [summarize(OVERALL_LABEL, results)] + [
        summarize(group, group_results)
        for group, group_results in sorted(results_by_group.items())
    ]


class Pacer:
    """Keeps at least interval_seconds between the starts of consecutive calls."""

    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = interval_seconds
        self.last_started_at: float | None = None

    def wait(self) -> None:
        """Sleep until the interval since the last call has passed. Never sleeps on the first call."""
        if self.last_started_at is not None:
            elapsed_seconds = time.monotonic() - self.last_started_at
            time.sleep(max(0.0, self.interval_seconds - elapsed_seconds))
        self.last_started_at = time.monotonic()
