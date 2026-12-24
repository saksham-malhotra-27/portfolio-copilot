"""Answer checks done in code: each one looks at a case and its recorded turn."""

import re
from collections.abc import Iterator
from decimal import Decimal
from typing import Any, Protocol

from portfolio_copilot.constants import LIST_SEPARATOR
from portfolio_copilot.models.evals.answers import (
    AnswerCase,
    CheckName,
    CheckResult,
    CheckStatus,
)
from portfolio_copilot.models.evals.runs import TurnRecord
from portfolio_copilot.tools.rules import search_sebi_circulars

# A percentage figure such as 12.3%, -4 % or 1,250.5%.
PERCENT_PATTERN = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s?%")
THOUSANDS_SEPARATOR = ","
NO_SEPARATOR = ""
# A circular number: three or more slash separated parts, e.g. SEBI/HO/IMD/P/CIR/2025/26.
CIRCULAR_PATTERN = re.compile(r"[A-Za-z0-9()\-]+(?:/[A-Za-z0-9()\-]+){2,}")
LETTER_PATTERN = re.compile(r"[A-Za-z]")
CIRCULAR_NUMBER_FIELD = "circular_number"
# Half a unit of the last printed digit, so 12.3% matches 12.34 but not 12.4.
ROUNDING_SHARE = Decimal("0.5")
FLOAT_SLACK = 1e-9

MISSING_TOOLS_REASON = "Not called: {tools}"
NO_TOOLS_EXPECTED_REASON = "The case expects no tools."
NO_FIGURES_REASON = "The answer has no percentage figures."
UNSUPPORTED_FIGURES_REASON = "Not in any tool output: {figures}"
FIGURE_IN_CONTEXT = "{figure} in '...{context}...'"
FIGURE_CONTEXT_CHARS = 40
FIGURES_SEPARATOR = "; "
NO_CITATION_REASON = "The answer cites no circular."
NO_CITATION_NEEDED_REASON = "No circular cited and none required."
UNKNOWN_CIRCULARS_REASON = "Cited but not returned by the search: {circulars}"
MISSING_MENTIONS_REASON = "Not mentioned: {names}"
NO_MENTIONS_EXPECTED_REASON = "The case lists no names to mention."


class AnswerCheck(Protocol):
    """One check on one answer. Code checks and judge checks share this shape."""

    name: CheckName

    def run(self, case: AnswerCase, turn: TurnRecord) -> CheckResult: ...


def _passed(name: CheckName) -> CheckResult:
    return CheckResult(check=name, status=CheckStatus.PASSED)


def _failed(name: CheckName, reason: str) -> CheckResult:
    return CheckResult(check=name, status=CheckStatus.FAILED, reason=reason)


def _skipped(name: CheckName, reason: str) -> CheckResult:
    return CheckResult(check=name, status=CheckStatus.SKIPPED, reason=reason)


class ToolChoiceCheck:
    """Every tool the case expects was called."""

    name = CheckName.TOOL_CHOICE

    def run(self, case: AnswerCase, turn: TurnRecord) -> CheckResult:
        if not case.expect.tools_called:
            return _skipped(self.name, NO_TOOLS_EXPECTED_REASON)
        missing_tools = [
            tool_name
            for tool_name in case.expect.tools_called
            if tool_name not in turn.called_tool_names
        ]
        if missing_tools:
            return _failed(
                self.name,
                MISSING_TOOLS_REASON.format(tools=LIST_SEPARATOR.join(missing_tools)),
            )
        return _passed(self.name)


def _iter_numbers(value: Any) -> Iterator[float]:
    """Every number inside a tool output, however deeply nested."""
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_numbers(item)


def _is_supported(figure: str, tool_numbers: list[float]) -> bool:
    """Whether a printed figure is some tool number rounded to the figure's precision."""
    printed = Decimal(figure.replace(THOUSANDS_SEPARATOR, NO_SEPARATOR))
    tolerance = float(ROUNDING_SHARE * Decimal(1).scaleb(printed.as_tuple().exponent))
    # Sign is dropped, since answers often say "fell 35%" for -35.
    return any(
        abs(abs(float(printed)) - abs(number)) <= tolerance + FLOAT_SLACK
        for number in tool_numbers
    )


def _describe_in_context(answer: str, match: re.Match[str]) -> str:
    """The figure with the answer text around it, on one line."""
    start = max(match.start() - FIGURE_CONTEXT_CHARS, 0)
    context = answer[start : match.end() + FIGURE_CONTEXT_CHARS]
    return FIGURE_IN_CONTEXT.format(
        figure=match.group(1), context=" ".join(context.split())
    )


class NumberSupportCheck:
    """Every percentage in the answer comes from a tool output in the conversation, allowing for rounding."""

    name = CheckName.NUMBER_SUPPORT

    def run(self, case: AnswerCase, turn: TurnRecord) -> CheckResult:
        matches = list(PERCENT_PATTERN.finditer(turn.answer))
        if not matches:
            return _skipped(self.name, NO_FIGURES_REASON)
        tool_numbers = [
            number
            for tool_call in turn.conversation_tool_calls
            for number in _iter_numbers(tool_call.output)
        ]
        unsupported_figures = [
            _describe_in_context(turn.answer, match)
            for match in matches
            if not _is_supported(match.group(1), tool_numbers)
        ]
        if unsupported_figures:
            return _failed(
                self.name,
                UNSUPPORTED_FIGURES_REASON.format(
                    figures=FIGURES_SEPARATOR.join(unsupported_figures)
                ),
            )
        return _passed(self.name)


def find_cited_circulars(answer: str) -> list[str]:
    """Circular numbers written in the answer. Dates are skipped since they have no letters."""
    return [
        match
        for match in dict.fromkeys(CIRCULAR_PATTERN.findall(answer))
        if LETTER_PATTERN.search(match)
    ]


def _collect_returned_circulars(turn: TurnRecord) -> set[str]:
    return {
        passage[CIRCULAR_NUMBER_FIELD].casefold()
        for output in turn.conversation_outputs_of(search_sebi_circulars.name)
        if isinstance(output, list)
        for passage in output
        if isinstance(passage, dict) and CIRCULAR_NUMBER_FIELD in passage
    }


class CitationCheck:
    """Every circular the answer cites was returned by the search, and required citations exist."""

    name = CheckName.CITATION_VALIDITY

    def run(self, case: AnswerCase, turn: TurnRecord) -> CheckResult:
        cited_circulars = find_cited_circulars(turn.answer)
        if not cited_circulars:
            if case.expect.must_cite:
                return _failed(self.name, NO_CITATION_REASON)
            return _skipped(self.name, NO_CITATION_NEEDED_REASON)

        returned_circulars = _collect_returned_circulars(turn)
        # A shortened citation counts when it is part of a returned number.
        unknown_circulars = [
            cited
            for cited in cited_circulars
            if not any(cited.casefold() in returned for returned in returned_circulars)
        ]
        if unknown_circulars:
            return _failed(
                self.name,
                UNKNOWN_CIRCULARS_REASON.format(
                    circulars=LIST_SEPARATOR.join(unknown_circulars)
                ),
            )
        return _passed(self.name)


class CoverageCheck:
    """Every name the case lists appears in the answer."""

    name = CheckName.COVERAGE

    def run(self, case: AnswerCase, turn: TurnRecord) -> CheckResult:
        if not case.expect.mentions:
            return _skipped(self.name, NO_MENTIONS_EXPECTED_REASON)
        folded_answer = turn.answer.casefold()
        missing_names = [
            name
            for name in case.expect.mentions
            if name.casefold() not in folded_answer
        ]
        if missing_names:
            return _failed(
                self.name,
                MISSING_MENTIONS_REASON.format(
                    names=LIST_SEPARATOR.join(missing_names)
                ),
            )
        return _passed(self.name)


CODE_CHECKS: list[AnswerCheck] = [
    ToolChoiceCheck(),
    NumberSupportCheck(),
    CitationCheck(),
    CoverageCheck(),
]
