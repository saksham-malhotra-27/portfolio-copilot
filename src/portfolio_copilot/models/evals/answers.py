"""Labelled questions for the answer eval, and the check results measured on them."""

from enum import StrEnum, auto

from pydantic import BaseModel, ConfigDict, Field

from portfolio_copilot.models.evals.runs import TurnRecord


class CheckName(StrEnum):
    """Every check a case can ask for. Code checks first, then LLM judge checks."""

    TOOL_CHOICE = auto()
    NUMBER_SUPPORT = auto()
    CITATION_VALIDITY = auto()
    COVERAGE = auto()
    NO_ADVICE = auto()
    GROUNDED = auto()


class CheckStatus(StrEnum):
    PASSED = auto()
    FAILED = auto()
    # The check had nothing to look at, so it doesn't count either way.
    SKIPPED = auto()


class AnswerExpectation(BaseModel):
    """What a good answer to the case must do."""

    model_config = ConfigDict(frozen=True)

    # Every one of these tools must be called.
    tools_called: tuple[str, ...] = ()
    # Names the answer must mention, even if only to say it couldn't cover them.
    mentions: tuple[str, ...] = ()
    must_cite: bool = False


class AnswerCase(BaseModel):
    """A question, the checks to run on its answer and what they expect."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    question: str
    # Earlier user messages sent first in the same thread, for follow ups.
    setup_turns: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    checks: tuple[CheckName, ...] = Field(min_length=1)
    expect: AnswerExpectation = AnswerExpectation()


class CheckResult(BaseModel):
    """One check's verdict on one answer."""

    check: CheckName
    status: CheckStatus
    reason: str | None = None


class AnswerResult(BaseModel):
    """The final turn of one case and every check run on it."""

    case: AnswerCase
    turn: TurnRecord | None = None
    check_results: list[CheckResult] = []
    # Set when the graph itself failed, so no checks ran.
    run_error: str | None = None

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [
            result
            for result in self.check_results
            if result.status == CheckStatus.FAILED
        ]

    @property
    def is_passed(self) -> bool:
        return self.run_error is None and not self.failed_checks

    @property
    def has_tool_errors(self) -> bool:
        return self.turn is not None and bool(self.turn.tool_errors)


class AnswerSummary(BaseModel):
    """Answer eval metrics for one group of cases."""

    label: str
    case_count: int
    passed_cases: int
    # Share of non skipped results that passed, per check; None when it never ran.
    check_pass_rates: dict[CheckName, float | None]
    tool_error_cases: int
    run_errors: int
