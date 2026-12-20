"""Scripted conversations for the memory eval, and what the stored profile should hold."""

from pydantic import BaseModel, ConfigDict, Field

from portfolio_copilot.models.evals.runs import TurnRecord
from portfolio_copilot.models.memory.profile import RiskAppetite, UserProfile


class MemoryStep(BaseModel):
    """One user message, sent in a named thread."""

    model_config = ConfigDict(frozen=True)

    thread: str
    say: str


class ExpectedProfile(BaseModel):
    """The profile after all steps. Fields left as None are not checked."""

    model_config = ConfigDict(frozen=True)

    name: str | None = None
    risk_appetite: RiskAppetite | None = None
    horizon_years: int | None = None
    # Each entry matches exactly one saved holding, by part of its name or its identifier.
    holdings: tuple[str, ...] | None = None
    # Each entry is a word that one saved preference must contain.
    preferences: tuple[str, ...] | None = None


class MemoryCase(BaseModel):
    """A scripted conversation and what memory should look like afterwards."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    steps: tuple[MemoryStep, ...] = Field(min_length=1)
    tags: tuple[str, ...] = ()
    expect_profile: ExpectedProfile | None = None
    # Nothing at all may be saved, for questions that share no facts.
    expect_empty: bool = False
    # Text the last answer must contain, to show saved facts were used.
    expect_recall: tuple[str, ...] = ()


class MemoryResult(BaseModel):
    """What one case's conversation left in memory and how it compares."""

    case: MemoryCase
    profile: UserProfile = UserProfile()
    turns: list[TurnRecord] = []
    profile_problems: list[str] = []
    recall_problems: list[str] = []
    run_error: str | None = None

    @property
    def is_profile_correct(self) -> bool:
        return self.run_error is None and not self.profile_problems

    @property
    def is_recall_correct(self) -> bool:
        return self.run_error is None and not self.recall_problems

    @property
    def is_passed(self) -> bool:
        return self.is_profile_correct and self.is_recall_correct

    @property
    def is_false_save(self) -> bool:
        return self.case.expect_empty and not self.profile.is_empty


class MemorySummary(BaseModel):
    """Memory eval metrics for one group of cases."""

    label: str
    case_count: int
    passed_cases: int
    # Share of cases with a profile or recall expectation that met it; None when none had one.
    profile_accuracy: float | None
    recall_rate: float | None
    false_saves: int
    run_errors: int
