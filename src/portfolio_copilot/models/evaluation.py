"""Golden questions and the retrieval metrics measured on them."""

from pydantic import BaseModel, ConfigDict


class EvalQuestion(BaseModel):
    """A golden question with the circulars that answer it."""

    model_config = ConfigDict(frozen=True)

    query: str
    relevant_circulars: frozenset[str]
    task_type: str


class QuestionResult(BaseModel):
    """How retrieval ranked the circulars for one question."""

    question: EvalQuestion
    ranked_circulars: list[str]
    # 1 based; None when no relevant circular was ranked.
    first_relevant_rank: int | None

    def is_hit_at(self, cutoff: int) -> bool:
        """Whether a relevant circular is within the top cutoff."""
        return (
            self.first_relevant_rank is not None and self.first_relevant_rank <= cutoff
        )

    @property
    def reciprocal_rank(self) -> float:
        """1 / rank of the first relevant circular, or 0 if none."""
        if self.first_relevant_rank is None:
            return 0.0
        return 1 / self.first_relevant_rank


class MetricSummary(BaseModel):
    """Retrieval metrics for one group of questions."""

    label: str
    question_count: int
    # Cutoff k mapped to the share of questions hit within the top k.
    hit_rates: dict[int, float]
    mrr: float
