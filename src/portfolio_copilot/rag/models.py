"""Shared data models for the RAG layer."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    """A parent piece of a circular: one numbered clause, or the preamble before the first one."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    # Clause number such as "17.8.1"; empty for the preamble.
    path: str
    heading: str | None
    # Headings of this clause and its parent clauses, outermost first.
    heading_trail: tuple[str, ...] = ()
    content: str


class Chunk(BaseModel):
    """A small searchable piece of a section."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    content: str
    # The content with its contextual header on top; this is what gets embedded.
    embedded_text: str


class RawCircular(BaseModel):
    """One circular as it comes from a source, before any cleaning or chunking."""

    model_config = ConfigDict(frozen=True, extra="ignore", coerce_numbers_to_str=True)

    circular_number: str
    text: str
    subject: str | None = None
    issue_date: date | None = None
    effective_date: date | None = None
    issuing_department: str | None = None
    circular_type: str | None = None
    source_url: str | None = None
    supersession_status: str | None = None
    validity_status: str | None = None
    # A circular can be replaced by several newer ones, so the dataset stores a list.
    superseded_by_ids: list[str] = Field(
        default_factory=list, validation_alias="superseded_by_id"
    )


class DocumentRecord(BaseModel):
    """One circular as it will be stored: source fields plus the ones we compute."""

    model_config = ConfigDict(frozen=True)

    circular_number: str
    title: str
    subject_raw: str | None
    issue_date: date | None
    effective_date: date | None
    department: str | None
    circular_type: str | None
    source_url: str | None
    supersession_status: str | None
    validity_status: str | None
    # Circular numbers of the newer circulars; they may be outside the corpus.
    superseded_by: list[str]
    is_current: bool
    content_hash: str


class EmbeddedChunk(BaseModel):
    """A chunk together with its embedding vector."""

    chunk: Chunk
    embedding: list[float]


class PreparedSection(BaseModel):
    """A section with all its chunks embedded, ready to save."""

    section: Section
    chunks: list[EmbeddedChunk]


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


class IngestSummary(BaseModel):
    """What an ingestion run did."""

    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    chunks_written: int = 0
