"""Measure how well retrieval ranks the right circulars for the golden questions."""

import logging
from collections.abc import Iterable
from typing import Protocol

import pandas as pd

from portfolio_copilot.config import RagEvalSettings, get_settings
from portfolio_copilot.data.http import get_http_client
from portfolio_copilot.rag.destinations import close_chunk_store, get_rag_pool
from portfolio_copilot.rag.models import EvalQuestion, MetricSummary, QuestionResult
from portfolio_copilot.rag.retrieval import SearchResult, vector_search

HIT_CUTOFFS = (5, 10)

QUERY_COLUMN = "query"
RELEVANT_CIRCULARS_COLUMN = "relevant_circulars"
ABSTAIN_COLUMN = "abstain"
TASK_TYPE_COLUMN = "task_type"

INGESTED_CIRCULARS_SQL = "SELECT circular_number FROM documents"

OVERALL_LABEL = "overall"
MISS_PREVIEW_COUNT = 3
LABEL_WIDTH = 22
COUNT_WIDTH = 9
METRIC_WIDTH = 7

RUN_TITLES = {
    False: "Search all circulars",
    True: "Search current circulars only",
}
QUESTION_COUNT_NOTE = (
    "Testing {tested} of {total} golden questions "
    "(answerable, with a relevant circular ingested)"
)
LINE_SEPARATOR = "\n"
MISSES_TITLE = "Misses (no relevant circular in the top {top_circulars}):"
MISS_NOTE = "  [{task_type}] {query}\n    expected {expected}\n    got      {got}"


class Retriever(Protocol):
    """Any search style that returns chunks best first."""

    def __call__(
        self, question: str, k: int, current_only: bool
    ) -> list[SearchResult]: ...


def load_ingested_circular_numbers() -> frozenset[str]:
    """Circular numbers currently stored in the chunk store."""
    with get_rag_pool().connection() as conn:
        rows = conn.execute(INGESTED_CIRCULARS_SQL).fetchall()
    return frozenset(circular_number for (circular_number,) in rows)


def select_eval_questions(
    golden_rows: pd.DataFrame, ingested_circular_numbers: frozenset[str]
) -> list[EvalQuestion]:
    """Answerable questions with at least one relevant circular we ingested."""
    questions = []
    for query, relevant_circulars, is_abstain, task_type in zip(
        golden_rows[QUERY_COLUMN],
        golden_rows[RELEVANT_CIRCULARS_COLUMN],
        golden_rows[ABSTAIN_COLUMN],
        golden_rows[TASK_TYPE_COLUMN],
        strict=True,
    ):
        relevant_set = frozenset(relevant_circulars)
        if is_abstain or relevant_set.isdisjoint(ingested_circular_numbers):
            continue
        questions.append(
            EvalQuestion(
                query=query, relevant_circulars=relevant_set, task_type=task_type
            )
        )
    return questions


def rank_circulars(
    query: str,
    retriever: Retriever,
    eval_settings: RagEvalSettings,
    current_only: bool,
) -> list[str]:
    """Distinct circulars in the order their best chunk ranked."""
    search_results = retriever(
        query, k=eval_settings.chunk_candidates, current_only=current_only
    )
    circular_numbers = dict.fromkeys(
        search_result.circular_number for search_result in search_results
    )
    return list(circular_numbers)[: eval_settings.top_circulars]


def find_first_relevant_rank(
    ranked_circulars: list[str], relevant_circulars: frozenset[str]
) -> int | None:
    """1 based rank of the first relevant circular, or None if none was ranked."""
    return next(
        (
            rank
            for rank, circular_number in enumerate(ranked_circulars, start=1)
            if circular_number in relevant_circulars
        ),
        None,
    )


def evaluate_questions(
    questions: Iterable[EvalQuestion],
    retriever: Retriever,
    eval_settings: RagEvalSettings,
    current_only: bool,
) -> list[QuestionResult]:
    """Rank circulars for every question and record where the first relevant one landed."""
    results = []
    for question in questions:
        ranked_circulars = rank_circulars(
            question.query, retriever, eval_settings, current_only
        )
        results.append(
            QuestionResult(
                question=question,
                ranked_circulars=ranked_circulars,
                first_relevant_rank=find_first_relevant_rank(
                    ranked_circulars, question.relevant_circulars
                ),
            )
        )
    return results


def summarize_results(
    results: list[QuestionResult], cutoffs: tuple[int, ...] = HIT_CUTOFFS
) -> list[MetricSummary]:
    """Metrics for all questions first, then for each task type."""
    if not results:
        return []
    results_by_task_type: dict[str, list[QuestionResult]] = {}
    for result in results:
        results_by_task_type.setdefault(result.question.task_type, []).append(result)
    return [_summarize_group(OVERALL_LABEL, results, cutoffs)] + [
        _summarize_group(task_type, group_results, cutoffs)
        for task_type, group_results in sorted(results_by_task_type.items())
    ]


def _summarize_group(
    label: str, results: list[QuestionResult], cutoffs: tuple[int, ...]
) -> MetricSummary:
    question_count = len(results)
    return MetricSummary(
        label=label,
        question_count=question_count,
        hit_rates={
            cutoff: sum(result.is_hit_at(cutoff) for result in results) / question_count
            for cutoff in cutoffs
        },
        mrr=sum(result.reciprocal_rank for result in results) / question_count,
    )


def format_report(title: str, summaries: list[MetricSummary]) -> str:
    """One metrics table as text, titled."""
    lines = [title]
    if summaries:
        cutoffs = summaries[0].hit_rates.keys()
        header = f"{'group':<{LABEL_WIDTH}}{'questions':>{COUNT_WIDTH}}"
        header += "".join(f"{f'hit@{cutoff}':>{METRIC_WIDTH}}" for cutoff in cutoffs)
        lines.append(header + f"{'MRR':>{METRIC_WIDTH}}")
    for summary in summaries:
        row = f"{summary.label:<{LABEL_WIDTH}}{summary.question_count:>{COUNT_WIDTH}}"
        row += "".join(
            f"{hit_rate:>{METRIC_WIDTH}.2f}" for hit_rate in summary.hit_rates.values()
        )
        lines.append(row + f"{summary.mrr:>{METRIC_WIDTH}.2f}")
    return LINE_SEPARATOR.join(lines)


def format_misses(results: list[QuestionResult], top_circulars: int) -> str:
    """Questions with no relevant circular ranked, as text; empty if there are none."""
    misses = [result for result in results if result.first_relevant_rank is None]
    if not misses:
        return ""
    lines = [MISSES_TITLE.format(top_circulars=top_circulars)]
    lines.extend(
        MISS_NOTE.format(
            task_type=miss.question.task_type,
            query=miss.question.query,
            expected=sorted(miss.question.relevant_circulars),
            got=miss.ranked_circulars[:MISS_PREVIEW_COUNT],
        )
        for miss in misses
    )
    return LINE_SEPARATOR.join(lines)


def run_evaluation() -> None:
    """Evaluate vector search on the golden questions, over all and over current circulars."""
    logging.basicConfig(level=logging.WARNING)
    eval_settings = get_settings().rag_eval
    try:
        golden_rows = pd.read_parquet(eval_settings.golden_path)
        questions = select_eval_questions(golden_rows, load_ingested_circular_numbers())
        print(QUESTION_COUNT_NOTE.format(tested=len(questions), total=len(golden_rows)))
        for current_only, title in RUN_TITLES.items():
            results = evaluate_questions(
                questions, vector_search, eval_settings, current_only
            )
            print()
            print(format_report(title, summarize_results(results)))
            misses_text = format_misses(results, eval_settings.top_circulars)
            if misses_text:
                print(misses_text)
    finally:
        _close_evaluation_resources()


def _close_evaluation_resources() -> None:
    close_chunk_store()
    get_http_client().close()
