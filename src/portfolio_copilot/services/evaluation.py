"""Measure how well retrieval ranks the right circulars for the golden questions."""

from collections.abc import Iterable
from typing import Protocol

import pandas as pd

from portfolio_copilot.config import RagEvalSettings
from portfolio_copilot.models.circulars import SearchResult
from portfolio_copilot.models.evaluation import (
    EvalQuestion,
    MetricSummary,
    QuestionResult,
)

HIT_CUTOFFS = (5, 10)

QUERY_COLUMN = "query"
RELEVANT_CIRCULARS_COLUMN = "relevant_circulars"
ABSTAIN_COLUMN = "abstain"
TASK_TYPE_COLUMN = "task_type"

OVERALL_LABEL = "overall"


class Retriever(Protocol):
    """Any search style that returns chunks best first."""

    def __call__(
        self, question: str, k: int, current_only: bool
    ) -> list[SearchResult]: ...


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
