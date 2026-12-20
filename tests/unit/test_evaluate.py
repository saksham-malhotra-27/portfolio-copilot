"""Unit tests for retrieval evaluation: question selection, ranking, and metrics."""

import pandas as pd
import pytest

from portfolio_copilot.config import RagEvalSettings
from portfolio_copilot.jobs.evals.retrieval import format_misses, format_report
from portfolio_copilot.models.circulars.documents import SearchResult
from portfolio_copilot.models.evals.retrieval import (
    EvalQuestion,
    MetricSummary,
    QuestionResult,
)
from portfolio_copilot.services.evals.retrieval import (
    OVERALL_LABEL,
    evaluate_questions,
    find_first_relevant_rank,
    rank_circulars,
    select_eval_questions,
    summarize_results,
)


class FakeRetriever:
    """Returns one chunk per given circular number, in order, and records its calls."""

    def __init__(self, circular_numbers: list[str]) -> None:
        self.circular_numbers = circular_numbers
        self.calls: list[tuple[str, int, bool]] = []

    def __call__(self, question: str, k: int, current_only: bool) -> list[SearchResult]:
        self.calls.append((question, k, current_only))
        return [_make_search_result(number) for number in self.circular_numbers[:k]]


def _make_search_result(circular_number: str) -> SearchResult:
    return SearchResult(
        circular_number=circular_number,
        title="Title",
        issue_date=None,
        is_current=True,
        section_path=None,
        heading=None,
        chunk_content="text",
        score=0.5,
    )


def _make_question(
    relevant: frozenset[str] = frozenset({"A"}), task_type: str = "body_paraphrase"
) -> EvalQuestion:
    return EvalQuestion(query="q", relevant_circulars=relevant, task_type=task_type)


def _make_result(
    rank: int | None, task_type: str = "body_paraphrase"
) -> QuestionResult:
    return QuestionResult(
        question=_make_question(task_type=task_type),
        ranked_circulars=[],
        first_relevant_rank=rank,
    )


# select_eval_questions


def test_select_keeps_only_answerable_questions_with_an_ingested_circular():
    golden_rows = pd.DataFrame(
        {
            "query": ["kept", "abstain", "outside corpus", "partly ingested"],
            "relevant_circulars": [["A"], ["A"], ["Z"], ["Z", "B"]],
            "abstain": [False, True, False, False],
            "task_type": ["title_direct"] * 4,
        }
    )

    questions = select_eval_questions(golden_rows, frozenset({"A", "B"}))

    assert [question.query for question in questions] == ["kept", "partly ingested"]
    assert questions[1].relevant_circulars == frozenset({"Z", "B"})


# find_first_relevant_rank


@pytest.mark.parametrize(
    ("ranked", "relevant", "expected_rank"),
    [
        (["A", "B"], frozenset({"A"}), 1),
        (["X", "Y", "A"], frozenset({"A"}), 3),
        (["X", "Y"], frozenset({"A"}), None),
        (["X", "B", "A"], frozenset({"A", "B"}), 2),
        ([], frozenset({"A"}), None),
    ],
)
def test_find_first_relevant_rank(ranked, relevant, expected_rank):
    assert find_first_relevant_rank(ranked, relevant) == expected_rank


# rank_circulars


def test_rank_circulars_keeps_each_circular_once_in_best_chunk_order():
    retriever = FakeRetriever(["A", "A", "B", "A", "C"])

    ranked = rank_circulars("q", retriever, RagEvalSettings(), current_only=False)

    assert ranked == ["A", "B", "C"]


def test_rank_circulars_applies_candidate_and_top_limits():
    retriever = FakeRetriever(["A", "B", "C", "D", "E"])
    eval_settings = RagEvalSettings(chunk_candidates=4, top_circulars=2)

    ranked = rank_circulars("q", retriever, eval_settings, current_only=True)

    assert ranked == ["A", "B"]
    assert retriever.calls == [("q", 4, True)]


# evaluate_questions


def test_evaluate_questions_records_first_relevant_rank():
    retriever = FakeRetriever(["X", "A"])

    (result,) = evaluate_questions(
        [_make_question()], retriever, RagEvalSettings(), current_only=False
    )

    assert result.ranked_circulars == ["X", "A"]
    assert result.first_relevant_rank == 2
    assert result.reciprocal_rank == 0.5


# summarize_results


def test_summarize_overall_hit_rates_and_mrr():
    results = [_make_result(1), _make_result(7), _make_result(None)]

    (overall, _) = summarize_results(results)

    assert overall.label == OVERALL_LABEL
    assert overall.question_count == 3
    assert overall.hit_rates == {5: pytest.approx(1 / 3), 10: pytest.approx(2 / 3)}
    assert overall.mrr == pytest.approx((1 + 1 / 7 + 0) / 3)


def test_summarize_groups_by_task_type_after_overall():
    results = [
        _make_result(1, "title_direct"),
        _make_result(2, "body_paraphrase"),
        _make_result(None, "body_paraphrase"),
    ]

    summaries = summarize_results(results)

    assert [summary.label for summary in summaries] == [
        OVERALL_LABEL,
        "body_paraphrase",
        "title_direct",
    ]
    assert summaries[1].question_count == 2
    assert summaries[1].mrr == pytest.approx(0.25)


def test_summarize_with_no_results_is_empty():
    assert summarize_results([]) == []


# format_report and format_misses


def test_format_report_has_title_header_and_one_row_per_group():
    summaries = [
        MetricSummary(
            label="overall",
            question_count=45,
            hit_rates={5: 0.644, 10: 0.667},
            mrr=0.47,
        )
    ]

    lines = format_report("Search all circulars", summaries).splitlines()

    assert lines[0] == "Search all circulars"
    assert lines[1].split() == ["group", "questions", "hit@5", "hit@10", "MRR"]
    assert lines[2].split() == ["overall", "45", "0.64", "0.67", "0.47"]


def test_format_misses_lists_only_unranked_questions():
    missed = QuestionResult(
        question=_make_question(),
        ranked_circulars=["X", "Y", "Z", "W"],
        first_relevant_rank=None,
    )

    text = format_misses([_make_result(1), missed], top_circulars=10)

    assert "top 10" in text
    assert text.count("expected") == 1
    assert "['X', 'Y', 'Z']" in text


def test_format_misses_is_empty_when_everything_was_found():
    assert format_misses([_make_result(1)], top_circulars=10) == ""
