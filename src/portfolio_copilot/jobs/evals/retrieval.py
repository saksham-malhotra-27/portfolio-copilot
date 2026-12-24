"""Command line job: evaluate circular retrieval on the golden questions and print the report."""

import argparse
import logging

import pandas as pd

from portfolio_copilot.config import get_settings
from portfolio_copilot.constants import SearchMode
from portfolio_copilot.evals.retrieval import (
    evaluate_questions,
    select_eval_questions,
    summarize_results,
)
from portfolio_copilot.lifecycle import close_resources
from portfolio_copilot.models.evals.retrieval import MetricSummary, QuestionResult
from portfolio_copilot.repositories.circulars.store import (
    load_ingested_circular_numbers,
)
from portfolio_copilot.services.circulars.retrieval import get_searcher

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
    "(answerable, with a relevant circular ingested), {mode} search"
)
LINE_SEPARATOR = "\n"
MISSES_TITLE = "Misses (no relevant circular in the top {top_circulars}):"
MISS_NOTE = "  [{task_type}] {query}\n    expected {expected}\n    got      {got}"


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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate circular search")
    parser.add_argument(
        "--mode",
        type=SearchMode,
        choices=list(SearchMode),
        default=get_settings().rag_search.mode,
        help="Search mode to evaluate. Defaults to the configured one",
    )
    return parser.parse_args()


def run_evaluation() -> None:
    """Evaluate circular search on the golden questions, over all and over current circulars."""
    logging.basicConfig(level=logging.WARNING)
    args = _parse_args()
    eval_settings = get_settings().rag_eval
    search = get_searcher(args.mode)
    try:
        golden_rows = pd.read_parquet(eval_settings.golden_path)
        questions = select_eval_questions(golden_rows, load_ingested_circular_numbers())
        print(
            QUESTION_COUNT_NOTE.format(
                tested=len(questions), total=len(golden_rows), mode=args.mode
            )
        )
        for current_only, title in RUN_TITLES.items():
            results = evaluate_questions(questions, search, eval_settings, current_only)
            print()
            print(format_report(title, summarize_results(results)))
            misses_text = format_misses(results, eval_settings.top_circulars)
            if misses_text:
                print(misses_text)
    finally:
        close_resources()
