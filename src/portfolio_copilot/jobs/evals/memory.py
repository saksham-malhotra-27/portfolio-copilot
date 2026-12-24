"""Command line job: run scripted conversations and check what long term memory holds."""

import argparse
import logging

from portfolio_copilot.agents.token_usage import add_token_totals, build_token_totals
from portfolio_copilot.clients.tracing import is_tracing_enabled
from portfolio_copilot.config import get_settings
from portfolio_copilot.evals.common import Pacer, select_cases
from portfolio_copilot.evals.memory import (
    evaluate_memory_case,
    find_memory_failures,
    parse_memory_cases,
    summarize_memory,
)
from portfolio_copilot.evals.runner import EvalConversation
from portfolio_copilot.jobs.evals.common import (
    ESTIMATED_LLM_CALLS_PER_TURN,
    NO_CASES_NOTE,
    TRACING_NOTE,
    add_model_arguments,
    add_router_arguments,
    add_selection_arguments,
    build_run_id,
    build_tracing_config,
    create_graph_llms_or_exit,
    format_case_tokens,
    format_run_tokens,
    load_case_file,
    print_router_note,
    resolve_graph_choices,
)
from portfolio_copilot.lifecycle import close_resources
from portfolio_copilot.models.evals.memory import MemoryResult, MemorySummary
from portfolio_copilot.repositories.market.tables import init_market_tables

EVAL_NAME = "memory-eval"

LABEL_WIDTH = 14
COUNT_WIDTH = 7
METRIC_WIDTH = 13
NOT_RUN = "-"
LINE_SEPARATOR = "\n"

TITLE = (
    "Memory eval: {case_count} cases, {turn_count} turns, {provider} {model}, "
    "{interval}s between turns"
)
COST_NOTE = "About {calls} LLM calls."
CASE_PROGRESS = "  [{number}/{count}] {case_id}: {outcome}{tokens}"
PASSED_OUTCOME = "passed"
FAILED_OUTCOME = "failed"
ERROR_OUTCOME = "run error"
FAILURES_TITLE = "Failures:"
FAILURE_NOTE = "  [{case_id}]"
PROBLEM_NOTE = "    {problem}"
RUN_ERROR_NOTE = "    run error: {error}"
SAVED_NOTE = "    saved: {profile}"


def _parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Check what scripted conversations save in long term memory"
    )
    add_model_arguments(parser, settings)
    add_router_arguments(parser, settings)
    add_selection_arguments(
        parser,
        settings.memory_eval.cases_path,
        settings.memory_eval.turn_interval_seconds,
    )
    return parser.parse_args()


def _describe_outcome(result: MemoryResult) -> str:
    if result.run_error is not None:
        return ERROR_OUTCOME
    return PASSED_OUTCOME if result.is_passed else FAILED_OUTCOME


def _format_rate(rate: float | None) -> str:
    return NOT_RUN if rate is None else f"{rate:.2f}"


def format_summary(summaries: list[MemorySummary]) -> str:
    """Memory metrics, overall first, then one row per tag."""
    header = (
        f"{'group':<{LABEL_WIDTH}}{'cases':>{COUNT_WIDTH}}{'passed':>{COUNT_WIDTH}}"
        f"{'profile':>{METRIC_WIDTH}}{'recall':>{METRIC_WIDTH}}"
        f"{'false saves':>{METRIC_WIDTH}}{'run errs':>{METRIC_WIDTH}}"
    )
    rows = [
        f"{summary.label:<{LABEL_WIDTH}}{summary.case_count:>{COUNT_WIDTH}}"
        f"{summary.passed_cases:>{COUNT_WIDTH}}"
        f"{_format_rate(summary.profile_accuracy):>{METRIC_WIDTH}}"
        f"{_format_rate(summary.recall_rate):>{METRIC_WIDTH}}"
        f"{summary.false_saves:>{METRIC_WIDTH}}{summary.run_errors:>{METRIC_WIDTH}}"
        for summary in summaries
    ]
    return LINE_SEPARATOR.join([header, *rows])


def format_failures(failures: list[MemoryResult]) -> str:
    """Each failing case with what differed and what was saved; empty if none."""
    if not failures:
        return ""
    lines = [FAILURES_TITLE]
    for failure in failures:
        lines.append(FAILURE_NOTE.format(case_id=failure.case.case_id))
        if failure.run_error is not None:
            lines.append(RUN_ERROR_NOTE.format(error=failure.run_error))
            continue
        lines.extend(
            PROBLEM_NOTE.format(problem=problem)
            for problem in [*failure.profile_problems, *failure.recall_problems]
        )
        lines.append(
            SAVED_NOTE.format(
                profile=failure.profile.model_dump_json(exclude_defaults=True)
            )
        )
    return LINE_SEPARATOR.join(lines)


def run_memory_evaluation() -> None:
    """Run every selected conversation and print the memory scores and failures."""
    logging.basicConfig(level=logging.WARNING)
    args = _parse_args()
    settings = get_settings()
    cases = select_cases(parse_memory_cases(load_case_file(args.cases)), args.tag)
    cases = cases[: args.limit]
    if not cases:
        print(NO_CASES_NOTE.format(tag=args.tag))
        return

    run_id = build_run_id(EVAL_NAME)
    tracing_config = build_tracing_config(EVAL_NAME, run_id)
    main_choice, router_choice = resolve_graph_choices(args)
    turn_count = sum(len(case.steps) for case in cases)
    print(
        TITLE.format(
            case_count=len(cases),
            turn_count=turn_count,
            provider=main_choice.provider.value,
            model=main_choice.model,
            interval=args.interval,
        )
    )
    print_router_note(main_choice, router_choice)
    print(COST_NOTE.format(calls=turn_count * ESTIMATED_LLM_CALLS_PER_TURN))
    if is_tracing_enabled():
        print(TRACING_NOTE.format(run_id=run_id))

    llm, router_llm = create_graph_llms_or_exit(main_choice, router_choice)
    init_market_tables()
    pacer = Pacer(args.interval)
    results = []
    run_tokens = build_token_totals()
    try:
        for number, case in enumerate(cases, start=1):
            conversation = EvalConversation(
                llm,
                settings.memory_eval.user_id,
                tracing_config,
                pacer.wait,
                router_llm,
            )
            result = evaluate_memory_case(case, conversation)
            results.append(result)
            print(
                CASE_PROGRESS.format(
                    number=number,
                    count=len(cases),
                    case_id=case.case_id,
                    outcome=_describe_outcome(result),
                    tokens=format_case_tokens(conversation.token_usage),
                )
            )
            run_tokens = add_token_totals(run_tokens, conversation.token_usage)
    finally:
        close_resources()

    print()
    print(format_summary(summarize_memory(results)))
    print(format_run_tokens(run_tokens, len(results)))
    failures_text = format_failures(find_memory_failures(results))
    if failures_text:
        print()
        print(failures_text)
