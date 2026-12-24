"""Command line job: run real turns on labelled questions and score the answers."""

import argparse
import logging

from portfolio_copilot.agents.token_usage import add_token_totals, build_token_totals
from portfolio_copilot.clients.tracing import is_tracing_enabled
from portfolio_copilot.config import LLMProvider, get_settings
from portfolio_copilot.constants import LIST_SEPARATOR
from portfolio_copilot.evals.answer_checks import CODE_CHECKS
from portfolio_copilot.evals.answer_judge import build_judge_checks
from portfolio_copilot.evals.answers import (
    JUDGE_CHECKS,
    build_check_registry,
    evaluate_answer_case,
    find_failures,
    needs_judge,
    parse_answer_cases,
    require_registered_checks,
    summarize_answers,
)
from portfolio_copilot.evals.common import Pacer, select_cases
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
    create_llm_or_exit,
    format_case_tokens,
    format_run_tokens,
    load_case_file,
    print_router_note,
    resolve_graph_choices,
)
from portfolio_copilot.lifecycle import close_resources
from portfolio_copilot.models.evals.answers import (
    AnswerCase,
    AnswerResult,
    AnswerSummary,
    CheckName,
)
from portfolio_copilot.repositories.market.tables import init_market_tables

EVAL_NAME = "answer-eval"
# The answer eval's cases use one placeholder user; memory has its own eval.
ANSWER_EVAL_USER_ID = "answer-eval-user"

LABEL_WIDTH = 14
COUNT_WIDTH = 7
COLUMN_GAP = 2
# Wide enough for the longest check name, so headers never run together.
CHECK_WIDTH = max(len(check_name) for check_name in CheckName) + COLUMN_GAP
NOT_RUN = "-"
QUESTION_PREVIEW_CHARS = 100
ANSWER_PREVIEW_CHARS = 300
LINE_SEPARATOR = "\n"

TITLE = (
    "Answer eval: {case_count} cases, {provider} {model}, judge {judge}, "
    "{interval}s between turns"
)
NO_JUDGE = "none"
JUDGE_LABEL = "{provider} {model}"
COST_NOTE = "About {calls} LLM calls ({turns} turns, {judge_calls} judge calls)."
CASE_PROGRESS = "  [{number}/{count}] {case_id}: {outcome}{tokens}"
PASSED_OUTCOME = "passed"
FAILED_OUTCOME = "failed {checks}"
ERROR_OUTCOME = "run error"
FAILURES_TITLE = "Failures:"
FAILURE_NOTE = "  [{case_id}] {question}"
CHECK_FAILURE_NOTE = "    {check}: {reason}"
RUN_ERROR_NOTE = "    run error: {error}"
TOOL_ERROR_NOTE = "    tool error in {tool}: {error}"
ANSWER_NOTE = "    answer: {answer}"


def _parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Score real answers on labelled questions"
    )
    add_model_arguments(parser, settings)
    add_router_arguments(parser, settings)
    parser.add_argument(
        "--judge-provider",
        type=LLMProvider,
        choices=list(LLMProvider),
        default=settings.answer_eval.judge_provider,
    )
    parser.add_argument("--judge-model", default=settings.answer_eval.judge_model)
    add_selection_arguments(
        parser,
        settings.answer_eval.cases_path,
        settings.answer_eval.turn_interval_seconds,
    )
    return parser.parse_args()


def estimate_llm_calls(cases: list[AnswerCase]) -> tuple[int, int, int]:
    """Rough (total, turns, judge calls) for the selected cases."""
    turn_count = sum(len(case.setup_turns) + 1 for case in cases)
    judge_calls = sum(check in JUDGE_CHECKS for case in cases for check in case.checks)
    return (
        turn_count * ESTIMATED_LLM_CALLS_PER_TURN + judge_calls,
        turn_count,
        judge_calls,
    )


def _describe_outcome(result: AnswerResult) -> str:
    if result.run_error is not None:
        return ERROR_OUTCOME
    if result.failed_checks:
        return FAILED_OUTCOME.format(
            checks=LIST_SEPARATOR.join(check.check for check in result.failed_checks)
        )
    return PASSED_OUTCOME


def _format_rate(rate: float | None) -> str:
    return NOT_RUN if rate is None else f"{rate:.2f}"


def format_summary(summaries: list[AnswerSummary]) -> str:
    """Pass rate per check, overall first, then one row per tag."""
    header = (
        f"{'group':<{LABEL_WIDTH}}{'cases':>{COUNT_WIDTH}}{'passed':>{COUNT_WIDTH}}"
        + "".join(f"{check_name:>{CHECK_WIDTH}}" for check_name in CheckName)
        + f"{'tool errs':>{CHECK_WIDTH}}{'run errs':>{CHECK_WIDTH}}"
    )
    rows = [
        f"{summary.label:<{LABEL_WIDTH}}{summary.case_count:>{COUNT_WIDTH}}"
        f"{summary.passed_cases:>{COUNT_WIDTH}}"
        + "".join(
            f"{_format_rate(summary.check_pass_rates[check_name]):>{CHECK_WIDTH}}"
            for check_name in CheckName
        )
        + f"{summary.tool_error_cases:>{CHECK_WIDTH}}{summary.run_errors:>{CHECK_WIDTH}}"
        for summary in summaries
    ]
    return LINE_SEPARATOR.join([header, *rows])


def format_failures(failures: list[AnswerResult]) -> str:
    """Each failing case with the reasons and a preview of the answer; empty if none."""
    if not failures:
        return ""
    lines = [FAILURES_TITLE]
    for failure in failures:
        lines.append(
            FAILURE_NOTE.format(
                case_id=failure.case.case_id,
                question=failure.case.question[:QUESTION_PREVIEW_CHARS],
            )
        )
        if failure.run_error is not None:
            lines.append(RUN_ERROR_NOTE.format(error=failure.run_error))
            continue
        lines.extend(
            CHECK_FAILURE_NOTE.format(check=check.check, reason=check.reason)
            for check in failure.failed_checks
        )
        lines.extend(
            TOOL_ERROR_NOTE.format(tool=tool_call.name, error=tool_call.error)
            for tool_call in failure.turn.tool_errors
        )
        lines.append(
            ANSWER_NOTE.format(answer=failure.turn.answer[:ANSWER_PREVIEW_CHARS])
        )
    return LINE_SEPARATOR.join(lines)


def run_answer_evaluation() -> None:
    """Run every selected case on the chosen model and print the scores and failures."""
    logging.basicConfig(level=logging.WARNING)
    args = _parse_args()
    cases = select_cases(parse_answer_cases(load_case_file(args.cases)), args.tag)
    cases = cases[: args.limit]
    if not cases:
        print(NO_CASES_NOTE.format(tag=args.tag))
        return

    run_id = build_run_id(EVAL_NAME)
    tracing_config = build_tracing_config(EVAL_NAME, run_id)
    main_choice, router_choice = resolve_graph_choices(args)
    is_judged = needs_judge(cases)
    judge_label = (
        JUDGE_LABEL.format(provider=args.judge_provider.value, model=args.judge_model)
        if is_judged
        else NO_JUDGE
    )
    print(
        TITLE.format(
            case_count=len(cases),
            provider=main_choice.provider.value,
            model=main_choice.model,
            judge=judge_label,
            interval=args.interval,
        )
    )
    print_router_note(main_choice, router_choice)
    total_calls, turn_count, judge_calls = estimate_llm_calls(cases)
    print(
        COST_NOTE.format(calls=total_calls, turns=turn_count, judge_calls=judge_calls)
    )
    if is_tracing_enabled():
        print(TRACING_NOTE.format(run_id=run_id))

    llm, router_llm = create_graph_llms_or_exit(main_choice, router_choice)
    checks = list(CODE_CHECKS)
    if is_judged:
        judge_llm = create_llm_or_exit(args.judge_provider, args.judge_model)
        checks.extend(build_judge_checks(judge_llm, tracing_config))
    checks_by_name = build_check_registry(checks)
    require_registered_checks(cases, checks_by_name)

    init_market_tables()
    pacer = Pacer(args.interval)
    results = []
    run_tokens = build_token_totals()
    try:
        for number, case in enumerate(cases, start=1):
            conversation = EvalConversation(
                llm, ANSWER_EVAL_USER_ID, tracing_config, pacer.wait, router_llm
            )
            result = evaluate_answer_case(case, conversation, checks_by_name)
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
    print(format_summary(summarize_answers(results)))
    print(format_run_tokens(run_tokens, len(results)))
    failures_text = format_failures(find_failures(results))
    if failures_text:
        print()
        print(failures_text)
