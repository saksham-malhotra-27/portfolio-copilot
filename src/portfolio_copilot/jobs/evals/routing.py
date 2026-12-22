"""Command line job: evaluate the supervisor's routing on labelled cases and print the report."""

import argparse
import logging
from collections import Counter
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableLambda

from portfolio_copilot.agents.supervisor import build_router
from portfolio_copilot.clients.llm.chat_models import resolve_model_name
from portfolio_copilot.clients.tracing import is_tracing_enabled
from portfolio_copilot.config import get_settings
from portfolio_copilot.constants import LIST_SEPARATOR
from portfolio_copilot.evals.common import Pacer
from portfolio_copilot.evals.routing import (
    UNREADABLE_LABEL,
    RouteDecider,
    build_confusion,
    evaluate_cases,
    find_misses,
    parse_routing_cases,
    select_cases,
    summarize_routing,
)
from portfolio_copilot.jobs.evals.common import (
    NO_CASES_NOTE,
    TRACING_NOTE,
    add_model_arguments,
    build_run_id,
    build_tracing_config,
    create_llm_or_exit,
    load_case_file,
)
from portfolio_copilot.lifecycle import close_resources
from portfolio_copilot.models.agents.routing import Route, RouteDecision
from portfolio_copilot.models.evals.routing import RoutingResult, RoutingSummary

EVAL_NAME = "routing-eval"

LABEL_WIDTH = 16
COUNT_WIDTH = 7
METRIC_WIDTH = 11
# Wide enough for the longest route name, out_of_scope.
CONFUSION_COLUMN_WIDTH = 13
QUESTION_PREVIEW_CHARS = 100

CONFUSION_COLUMNS = [*Route, UNREADABLE_LABEL]
LINE_SEPARATOR = "\n"

TITLE = (
    "Routing eval: {case_count} cases, {repeats} run(s) each, {provider} {model}, "
    "{interval}s between calls"
)
CONFUSION_TITLE = "Expected route (rows) vs chosen route (columns):"
MISSES_TITLE = "Misses:"
MISS_NOTE = "  [{case_id}] {question}\n    accepted {accepted}"
DECISION_NOTE = "    got {route}: {reason}"
UNREADABLE_NOTE = "    got unreadable output"


def _parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Evaluate the supervisor's routing on labelled cases"
    )
    add_model_arguments(parser, settings)
    parser.add_argument(
        "--tag", default=None, help="Only run cases with this tag, e.g. multi-part"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=settings.routing_eval.repeats,
        help="Times each case is routed; above 1 also finds unstable cases",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=settings.routing_eval.call_interval_seconds,
        help="Minimum seconds between router calls, to stay within rate limits",
    )
    parser.add_argument("--cases", type=Path, default=settings.routing_eval.cases_path)
    return parser.parse_args()


def _build_traced_router(
    llm: BaseChatModel, run_id: str, interval_seconds: float
) -> RouteDecider:
    """The app's router, paced between calls, with each call in one Langfuse session."""
    traced_router = RunnableLambda(build_router(llm))
    config = build_tracing_config(EVAL_NAME, run_id)
    pacer = Pacer(interval_seconds)

    def _decide_route(messages: list[AnyMessage]) -> RouteDecision | None:
        pacer.wait()
        return traced_router.invoke(messages, config)

    return _decide_route


def format_summary(summaries: list[RoutingSummary]) -> str:
    """The metrics table: overall first, then one row per tag."""
    header = (
        f"{'group':<{LABEL_WIDTH}}{'cases':>{COUNT_WIDTH}}"
        f"{'accuracy':>{METRIC_WIDTH}}{'refusals':>{METRIC_WIDTH}}"
        f"{'unreadable':>{METRIC_WIDTH}}{'unstable':>{METRIC_WIDTH}}"
    )
    rows = [
        f"{summary.label:<{LABEL_WIDTH}}{summary.case_count:>{COUNT_WIDTH}}"
        f"{summary.accuracy:>{METRIC_WIDTH}.2f}{summary.false_refusals:>{METRIC_WIDTH}}"
        f"{summary.unreadable:>{METRIC_WIDTH}}{summary.unstable_cases:>{METRIC_WIDTH}}"
        for summary in summaries
    ]
    return LINE_SEPARATOR.join([header, *rows])


def format_confusion(confusion: dict[str, Counter[str]]) -> str:
    """Counts of chosen routes for each expected route."""
    header = f"{'expected':<{LABEL_WIDTH}}" + "".join(
        f"{column:>{CONFUSION_COLUMN_WIDTH}}" for column in CONFUSION_COLUMNS
    )
    rows = [
        f"{expected_route:<{LABEL_WIDTH}}"
        + "".join(
            f"{confusion[expected_route][column]:>{CONFUSION_COLUMN_WIDTH}}"
            for column in CONFUSION_COLUMNS
        )
        for expected_route in Route
        if expected_route in confusion
    ]
    return LINE_SEPARATOR.join([CONFUSION_TITLE, header, *rows])


def format_misses(misses: list[RoutingResult]) -> str:
    """Each wrong case with the router's own reason; empty if there are none."""
    if not misses:
        return ""
    lines = [MISSES_TITLE]
    for miss in misses:
        lines.append(
            MISS_NOTE.format(
                case_id=miss.case.case_id,
                question=miss.case.question[:QUESTION_PREVIEW_CHARS],
                accepted=LIST_SEPARATOR.join(miss.case.accepted_routes),
            )
        )
        lines.extend(
            DECISION_NOTE.format(route=decision.route, reason=decision.reason)
            if decision
            else UNREADABLE_NOTE
            for decision in miss.decisions
        )
    return LINE_SEPARATOR.join(lines)


def run_routing_evaluation() -> None:
    """Route every labelled case with the chosen model and print the metrics and misses."""
    logging.basicConfig(level=logging.WARNING)
    args = _parse_args()
    cases = select_cases(parse_routing_cases(load_case_file(args.cases)), args.tag)
    if not cases:
        print(NO_CASES_NOTE.format(tag=args.tag))
        return

    run_id = build_run_id(EVAL_NAME)
    model = resolve_model_name(args.provider, args.model)
    print(
        TITLE.format(
            case_count=len(cases),
            repeats=args.repeats,
            provider=args.provider.value,
            model=model,
            interval=args.interval,
        )
    )
    if is_tracing_enabled():
        print(TRACING_NOTE.format(run_id=run_id))

    llm = create_llm_or_exit(args.provider, model)
    try:
        decide_route = _build_traced_router(llm, run_id, args.interval)
        results = evaluate_cases(cases, decide_route, args.repeats)
    finally:
        close_resources()

    print()
    print(format_summary(summarize_routing(results)))
    print()
    print(format_confusion(build_confusion(results)))
    misses_text = format_misses(find_misses(results))
    if misses_text:
        print()
        print(misses_text)
