"""Command line job: evaluate the supervisor's routing on labelled cases and print the report."""

import argparse
import logging
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from portfolio_copilot.agents.supervisor import build_router
from portfolio_copilot.clients.llm import (
    MissingApiKeyError,
    create_llm,
    resolve_model_name,
)
from portfolio_copilot.clients.tracing import (
    SESSION_ID_METADATA_KEY,
    TAGS_METADATA_KEY,
    TRACE_NAME_METADATA_KEY,
    build_tracing_callbacks,
    flush_tracing,
    is_tracing_enabled,
)
from portfolio_copilot.config import LLMProvider, get_settings
from portfolio_copilot.constants import CALLBACKS_KEY, METADATA_KEY
from portfolio_copilot.models.routing import (
    Route,
    RouteDecision,
    RoutingResult,
    RoutingSummary,
)
from portfolio_copilot.services.routing_evaluation import (
    UNREADABLE_LABEL,
    RouteDecider,
    build_confusion,
    evaluate_cases,
    find_misses,
    parse_routing_cases,
    select_cases,
    summarize_routing,
)

EVAL_NAME = "routing-eval"
RUN_ID_FORMAT = "%Y%m%d-%H%M%S"
CASES_FILE_ENCODING = "utf-8"

LABEL_WIDTH = 16
COUNT_WIDTH = 7
METRIC_WIDTH = 11
# Wide enough for the longest route name, out_of_scope.
CONFUSION_COLUMN_WIDTH = 13
QUESTION_PREVIEW_CHARS = 100

CONFUSION_COLUMNS = [*Route, UNREADABLE_LABEL]
LINE_SEPARATOR = "\n"
LIST_SEPARATOR = ", "

TITLE = (
    "Routing eval: {case_count} cases, {repeats} run(s) each, {provider} {model}, "
    "{interval}s between calls"
)
TRACING_NOTE = "Langfuse session: {run_id}"
CONFUSION_TITLE = "Expected route (rows) vs chosen route (columns):"
MISSES_TITLE = "Misses:"
MISS_NOTE = "  [{case_id}] {question}\n    accepted {accepted}"
DECISION_NOTE = "    got {route}: {reason}"
UNREADABLE_NOTE = "    got unreadable output"
NO_CASES_NOTE = "No cases match tag {tag!r}."


def _parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Evaluate the supervisor's routing on labelled cases"
    )
    parser.add_argument(
        "--provider",
        type=LLMProvider,
        choices=list(LLMProvider),
        default=settings.llm.provider,
    )
    parser.add_argument(
        "--model",
        default=settings.llm.model,
        help="Defaults to the provider's default model",
    )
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
    config: RunnableConfig = {
        CALLBACKS_KEY: build_tracing_callbacks(),
        METADATA_KEY: {
            SESSION_ID_METADATA_KEY: run_id,
            TRACE_NAME_METADATA_KEY: EVAL_NAME,
            TAGS_METADATA_KEY: [EVAL_NAME],
        },
    }

    last_call_started_at = None

    def _decide_route(messages: list[AnyMessage]) -> RouteDecision | None:
        nonlocal last_call_started_at
        if last_call_started_at is not None:
            elapsed_seconds = time.monotonic() - last_call_started_at
            time.sleep(max(0.0, interval_seconds - elapsed_seconds))
        last_call_started_at = time.monotonic()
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
    raw_cases = yaml.safe_load(args.cases.read_text(encoding=CASES_FILE_ENCODING))
    cases = select_cases(parse_routing_cases(raw_cases), args.tag)
    if not cases:
        print(NO_CASES_NOTE.format(tag=args.tag))
        return

    run_id = f"{EVAL_NAME}-{datetime.now().strftime(RUN_ID_FORMAT)}"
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

    try:
        llm = create_llm(args.provider, model)
    except MissingApiKeyError as error:
        sys.exit(str(error))

    try:
        decide_route = _build_traced_router(llm, run_id, args.interval)
        results = evaluate_cases(cases, decide_route, args.repeats)
    finally:
        flush_tracing()

    print()
    print(format_summary(summarize_routing(results)))
    print()
    print(format_confusion(build_confusion(results)))
    misses_text = format_misses(find_misses(results))
    if misses_text:
        print()
        print(misses_text)
