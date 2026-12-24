"""The supervisor: decides which agents answer each question."""

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage

from portfolio_copilot.agents.prompts import ROUTER_PROMPT
from portfolio_copilot.agents.summarizer import NO_SUMMARY, format_summary_note
from portfolio_copilot.agents.token_usage import count_message_tokens
from portfolio_copilot.agents.workers import select_conversation
from portfolio_copilot.constants import (
    ANALYSIS_AGENT_NODE,
    GENERAL_AGENT_NODE,
    OUT_OF_SCOPE_NODE,
    PARSED_KEY,
    RAW_KEY,
    RULES_AGENT_NODE,
)
from portfolio_copilot.models.agents.routing import Route, RouteDecision
from portfolio_copilot.models.agents.token_usage import TokenTotals

# Agents that run for each route, in order.
ROUTE_PLANS = {
    Route.ANALYSIS: [ANALYSIS_AGENT_NODE],
    Route.RULES: [RULES_AGENT_NODE],
    Route.BOTH: [ANALYSIS_AGENT_NODE, RULES_AGENT_NODE],
    Route.OUT_OF_SCOPE: [OUT_OF_SCOPE_NODE],
}

# Used when the model's routing output can't be read.
FALLBACK_ROUTE = "fallback"
FALLBACK_REASON = "Routing output could not be read."
FALLBACK_PLAN = [GENERAL_AGENT_NODE]


@dataclass(frozen=True)
class RouterCall:
    """One routing call: the decision, or None if unreadable, and the tokens it used."""

    decision: RouteDecision | None
    token_usage: TokenTotals


def build_router_call(
    llm: BaseChatModel,
) -> Callable[[list[AnyMessage], str], RouterCall]:
    """A function that routes the conversation so far, given the thread's summary."""
    structured_llm = llm.with_structured_output(RouteDecision, include_raw=True)

    def _call_router(messages: list[AnyMessage], summary: str) -> RouterCall:
        system_message = SystemMessage(ROUTER_PROMPT + format_summary_note(summary))
        result = structured_llm.invoke([system_message, *select_conversation(messages)])
        raw_message: AIMessage | None = result.get(RAW_KEY)
        return RouterCall(
            decision=result[PARSED_KEY],
            token_usage=count_message_tokens([raw_message]),
        )

    return _call_router


def build_router(
    llm: BaseChatModel,
) -> Callable[[list[AnyMessage]], RouteDecision | None]:
    """A function that picks the route for the conversation so far, or None if it can't."""
    call_router = build_router_call(llm)

    def _decide_route(messages: list[AnyMessage]) -> RouteDecision | None:
        return call_router(messages, NO_SUMMARY).decision

    return _decide_route
