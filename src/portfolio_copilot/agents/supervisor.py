"""The supervisor: decides which agents answer each question."""

from collections.abc import Callable
from enum import StrEnum, auto

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage
from pydantic import BaseModel, Field

from portfolio_copilot.agents.prompts import ROUTER_PROMPT
from portfolio_copilot.agents.workers import select_conversation
from portfolio_copilot.constants import (
    ANALYSIS_AGENT_NODE,
    GENERAL_AGENT_NODE,
    OUT_OF_SCOPE_NODE,
    RULES_AGENT_NODE,
)

PARSED_KEY = "parsed"


class Route(StrEnum):
    """The choices the supervisor can make."""

    ANALYSIS = auto()
    RULES = auto()
    BOTH = auto()
    OUT_OF_SCOPE = auto()


class RouteDecision(BaseModel):
    """Which agents should answer the user's last message."""

    route: Route = Field(description="The route for the user's last message.")
    reason: str = Field(description="One short sentence on why.")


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


def build_router(
    llm: BaseChatModel,
) -> Callable[[list[AnyMessage]], RouteDecision | None]:
    """A function that picks the route for the conversation so far, or None if it can't."""
    structured_llm = llm.with_structured_output(RouteDecision, include_raw=True)

    def _decide_route(messages: list[AnyMessage]) -> RouteDecision | None:
        result = structured_llm.invoke(
            [SystemMessage(ROUTER_PROMPT), *select_conversation(messages)]
        )
        return result[PARSED_KEY]

    return _decide_route
