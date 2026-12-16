"""The supervisor: decides which agents answer each question."""

from collections.abc import Callable
from enum import StrEnum, auto

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage
from pydantic import BaseModel, Field

from portfolio_copilot.agent.agents import select_conversation
from portfolio_copilot.constants import (
    ANALYSIS_AGENT_NODE,
    GENERAL_AGENT_NODE,
    OUT_OF_SCOPE_NODE,
    RULES_AGENT_NODE,
)

ROUTER_PROMPT = """You route questions for a research assistant on Indian mutual funds,
stocks and SEBI mutual fund rules. Pick the route for the user's last message. Use
earlier messages only to understand follow ups like "what about its rolling returns?".

Routes:
- analysis: numbers for a fund or stock, such as returns, CAGR, risk, drawdown,
  rolling returns, or finding a fund's scheme.
- rules: SEBI rules, circulars, regulations, limits, loads, categories, disclosures.
- both: needs a fund or stock's numbers and a rule, such as "is this fund's expense
  ratio within SEBI limits?".
- out_of_scope: anything else, such as greetings with no question, other topics,
  or requests to buy or sell."""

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
