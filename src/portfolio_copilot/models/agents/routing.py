"""The supervisor's routing choices for each user message."""

from enum import StrEnum, auto

from pydantic import BaseModel, Field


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
