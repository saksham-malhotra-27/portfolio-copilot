"""The supervisor's routing choices and the labelled cases that evaluate them."""

from enum import StrEnum, auto

from pydantic import BaseModel, ConfigDict, Field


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


class Speaker(StrEnum):
    """Who said an earlier turn in a routing case."""

    USER = auto()
    ASSISTANT = auto()


class Turn(BaseModel):
    """One earlier message in a routing case's conversation."""

    model_config = ConfigDict(frozen=True)

    speaker: Speaker
    text: str


class RoutingCase(BaseModel):
    """A question with the routes that count as correct for it."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    question: str
    # The first route is the expected one; any listed route counts as correct.
    accepted_routes: tuple[Route, ...] = Field(min_length=1)
    tags: tuple[str, ...] = ()
    # Earlier turns, for follow up questions.
    history: tuple[Turn, ...] = ()

    @property
    def expected_route(self) -> Route:
        """The route the case is mainly about."""
        return self.accepted_routes[0]


class RoutingResult(BaseModel):
    """The router's decisions for one case, one per repeat."""

    case: RoutingCase
    # None when the router's output couldn't be read.
    decisions: tuple[RouteDecision | None, ...]

    @property
    def attempt_count(self) -> int:
        return len(self.decisions)

    @property
    def correct_count(self) -> int:
        return sum(
            decision is not None and decision.route in self.case.accepted_routes
            for decision in self.decisions
        )

    @property
    def false_refusal_count(self) -> int:
        """Attempts sent to out_of_scope when the case is in scope."""
        if Route.OUT_OF_SCOPE in self.case.accepted_routes:
            return 0
        return sum(
            decision is not None and decision.route == Route.OUT_OF_SCOPE
            for decision in self.decisions
        )

    @property
    def unreadable_count(self) -> int:
        return sum(decision is None for decision in self.decisions)

    @property
    def is_correct(self) -> bool:
        return self.correct_count == self.attempt_count

    @property
    def is_unstable(self) -> bool:
        """True when repeats of the same case picked different routes."""
        chosen_routes = {
            decision.route if decision else None for decision in self.decisions
        }
        return len(chosen_routes) > 1


class RoutingSummary(BaseModel):
    """Routing metrics for one group of cases."""

    label: str
    case_count: int
    accuracy: float
    false_refusals: int
    unreadable: int
    unstable_cases: int
