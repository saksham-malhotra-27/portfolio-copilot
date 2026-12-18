"""Fake chat models shared by the agent, graph and checkpointer tests."""

from collections.abc import Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from portfolio_copilot.agents.supervisor import PARSED_KEY, RouteDecision


class FakeToolModel(GenericFakeChatModel):
    """Returns pre-written replies and route decisions in order."""

    route_decisions: Iterator[RouteDecision | None] = Field(
        default_factory=lambda: iter(())
    )

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(
            lambda _messages: {PARSED_KEY: next(self.route_decisions)}
        )
