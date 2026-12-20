"""LangGraph checkpointer backed by Postgres, saving every conversation turn."""

from functools import cache

from langgraph.checkpoint.postgres import PostgresSaver

from portfolio_copilot.repositories.pool import get_langgraph_pool


@cache
def get_checkpointer() -> PostgresSaver:
    """One checkpointer for the whole app. Creates LangGraph's tables on first use."""
    checkpointer = PostgresSaver(get_langgraph_pool())
    checkpointer.setup()
    return checkpointer
