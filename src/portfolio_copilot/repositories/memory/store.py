"""LangGraph store backed by Postgres, holding user memories across threads."""

from functools import cache

from langgraph.store.postgres import PostgresStore

from portfolio_copilot.repositories.pool import get_langgraph_pool


@cache
def get_memory_store() -> PostgresStore:
    """One store for the whole app. Creates its tables on first use."""
    store = PostgresStore(get_langgraph_pool())
    store.setup()
    return store
