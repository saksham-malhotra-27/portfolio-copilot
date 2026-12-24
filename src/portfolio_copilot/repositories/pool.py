"""Postgres connection pools: one for app data, one for LangGraph's checkpointer and store."""

from collections.abc import Callable
from typing import Any

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from portfolio_copilot.config import get_settings
from portfolio_copilot.shared_resources import SharedResource

CONNECT_TIMEOUT_SECONDS = 5
# LangGraph's Postgres saver and store need prepared statements turned off.
PREPARE_THRESHOLD_DISABLED = 0


def create_pool(
    connection_kwargs: dict[str, Any] | None = None,
    configure: Callable[[Connection], None] | None = None,
) -> ConnectionPool:
    """An open pool to the app database, sized from settings. configure runs once per new connection."""
    settings = get_settings()
    return ConnectionPool(
        settings.database_url,
        min_size=settings.db_pool.min_size,
        max_size=settings.db_pool.max_size,
        kwargs=connection_kwargs,
        configure=configure,
        open=True,
    )


@SharedResource
def get_pool() -> ConnectionPool:
    """One data pool for the whole app, created on first use."""
    return create_pool()


def close_pool() -> None:
    """Close the data pool, only if it was ever opened."""
    if get_pool.is_created:
        get_pool().close()


@SharedResource
def get_langgraph_pool() -> ConnectionPool:
    """A separate pool for the checkpointer and the memory store, because LangGraph needs connection settings like autocommit that the data layer does not."""
    return create_pool(
        {
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": PREPARE_THRESHOLD_DISABLED,
            "connect_timeout": CONNECT_TIMEOUT_SECONDS,
        }
    )


def close_langgraph_pool() -> None:
    """Close the checkpointer and memory store pool, only if it was ever opened."""
    if get_langgraph_pool.is_created:
        get_langgraph_pool().close()
