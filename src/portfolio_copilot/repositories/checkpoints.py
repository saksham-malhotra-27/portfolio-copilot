"""LangGraph checkpointer backed by Postgres, with its own connection pool."""

from functools import cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from portfolio_copilot.repositories.pool import create_pool

CONNECT_TIMEOUT_SECONDS = 5
# LangGraph's Postgres saver needs prepared statements turned off.
PREPARE_THRESHOLD_DISABLED = 0


@cache
def _get_checkpoint_pool() -> ConnectionPool:
    """A separate pool, because LangGraph needs connection settings like autocommit that the data layer does not."""
    return create_pool(
        {
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": PREPARE_THRESHOLD_DISABLED,
            "connect_timeout": CONNECT_TIMEOUT_SECONDS,
        }
    )


@cache
def get_checkpointer() -> PostgresSaver:
    """One checkpointer for the whole app. Creates LangGraph's tables on first use."""
    checkpointer = PostgresSaver(_get_checkpoint_pool())
    checkpointer.setup()
    return checkpointer


def close_checkpointer() -> None:
    """Close the checkpointer's connection pool."""
    _get_checkpoint_pool().close()
