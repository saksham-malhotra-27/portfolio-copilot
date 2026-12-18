"""Postgres connection pools for the app database."""

from collections.abc import Callable
from functools import cache
from typing import Any

from psycopg import Connection
from psycopg_pool import ConnectionPool

from portfolio_copilot.config import get_settings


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


@cache
def get_pool() -> ConnectionPool:
    """One data pool for the whole app, created on first use."""
    return create_pool()
