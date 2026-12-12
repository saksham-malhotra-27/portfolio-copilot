"""Postgres connection, schema setup and price cache helpers."""

from collections.abc import Callable
from functools import cache
from typing import Any

from psycopg import Connection
from psycopg.rows import class_row
from psycopg_pool import ConnectionPool

from portfolio_copilot.config import get_settings
from portfolio_copilot.data.models import PricePoint, Source

# CREATE TABLE IF NOT EXISTS never alters a table, so a new Source needs a migration.
SOURCE_VALUES_SQL = ", ".join(f"'{source.value}'" for source in Source)

SCHEMA_STATEMENTS = [
    f"""
    CREATE TABLE IF NOT EXISTS instruments (
        source       TEXT NOT NULL CHECK (source IN ({SOURCE_VALUES_SQL})),
        symbol       TEXT NOT NULL,          -- scheme code or ticker
        name         TEXT,
        last_fetched TIMESTAMPTZ,
        PRIMARY KEY (source, symbol)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS price_history (
        source TEXT    NOT NULL CHECK (source IN ({SOURCE_VALUES_SQL})),
        symbol TEXT    NOT NULL,
        date   DATE    NOT NULL,
        price  NUMERIC NOT NULL,
        PRIMARY KEY (source, symbol, date)
    )
    """,
]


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


def init_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    with get_pool().connection() as conn:
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)


def is_fresh(source: Source, symbol: str, max_age_hours: int | None = None) -> bool:
    """True if this instrument was fetched within max_age_hours (default from settings)."""
    if max_age_hours is None:
        max_age_hours = get_settings().price_cache.max_age_hours
    with get_pool().connection() as conn:
        row = conn.execute(
            """
            SELECT last_fetched > now() - make_interval(hours => %s)
            FROM instruments
            WHERE source = %s AND symbol = %s
            """,
            (max_age_hours, source.value, symbol),
        ).fetchone()
    return bool(row and row[0])


def save_prices(
    source: Source, symbol: str, name: str | None, prices: list[PricePoint]
) -> None:
    """Insert or update price rows and mark the instrument as fetched."""
    with get_pool().connection() as conn:
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO price_history (source, symbol, date, price)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (source, symbol, date) DO UPDATE SET price = EXCLUDED.price
                """,
                [
                    (source.value, symbol, point.price_date, point.price)
                    for point in prices
                ],
            )
        conn.execute(
            """
            INSERT INTO instruments (source, symbol, name, last_fetched)
            VALUES (%s, %s, %s, now())
            ON CONFLICT (source, symbol)
            DO UPDATE SET name = COALESCE(EXCLUDED.name, instruments.name), last_fetched = now()
            """,
            (source.value, symbol, name),
        )


def load_prices(source: Source, symbol: str) -> list[PricePoint]:
    """All cached prices for an instrument, oldest first."""
    with (
        get_pool().connection() as conn,
        conn.cursor(row_factory=class_row(PricePoint)) as cursor,
    ):
        return cursor.execute(
            """
            SELECT date AS price_date, price::float8 AS price
            FROM price_history
            WHERE source = %s AND symbol = %s
            ORDER BY date
            """,
            (source.value, symbol),
        ).fetchall()
