"""The stock fundamentals cache table: one row of numbers per ticker."""

from psycopg.types.json import Jsonb

from portfolio_copilot.models.market.fundamentals import (
    CachedFundamentals,
    Fundamentals,
)
from portfolio_copilot.repositories.pool import get_pool

# The numbers are stored as JSON, so a new field needs no migration.
CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS stock_fundamentals (
        symbol     TEXT PRIMARY KEY,
        data       JSONB NOT NULL,
        fetched_at TIMESTAMPTZ NOT NULL
    )
"""
SELECT_SQL = """
    SELECT data, fetched_at > now() - make_interval(hours => %s)
    FROM stock_fundamentals
    WHERE symbol = %s
"""
UPSERT_SQL = """
    INSERT INTO stock_fundamentals (symbol, data, fetched_at)
    VALUES (%s, %s, now())
    ON CONFLICT (symbol) DO UPDATE SET data = EXCLUDED.data, fetched_at = now()
"""


def init_fundamentals_table() -> None:
    """Create the table if it doesn't exist. Safe to call on every startup."""
    with get_pool().connection() as conn:
        conn.execute(CREATE_TABLE_SQL)


def load_fundamentals(symbol: str, max_age_hours: int) -> CachedFundamentals | None:
    """The saved fundamentals and whether they are fresh, or None if never saved."""
    with get_pool().connection() as conn:
        row = conn.execute(SELECT_SQL, (max_age_hours, symbol)).fetchone()
    if row is None:
        return None
    data, is_fresh = row
    return CachedFundamentals(
        fundamentals=Fundamentals.model_validate(data), is_fresh=bool(is_fresh)
    )


def save_fundamentals(fundamentals: Fundamentals) -> None:
    """Insert or replace the ticker's fundamentals and mark them as just fetched."""
    with get_pool().connection() as conn:
        conn.execute(
            UPSERT_SQL, (fundamentals.symbol, Jsonb(fundamentals.model_dump()))
        )
