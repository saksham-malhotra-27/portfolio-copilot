"""Integration tests for the stock fundamentals table: need the running Postgres."""

import pytest

from portfolio_copilot.models.market.fundamentals import Fundamentals
from portfolio_copilot.repositories.market.fundamentals import (
    load_fundamentals,
    save_fundamentals,
)
from portfolio_copilot.repositories.pool import get_pool

pytestmark = pytest.mark.integration

TEST_SYMBOL = "TEST-FUNDAMENTALS.NS"
MAX_AGE_HOURS = 24


@pytest.fixture
def clean_symbol():
    yield TEST_SYMBOL
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM stock_fundamentals WHERE symbol = %s", (TEST_SYMBOL,))


def test_saved_fundamentals_round_trip_and_replace(clean_symbol):
    assert load_fundamentals(clean_symbol, MAX_AGE_HOURS) is None

    save_fundamentals(Fundamentals(symbol=clean_symbol, trailing_pe=18.0))
    save_fundamentals(Fundamentals(symbol=clean_symbol, trailing_pe=19.5))
    cached = load_fundamentals(clean_symbol, MAX_AGE_HOURS)

    assert cached.fundamentals.trailing_pe == 19.5
    assert cached.is_fresh


def test_old_rows_are_stale(clean_symbol):
    save_fundamentals(Fundamentals(symbol=clean_symbol))
    with get_pool().connection() as conn:
        conn.execute(
            "UPDATE stock_fundamentals SET fetched_at = now() - interval '2 days' "
            "WHERE symbol = %s",
            (clean_symbol,),
        )

    assert not load_fundamentals(clean_symbol, MAX_AGE_HOURS).is_fresh
