"""Stock fundamentals through a read through cache: refetch after a day, fall back to the saved copy."""

from portfolio_copilot.clients.market import yahoo
from portfolio_copilot.config import get_settings
from portfolio_copilot.models.market.fundamentals import Fundamentals
from portfolio_copilot.repositories.market.fundamentals import (
    load_fundamentals,
    save_fundamentals,
)


def get_stock_fundamentals(ticker: str) -> Fundamentals:
    """Saved fundamentals while fresh, otherwise fetched from Yahoo and saved.

    A failed fetch returns the older saved copy, and raises only when none exists.
    """
    ticker = ticker.strip().upper()
    max_age_hours = get_settings().fundamentals_cache.max_age_hours
    cached = load_fundamentals(ticker, max_age_hours)
    if cached is not None and cached.is_fresh:
        return cached.fundamentals
    try:
        fundamentals = yahoo.fetch_fundamentals(ticker)
    except yahoo.FETCH_ERRORS:
        if cached is not None:
            return cached.fundamentals
        raise
    save_fundamentals(fundamentals)
    return fundamentals
