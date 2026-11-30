"""Stock price history from Yahoo Finance (via yfinance), cached in Postgres."""

import math

import yfinance as yf

from portfolio_copilot.config import get_settings
from portfolio_copilot.data.cache import get_cached_prices
from portfolio_copilot.data.models import PricePoint, Source

SOURCE = Source.STOCK
HISTORY_PERIOD = "5y"
CLOSE_COLUMN = "Close"
# yfinance raises many unrelated error types.
REFRESH_ERRORS = (Exception,)


def _fetch_price_history(ticker: str) -> list[PricePoint]:
    """Daily closing prices for a ticker over HISTORY_PERIOD, adjusted for splits and dividends."""
    history = yf.Ticker(ticker).history(
        period=HISTORY_PERIOD,
        auto_adjust=True,
        timeout=get_settings().http_timeout_seconds,
    )
    if history.empty:
        raise ValueError(f"No price data for ticker {ticker}")

    return [
        PricePoint(price_date=timestamp.date(), price=float(close))
        for timestamp, close in history[CLOSE_COLUMN].items()
        if not math.isnan(close) and close > 0
    ]


def get_stock_history(ticker: str) -> list[PricePoint]:
    """Price history for a ticker (e.g. TCS.NS, VOO), oldest first. Refreshes when the cache is stale."""
    ticker = ticker.strip().upper()
    return get_cached_prices(
        SOURCE,
        ticker,
        lambda: (None, _fetch_price_history(ticker)),
        REFRESH_ERRORS,
    )
