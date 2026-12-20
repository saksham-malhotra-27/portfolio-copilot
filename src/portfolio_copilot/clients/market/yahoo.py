"""Stock price history from Yahoo Finance, via yfinance."""

import math

import yfinance as yf

from portfolio_copilot.config import get_settings
from portfolio_copilot.models.market.prices import PricePoint

HISTORY_PERIOD = "5y"
CLOSE_COLUMN = "Close"
# yfinance raises many unrelated error types.
FETCH_ERRORS = (Exception,)


def fetch_price_history(ticker: str) -> list[PricePoint]:
    """Daily closing prices for a ticker over HISTORY_PERIOD, adjusted for splits and dividends."""
    history = yf.Ticker(ticker).history(
        period=HISTORY_PERIOD,
        auto_adjust=True,
        timeout=get_settings().http.timeout_seconds,
    )
    if history.empty:
        raise ValueError(f"No price data for ticker {ticker}")

    return [
        PricePoint(price_date=timestamp.date(), price=float(close))
        for timestamp, close in history[CLOSE_COLUMN].items()
        if not math.isnan(close) and close > 0
    ]
