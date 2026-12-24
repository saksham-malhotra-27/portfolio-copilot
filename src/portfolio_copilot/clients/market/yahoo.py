"""Stock price history and company fundamentals from Yahoo Finance, via yfinance."""

import math
from typing import Any

import yfinance as yf

from portfolio_copilot.config import get_settings
from portfolio_copilot.models.market.fundamentals import Fundamentals
from portfolio_copilot.models.market.prices import PricePoint

HISTORY_PERIOD = "5y"
CLOSE_COLUMN = "Close"
# yfinance raises many unrelated error types.
FETCH_ERRORS = (Exception,)

# Yahoo's info keys. dividendYield is already a percent; returnOnEquity is a fraction.
QUOTE_TYPE_KEY = "quoteType"
LONG_NAME_KEY = "longName"
SHORT_NAME_KEY = "shortName"
SECTOR_KEY = "sector"
INDUSTRY_KEY = "industry"
CURRENCY_KEY = "currency"
TRAILING_PE_KEY = "trailingPE"
FORWARD_PE_KEY = "forwardPE"
PRICE_TO_BOOK_KEY = "priceToBook"
DIVIDEND_YIELD_PCT_KEY = "dividendYield"
RETURN_ON_EQUITY_KEY = "returnOnEquity"
DEBT_TO_EQUITY_PCT_KEY = "debtToEquity"
MARKET_CAP_KEY = "marketCap"
PERCENT = 100
RATIO_DECIMALS = 2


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


def _read_number(info: dict[str, Any], key: str, scale: float = 1) -> float | None:
    value = info.get(key)
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    if math.isnan(value):
        return None
    return round(value * scale, RATIO_DECIMALS)


def parse_fundamentals(ticker: str, info: dict[str, Any]) -> Fundamentals:
    """Fundamentals from a yfinance info dict, with every percentage x100."""
    if info.get(QUOTE_TYPE_KEY) is None:
        raise ValueError(f"No company data for ticker {ticker}")
    return Fundamentals(
        symbol=ticker,
        name=info.get(LONG_NAME_KEY) or info.get(SHORT_NAME_KEY),
        sector=info.get(SECTOR_KEY),
        industry=info.get(INDUSTRY_KEY),
        currency=info.get(CURRENCY_KEY),
        trailing_pe=_read_number(info, TRAILING_PE_KEY),
        forward_pe=_read_number(info, FORWARD_PE_KEY),
        price_to_book=_read_number(info, PRICE_TO_BOOK_KEY),
        dividend_yield_pct=_read_number(info, DIVIDEND_YIELD_PCT_KEY),
        return_on_equity_pct=_read_number(info, RETURN_ON_EQUITY_KEY, PERCENT),
        debt_to_equity_pct=_read_number(info, DEBT_TO_EQUITY_PCT_KEY),
        market_cap=_read_number(info, MARKET_CAP_KEY),
    )


def fetch_fundamentals(ticker: str) -> Fundamentals:
    """The latest valuation and profitability numbers for a ticker."""
    return parse_fundamentals(ticker, yf.Ticker(ticker).info)
