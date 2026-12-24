"""Ranking requests and results for funds and stocks. Percentages are already x100."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from portfolio_copilot.models.market.fundamentals import Fundamentals
from portfolio_copilot.models.market.reports import (
    PerformanceReport,
    RollingReturnsReport,
)


class RankMetric(StrEnum):
    """Metrics a ranking can sort by."""

    CAGR = "cagr"
    ABSOLUTE_RETURN = "absolute_return"
    VOLATILITY = "volatility"
    MAX_DRAWDOWN = "max_drawdown"
    RETURN_TO_VOLATILITY = "return_to_volatility"
    ROLLING_MEDIAN_RETURN = "rolling_median_return"
    ROLLING_POSITIVE_SHARE = "rolling_positive_share"
    PE_RATIO = "pe_ratio"
    FORWARD_PE = "forward_pe"
    PRICE_TO_BOOK = "price_to_book"
    DIVIDEND_YIELD = "dividend_yield"
    RETURN_ON_EQUITY = "return_on_equity"
    DEBT_TO_EQUITY = "debt_to_equity"
    MARKET_CAP = "market_cap"


class MetricData(StrEnum):
    """The data a metric is computed from."""

    PRICES = "prices"
    FUNDAMENTALS = "fundamentals"


class Candidate(BaseModel):
    """One fund or stock that can be ranked."""

    model_config = ConfigDict(frozen=True)

    # Scheme code for a fund, Yahoo ticker for a stock.
    symbol: str
    name: str
    # Category for a fund, industry for a stock.
    group: str | None = None


class CandidateMetrics(BaseModel):
    """What was computed for one candidate; only the data its metric needs is filled."""

    performance: PerformanceReport | None = None
    rolling: RollingReturnsReport | None = None
    fundamentals: Fundamentals | None = None


class RankingRequest(BaseModel):
    """How to rank: the metric, the periods and the filters."""

    metric: RankMetric
    years: float
    rolling_window_years: float
    name_contains: str | None = None
    group_contains: str | None = None
    top_n: int


class RankedEntry(BaseModel):
    """One ranked fund or stock with the numbers computed for it."""

    rank: int
    symbol: str
    name: str
    group: str | None = None
    # The value the ranking sorted by.
    score: float
    cagr_pct: float | None = None
    absolute_return_pct: float | None = None
    annualized_volatility_pct: float | None = None
    max_drawdown_pct: float | None = None
    rolling_median_pct: float | None = None
    rolling_positive_share_pct: float | None = None
    fundamentals: Fundamentals | None = None


class SkippedEntry(BaseModel):
    """A candidate that could not be ranked, and why."""

    symbol: str
    name: str
    reason: str


class Ranking(BaseModel):
    """The ranked candidates of one universe, plus the ones that were skipped."""

    universe: str
    metric: RankMetric
    # Price metrics only; None when the metric uses fundamentals.
    years: float | None = None
    rolling_window_years: float | None = None
    candidate_count: int
    ranked: list[RankedEntry]
    skipped: list[SkippedEntry]
