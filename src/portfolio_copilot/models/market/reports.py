"""What the market tools return to the LLM. Percentages are already x100."""

from datetime import date

from pydantic import BaseModel


class PerformanceReport(BaseModel):
    """Returns, risk and worst fall for one instrument over a period."""

    symbol: str
    period_start: date
    period_end: date
    start_price: float
    end_price: float
    absolute_return_pct: float
    # None when the period is shorter than a year.
    cagr_pct: float | None
    annualized_volatility_pct: float
    max_drawdown_pct: float
    drawdown_peak_date: date
    drawdown_trough_date: date


class RollingReturnsReport(BaseModel):
    """Worst, median and best yearly return over every window of one length."""

    symbol: str
    window_years: float
    window_count: int
    worst_pct: float
    median_pct: float
    best_pct: float
    positive_share_pct: float
