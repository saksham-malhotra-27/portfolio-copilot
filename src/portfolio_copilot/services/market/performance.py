"""Performance and rolling return reports per instrument, in percent."""

from collections.abc import Sequence
from datetime import date, timedelta

from portfolio_copilot.constants import DAYS_PER_YEAR, MIN_PRICES_FOR_VOLATILITY
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.models.market.reports import (
    PerformanceReport,
    RollingReturnsReport,
)
from portfolio_copilot.services.market.returns import (
    absolute_return,
    cagr,
    rolling_returns,
)
from portfolio_copilot.services.market.risk import annualized_volatility, max_drawdown

PERCENT = 100
PERCENT_DECIMALS = 2


def to_pct(value: float) -> float:
    """A fraction as a rounded percentage, e.g. 0.1234 to 12.34."""
    return round(value * PERCENT, PERCENT_DECIMALS)


def _get_period_start(prices: Sequence[PricePoint], years: float) -> date:
    """The date `years` before the last price."""
    return prices[-1].price_date - timedelta(days=round(years * DAYS_PER_YEAR))


def slice_last_years(
    prices: Sequence[PricePoint], years: float | None
) -> list[PricePoint]:
    """Keep only the last `years` of history, or everything when years is None."""
    if not prices:
        raise ValueError("No price history available")
    if years is None:
        return list(prices)
    period_start = _get_period_start(prices, years)
    return [point for point in prices if point.price_date >= period_start]


def has_full_period(
    prices: Sequence[PricePoint], years: float, tolerance_days: int
) -> bool:
    """True when the history starts within `tolerance_days` of the period start."""
    if not prices:
        return False
    period_start = _get_period_start(prices, years)
    return prices[0].price_date <= period_start + timedelta(days=tolerance_days)


def build_performance_report(
    symbol: str, prices: Sequence[PricePoint], years: float | None
) -> PerformanceReport:
    """Returns, risk and worst fall over the last `years`, or the full history when None."""
    window_prices = slice_last_years(prices, years)
    if len(window_prices) < MIN_PRICES_FOR_VOLATILITY:
        raise ValueError(f"Not enough price history for {symbol} in that period")

    try:
        cagr_pct = to_pct(cagr(window_prices))
    except ValueError:
        # Under a year, annualizing would exaggerate the return.
        cagr_pct = None

    drawdown = max_drawdown(window_prices)
    return PerformanceReport(
        symbol=symbol,
        period_start=window_prices[0].price_date,
        period_end=window_prices[-1].price_date,
        start_price=window_prices[0].price,
        end_price=window_prices[-1].price,
        absolute_return_pct=to_pct(absolute_return(window_prices)),
        cagr_pct=cagr_pct,
        annualized_volatility_pct=to_pct(annualized_volatility(window_prices)),
        max_drawdown_pct=to_pct(drawdown.max_drawdown),
        drawdown_peak_date=drawdown.peak_date,
        drawdown_trough_date=drawdown.trough_date,
    )


def build_rolling_report(
    symbol: str, prices: Sequence[PricePoint], window_years: float
) -> RollingReturnsReport:
    """Worst, median and best yearly return over every window of `window_years`."""
    summary = rolling_returns(prices, window_years)
    return RollingReturnsReport(
        symbol=symbol,
        window_years=summary.window_years,
        window_count=summary.window_count,
        worst_pct=to_pct(summary.min_return),
        median_pct=to_pct(summary.median_return),
        best_pct=to_pct(summary.max_return),
        positive_share_pct=to_pct(summary.positive_share),
    )
