"""Unit tests for ranking performance reports and checking the period is covered."""

from datetime import date, timedelta

import pytest

from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.models.market.reports import PerformanceReport, RankMetric
from portfolio_copilot.services.market.performance import has_full_period
from portfolio_copilot.services.market.ranking import rank_reports

PERIOD_END = date(2026, 12, 16)


def _report(
    symbol: str, cagr_pct: float | None, volatility_pct: float, drawdown_pct: float
) -> PerformanceReport:
    return PerformanceReport(
        symbol=symbol,
        period_start=date(2023, 12, 16),
        period_end=PERIOD_END,
        start_price=100,
        end_price=130,
        absolute_return_pct=30,
        cagr_pct=cagr_pct,
        annualized_volatility_pct=volatility_pct,
        max_drawdown_pct=drawdown_pct,
        drawdown_peak_date=date(2024, 6, 1),
        drawdown_trough_date=date(2024, 9, 1),
    )


# steady: low return, low risk. rocket: high return, high risk.
STEADY = _report("steady", cagr_pct=10, volatility_pct=5, drawdown_pct=-4)
ROCKET = _report("rocket", cagr_pct=20, volatility_pct=25, drawdown_pct=-30)
MIDDLE = _report("middle", cagr_pct=15, volatility_pct=10, drawdown_pct=-12)


@pytest.mark.parametrize(
    ("metric", "expected_order"),
    [
        (RankMetric.CAGR, ["rocket", "middle", "steady"]),
        (RankMetric.VOLATILITY, ["steady", "middle", "rocket"]),
        (RankMetric.MAX_DRAWDOWN, ["steady", "middle", "rocket"]),
        # 10/5 = 2.0, 15/10 = 1.5, 20/25 = 0.8
        (RankMetric.RETURN_TO_VOLATILITY, ["steady", "middle", "rocket"]),
    ],
)
def test_rank_orders_best_first(metric, expected_order):
    ranked_reports, unscored_reports = rank_reports([ROCKET, STEADY, MIDDLE], metric)

    assert [ranked.report.symbol for ranked in ranked_reports] == expected_order
    assert unscored_reports == []


def test_return_to_volatility_score_is_rounded():
    ranked_reports, _unscored = rank_reports([ROCKET], RankMetric.RETURN_TO_VOLATILITY)

    assert ranked_reports[0].score == 0.8


def test_reports_without_a_score_are_returned_separately():
    no_cagr = _report("young", cagr_pct=None, volatility_pct=8, drawdown_pct=-5)

    ranked_reports, unscored_reports = rank_reports([no_cagr, STEADY], RankMetric.CAGR)

    assert [ranked.report.symbol for ranked in ranked_reports] == ["steady"]
    assert unscored_reports == [no_cagr]


def _prices_since(start: date) -> list[PricePoint]:
    return [
        PricePoint(price_date=start, price=100),
        PricePoint(price_date=PERIOD_END, price=110),
    ]


def test_full_period_allows_a_few_days_of_slack():
    three_years_back = PERIOD_END - timedelta(days=round(3 * 365.25))

    assert has_full_period(_prices_since(three_years_back + timedelta(days=5)), 3, 7)
    assert not has_full_period(
        _prices_since(three_years_back + timedelta(days=30)), 3, 7
    )
