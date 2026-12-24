"""Unit tests for the ranking metric table and the shared ranking pipeline, with a fake candidate source."""

from datetime import date, timedelta

import pytest

from portfolio_copilot.models.market.fundamentals import Fundamentals
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.models.market.ranking import (
    Candidate,
    CandidateMetrics,
    MetricData,
    RankingRequest,
    RankMetric,
)
from portfolio_copilot.models.market.reports import PerformanceReport
from portfolio_copilot.services.market.performance import has_full_period
from portfolio_copilot.services.market.ranking.metrics import (
    RANK_METRICS,
    list_metrics_using,
)
from portfolio_copilot.services.market.ranking.pipeline import rank_candidates
from portfolio_copilot.services.market.ranking.sources import (
    PRICES_AND_FUNDAMENTALS,
    PRICES_ONLY,
    CandidateList,
)

PERIOD_END = date(2026, 12, 16)
DAYS_PER_YEAR = 365.25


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


def _score(metric: RankMetric, metrics: CandidateMetrics) -> float | None:
    return RANK_METRICS[metric].score(metrics)


# steady: low return, low risk. rocket: high return, high risk.
STEADY = CandidateMetrics(performance=_report("steady", 10, 5, -4))
ROCKET = CandidateMetrics(performance=_report("rocket", 20, 25, -30))


def test_every_metric_has_a_rule():
    assert set(RANK_METRICS) == set(RankMetric)


def test_price_metrics_score_from_the_performance_report():
    assert _score(RankMetric.CAGR, ROCKET) == 20
    assert _score(RankMetric.VOLATILITY, STEADY) == 5
    # 20 / 25, rounded.
    assert _score(RankMetric.RETURN_TO_VOLATILITY, ROCKET) == 0.8
    assert _score(RankMetric.CAGR, CandidateMetrics()) is None


def test_valuation_ratios_skip_loss_makers():
    loss_maker = CandidateMetrics(
        fundamentals=Fundamentals(
            symbol="X.NS", trailing_pe=-12.0, dividend_yield_pct=0
        )
    )

    assert _score(RankMetric.PE_RATIO, loss_maker) is None
    # A zero yield is a real value, unlike a negative P/E.
    assert _score(RankMetric.DIVIDEND_YIELD, loss_maker) == 0


def test_metrics_are_grouped_by_the_data_they_need():
    assert RankMetric.CAGR in list_metrics_using(MetricData.PRICES)
    assert RankMetric.PE_RATIO in list_metrics_using(MetricData.FUNDAMENTALS)
    assert RankMetric.PE_RATIO not in list_metrics_using(MetricData.PRICES)


def _growth_series(years: float, annual_rate: float) -> list[PricePoint]:
    total_days = round(years * DAYS_PER_YEAR)
    start = PERIOD_END - timedelta(days=total_days)
    return [
        PricePoint(
            price_date=start + timedelta(days=day),
            price=100 * (1 + annual_rate) ** (day / DAYS_PER_YEAR),
        )
        for day in range(total_days + 1)
    ]


class FakeSource:
    """Three stocks: fast and cheap, slow and pricey, and one too young for 3 years."""

    supported_data = PRICES_AND_FUNDAMENTALS
    fetch_errors = (LookupError,)
    narrowing_hint = "Narrow it."

    def __init__(self) -> None:
        self.candidates = [
            Candidate(symbol="FAST.NS", name="Fast Ltd", group="Banks"),
            Candidate(symbol="SLOW.NS", name="Slow Ltd", group="IT"),
            Candidate(symbol="YOUNG.NS", name="Young Ltd", group="Banks"),
        ]
        self.histories = {
            "FAST.NS": _growth_series(4, 0.20),
            "SLOW.NS": _growth_series(4, 0.08),
            "YOUNG.NS": _growth_series(1, 0.30),
        }
        self.pe_ratios = {"FAST.NS": 12.0, "SLOW.NS": 30.0, "YOUNG.NS": -5.0}
        self.loaded: list[str] = []

    def list_candidates(self) -> CandidateList:
        return CandidateList(universe="Fake Index", candidates=self.candidates)

    def load_prices(self, candidate: Candidate) -> list[PricePoint]:
        self.loaded.append("prices")
        return self.histories[candidate.symbol]

    def load_fundamentals(self, candidate: Candidate) -> Fundamentals:
        self.loaded.append("fundamentals")
        return Fundamentals(
            symbol=candidate.symbol, trailing_pe=self.pe_ratios[candidate.symbol]
        )


def _request(metric: RankMetric = RankMetric.CAGR, **overrides) -> RankingRequest:
    fields = {
        "metric": metric,
        "years": 3,
        "rolling_window_years": 1,
        "top_n": 10,
        **overrides,
    }
    return RankingRequest(**fields)


def test_price_ranking_orders_best_first_and_lists_skips():
    ranking = rank_candidates(FakeSource(), _request())

    assert [entry.symbol for entry in ranking.ranked] == ["FAST.NS", "SLOW.NS"]
    assert ranking.ranked[0].rank == 1
    assert ranking.ranked[0].score == pytest.approx(20, abs=0.1)
    assert ranking.ranked[0].rolling_median_pct == pytest.approx(20, abs=0.1)
    assert ranking.candidate_count == 3
    assert [skip.reason for skip in ranking.skipped] == [
        "History is shorter than 3.0 years"
    ]


def test_fundamental_ranking_fetches_only_fundamentals():
    source = FakeSource()

    ranking = rank_candidates(source, _request(RankMetric.PE_RATIO))

    # Lowest P/E first; the loss maker has no usable P/E.
    assert [entry.symbol for entry in ranking.ranked] == ["FAST.NS", "SLOW.NS"]
    assert ranking.skipped[0].symbol == "YOUNG.NS"
    assert ranking.years is None
    assert set(source.loaded) == {"fundamentals"}


def test_metric_needing_missing_data_fails_before_any_fetch():
    source = FakeSource()
    source.supported_data = PRICES_ONLY

    with pytest.raises(
        ValueError, match="pe_ratio needs fundamentals.*Use one of: cagr"
    ):
        rank_candidates(source, _request(RankMetric.PE_RATIO))
    assert source.loaded == []


def test_filters_narrow_by_group_and_name():
    by_group = rank_candidates(FakeSource(), _request(group_contains="it"))
    by_name = rank_candidates(FakeSource(), _request(name_contains="fast"))

    assert [entry.symbol for entry in by_group.ranked] == ["SLOW.NS"]
    assert [entry.symbol for entry in by_name.ranked] == ["FAST.NS"]


def test_fetch_errors_skip_one_candidate():
    source = FakeSource()
    del source.histories["SLOW.NS"]

    def load_prices(candidate: Candidate) -> list[PricePoint]:
        if candidate.symbol not in source.histories:
            raise LookupError("no prices")
        return source.histories[candidate.symbol]

    source.load_prices = load_prices

    ranking = rank_candidates(source, _request())

    assert [entry.symbol for entry in ranking.ranked] == ["FAST.NS"]
    reasons = {skip.symbol: skip.reason for skip in ranking.skipped}
    assert reasons["SLOW.NS"] == "no prices"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"years": 0.5, "rolling_window_years": 0.5}, "at least 1 year"),
        ({"rolling_window_years": 5}, "rolling_window_years must be from 1"),
    ],
)
def test_bad_periods_fail_before_any_fetch(overrides, message):
    source = FakeSource()

    with pytest.raises(ValueError, match=message):
        rank_candidates(source, _request(**overrides))
    assert source.loaded == []


def test_no_match_is_an_error():
    with pytest.raises(ValueError, match="Nothing in 'Fake Index' matches"):
        rank_candidates(FakeSource(), _request(name_contains="nobody"))


def _prices_since(start: date) -> list[PricePoint]:
    return [
        PricePoint(price_date=start, price=100),
        PricePoint(price_date=PERIOD_END, price=110),
    ]


def test_full_period_allows_a_few_days_of_slack():
    three_years_back = PERIOD_END - timedelta(days=round(3 * DAYS_PER_YEAR))

    assert has_full_period(_prices_since(three_years_back + timedelta(days=5)), 3, 7)
    assert not has_full_period(
        _prices_since(three_years_back + timedelta(days=30)), 3, 7
    )
