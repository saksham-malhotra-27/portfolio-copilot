"""How each ranking metric scores a candidate, which way is better, and what data it needs."""

from collections.abc import Callable
from dataclasses import dataclass

from portfolio_copilot.models.market.ranking import (
    CandidateMetrics,
    MetricData,
    RankMetric,
)

RATIO_DECIMALS = 2

type ScoreFunction = Callable[[CandidateMetrics], float | None]


@dataclass(frozen=True)
class MetricRule:
    """How to score a candidate for one metric, which direction is better, and its data."""

    score: ScoreFunction
    is_higher_better: bool
    needs: MetricData


def _performance_value(field: str) -> ScoreFunction:
    def score(metrics: CandidateMetrics) -> float | None:
        return (
            None if metrics.performance is None else getattr(metrics.performance, field)
        )

    return score


def _rolling_value(field: str) -> ScoreFunction:
    def score(metrics: CandidateMetrics) -> float | None:
        return None if metrics.rolling is None else getattr(metrics.rolling, field)

    return score


def _fundamental_value(field: str, is_positive_only: bool = False) -> ScoreFunction:
    """A fundamentals field; with is_positive_only, zero or negative counts as no value."""

    def score(metrics: CandidateMetrics) -> float | None:
        if metrics.fundamentals is None:
            return None
        value = getattr(metrics.fundamentals, field)
        if value is None or (is_positive_only and value <= 0):
            return None
        return value

    return score


def _get_return_to_volatility(metrics: CandidateMetrics) -> float | None:
    """CAGR per unit of volatility, or None without a CAGR or with zero volatility."""
    report = metrics.performance
    if report is None or report.cagr_pct is None:
        return None
    if report.annualized_volatility_pct == 0:
        return None
    return round(report.cagr_pct / report.annualized_volatility_pct, RATIO_DECIMALS)


def _price_rule(score: ScoreFunction, is_higher_better: bool) -> MetricRule:
    return MetricRule(score, is_higher_better, MetricData.PRICES)


def _fundamental_rule(score: ScoreFunction, is_higher_better: bool) -> MetricRule:
    return MetricRule(score, is_higher_better, MetricData.FUNDAMENTALS)


RANK_METRICS = {
    RankMetric.CAGR: _price_rule(_performance_value("cagr_pct"), True),
    RankMetric.ABSOLUTE_RETURN: _price_rule(
        _performance_value("absolute_return_pct"), True
    ),
    RankMetric.VOLATILITY: _price_rule(
        _performance_value("annualized_volatility_pct"), False
    ),
    # Drawdowns are negative, so closer to zero means a smaller fall.
    RankMetric.MAX_DRAWDOWN: _price_rule(_performance_value("max_drawdown_pct"), True),
    RankMetric.RETURN_TO_VOLATILITY: _price_rule(_get_return_to_volatility, True),
    RankMetric.ROLLING_MEDIAN_RETURN: _price_rule(_rolling_value("median_pct"), True),
    RankMetric.ROLLING_POSITIVE_SHARE: _price_rule(
        _rolling_value("positive_share_pct"), True
    ),
    # A zero or negative P/E means losses, which a cheapness ranking can't place.
    RankMetric.PE_RATIO: _fundamental_rule(
        _fundamental_value("trailing_pe", is_positive_only=True), False
    ),
    RankMetric.FORWARD_PE: _fundamental_rule(
        _fundamental_value("forward_pe", is_positive_only=True), False
    ),
    RankMetric.PRICE_TO_BOOK: _fundamental_rule(
        _fundamental_value("price_to_book", is_positive_only=True), False
    ),
    RankMetric.DIVIDEND_YIELD: _fundamental_rule(
        _fundamental_value("dividend_yield_pct"), True
    ),
    RankMetric.RETURN_ON_EQUITY: _fundamental_rule(
        _fundamental_value("return_on_equity_pct"), True
    ),
    RankMetric.DEBT_TO_EQUITY: _fundamental_rule(
        _fundamental_value("debt_to_equity_pct"), False
    ),
    RankMetric.MARKET_CAP: _fundamental_rule(_fundamental_value("market_cap"), True),
}


def list_metrics_using(data: MetricData) -> list[RankMetric]:
    """Metrics computed from one kind of data, in table order."""
    return [metric for metric, rule in RANK_METRICS.items() if rule.needs == data]
