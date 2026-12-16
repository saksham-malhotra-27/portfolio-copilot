"""Rank performance reports by a chosen metric."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from portfolio_copilot.analysis.performance import PerformanceReport

RATIO_DECIMALS = 2


class RankMetric(StrEnum):
    """Metrics a ranking can sort by."""

    CAGR = "cagr"
    VOLATILITY = "volatility"
    MAX_DRAWDOWN = "max_drawdown"
    RETURN_TO_VOLATILITY = "return_to_volatility"


@dataclass(frozen=True)
class MetricRule:
    """How to score a report for one metric, and which direction is better."""

    score: Callable[[PerformanceReport], float | None]
    is_higher_better: bool


@dataclass(frozen=True)
class RankedReport:
    report: PerformanceReport
    score: float


def _get_return_to_volatility(report: PerformanceReport) -> float | None:
    """CAGR per unit of volatility, or None without a CAGR or with zero volatility."""
    if report.cagr_pct is None or report.annualized_volatility_pct == 0:
        return None
    return round(report.cagr_pct / report.annualized_volatility_pct, RATIO_DECIMALS)


RANK_METRICS = {
    RankMetric.CAGR: MetricRule(
        score=lambda report: report.cagr_pct, is_higher_better=True
    ),
    RankMetric.VOLATILITY: MetricRule(
        score=lambda report: report.annualized_volatility_pct, is_higher_better=False
    ),
    # Drawdowns are negative, so closer to zero means a smaller fall.
    RankMetric.MAX_DRAWDOWN: MetricRule(
        score=lambda report: report.max_drawdown_pct, is_higher_better=True
    ),
    RankMetric.RETURN_TO_VOLATILITY: MetricRule(
        score=_get_return_to_volatility, is_higher_better=True
    ),
}


def rank_reports(
    reports: Sequence[PerformanceReport], metric: RankMetric
) -> tuple[list[RankedReport], list[PerformanceReport]]:
    """Best first by the metric, plus the reports that have no score for it."""
    rule = RANK_METRICS[metric]
    ranked_reports = []
    unscored_reports = []
    for report in reports:
        score = rule.score(report)
        if score is None:
            unscored_reports.append(report)
        else:
            ranked_reports.append(RankedReport(report=report, score=score))
    ranked_reports.sort(key=lambda ranked: ranked.score, reverse=rule.is_higher_better)
    return ranked_reports, unscored_reports
