"""Rank every active Direct Growth fund in a SEBI category by past performance."""

from concurrent.futures import ThreadPoolExecutor

from portfolio_copilot.clients.market.mfapi import FETCH_ERRORS
from portfolio_copilot.config import get_settings
from portfolio_copilot.models.market.funds import AmfiScheme
from portfolio_copilot.models.market.reports import (
    FundRanking,
    PerformanceReport,
    RankedFund,
    RankMetric,
    SkippedFund,
)
from portfolio_copilot.services.market.performance import (
    build_performance_report,
    has_full_period,
)
from portfolio_copilot.services.market.prices import get_mf_history
from portfolio_copilot.services.market.ranking import rank_reports
from portfolio_copilot.services.market.schemes import (
    find_schemes_in_category,
    get_active_schemes,
)

MIN_RANKING_YEARS = 1


def _evaluate_fund(scheme: AmfiScheme, years: float) -> PerformanceReport | SkippedFund:
    """The fund's report over the period, or why it can't be ranked."""
    tolerance_days = get_settings().fund_ranking.full_period_tolerance_days
    try:
        prices = get_mf_history(scheme.scheme_code)
        if not has_full_period(prices, years, tolerance_days):
            raise ValueError(f"History is shorter than {years} years")
        return build_performance_report(scheme.scheme_code, prices, years)
    except FETCH_ERRORS as error:
        return SkippedFund(
            scheme_code=scheme.scheme_code,
            scheme_name=scheme.scheme_name,
            reason=str(error),
        )


def _select_candidates(category: str, name_contains: str | None) -> list[AmfiScheme]:
    """The category's active Direct Growth schemes, narrowed by name and capped in number."""
    candidates = find_schemes_in_category(get_active_schemes(), category)
    if name_contains:
        wanted = name_contains.lower()
        candidates = [
            scheme for scheme in candidates if wanted in scheme.scheme_name.lower()
        ]
    if not candidates:
        raise ValueError(f"No funds in '{category}' match '{name_contains}'")

    max_candidates = get_settings().fund_ranking.max_candidates
    if len(candidates) > max_candidates:
        raise ValueError(
            f"'{category}' has {len(candidates)} funds, more than the {max_candidates} "
            "that can be ranked at once. Narrow it with name_contains, e.g. 'nifty 50' "
            "or 'pharma'."
        )
    return candidates


def rank_funds_in_category(
    category: str,
    metric: RankMetric,
    years: float,
    name_contains: str | None,
    top_n: int,
) -> FundRanking:
    """The top_n funds of the category by the metric, plus every fund that was skipped and why."""
    if years < MIN_RANKING_YEARS:
        raise ValueError(f"Rank over at least {MIN_RANKING_YEARS} year")
    candidates = _select_candidates(category, name_contains)
    scheme_names = {scheme.scheme_code: scheme.scheme_name for scheme in candidates}

    workers = get_settings().fund_ranking.fetch_workers
    with ThreadPoolExecutor(max_workers=workers) as executor:
        outcomes = list(
            executor.map(lambda scheme: _evaluate_fund(scheme, years), candidates)
        )

    reports = [
        outcome for outcome in outcomes if isinstance(outcome, PerformanceReport)
    ]
    skipped_funds = [
        outcome for outcome in outcomes if isinstance(outcome, SkippedFund)
    ]
    ranked_reports, unscored_reports = rank_reports(reports, metric)
    skipped_funds += [
        SkippedFund(
            scheme_code=report.symbol,
            scheme_name=scheme_names[report.symbol],
            reason=f"No {metric} value for this period",
        )
        for report in unscored_reports
    ]

    return FundRanking(
        category=candidates[0].category,
        metric=metric,
        years=years,
        funds_in_category=len(candidates),
        ranked=[
            RankedFund(
                rank=position,
                scheme_code=ranked.report.symbol,
                scheme_name=scheme_names[ranked.report.symbol],
                score=ranked.score,
                cagr_pct=ranked.report.cagr_pct,
                absolute_return_pct=ranked.report.absolute_return_pct,
                annualized_volatility_pct=ranked.report.annualized_volatility_pct,
                max_drawdown_pct=ranked.report.max_drawdown_pct,
            )
            for position, ranked in enumerate(ranked_reports[:top_n], start=1)
        ],
        skipped=skipped_funds,
    )
