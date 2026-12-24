"""Rank any candidate source by one metric: filter, cap, evaluate in parallel, sort, report skips."""

from concurrent.futures import ThreadPoolExecutor

from portfolio_copilot.config import get_settings
from portfolio_copilot.constants import LIST_SEPARATOR
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.models.market.ranking import (
    Candidate,
    CandidateMetrics,
    MetricData,
    RankedEntry,
    Ranking,
    RankingRequest,
    SkippedEntry,
)
from portfolio_copilot.services.market.performance import (
    build_performance_report,
    build_rolling_report,
    has_full_period,
    slice_last_years,
)
from portfolio_copilot.services.market.ranking.metrics import (
    RANK_METRICS,
    MetricRule,
    list_metrics_using,
)
from portfolio_copilot.services.market.ranking.sources import CandidateSource

MIN_RANKING_YEARS = 1
MIN_ROLLING_WINDOW_YEARS = 1

YEARS_TOO_SHORT_MESSAGE = "Rank over at least {minimum} year"
WINDOW_OUT_OF_RANGE_MESSAGE = (
    "rolling_window_years must be from {minimum} to years ({years})"
)
UNSUPPORTED_DATA_MESSAGE = (
    "{metric} needs {data}, which this universe doesn't have. Use one of: {metrics}"
)
NO_MATCH_MESSAGE = "Nothing in '{universe}' matches the filters"
TOO_MANY_MESSAGE = (
    "'{universe}' has {count} candidates, more than the {maximum} that can be "
    "ranked at once. {hint}"
)
SHORT_HISTORY_REASON = "History is shorter than {years} years"
# Why a candidate that was measured still has no score, by the data its metric uses.
NO_SCORE_REASONS = {
    MetricData.PRICES: "No {metric} value for this period",
    MetricData.FUNDAMENTALS: "No usable {metric} value, e.g. losses or no data",
}


def _check_request(
    source: CandidateSource, rule: MetricRule, request: RankingRequest
) -> None:
    """Fail before any fetch when the metric or periods can't work for this source."""
    if rule.needs not in source.supported_data:
        usable_metrics = [
            metric
            for data in source.supported_data
            for metric in list_metrics_using(data)
        ]
        raise ValueError(
            UNSUPPORTED_DATA_MESSAGE.format(
                metric=request.metric,
                data=rule.needs,
                metrics=LIST_SEPARATOR.join(usable_metrics),
            )
        )
    if rule.needs != MetricData.PRICES:
        return
    if request.years < MIN_RANKING_YEARS:
        raise ValueError(YEARS_TOO_SHORT_MESSAGE.format(minimum=MIN_RANKING_YEARS))
    if not MIN_ROLLING_WINDOW_YEARS <= request.rolling_window_years <= request.years:
        raise ValueError(
            WINDOW_OUT_OF_RANGE_MESSAGE.format(
                minimum=MIN_ROLLING_WINDOW_YEARS, years=request.years
            )
        )


def _matches_filter(value: str | None, wanted: str | None) -> bool:
    if not wanted:
        return True
    return value is not None and wanted.casefold() in value.casefold()


def _select_candidates(
    source: CandidateSource, request: RankingRequest
) -> tuple[str, list[Candidate]]:
    """The universe name and its candidates after the filters, within the cap."""
    candidate_list = source.list_candidates()
    candidates = [
        candidate
        for candidate in candidate_list.candidates
        if _matches_filter(candidate.name, request.name_contains)
        and _matches_filter(candidate.group, request.group_contains)
    ]
    if not candidates:
        raise ValueError(NO_MATCH_MESSAGE.format(universe=candidate_list.universe))

    max_candidates = get_settings().ranking.max_candidates
    if len(candidates) > max_candidates:
        raise ValueError(
            TOO_MANY_MESSAGE.format(
                universe=candidate_list.universe,
                count=len(candidates),
                maximum=max_candidates,
                hint=source.narrowing_hint,
            )
        )
    return candidate_list.universe, candidates


def _measure_prices(
    candidate: Candidate, prices: list[PricePoint], request: RankingRequest
) -> CandidateMetrics:
    """Returns, risk and rolling returns over the requested period."""
    tolerance_days = get_settings().ranking.full_period_tolerance_days
    if not has_full_period(prices, request.years, tolerance_days):
        raise ValueError(SHORT_HISTORY_REASON.format(years=request.years))
    performance = build_performance_report(candidate.symbol, prices, request.years)
    try:
        rolling = build_rolling_report(
            candidate.symbol,
            slice_last_years(prices, request.years),
            request.rolling_window_years,
        )
    except ValueError:
        # A window as long as the period can leave no full window to measure.
        rolling = None
    return CandidateMetrics(performance=performance, rolling=rolling)


def _evaluate(
    source: CandidateSource,
    candidate: Candidate,
    needs: MetricData,
    request: RankingRequest,
) -> CandidateMetrics | SkippedEntry:
    """The data the metric needs for one candidate, or why it can't be ranked."""
    try:
        match needs:
            case MetricData.PRICES:
                return _measure_prices(
                    candidate, source.load_prices(candidate), request
                )
            case MetricData.FUNDAMENTALS:
                return CandidateMetrics(
                    fundamentals=source.load_fundamentals(candidate)
                )
    except (*source.fetch_errors, ValueError) as error:
        return SkippedEntry(
            symbol=candidate.symbol, name=candidate.name, reason=str(error)
        )


def _build_entry(
    rank: int, candidate: Candidate, metrics: CandidateMetrics, score: float
) -> RankedEntry:
    performance, rolling, fundamentals = (
        metrics.performance,
        metrics.rolling,
        metrics.fundamentals,
    )
    return RankedEntry(
        rank=rank,
        symbol=candidate.symbol,
        name=(fundamentals.name if fundamentals and fundamentals.name else None)
        or candidate.name,
        group=candidate.group,
        score=score,
        cagr_pct=performance.cagr_pct if performance else None,
        absolute_return_pct=performance.absolute_return_pct if performance else None,
        annualized_volatility_pct=(
            performance.annualized_volatility_pct if performance else None
        ),
        max_drawdown_pct=performance.max_drawdown_pct if performance else None,
        rolling_median_pct=rolling.median_pct if rolling else None,
        rolling_positive_share_pct=rolling.positive_share_pct if rolling else None,
        fundamentals=fundamentals,
    )


def rank_candidates(source: CandidateSource, request: RankingRequest) -> Ranking:
    """The best top_n candidates of the source by the metric, plus every skipped one and why."""
    rule = RANK_METRICS[request.metric]
    _check_request(source, rule, request)
    universe, candidates = _select_candidates(source, request)

    workers = get_settings().ranking.fetch_workers
    with ThreadPoolExecutor(max_workers=workers) as executor:
        outcomes = list(
            executor.map(
                lambda candidate: _evaluate(source, candidate, rule.needs, request),
                candidates,
            )
        )

    scored: list[tuple[Candidate, CandidateMetrics, float]] = []
    skipped: list[SkippedEntry] = []
    for candidate, outcome in zip(candidates, outcomes, strict=True):
        if isinstance(outcome, SkippedEntry):
            skipped.append(outcome)
            continue
        score = rule.score(outcome)
        if score is None:
            skipped.append(
                SkippedEntry(
                    symbol=candidate.symbol,
                    name=candidate.name,
                    reason=NO_SCORE_REASONS[rule.needs].format(metric=request.metric),
                )
            )
            continue
        scored.append((candidate, outcome, score))
    scored.sort(key=lambda item: item[2], reverse=rule.is_higher_better)

    is_price_metric = rule.needs == MetricData.PRICES
    return Ranking(
        universe=universe,
        metric=request.metric,
        years=request.years if is_price_metric else None,
        rolling_window_years=request.rolling_window_years if is_price_metric else None,
        candidate_count=len(candidates),
        ranked=[
            _build_entry(position, candidate, metrics, score)
            for position, (candidate, metrics, score) in enumerate(
                scored[: request.top_n], start=1
            )
        ],
        skipped=skipped,
    )
