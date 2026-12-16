"""Tools the agent can call: thin wrappers over the data and analysis layers."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Annotated

from langchain_core.tools import tool
from pydantic import BaseModel

from portfolio_copilot.analysis.performance import (
    PerformanceReport,
    build_performance_report,
    has_full_period,
    to_pct,
)
from portfolio_copilot.analysis.ranking import RankMetric, rank_reports
from portfolio_copilot.analysis.returns import rolling_returns
from portfolio_copilot.config import get_settings
from portfolio_copilot.data.amfi import (
    AmfiScheme,
    find_schemes_in_category,
    get_active_schemes,
)
from portfolio_copilot.data.models import PricePoint
from portfolio_copilot.data.mutual_funds import (
    REFRESH_ERRORS,
    get_mf_history,
    search_mf,
)
from portfolio_copilot.data.stocks import get_stock_history
from portfolio_copilot.rag.retrieval import SearchResult, vector_search

TOOL_SEARCH_LIMIT = 5
TOOL_RANK_LIMIT = 10
MIN_RANKING_YEARS = 1
JSON_DUMP_MODE = "json"


class RollingReturnsReport(BaseModel):
    """What the LLM gets back from a rolling returns tool. Percentages are already x100."""

    symbol: str
    window_years: float
    window_count: int
    worst_pct: float
    median_pct: float
    best_pct: float
    positive_share_pct: float


class CircularPassage(BaseModel):
    """What the LLM gets back from the circular search tool: one passage it can cite."""

    circular_number: str
    title: str
    issue_date: date | None
    # False when a newer circular has replaced this one.
    is_current: bool
    # Clause number such as "10.9.1"; empty for the text before the first clause.
    clause: str | None
    heading: str | None
    text: str
    score: float


def _to_passage(search_result: SearchResult) -> CircularPassage:
    return CircularPassage(
        circular_number=search_result.circular_number,
        title=search_result.title,
        issue_date=search_result.issue_date,
        is_current=search_result.is_current,
        clause=search_result.section_path,
        heading=search_result.heading,
        text=search_result.chunk_content,
        score=search_result.score,
    )


def _build_rolling_report(
    symbol: str, prices: Sequence[PricePoint], window_years: float
) -> dict:
    summary = rolling_returns(prices, window_years)
    report = RollingReturnsReport(
        symbol=symbol,
        window_years=summary.window_years,
        window_count=summary.window_count,
        worst_pct=to_pct(summary.min_return),
        median_pct=to_pct(summary.median_return),
        best_pct=to_pct(summary.max_return),
        positive_share_pct=to_pct(summary.positive_share),
    )
    return report.model_dump(mode=JSON_DUMP_MODE)


@tool
def search_mutual_funds(
    query: Annotated[
        str, "Fund name or part of it, e.g. 'parag parikh flexi cap direct growth'"
    ],
    limit: Annotated[int, "Maximum number of results"] = TOOL_SEARCH_LIMIT,
) -> list[dict]:
    """Search Indian mutual funds by name and get their scheme codes.

    Call this first whenever the user names a fund, because the other mutual fund
    tools need a scheme code. Prefer 'Direct' and 'Growth' plans unless the user
    asks for something else. If several schemes match, pick the closest one and
    tell the user which one you used. If nothing matches, retry with fewer words,
    since funds are sometimes renamed (e.g. SBI Bluechip is now SBI Large Cap).
    """
    return [result.model_dump() for result in search_mf(query, limit)]


@tool
def mutual_fund_performance(
    scheme_code: Annotated[str, "Scheme code from search_mutual_funds, e.g. '122639'"],
    years: Annotated[
        float | None,
        "Look back this many years, e.g. 3 or 5. Leave empty for the full history",
    ] = None,
) -> dict:
    """Returns, risk and worst fall for an Indian mutual fund, from its daily NAV history.

    Gives absolute return, CAGR (yearly growth rate, empty if under a year),
    annualized volatility (how bumpy it is) and max drawdown (worst fall from a peak,
    with dates). All percentages are already multiplied by 100. When comparing funds,
    use the same `years` for each so the periods match.
    """
    return build_performance_report(
        scheme_code, get_mf_history(scheme_code), years
    ).model_dump(mode=JSON_DUMP_MODE)


@tool
def stock_performance(
    ticker: Annotated[
        str,
        "Yahoo Finance ticker. NSE stocks end in .NS (e.g. TCS.NS, RELIANCE.NS); US tickers have no suffix (e.g. VOO)",
    ],
    years: Annotated[
        float | None,
        "Look back this many years, e.g. 3 or 5. Leave empty for about 5 years of history",
    ] = None,
) -> dict:
    """Returns, risk and worst fall for a stock or ETF, from daily prices adjusted for splits and dividends.

    Gives absolute return, CAGR (empty if under a year), annualized volatility and
    max drawdown with dates. All percentages are already multiplied by 100.
    """
    return build_performance_report(
        ticker, get_stock_history(ticker), years
    ).model_dump(mode=JSON_DUMP_MODE)


@tool
def mutual_fund_rolling_returns(
    scheme_code: Annotated[str, "Scheme code from search_mutual_funds, e.g. '122639'"],
    window_years: Annotated[float, "Holding period in years, e.g. 1, 3 or 5"],
) -> dict:
    """How consistent a mutual fund has been over every holding period of a given length.

    Computes the yearly return of every `window_years` long period in the fund's history
    and returns the worst, median and best, plus the percentage of periods that made
    money. Use it for questions like 'how likely was I to lose money holding this for
    3 years?' or 'how reliable is this fund?'.
    """
    return _build_rolling_report(scheme_code, get_mf_history(scheme_code), window_years)


@tool
def stock_rolling_returns(
    ticker: Annotated[str, "Yahoo Finance ticker, e.g. TCS.NS or VOO"],
    window_years: Annotated[
        float,
        "Holding period in years, e.g. 1 or 3. Stock history covers about 5 years",
    ],
) -> dict:
    """How consistent a stock or ETF has been over every holding period of a given length.

    Returns the worst, median and best yearly return across all `window_years` long
    periods, plus the percentage of periods that made money.
    """
    return _build_rolling_report(ticker, get_stock_history(ticker), window_years)


@tool
def search_sebi_circulars(
    question: Annotated[
        str,
        "The regulatory question in plain words, e.g. 'how should mutual funds value physical gold?'",
    ],
    current_only: Annotated[
        bool,
        "Search only circulars in force today. Set false only for questions about past rules, e.g. 'as of 2013'",
    ] = True,
) -> list[dict]:
    """Search SEBI circulars on mutual funds and get the passages most relevant to a question.

    Use it for any question about SEBI rules, circulars or mutual fund regulations,
    such as valuation, expense limits, investor protection or what an AMC may do.
    Each passage gives the circular number, its clause, whether the circular is still
    in force, and the text. Answer only from these passages and cite the circular
    number and clause. An empty list means nothing relevant was found.
    """
    search_results = vector_search(
        question, k=get_settings().rag_search.top_k, current_only=current_only
    )
    return [
        _to_passage(search_result).model_dump(mode=JSON_DUMP_MODE)
        for search_result in search_results
    ]


class RankedFund(BaseModel):
    """One fund in a ranking. Percentages are already x100."""

    rank: int
    scheme_code: str
    scheme_name: str
    # The value the ranking sorted by.
    score: float
    cagr_pct: float | None
    absolute_return_pct: float
    annualized_volatility_pct: float
    max_drawdown_pct: float


class SkippedFund(BaseModel):
    """A fund in the category that could not be ranked, and why."""

    scheme_code: str
    scheme_name: str
    reason: str


class FundRanking(BaseModel):
    """What the LLM gets back from the ranking tool."""

    category: str
    metric: RankMetric
    years: float
    funds_in_category: int
    ranked: list[RankedFund]
    skipped: list[SkippedFund]


def _evaluate_fund(scheme: AmfiScheme, years: float) -> PerformanceReport | SkippedFund:
    """The fund's report over the period, or why it can't be ranked."""
    tolerance_days = get_settings().fund_ranking.full_period_tolerance_days
    try:
        prices = get_mf_history(scheme.scheme_code)
        if not has_full_period(prices, years, tolerance_days):
            raise ValueError(f"History is shorter than {years} years")
        return build_performance_report(scheme.scheme_code, prices, years)
    except REFRESH_ERRORS as error:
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


@tool
def rank_mutual_funds(
    category: Annotated[
        str, "SEBI category, e.g. 'Flexi Cap', 'Small Cap', 'ELSS', 'Liquid'"
    ],
    metric: Annotated[
        RankMetric,
        "cagr (growth), volatility (lowest first), max_drawdown (smallest fall "
        "first) or return_to_volatility (growth per unit of risk)",
    ] = RankMetric.CAGR,
    years: Annotated[float, "Period in years, at least 1, e.g. 1, 3 or 5"] = 3,
    name_contains: Annotated[
        str | None,
        "Only funds whose name contains this, e.g. 'nifty 50' within Index Funds",
    ] = None,
    top_n: Annotated[int, "How many of the best funds to return"] = TOOL_RANK_LIMIT,
) -> dict:
    """Rank the Direct Growth mutual funds of one SEBI category by past performance.

    Use it for questions like 'top flexi cap funds' or 'least volatile large cap
    funds over 5 years'. Funds younger than the period are skipped and listed with
    the reason, so say how many were skipped. An unknown category raises an error
    that lists the valid names. This ranks past numbers only: never present it as a
    recommendation.
    """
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

    ranking = FundRanking(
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
    return ranking.model_dump(mode=JSON_DUMP_MODE)


# Tools for fund and stock numbers.
MARKET_TOOLS = [
    search_mutual_funds,
    rank_mutual_funds,
    mutual_fund_performance,
    stock_performance,
    mutual_fund_rolling_returns,
    stock_rolling_returns,
]

# Tools for SEBI rules.
RULES_TOOLS = [search_sebi_circulars]

TOOLS = [*MARKET_TOOLS, *RULES_TOOLS]
