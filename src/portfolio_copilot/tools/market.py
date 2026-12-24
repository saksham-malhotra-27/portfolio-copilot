"""Tools for fund and stock numbers: thin wrappers that call a service and return JSON."""

from typing import Annotated

from langchain_core.tools import tool

from portfolio_copilot.constants import JSON_DUMP_MODE
from portfolio_copilot.models.market.ranking import RankingRequest, RankMetric
from portfolio_copilot.services.market.performance import (
    build_performance_report,
    build_rolling_report,
)
from portfolio_copilot.services.market.prices import get_mf_history, get_stock_history
from portfolio_copilot.services.market.ranking.pipeline import rank_candidates
from portfolio_copilot.services.market.ranking.sources import (
    FundCategorySource,
    StockIndexSource,
    StockListSource,
)
from portfolio_copilot.services.market.schemes import search_schemes

TOOL_SEARCH_LIMIT = 5
TOOL_RANK_LIMIT = 10
DEFAULT_RANK_YEARS = 3
DEFAULT_ROLLING_WINDOW_YEARS = 1
ONE_STOCK_UNIVERSE_MESSAGE = "Pass either index or tickers, not both and not neither."

PRICE_METRICS_HELP = (
    "From prices over `years`: cagr, absolute_return, volatility (lowest first), "
    "max_drawdown (smallest fall first), return_to_volatility (CAGR divided by "
    "volatility), rolling_median_return and rolling_positive_share (median return "
    "and share of rolling_window_years periods that made money)"
)
STOCK_METRICS_HELP = (
    PRICE_METRICS_HELP
    + ". From company fundamentals, stocks only: pe_ratio, forward_pe and "
    "price_to_book (lowest first, loss makers skipped), dividend_yield, "
    "return_on_equity, debt_to_equity (lowest first) and market_cap"
)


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
    return [result.model_dump() for result in search_schemes(query, limit)]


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
    return build_rolling_report(
        scheme_code, get_mf_history(scheme_code), window_years
    ).model_dump(mode=JSON_DUMP_MODE)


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
    return build_rolling_report(
        ticker, get_stock_history(ticker), window_years
    ).model_dump(mode=JSON_DUMP_MODE)


def _dump_ranking(ranking) -> dict:
    return ranking.model_dump(mode=JSON_DUMP_MODE, exclude_none=True)


@tool
def rank_mutual_funds(
    category: Annotated[
        str, "SEBI category, e.g. 'Flexi Cap', 'Small Cap', 'ELSS', 'Liquid'"
    ],
    metric: Annotated[RankMetric, PRICE_METRICS_HELP] = RankMetric.CAGR,
    years: Annotated[float, "Period in years, at least 1, e.g. 1, 3 or 5"] = (
        DEFAULT_RANK_YEARS
    ),
    rolling_window_years: Annotated[
        float, "Holding period for the rolling metrics, from 1 to years"
    ] = DEFAULT_ROLLING_WINDOW_YEARS,
    name_contains: Annotated[
        str | None,
        "Only funds whose name contains this, e.g. 'nifty 50' within Index Funds",
    ] = None,
    top_n: Annotated[int, "How many of the best funds to return"] = TOOL_RANK_LIMIT,
) -> dict:
    """Rank the Direct Growth mutual funds of one SEBI category by past performance.

    Use it for questions like 'top flexi cap funds', 'least volatile large cap funds
    over 5 years' or 'most consistent small cap funds'. Pick the metric that matches
    the question. Each fund comes with its other numbers too. Funds younger than the
    period are skipped and listed with the reason, so say how many were skipped. An
    unknown category raises an error that lists the valid names. This ranks past
    numbers only: never present it as a recommendation.
    """
    request = RankingRequest(
        metric=metric,
        years=years,
        rolling_window_years=rolling_window_years,
        name_contains=name_contains,
        top_n=top_n,
    )
    return _dump_ranking(rank_candidates(FundCategorySource(category), request))


@tool
def rank_stocks(
    index: Annotated[
        str | None,
        "NSE index name as niftyindices.com writes it, e.g. 'Nifty 50', 'Nifty Bank', "
        "'Nifty IT', 'Nifty Midcap 150'. Leave empty when passing tickers",
    ] = None,
    tickers: Annotated[
        list[str] | None,
        "Yahoo tickers to rank instead of an index, such as the user's own holdings, "
        "e.g. ['TCS.NS', 'INFY.NS'] or US tickers",
    ] = None,
    metric: Annotated[RankMetric, STOCK_METRICS_HELP] = RankMetric.CAGR,
    years: Annotated[
        float, "Period in years for price metrics, from 1 to about 5"
    ] = DEFAULT_RANK_YEARS,
    rolling_window_years: Annotated[
        float, "Holding period for the rolling metrics, from 1 to years"
    ] = DEFAULT_ROLLING_WINDOW_YEARS,
    industry: Annotated[
        str | None, "Only stocks whose NSE industry contains this, e.g. 'Healthcare'"
    ] = None,
    name_contains: Annotated[
        str | None, "Only stocks whose company name contains this"
    ] = None,
    top_n: Annotated[int, "How many of the best stocks to return"] = TOOL_RANK_LIMIT,
) -> dict:
    """Rank the stocks of an NSE index, or a given list of tickers, by one metric.

    Use it for questions like 'cheapest Nifty 50 stocks by P/E', 'best performing
    Nifty Bank stocks over 3 years' or 'which of my stocks has the highest ROE'.
    Pick the metric that matches the question. Index members are fetched live.
    Stocks without enough history or without the metric are skipped and listed with
    the reason, so say how many were skipped. Large indices must be narrowed by
    industry or name. This ranks past and current numbers only: never present it as
    a recommendation.
    """
    if (index is None) == (tickers is None):
        raise ValueError(ONE_STOCK_UNIVERSE_MESSAGE)
    source = StockIndexSource(index) if index is not None else StockListSource(tickers)
    request = RankingRequest(
        metric=metric,
        years=years,
        rolling_window_years=rolling_window_years,
        name_contains=name_contains,
        group_contains=industry,
        top_n=top_n,
    )
    return _dump_ranking(rank_candidates(source, request))
