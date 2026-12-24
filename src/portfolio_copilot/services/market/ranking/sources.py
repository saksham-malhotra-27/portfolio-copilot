"""Where ranking candidates come from: a fund category, an NSE index, or given tickers."""

from typing import Protocol

from pydantic import BaseModel

from portfolio_copilot.clients.market import mfapi, yahoo
from portfolio_copilot.clients.market.nse_indices import (
    IndexMember,
    fetch_index_members,
)
from portfolio_copilot.config import get_settings
from portfolio_copilot.expiring_cache import cache_for_hours
from portfolio_copilot.models.market.fundamentals import Fundamentals
from portfolio_copilot.models.market.prices import PricePoint
from portfolio_copilot.models.market.ranking import Candidate, MetricData
from portfolio_copilot.services.market.fundamentals import get_stock_fundamentals
from portfolio_copilot.services.market.prices import get_mf_history, get_stock_history
from portfolio_copilot.services.market.schemes import (
    find_schemes_in_category,
    get_active_schemes,
)

NSE_TICKER_SUFFIX = ".NS"
TICKER_LIST_UNIVERSE = "the given tickers"
FUND_NARROWING_HINT = "Narrow it with name_contains, e.g. 'nifty 50' or 'pharma'."
STOCK_NARROWING_HINT = (
    "Narrow it with industry or name_contains, or rank a smaller index."
)
NO_FUNDAMENTALS_MESSAGE = "Mutual funds have no company fundamentals."
PRICES_ONLY = frozenset({MetricData.PRICES})
PRICES_AND_FUNDAMENTALS = frozenset({MetricData.PRICES, MetricData.FUNDAMENTALS})


class CandidateList(BaseModel):
    """The candidates of one universe, with the name the ranking reports it under."""

    universe: str
    candidates: list[Candidate]


class CandidateSource(Protocol):
    """Lists candidates and loads their data; the ranking pipeline does the rest."""

    supported_data: frozenset[MetricData]
    # Errors that skip one candidate instead of failing the whole ranking.
    fetch_errors: tuple[type[Exception], ...]
    narrowing_hint: str

    def list_candidates(self) -> CandidateList: ...

    def load_prices(self, candidate: Candidate) -> list[PricePoint]: ...

    def load_fundamentals(self, candidate: Candidate) -> Fundamentals: ...


class FundCategorySource:
    """Active Direct Growth funds in one SEBI category, from AMFI."""

    supported_data = PRICES_ONLY
    fetch_errors = mfapi.FETCH_ERRORS
    narrowing_hint = FUND_NARROWING_HINT

    def __init__(self, category: str) -> None:
        self.category = category

    def list_candidates(self) -> CandidateList:
        schemes = find_schemes_in_category(get_active_schemes(), self.category)
        return CandidateList(
            universe=schemes[0].category,
            candidates=[
                Candidate(
                    symbol=scheme.scheme_code,
                    name=scheme.scheme_name,
                    group=scheme.category,
                )
                for scheme in schemes
            ],
        )

    def load_prices(self, candidate: Candidate) -> list[PricePoint]:
        return get_mf_history(candidate.symbol)

    def load_fundamentals(self, candidate: Candidate) -> Fundamentals:
        raise ValueError(NO_FUNDAMENTALS_MESSAGE)


class _StockSource:
    """Prices and fundamentals for stocks, shared by every stock source."""

    supported_data = PRICES_AND_FUNDAMENTALS
    fetch_errors = yahoo.FETCH_ERRORS
    narrowing_hint = STOCK_NARROWING_HINT

    def load_prices(self, candidate: Candidate) -> list[PricePoint]:
        return get_stock_history(candidate.symbol)

    def load_fundamentals(self, candidate: Candidate) -> Fundamentals:
        return get_stock_fundamentals(candidate.symbol)


@cache_for_hours(lambda: get_settings().ranking.list_refresh_hours)
def _get_index_members(index_name: str) -> tuple[IndexMember, ...]:
    """An index's members, downloaded again once the cached list is a day old."""
    return tuple(fetch_index_members(index_name))


class StockIndexSource(_StockSource):
    """The members of an NSE index, as niftyindices.com lists them today."""

    def __init__(self, index_name: str) -> None:
        self.index_name = index_name.strip()

    def list_candidates(self) -> CandidateList:
        members = _get_index_members(self.index_name)
        return CandidateList(
            universe=self.index_name,
            candidates=[
                Candidate(
                    symbol=member.symbol + NSE_TICKER_SUFFIX,
                    name=member.company_name,
                    group=member.industry,
                )
                for member in members
            ],
        )


class StockListSource(_StockSource):
    """Tickers the agent passes, such as the user's own holdings."""

    def __init__(self, tickers: list[str]) -> None:
        # Repeated tickers are ranked once.
        self.tickers = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers))

    def list_candidates(self) -> CandidateList:
        return CandidateList(
            universe=TICKER_LIST_UNIVERSE,
            candidates=[
                Candidate(symbol=ticker, name=ticker) for ticker in self.tickers
            ],
        )
