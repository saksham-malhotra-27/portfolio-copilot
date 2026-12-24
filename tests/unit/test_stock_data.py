"""Unit tests for NSE index lists, Yahoo fundamentals parsing and the fundamentals cache."""

import pytest

from portfolio_copilot.clients.market import nse_indices, yahoo
from portfolio_copilot.models.market.fundamentals import (
    CachedFundamentals,
    Fundamentals,
)
from portfolio_copilot.services.market import fundamentals as fundamentals_service

INDEX_CSV = """Company Name,Industry,Symbol,Series,ISIN Code
Adani Enterprises Ltd.,Metals & Mining,ADANIENT,EQ,INE423A01024
Mahindra & Mahindra Ltd.,Automobile and Auto Components,M&M,EQ,INE101A01026
"""


@pytest.mark.parametrize(
    ("index_name", "slug"),
    [
        ("Nifty 50", "nifty50"),
        ("NIFTY Midcap 150", "niftymidcap150"),
        ("nifty-bank", "niftybank"),
    ],
)
def test_index_slug_keeps_only_letters_and_digits(index_name, slug):
    assert nse_indices.build_index_slug(index_name) == slug


def test_index_csv_parses_members():
    members = nse_indices.parse_index_members(INDEX_CSV)

    assert [member.symbol for member in members] == ["ADANIENT", "M&M"]
    assert members[1].industry == "Automobile and Auto Components"


def test_html_page_is_not_an_index_list():
    assert nse_indices.parse_index_members("<!DOCTYPE html><html></html>") is None


ITC_INFO = {
    "quoteType": "EQUITY",
    "longName": "ITC Limited",
    "industry": "Tobacco",
    "currency": "INR",
    "trailingPE": 19.794292,
    "dividendYield": 5.26,
    "returnOnEquity": 0.26790002,
    "debtToEquity": 0.683,
    "priceToBook": None,
}


def test_fundamentals_use_percent_units_and_skip_missing_numbers():
    fundamentals = yahoo.parse_fundamentals("ITC.NS", ITC_INFO)

    assert fundamentals.name == "ITC Limited"
    assert fundamentals.trailing_pe == 19.79
    # dividendYield is already a percent; returnOnEquity is a fraction.
    assert fundamentals.dividend_yield_pct == 5.26
    assert fundamentals.return_on_equity_pct == 26.79
    assert fundamentals.price_to_book is None


def test_unknown_ticker_has_no_fundamentals():
    with pytest.raises(ValueError, match="No company data for ticker NOPE.NS"):
        yahoo.parse_fundamentals("NOPE.NS", {"quoteType": None})


SAVED = Fundamentals(symbol="ITC.NS", trailing_pe=18.0)
FETCHED = Fundamentals(symbol="ITC.NS", trailing_pe=19.8)


@pytest.fixture
def cache(monkeypatch):
    """Fakes the table and the Yahoo fetch, and records what gets saved and fetched."""

    def install(cached: CachedFundamentals | None, fetch) -> dict[str, list]:
        calls: dict[str, list] = {"saved": [], "fetched": []}
        monkeypatch.setattr(
            fundamentals_service, "load_fundamentals", lambda *_args: cached
        )
        monkeypatch.setattr(
            fundamentals_service, "save_fundamentals", calls["saved"].append
        )

        def fetch_and_record(ticker: str) -> Fundamentals:
            calls["fetched"].append(ticker)
            return fetch(ticker)

        monkeypatch.setattr(yahoo, "fetch_fundamentals", fetch_and_record)
        return calls

    return install


def _fail(_ticker: str) -> Fundamentals:
    raise RuntimeError("Yahoo is down")


def test_fresh_copy_is_used_without_fetching(cache):
    calls = cache(CachedFundamentals(fundamentals=SAVED, is_fresh=True), _fail)

    assert fundamentals_service.get_stock_fundamentals(" itc.ns ") == SAVED
    assert calls["fetched"] == []


def test_stale_copy_is_refetched_and_saved(cache):
    calls = cache(
        CachedFundamentals(fundamentals=SAVED, is_fresh=False), lambda _t: FETCHED
    )

    assert fundamentals_service.get_stock_fundamentals("ITC.NS") == FETCHED
    assert calls["saved"] == [FETCHED]


def test_failed_fetch_falls_back_to_the_stale_copy(cache):
    cache(CachedFundamentals(fundamentals=SAVED, is_fresh=False), _fail)

    assert fundamentals_service.get_stock_fundamentals("ITC.NS") == SAVED


def test_failed_fetch_with_nothing_saved_raises(cache):
    cache(None, _fail)

    with pytest.raises(RuntimeError, match="Yahoo is down"):
        fundamentals_service.get_stock_fundamentals("ITC.NS")
