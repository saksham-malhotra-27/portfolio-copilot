"""Live tests for stock ranking data: niftyindices.com lists and Yahoo fundamentals."""

import pytest

from portfolio_copilot.clients.market.nse_indices import fetch_index_members
from portfolio_copilot.services.market.fundamentals import get_stock_fundamentals
from portfolio_copilot.tools import market

pytestmark = [pytest.mark.integration, pytest.mark.live]

NIFTY_50_SIZE = 50


def test_nifty_50_lists_fifty_members():
    members = fetch_index_members("Nifty 50")

    assert len(members) == NIFTY_50_SIZE
    assert all(member.symbol and member.industry for member in members)


def test_unknown_index_names_the_valid_style():
    with pytest.raises(ValueError, match="Unknown NSE index"):
        fetch_index_members("Nifty Imaginary 7")


def test_fundamentals_are_fetched_and_cached():
    fundamentals = get_stock_fundamentals("TCS.NS")

    assert fundamentals.trailing_pe is not None and fundamentals.trailing_pe > 0
    assert get_stock_fundamentals("tcs.ns") == fundamentals


def test_rank_bank_stocks_by_pe_end_to_end():
    ranking = market.rank_stocks.invoke(
        {"index": "Nifty Bank", "metric": "pe_ratio", "top_n": 3}
    )

    pe_ratios = [stock["score"] for stock in ranking["ranked"]]
    assert len(pe_ratios) == 3
    assert pe_ratios == sorted(pe_ratios)
