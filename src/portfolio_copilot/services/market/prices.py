"""Price history through a read through cache: refresh stale instruments, fall back to cached rows on failure."""

from collections.abc import Callable

from portfolio_copilot.clients.market import mfapi, yahoo
from portfolio_copilot.models.market.prices import PricePoint, Source
from portfolio_copilot.repositories.market.prices import (
    is_fresh,
    load_prices,
    save_prices,
)

type PriceFetcher = Callable[[], tuple[str | None, list[PricePoint]]]


def get_cached_prices(
    source: Source,
    symbol: str,
    fetch: PriceFetcher,
    refresh_errors: tuple[type[Exception], ...],
) -> list[PricePoint]:
    """Cached prices for an instrument, oldest first, refreshed with fetch when stale.

    fetch returns (instrument name, prices). Errors listed in refresh_errors fall back
    to the cache and are raised only when nothing is cached.
    """
    refresh_error = None
    if not is_fresh(source, symbol):
        try:
            name, fetched_prices = fetch()
        except refresh_errors as error:
            refresh_error = error
        else:
            save_prices(source, symbol, name, fetched_prices)

    prices = load_prices(source, symbol)
    if not prices and refresh_error:
        raise refresh_error
    return prices


def get_mf_history(scheme_code: str | int) -> list[PricePoint]:
    """NAV history for a scheme, oldest first. Refreshes from mfapi.in when the cache is stale."""
    # The API gives ints, the database stores text.
    scheme_code = str(scheme_code)
    return get_cached_prices(
        Source.MUTUAL_FUND,
        scheme_code,
        lambda: mfapi.fetch_nav_history(scheme_code),
        mfapi.FETCH_ERRORS,
    )


def get_stock_history(ticker: str) -> list[PricePoint]:
    """Price history for a ticker (e.g. TCS.NS, VOO), oldest first. Refreshes from Yahoo when the cache is stale."""
    ticker = ticker.strip().upper()
    return get_cached_prices(
        Source.STOCK,
        ticker,
        lambda: (None, yahoo.fetch_price_history(ticker)),
        yahoo.FETCH_ERRORS,
    )
