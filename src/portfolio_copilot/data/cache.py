"""Read through price cache: refresh stale instruments, fall back to cached rows on failure."""

from collections.abc import Callable

from portfolio_copilot.data.db import is_fresh, load_prices, save_prices
from portfolio_copilot.data.models import PricePoint, Source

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
            name, prices = fetch()
            save_prices(source, symbol, name, prices)
        except refresh_errors as error:
            refresh_error = error

    prices = load_prices(source, symbol)
    if not prices and refresh_error:
        raise refresh_error
    return prices
