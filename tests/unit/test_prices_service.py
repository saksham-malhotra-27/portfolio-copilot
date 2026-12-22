"""Unit tests for the read through price cache, with the database calls faked."""

from datetime import date

import pytest

from portfolio_copilot.models.market.prices import PricePoint, Source
from portfolio_copilot.services.market import prices as price_service
from tests.constants import PARAG_PARIKH_FLEXI_CAP_DIRECT

SYMBOL = PARAG_PARIKH_FLEXI_CAP_DIRECT
CACHED = [PricePoint(price_date=date(2020, 1, 1), price=100)]
FETCHED = [
    PricePoint(price_date=date(2020, 1, 1), price=100),
    PricePoint(price_date=date(2020, 1, 2), price=101),
]


class FakeStore:
    """In memory stand in for is_fresh, save_prices and load_prices."""

    def __init__(self, is_fresh: bool, prices: list[PricePoint]):
        self.is_fresh = is_fresh
        self.prices = prices
        self.saved_names: list[str | None] = []

    def install(self, monkeypatch) -> None:
        monkeypatch.setattr(price_service, "is_fresh", lambda *_: self.is_fresh)
        monkeypatch.setattr(price_service, "save_prices", self._save)
        monkeypatch.setattr(price_service, "load_prices", lambda *_: self.prices)

    def _save(self, _source, _symbol, name, prices) -> None:
        self.saved_names.append(name)
        self.prices = prices


@pytest.fixture
def store(monkeypatch):
    def install(is_fresh: bool, prices: list[PricePoint]) -> FakeStore:
        fake = FakeStore(is_fresh, prices)
        fake.install(monkeypatch)
        return fake

    return install


def _fetch_ok():
    return "Fund name", FETCHED


def _fetch_failing(error: Exception):
    def fetch():
        raise error

    return fetch


def _never_fetch():
    raise AssertionError("fetch should not run when the cache is fresh")


def test_fresh_cache_skips_fetch(store):
    store(is_fresh=True, prices=CACHED)
    assert (
        price_service.get_cached_prices(
            Source.MUTUAL_FUND, SYMBOL, _never_fetch, (ValueError,)
        )
        == CACHED
    )


def test_stale_cache_fetches_and_saves(store):
    fake = store(is_fresh=False, prices=CACHED)
    result = price_service.get_cached_prices(
        Source.MUTUAL_FUND, SYMBOL, _fetch_ok, (ValueError,)
    )

    assert result == FETCHED
    assert fake.saved_names == ["Fund name"]


def test_listed_error_falls_back_to_cache(store):
    store(is_fresh=False, prices=CACHED)
    fetch = _fetch_failing(ValueError("API down"))
    assert (
        price_service.get_cached_prices(
            Source.MUTUAL_FUND, SYMBOL, fetch, (ValueError,)
        )
        == CACHED
    )


def test_listed_error_with_empty_cache_is_raised(store):
    store(is_fresh=False, prices=[])
    fetch = _fetch_failing(ValueError("API down"))
    with pytest.raises(ValueError, match="API down"):
        price_service.get_cached_prices(
            Source.MUTUAL_FUND, SYMBOL, fetch, (ValueError,)
        )


def test_unlisted_error_propagates(store):
    store(is_fresh=False, prices=CACHED)
    fetch = _fetch_failing(KeyError("bug"))
    with pytest.raises(KeyError):
        price_service.get_cached_prices(
            Source.MUTUAL_FUND, SYMBOL, fetch, (ValueError,)
        )


def test_save_errors_are_not_hidden_by_the_cache_fallback(store, monkeypatch):
    store(is_fresh=False, prices=CACHED)

    def fail_to_save(*_args) -> None:
        raise RuntimeError("database write failed")

    monkeypatch.setattr(price_service, "save_prices", fail_to_save)

    # Even with every error listed as a refresh error, a failed save still raises.
    with pytest.raises(RuntimeError, match="database write failed"):
        price_service.get_cached_prices(Source.STOCK, SYMBOL, _fetch_ok, (Exception,))
