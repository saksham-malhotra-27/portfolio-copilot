"""Shared pytest setup: create tables once before all tests, close the pool after."""

import pytest

from portfolio_copilot.lifecycle import close_resources
from portfolio_copilot.repositories.market.prices import init_price_tables


@pytest.fixture(scope="session", autouse=True)
def database():
    init_price_tables()
    yield
    close_resources()
