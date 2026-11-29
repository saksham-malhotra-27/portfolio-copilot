"""Shared pytest setup: create tables once before all tests, close the pool after."""

import pytest

from portfolio_copilot.data.db import init_db
from portfolio_copilot.lifecycle import close_resources


@pytest.fixture(scope="session", autouse=True)
def database():
    init_db()
    yield
    close_resources()
