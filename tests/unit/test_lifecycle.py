"""Shutdown closes only the pools and clients that were opened."""

from portfolio_copilot import lifecycle
from portfolio_copilot.clients import http
from portfolio_copilot.repositories import pool
from portfolio_copilot.repositories.circulars import store


def test_close_resources_opens_nothing_when_nothing_was_used(monkeypatch):
    for cached in (
        pool.get_pool,
        pool.get_langgraph_pool,
        store.get_circular_pool,
        http.get_http_client,
    ):
        cached.cache_clear()
    monkeypatch.setattr(lifecycle, "flush_tracing", lambda: None)

    lifecycle.close_resources()

    assert pool.get_pool.cache_info().currsize == 0
    assert pool.get_langgraph_pool.cache_info().currsize == 0
    assert store.get_circular_pool.cache_info().currsize == 0
    assert http.get_http_client.cache_info().currsize == 0


def test_close_http_client_closes_a_client_that_was_created():
    http.get_http_client.cache_clear()
    client = http.get_http_client()

    http.close_http_client()

    assert client.is_closed
    http.get_http_client.cache_clear()
