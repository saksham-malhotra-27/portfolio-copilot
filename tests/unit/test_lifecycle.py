"""Shutdown closes only the pools and clients that were opened, and shared ones are created once."""

import threading
import time

import httpx

from portfolio_copilot import lifecycle
from portfolio_copilot.clients import http
from portfolio_copilot.repositories import pool
from portfolio_copilot.repositories.circulars import store
from portfolio_copilot.shared_resources import SharedResource

RACING_THREADS = 8
SHARED_RESOURCE_NAMES = (
    (pool, "get_pool"),
    (pool, "get_langgraph_pool"),
    (store, "get_circular_pool"),
    (http, "get_http_client"),
)


def _never_create() -> object:
    raise AssertionError("shutdown must not create a resource")


def test_close_resources_opens_nothing_when_nothing_was_used(monkeypatch):
    # Fresh stand ins, so pools other tests opened are left alone.
    for module, name in SHARED_RESOURCE_NAMES:
        monkeypatch.setattr(module, name, SharedResource(_never_create))
    monkeypatch.setattr(lifecycle, "flush_tracing", lambda: None)

    lifecycle.close_resources()


def test_close_http_client_closes_a_client_that_was_created(monkeypatch):
    monkeypatch.setattr(http, "get_http_client", SharedResource(httpx.Client))
    client = http.get_http_client()

    http.close_http_client()

    assert client.is_closed


def test_threads_racing_on_the_first_call_share_one_resource():
    created = []

    def slow_create() -> object:
        time.sleep(0.01)
        created.append(object())
        return created[-1]

    shared = SharedResource(slow_create)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(shared()))
        for _ in range(RACING_THREADS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(created) == 1
    assert all(result is created[0] for result in results)
