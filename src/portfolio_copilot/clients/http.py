"""Shared HTTP client for all outbound API calls."""

import httpx

from portfolio_copilot.config import get_settings
from portfolio_copilot.shared_resources import SharedResource

CONNECT_RETRIES = 2


@SharedResource
def get_http_client() -> httpx.Client:
    """One client for the whole app: reuses connections and retries failed connection attempts."""
    return httpx.Client(
        timeout=get_settings().http.timeout_seconds,
        transport=httpx.HTTPTransport(retries=CONNECT_RETRIES),
    )


def close_http_client() -> None:
    """Close the shared client, only if it was ever created."""
    if get_http_client.is_created:
        get_http_client().close()
