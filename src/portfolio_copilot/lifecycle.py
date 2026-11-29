"""Shutdown of the app's shared resources."""

from portfolio_copilot.agent.checkpointer import close_checkpointer
from portfolio_copilot.data.db import get_pool
from portfolio_copilot.data.http import get_http_client


def close_resources() -> None:
    """Close the data pool, the checkpointer pool and the HTTP client."""
    get_pool().close()
    close_checkpointer()
    get_http_client().close()
