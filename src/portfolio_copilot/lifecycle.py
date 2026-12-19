"""Shutdown of the app's shared resources."""

from portfolio_copilot.clients.http import get_http_client
from portfolio_copilot.clients.tracing import flush_tracing
from portfolio_copilot.repositories.checkpoints import close_checkpointer
from portfolio_copilot.repositories.circulars import close_chunk_store
from portfolio_copilot.repositories.pool import get_pool


def close_resources() -> None:
    """Close the pools and the HTTP client, and send any buffered traces."""
    get_pool().close()
    close_checkpointer()
    close_chunk_store()
    get_http_client().close()
    flush_tracing()
