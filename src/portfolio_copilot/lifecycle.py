"""Shutdown of the app's shared resources."""

from portfolio_copilot.clients.http import close_http_client
from portfolio_copilot.clients.tracing import flush_tracing
from portfolio_copilot.repositories.circulars.store import close_chunk_store
from portfolio_copilot.repositories.pool import close_langgraph_pool, close_pool


def close_resources() -> None:
    """Close whichever pools and clients were opened, and send any buffered traces."""
    close_pool()
    close_langgraph_pool()
    close_chunk_store()
    close_http_client()
    flush_tracing()
