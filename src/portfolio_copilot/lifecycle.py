"""Shutdown of the app's shared resources."""

from portfolio_copilot.clients.http import get_http_client
from portfolio_copilot.repositories.checkpoints import close_checkpointer
from portfolio_copilot.repositories.circulars import close_chunk_store
from portfolio_copilot.repositories.pool import get_pool


def close_resources() -> None:
    """Close the data pool, the checkpointer pool, the circular pool and the HTTP client."""
    get_pool().close()
    close_checkpointer()
    close_chunk_store()
    get_http_client().close()
