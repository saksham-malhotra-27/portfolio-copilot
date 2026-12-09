"""Shutdown of the app's shared resources."""

from portfolio_copilot.agent.checkpointer import close_checkpointer
from portfolio_copilot.data.db import get_pool
from portfolio_copilot.data.http import get_http_client
from portfolio_copilot.rag.destinations import close_chunk_store


def close_resources() -> None:
    """Close the data pool, the checkpointer pool, the RAG pool and the HTTP client."""
    get_pool().close()
    close_checkpointer()
    close_chunk_store()
    get_http_client().close()
