"""Integration test: RAG pool connections are set up for filtered vector search."""

import pytest

from portfolio_copilot.rag.destinations import get_rag_pool
from portfolio_copilot.rag.schema import init_rag_db

pytestmark = pytest.mark.integration


def test_rag_connections_use_strict_iterative_scan():
    init_rag_db()

    with get_rag_pool().connection() as conn:
        (iterative_scan,) = conn.execute("SHOW hnsw.iterative_scan").fetchone()

    assert iterative_scan == "strict_order"
