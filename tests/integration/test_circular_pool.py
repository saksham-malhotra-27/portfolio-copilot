"""Integration test: RAG pool connections are set up for filtered vector search."""

import pytest

from portfolio_copilot.repositories.circulars.schema import init_circular_tables
from portfolio_copilot.repositories.circulars.store import get_circular_pool

pytestmark = pytest.mark.integration


def test_rag_connections_use_strict_iterative_scan():
    init_circular_tables()

    with get_circular_pool().connection() as conn:
        (iterative_scan,) = conn.execute("SHOW hnsw.iterative_scan").fetchone()

    assert iterative_scan == "strict_order"
