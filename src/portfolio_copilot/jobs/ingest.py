"""Command line job: ingest SEBI circulars into the circular store."""

import argparse
import logging

from portfolio_copilot.clients.circulars.sources import get_source
from portfolio_copilot.clients.llm.embeddings import get_embedder
from portfolio_copilot.config import get_settings
from portfolio_copilot.lifecycle import close_resources
from portfolio_copilot.repositories.circulars.store import get_chunk_store
from portfolio_copilot.services.circulars.ingestion import ingest_circulars

SUMMARY_NOTE = (
    "Inserted {inserted}, updated {updated}, skipped {skipped}, "
    "failed {failed}, chunks written {chunks_written}"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest SEBI circulars for search")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ingest only the first N circulars. Omit to ingest all",
    )
    return parser.parse_args()


def run_ingestion() -> None:
    """Ingest circulars from the configured source, print a summary, then close resources."""
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    try:
        summary = ingest_circulars(
            get_source(),
            get_chunk_store(),
            get_embedder(),
            limit=args.limit,
            chunking=get_settings().chunking,
        )
        print(SUMMARY_NOTE.format(**summary.model_dump()))
    finally:
        close_resources()
