"""Ingest circulars: build records, skip unchanged ones, chunk, embed, then save."""

import argparse
import hashlib
import logging
from collections.abc import Iterable
from datetime import date

from portfolio_copilot.data.db import get_pool
from portfolio_copilot.data.http import get_http_client
from portfolio_copilot.rag.chunking import (
    clean_text,
    split_into_sections,
    split_section_into_chunks,
)
from portfolio_copilot.rag.destinations import (
    ChunkStore,
    close_chunk_store,
    get_chunk_store,
)
from portfolio_copilot.rag.embeddings import Embedder, get_embedder
from portfolio_copilot.rag.models import (
    DocumentRecord,
    EmbeddedChunk,
    IngestSummary,
    PreparedSection,
    RawCircular,
)
from portfolio_copilot.rag.sources import DocumentSource, get_source

IN_FORCE_STATUS = "in_force"
MASTER_CIRCULAR_TYPE = "MASTER_CIRCULAR"
MUTUAL_FUND_MASTER_KEYWORD = "master circular for mutual funds"
TEXT_ENCODING = "utf-8"
SUMMARY_NOTE = (
    "Inserted {inserted}, updated {updated}, skipped {skipped}, "
    "failed {failed}, chunks written {chunks_written}"
)

logger = logging.getLogger(__name__)


def make_title(circular: RawCircular) -> str:
    """The subject on one line with single spaces, or the circular number if there is no subject."""
    title = " ".join((circular.subject or "").split())
    return title or circular.circular_number


def compute_content_hash(text: str) -> str:
    """SHA-256 of the text, so an unchanged circular can be skipped on the next run."""
    return hashlib.sha256(text.encode(TEXT_ENCODING)).hexdigest()


def is_mutual_fund_master_circular(circular: RawCircular) -> bool:
    """True for any version of the Master Circular for Mutual Funds."""
    subject = (circular.subject or "").lower()
    return (
        circular.circular_type == MASTER_CIRCULAR_TYPE
        and MUTUAL_FUND_MASTER_KEYWORD in subject
    )


def find_newest_master_circular_number(
    circulars: Iterable[RawCircular],
) -> str | None:
    """The circular number of the latest Master Circular for Mutual Funds, or None if there is none."""
    masters = [
        circular for circular in circulars if is_mutual_fund_master_circular(circular)
    ]
    if not masters:
        return None
    newest = max(masters, key=lambda circular: circular.issue_date or date.min)
    return newest.circular_number


def compute_is_current(
    circular: RawCircular, newest_master_circular_number: str | None
) -> bool:
    """In force, and if it is a mutual fund master circular, also the newest one."""
    if circular.supersession_status != IN_FORCE_STATUS:
        return False
    if is_mutual_fund_master_circular(circular):
        return circular.circular_number == newest_master_circular_number
    return True


def build_document_record(
    circular: RawCircular, newest_master_circular_number: str | None
) -> DocumentRecord:
    """Source fields plus the title, is_current flag and content hash we compute."""
    return DocumentRecord(
        circular_number=circular.circular_number,
        title=make_title(circular),
        subject_raw=circular.subject,
        issue_date=circular.issue_date,
        effective_date=circular.effective_date,
        department=circular.issuing_department,
        circular_type=circular.circular_type,
        source_url=circular.source_url,
        supersession_status=circular.supersession_status,
        validity_status=circular.validity_status,
        superseded_by=circular.superseded_by_ids,
        is_current=compute_is_current(circular, newest_master_circular_number),
        content_hash=compute_content_hash(circular.text),
    )


def prepare_sections(
    text: str, title: str, embedder: Embedder
) -> list[PreparedSection]:
    """Clean, split and chunk the text, then embed every chunk before any database work."""
    sections = split_into_sections(clean_text(text))
    chunks_per_section = [
        split_section_into_chunks(section, title) for section in sections
    ]
    all_texts = [
        chunk.embedded_text for chunks in chunks_per_section for chunk in chunks
    ]
    vectors = iter(embedder.embed_documents(all_texts))
    return [
        PreparedSection(
            section=section,
            chunks=[
                EmbeddedChunk(chunk=chunk, embedding=next(vectors)) for chunk in chunks
            ],
        )
        for section, chunks in zip(sections, chunks_per_section, strict=True)
    ]


def ingest_circulars(
    source: DocumentSource,
    store: ChunkStore,
    embedder: Embedder,
    limit: int | None = None,
) -> IngestSummary:
    """Ingest circulars from the source into the store, skipping unchanged ones."""
    circulars = list(source.iter_circulars())
    # Found across every circular, so --limit cannot make an old master look newest.
    newest_master_circular_number = find_newest_master_circular_number(circulars)
    summary = IngestSummary()

    for circular in circulars[:limit]:
        document = build_document_record(circular, newest_master_circular_number)
        stored_hash = store.get_content_hash(document.circular_number)
        if stored_hash == document.content_hash:
            summary.skipped += 1
            continue
        try:
            sections = prepare_sections(circular.text, document.title, embedder)
            store.save_document(document, sections, embedder.model_name)
        except Exception:
            logger.exception("Failed to ingest %s", document.circular_number)
            summary.failed += 1
            continue

        if stored_hash is None:
            summary.inserted += 1
        else:
            summary.updated += 1
        summary.chunks_written += sum(len(prepared.chunks) for prepared in sections)
    return summary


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
            get_source(), get_chunk_store(), get_embedder(), limit=args.limit
        )
        print(SUMMARY_NOTE.format(**summary.model_dump()))
    finally:
        _close_ingestion_resources()


def _close_ingestion_resources() -> None:
    """Close only what ingestion opens, so this job never loads the agent's checkpointer."""
    get_pool().close()
    close_chunk_store()
    get_http_client().close()
