"""Ingest circulars: build records, skip unchanged ones, chunk, embed, then save."""

import hashlib
import logging
from collections.abc import Iterable
from datetime import date

from portfolio_copilot.clients.circulars.sources import DocumentSource
from portfolio_copilot.clients.llm.embeddings import Embedder
from portfolio_copilot.config import ChunkingSettings
from portfolio_copilot.models.circulars.documents import (
    DocumentRecord,
    EmbeddedChunk,
    IngestSummary,
    PreparedSection,
    RawCircular,
)
from portfolio_copilot.repositories.circulars.store import ChunkStore
from portfolio_copilot.services.circulars.chunking import (
    clean_text,
    drop_lines,
    find_boilerplate_lines,
    split_into_sections,
    split_section_into_chunks,
)

IN_FORCE_STATUS = "in_force"
MASTER_CIRCULAR_TYPE = "MASTER_CIRCULAR"
MUTUAL_FUND_MASTER_KEYWORD = "master circular for mutual funds"
TEXT_ENCODING = "utf-8"
# Bump when the cleaning rules change, so every circular is chunked again.
CLEANING_VERSION = "2"
CLEANING_KEY_TEMPLATE = "{version}|{min_share}|{min_chars}"
HASH_PARTS_SEPARATOR = "\n"
NO_CLEANING_KEY = ""

logger = logging.getLogger(__name__)


def make_title(circular: RawCircular) -> str:
    """The subject on one line with single spaces, or the circular number if there is no subject."""
    title = " ".join((circular.subject or "").split())
    return title or circular.circular_number


def build_cleaning_key(chunking: ChunkingSettings) -> str:
    """The cleaning rules and settings in one string, part of every content hash."""
    return CLEANING_KEY_TEMPLATE.format(
        version=CLEANING_VERSION,
        min_share=chunking.boilerplate_min_share,
        min_chars=chunking.boilerplate_min_chars,
    )


def compute_content_hash(text: str, cleaning_key: str = NO_CLEANING_KEY) -> str:
    """SHA-256 of the cleaning rules and the text, so an unchanged circular can be skipped.

    Changing the cleaning rules changes every hash, so all circulars are chunked again.
    """
    hashed = text if not cleaning_key else cleaning_key + HASH_PARTS_SEPARATOR + text
    return hashlib.sha256(hashed.encode(TEXT_ENCODING)).hexdigest()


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
    circular: RawCircular,
    newest_master_circular_number: str | None,
    cleaning_key: str = NO_CLEANING_KEY,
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
        content_hash=compute_content_hash(circular.text, cleaning_key),
    )


def prepare_sections(
    text: str,
    title: str,
    embedder: Embedder,
    boilerplate_lines: frozenset[str] = frozenset(),
) -> list[PreparedSection]:
    """Clean, split and chunk the text, then embed every chunk before any database work."""
    sections = split_into_sections(drop_lines(clean_text(text), boilerplate_lines))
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
    chunking: ChunkingSettings | None = None,
) -> IngestSummary:
    """Ingest circulars from the source into the store, skipping unchanged ones."""
    chunking = chunking or ChunkingSettings()
    circulars = list(source.iter_circulars())
    # Found across every circular, so --limit cannot make an old master look newest.
    newest_master_circular_number = find_newest_master_circular_number(circulars)
    # Also found across every circular, since boilerplate is what they share.
    boilerplate_lines = find_boilerplate_lines(
        [circular.text for circular in circulars],
        chunking.boilerplate_min_share,
        chunking.boilerplate_min_chars,
    )
    logger.info("Dropping %d boilerplate lines", len(boilerplate_lines))
    cleaning_key = build_cleaning_key(chunking)
    summary = IngestSummary()

    for circular in circulars[:limit]:
        document = build_document_record(
            circular, newest_master_circular_number, cleaning_key
        )
        stored_hash = store.get_content_hash(document.circular_number)
        if stored_hash == document.content_hash:
            summary.skipped += 1
            continue
        try:
            sections = prepare_sections(
                circular.text, document.title, embedder, boilerplate_lines
            )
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
