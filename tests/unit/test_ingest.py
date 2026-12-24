"""Unit tests for ingestion: titles, the is_current rules and skipping, with fake source, store and embedder."""

from datetime import date

import pytest

from portfolio_copilot.config import ChunkingSettings
from portfolio_copilot.models.circulars.documents import RawCircular
from portfolio_copilot.services.circulars.ingestion import (
    build_cleaning_key,
    compute_content_hash,
    compute_is_current,
    find_newest_master_circular_number,
    ingest_circulars,
    make_title,
)

DIMENSIONS = 3
MASTER_SUBJECT = "Master Circular for Mutual Funds"
CIRCULAR_TEXT = "1. Scope:\nThis circular applies to all mutual funds.\n2. Effective date\nIt applies immediately."


def _make_circular(
    circular_number: str = "C1",
    subject: str | None = "Some subject",
    text: str = CIRCULAR_TEXT,
    status: str | None = "in_force",
    circular_type: str | None = "CIRCULAR",
    issue_date: date | None = date(2024, 1, 1),
) -> RawCircular:
    return RawCircular(
        circular_number=circular_number,
        subject=subject,
        text=text,
        supersession_status=status,
        circular_type=circular_type,
        issue_date=issue_date,
    )


def _make_master(circular_number: str, issue_date: date, status: str = "in_force"):
    return _make_circular(
        circular_number=circular_number,
        subject=MASTER_SUBJECT,
        circular_type="MASTER_CIRCULAR",
        issue_date=issue_date,
        status=status,
    )


class FakeSource:
    def __init__(self, circulars: list[RawCircular]):
        self.circulars = circulars

    def iter_circulars(self):
        yield from self.circulars


class FakeStore:
    """Keeps documents in a dict keyed by circular number."""

    def __init__(self):
        self.documents = {}
        self.sections = {}

    def get_content_hash(self, circular_number):
        document = self.documents.get(circular_number)
        return document.content_hash if document else None

    def save_document(self, document, sections, embedding_model):
        self.documents[document.circular_number] = document
        self.sections[document.circular_number] = sections


class FakeEmbedder:
    model_name = "fake-model"

    def __init__(self, failing_texts: tuple[str, ...] = ()):
        self.failing_texts = failing_texts
        self.call_count = 0

    def embed_documents(self, texts):
        self.call_count += 1
        if any(failing in text for text in texts for failing in self.failing_texts):
            raise ConnectionError("API down")
        return [[0.0] * DIMENSIONS for _ in texts]

    def embed_query(self, text):
        return [0.0] * DIMENSIONS


# make_title


def test_make_title_puts_subject_on_one_line():
    circular = _make_circular(subject="  Amendment to\nSEBI   Regulations ")
    assert make_title(circular) == "Amendment to SEBI Regulations"


@pytest.mark.parametrize("subject", [None, "", "  \n "])
def test_make_title_falls_back_to_circular_number(subject):
    circular = _make_circular(circular_number="SEBI/HO/IMD/1", subject=subject)
    assert make_title(circular) == "SEBI/HO/IMD/1"


def test_content_hash_changes_only_with_text():
    assert compute_content_hash("a") == compute_content_hash("a")
    assert compute_content_hash("a") != compute_content_hash("b")


# compute_is_current and the master circular rule


def test_in_force_circular_is_current():
    assert compute_is_current(_make_circular(), None)


@pytest.mark.parametrize("status", ["superseded", "amended", None])
def test_circular_not_in_force_is_not_current(status):
    assert not compute_is_current(_make_circular(status=status), None)


def test_only_the_newest_master_circular_is_current():
    old = _make_master("MC-2024", date(2024, 6, 27))
    new = _make_master("MC-2026", date(2026, 3, 20))
    newest = find_newest_master_circular_number([new, old])

    assert newest == "MC-2026"
    assert compute_is_current(new, newest)
    # Wrongly labelled in force in the data, but an older master is never current.
    assert not compute_is_current(old, newest)


def test_superseded_newest_master_is_not_current():
    master = _make_master("MC-2026", date(2026, 3, 20), status="superseded")
    assert not compute_is_current(master, "MC-2026")


def test_master_circular_on_another_topic_follows_the_normal_rule():
    other_master = _make_circular(
        subject="Master Circular for Stock Brokers", circular_type="MASTER_CIRCULAR"
    )
    assert find_newest_master_circular_number([other_master]) is None
    assert compute_is_current(other_master, None)


def test_master_without_issue_date_is_never_the_newest():
    undated = _make_master("MC-undated", date(2026, 1, 1)).model_copy(
        update={"issue_date": None}
    )
    dated = _make_master("MC-2010", date(2010, 1, 1))
    assert find_newest_master_circular_number([undated, dated]) == "MC-2010"


# ingest_circulars and the skip logic


def test_first_run_inserts_every_circular():
    store, embedder = FakeStore(), FakeEmbedder()
    source = FakeSource([_make_circular("C1"), _make_circular("C2")])

    summary = ingest_circulars(source, store, embedder)

    assert (summary.inserted, summary.skipped, summary.failed) == (2, 0, 0)
    assert summary.chunks_written > 0
    assert set(store.documents) == {"C1", "C2"}


def test_second_run_with_same_text_skips_without_embedding():
    store = FakeStore()
    source = FakeSource([_make_circular("C1"), _make_circular("C2")])
    ingest_circulars(source, store, FakeEmbedder())

    embedder = FakeEmbedder()
    summary = ingest_circulars(source, store, embedder)

    assert summary.skipped == 2
    assert summary.chunks_written == 0
    assert embedder.call_count == 0


def test_changed_text_is_reingested_as_update():
    store = FakeStore()
    ingest_circulars(FakeSource([_make_circular("C1")]), store, FakeEmbedder())

    changed = _make_circular("C1", text=CIRCULAR_TEXT + "\n3. New clause added.")
    summary = ingest_circulars(FakeSource([changed]), store, FakeEmbedder())

    assert (summary.inserted, summary.updated) == (0, 1)
    assert store.documents["C1"].content_hash == compute_content_hash(
        changed.text, build_cleaning_key(ChunkingSettings())
    )


def test_failure_is_counted_and_other_circulars_continue():
    store = FakeStore()
    broken = _make_circular("BAD", text="1. Broken text here.")
    source = FakeSource([broken, _make_circular("C1")])

    summary = ingest_circulars(source, store, FakeEmbedder(failing_texts=("Broken",)))

    assert (summary.inserted, summary.failed) == (1, 1)
    assert set(store.documents) == {"C1"}


def test_limit_ingests_only_the_first_circulars():
    source = FakeSource([_make_circular(f"C{number}") for number in range(5)])
    summary = ingest_circulars(source, FakeStore(), FakeEmbedder(), limit=2)
    assert summary.inserted == 2


def test_limit_still_finds_the_newest_master_across_all_circulars():
    old = _make_master("MC-2024", date(2024, 6, 27))
    new = _make_master("MC-2026", date(2026, 3, 20))
    store = FakeStore()

    ingest_circulars(FakeSource([old, new]), store, FakeEmbedder(), limit=1)

    assert not store.documents["MC-2024"].is_current


def test_every_chunk_gets_its_own_vector():
    store = FakeStore()
    ingest_circulars(FakeSource([_make_circular("C1")]), store, FakeEmbedder())

    sections = store.sections["C1"]
    assert [prepared.section.path for prepared in sections] == ["1", "2"]
    for prepared in sections:
        for embedded in prepared.chunks:
            assert len(embedded.embedding) == DIMENSIONS


def test_cleaning_rules_are_part_of_the_hash():
    default_key = build_cleaning_key(ChunkingSettings())
    stricter_key = build_cleaning_key(ChunkingSettings(boilerplate_min_share=0.5))

    assert compute_content_hash("a", default_key) != compute_content_hash("a")
    assert compute_content_hash("a", default_key) != compute_content_hash(
        "a", stricter_key
    )


def test_changed_cleaning_rules_reingest_unchanged_circulars():
    store = FakeStore()
    source = FakeSource([_make_circular("C1")])
    ingest_circulars(source, store, FakeEmbedder())

    summary = ingest_circulars(
        source,
        store,
        FakeEmbedder(),
        chunking=ChunkingSettings(boilerplate_min_chars=40),
    )

    assert summary.updated == 1
