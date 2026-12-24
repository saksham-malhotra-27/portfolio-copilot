"""Unit tests for cleaning circular text and splitting it into sections and chunks."""

from itertools import pairwise

import pytest

from portfolio_copilot.models.circulars.documents import Section
from portfolio_copilot.services.circulars.chunking import (
    clean_text,
    drop_lines,
    find_boilerplate_lines,
    split_into_sections,
    split_section_into_chunks,
)

TITLE = "Municipal debt securities"
BOARD_HEADER = "Securities and Exchange Board of India"

CIRCULAR = """To,
All Recognized Stock Exchanges
Subject: Municipal debt securities
1. SEBI had constituted a Working Group.
2. Face value of municipal debt securities:
2.1. Regulation 22 of the ILMDS Regulations provides that the face value of
municipal debt securities shall be disclosed.
i. The face value shall be Rs. One Lakh.
ii. The security shall have a fixed maturity.
2.2 Trading lot
The trading lot shall equal 10.5 crore units in 2015 terms.
3. This circular is effective immediately."""


# clean_text


def test_clean_text_drops_page_markers_mid_sentence():
    text = "the face value of\nPage 1 of 5\nmunicipal debt"
    assert clean_text(text) == "the face value of\nmunicipal debt"


@pytest.mark.parametrize(
    "marker",
    [
        "Page 2 of 9",
        "page 2 of 9",
        "Version 1.0 Page 2 of 9",
        "Page 2 of 9 Back to Index",
    ],
)
def test_clean_text_recognises_page_marker_variants(marker):
    assert clean_text(f"body\n{marker}") == "body"


def test_clean_text_drops_header_repeated_on_most_pages():
    pages = [f"{BOARD_HEADER}\nclause {page}\nPage {page} of 4" for page in range(1, 5)]
    assert clean_text("\n".join(pages)) == "clause 1\nclause 2\nclause 3\nclause 4"


def test_clean_text_keeps_repeated_lines_in_short_documents():
    text = f"{BOARD_HEADER}\nbody\n{BOARD_HEADER}\nPage 1 of 1"
    assert clean_text(text) == f"{BOARD_HEADER}\nbody\n{BOARD_HEADER}"


def test_clean_text_squashes_spaces_and_drops_blank_lines():
    assert clean_text("  a \t  b  c  \n\n\n  d  ") == "a b c\nd"


def test_clean_text_leaves_clean_text_unchanged():
    assert clean_text(CIRCULAR) == CIRCULAR


def test_clean_text_of_empty_string_is_empty():
    assert clean_text("") == ""


# split_into_sections


def test_split_into_sections_finds_every_clause_in_order():
    sections = split_into_sections(CIRCULAR)
    # Clause 2 is only a heading, so it is skipped.
    assert [section.path for section in sections] == ["", "1", "2.1", "2.2", "3"]
    assert [section.index for section in sections] == list(range(len(sections)))


def test_split_into_sections_keeps_preamble_first():
    preamble = split_into_sections(CIRCULAR)[0]
    assert preamble.heading is None
    assert preamble.content.startswith("To,")
    assert preamble.content.endswith("Subject: Municipal debt securities")


def test_split_into_sections_reads_headings():
    headings = {
        section.path: section.heading for section in split_into_sections(CIRCULAR)
    }
    assert headings["2.2"] == "Trading lot"
    # Sentences are not headings, even short ones.
    assert headings["1"] is None
    assert headings["2.1"] is None
    assert headings["3"] is None


def test_split_into_sections_does_not_take_a_wrapped_line_as_heading():
    text = "3.1. SEBI Circular No. 134 dated November 13, 2019\n(“Circular”), inter alia, specifies rules."
    assert split_into_sections(text)[0].heading is None


def test_split_into_sections_builds_heading_trail_from_parents():
    trails = {
        section.path: section.heading_trail for section in split_into_sections(CIRCULAR)
    }
    assert trails["2.1"] == ("Face value of municipal debt securities",)
    assert trails["2.2"] == ("Face value of municipal debt securities", "Trading lot")
    assert trails["3"] == ()


def test_split_into_sections_skips_heading_only_clauses():
    table_of_contents = "1.1 Applicability 3\n1.2 Definitions 4\n1.1 Applicability\nThese rules apply to all funds."
    sections = split_into_sections(table_of_contents)
    assert [section.content for section in sections] == [
        "1.1 Applicability\nThese rules apply to all funds."
    ]
    assert sections[0].index == 0


def test_split_into_sections_keeps_short_clauses_that_are_sentences():
    sections = split_into_sections("3. This circular is effective immediately.")
    assert [section.path for section in sections] == ["3"]


def test_split_into_sections_keeps_roman_items_inside_their_clause():
    clause = next(
        section for section in split_into_sections(CIRCULAR) if section.path == "2.1"
    )
    assert "i. The face value shall be Rs. One Lakh." in clause.content
    assert "ii. The security shall have a fixed maturity." in clause.content


def test_split_into_sections_ignores_decimals_and_years_at_line_start():
    text = "1. Limits\n10.5 crore is the cap.\n2015 was the base year."
    sections = split_into_sections(text)
    assert [section.path for section in sections] == ["1"]


def test_split_into_sections_without_clauses_returns_one_section():
    sections = split_into_sections("Just a short note.")
    assert len(sections) == 1
    assert sections[0].path == ""
    assert sections[0].content == "Just a short note."


def test_split_into_sections_of_empty_text_is_empty():
    assert split_into_sections("   ") == []


# split_section_into_chunks


def _make_section(word_count: int, path: str = "2.1") -> Section:
    content = " ".join(f"w{position}" for position in range(word_count))
    return Section(
        index=1,
        path=path,
        heading=None,
        heading_trail=("Face value",),
        content=content,
    )


def test_short_section_is_one_chunk():
    chunks = split_section_into_chunks(
        _make_section(5), TITLE, max_words=10, overlap_words=2
    )
    assert len(chunks) == 1
    assert chunks[0].content == "w0 w1 w2 w3 w4"


def test_long_section_is_split_into_overlapping_chunks():
    chunks = split_section_into_chunks(
        _make_section(25), TITLE, max_words=10, overlap_words=2
    )
    # Windows start at 0, 8 and 16; the last one reaches the end.
    assert [chunk.content.split()[0] for chunk in chunks] == ["w0", "w8", "w16"]
    assert chunks[-1].content.split()[-1] == "w24"
    assert [chunk.index for chunk in chunks] == [0, 1, 2]


def test_consecutive_chunks_share_the_overlap():
    chunks = split_section_into_chunks(
        _make_section(25), TITLE, max_words=10, overlap_words=2
    )
    for previous, current in pairwise(chunks):
        assert previous.content.split()[-2:] == current.content.split()[:2]


def test_exact_fit_does_not_add_a_trailing_chunk():
    chunks = split_section_into_chunks(
        _make_section(10), TITLE, max_words=10, overlap_words=2
    )
    assert len(chunks) == 1


def test_every_chunk_embeds_the_contextual_header():
    chunks = split_section_into_chunks(
        _make_section(25), TITLE, max_words=10, overlap_words=2
    )
    header = f"{TITLE} > Face value > 2.1"
    for chunk in chunks:
        assert chunk.embedded_text == f"{header}\n\n{chunk.content}"


def test_preamble_header_is_just_the_title():
    preamble = Section(index=0, path="", heading=None, content="To, all exchanges")
    chunk = split_section_into_chunks(preamble, TITLE)[0]
    assert chunk.embedded_text == f"{TITLE}\n\nTo, all exchanges"


def test_empty_section_has_no_chunks():
    assert split_section_into_chunks(_make_section(0), TITLE) == []


@pytest.mark.parametrize(("max_words", "overlap_words"), [(10, 10), (10, 15), (10, -1)])
def test_invalid_overlap_is_rejected(max_words, overlap_words):
    with pytest.raises(ValueError, match="overlap_words"):
        split_section_into_chunks(_make_section(5), TITLE, max_words, overlap_words)


SIGN_OFF = "Yours faithfully,"
OFFICER = "Deputy General Manager"


def _letter(rule: str) -> str:
    return f"To,\nAll Mutual Funds\n{rule}\n{SIGN_OFF}\n{OFFICER}"


def test_boilerplate_is_lines_shared_by_many_circulars():
    letters = [
        _letter(f"Rule number {index} applies to every scheme.") for index in range(10)
    ]

    boilerplate = find_boilerplate_lines(letters, min_share=0.15, min_chars=15)

    # "To," is too short to count; each rule appears once.
    assert boilerplate == {"All Mutual Funds", SIGN_OFF, OFFICER}


def test_small_corpus_has_no_boilerplate():
    letters = [_letter("Same rule.")] * 3

    assert find_boilerplate_lines(letters, min_share=0.15, min_chars=15) == frozenset()


def test_drop_lines_removes_only_whole_matching_lines():
    text = f"Rule text.\n{SIGN_OFF}\nYours faithfully, see clause 4."

    assert drop_lines(text, frozenset({SIGN_OFF})) == (
        "Rule text.\nYours faithfully, see clause 4."
    )
