"""Clean circular text, split it into numbered sections, then into overlapping chunks."""

import math
import re
from collections import Counter
from collections.abc import Sequence

from portfolio_copilot.models.circulars.documents import Chunk, Section

DEFAULT_CHUNK_MAX_WORDS = 300
DEFAULT_CHUNK_OVERLAP_WORDS = 50

# A header or footer must repeat on at least this share of pages to be dropped.
REPEATED_LINE_PAGE_SHARE = 0.5
REPEATED_LINE_MIN_COUNT = 3
HEADING_MAX_WORDS = 8
HEADING_END = ":"
SENTENCE_ENDINGS = (".", ";")
HEADER_SEPARATOR = " > "
LINE_SEPARATOR = "\n"
# A line must repeat in at least this many circulars, so a small corpus keeps shared text.
MIN_BOILERPLATE_DOCUMENTS = 5

# Matches "Page 3 of 12", plus the "Version 1.0" prefix and "Back to Index" suffix some circulars add.
PAGE_MARKER_PATTERN = re.compile(
    r"^(?:Version \d+(?:\.\d+)* )?Page \d+ of \d+(?: Back to Index)?$", re.IGNORECASE
)
# Any whitespace run inside a line, so line breaks survive for section splitting.
INLINE_SPACE_PATTERN = re.compile(r"[^\S\n]+")
# A clause number at the start of a line: "2.", "2.6", "17.8.1." followed by capitalised text.
# Needing a dot rules out years and table rows; needing a capital rules out decimals like "10.5 crore".
CLAUSE_START_PATTERN = re.compile(
    r"^(?P<path>\d{1,3}(?:\.\d{1,3})+|\d{1,3}(?=\.))\.?[ \t]+(?=[A-Z(\"'“‘])",
    re.MULTILINE,
)


def clean_text(text: str) -> str:
    """Drop page markers, repeated page headers and footers, blank lines and extra spaces."""
    lines = [INLINE_SPACE_PATTERN.sub(" ", line).strip() for line in text.splitlines()]
    page_count = sum(1 for line in lines if PAGE_MARKER_PATTERN.match(line))
    repeated_lines = _find_repeated_lines(lines, page_count)
    kept_lines = [
        line
        for line in lines
        if line and not PAGE_MARKER_PATTERN.match(line) and line not in repeated_lines
    ]
    return LINE_SEPARATOR.join(kept_lines)


def find_boilerplate_lines(
    texts: Sequence[str], min_share: float, min_chars: int
) -> frozenset[str]:
    """Cleaned lines longer than min_chars that appear in at least min_share of the texts.

    These are letterhead lines such as sign offs, signer titles and addressee lists,
    which say nothing about the rule and pull search towards every circular at once.
    """
    document_counts = Counter(
        line
        for text in texts
        for line in set(clean_text(text).split(LINE_SEPARATOR))
        if len(line) > min_chars
    )
    min_documents = max(MIN_BOILERPLATE_DOCUMENTS, math.ceil(len(texts) * min_share))
    return frozenset(
        line for line, count in document_counts.items() if count >= min_documents
    )


def drop_lines(text: str, lines_to_drop: frozenset[str]) -> str:
    """The text without any line in lines_to_drop."""
    if not lines_to_drop:
        return text
    return LINE_SEPARATOR.join(
        line for line in text.split(LINE_SEPARATOR) if line not in lines_to_drop
    )


def _find_repeated_lines(lines: list[str], page_count: int) -> set[str]:
    """Lines that appear on so many pages that they must be a page header or footer."""
    if page_count < REPEATED_LINE_MIN_COUNT:
        return set()
    min_count = max(REPEATED_LINE_MIN_COUNT, page_count * REPEATED_LINE_PAGE_SHARE)
    line_counts = Counter(line for line in lines if line)
    return {line for line, count in line_counts.items() if count >= min_count}


def split_into_sections(text: str) -> list[Section]:
    """Cut cleaned text at numbered clauses; text before the first clause becomes the preamble."""
    matches = list(CLAUSE_START_PATTERN.finditer(text))
    if not matches:
        # No numbered clauses, so the whole text is one section.
        return (
            [Section(index=0, path="", heading=None, content=text.strip())]
            if text.strip()
            else []
        )

    sections: list[Section] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(Section(index=0, path="", heading=None, content=preamble))

    headings_by_path: dict[str, str] = {}
    for match_index, match in enumerate(matches):
        end = (
            matches[match_index + 1].start()
            if match_index + 1 < len(matches)
            else len(text)
        )
        path = match.group("path")
        clause_body = text[match.end() : end]
        heading = _extract_heading(clause_body)
        if heading:
            headings_by_path[path] = heading
        else:
            headings_by_path.pop(path, None)
        # Nothing to search; its heading still reaches children via heading_trail.
        if heading and _is_heading_only(clause_body):
            continue
        sections.append(
            Section(
                index=len(sections),
                path=path,
                heading=heading,
                heading_trail=_build_heading_trail(path, headings_by_path),
                content=text[match.start() : end].strip(),
            )
        )
    return sections


def _extract_heading(clause_body: str) -> str | None:
    """The clause's first line if it reads like a title rather than the start of a sentence."""
    first_line, _, rest = clause_body.strip().partition("\n")
    if first_line.endswith(HEADING_END):
        return first_line.removesuffix(HEADING_END).strip()
    is_short = len(first_line.split()) <= HEADING_MAX_WORDS
    # A wrapped sentence carries on in lowercase or a bracket; a heading is followed by a new sentence.
    is_followed_by_sentence = not rest or rest[0].isupper()
    if (
        first_line
        and is_short
        and is_followed_by_sentence
        and not first_line.endswith(SENTENCE_ENDINGS)
    ):
        return first_line
    return None


def _is_heading_only(clause_body: str) -> bool:
    """True when the clause has no text after its first line."""
    return "\n" not in clause_body.strip()


def _build_heading_trail(
    path: str, headings_by_path: dict[str, str]
) -> tuple[str, ...]:
    """Headings of every clause from the outermost parent down to this one, e.g. 2 then 2.1."""
    parts = path.split(".")
    prefixes = (".".join(parts[:depth]) for depth in range(1, len(parts) + 1))
    return tuple(
        headings_by_path[prefix] for prefix in prefixes if prefix in headings_by_path
    )


def split_section_into_chunks(
    section: Section,
    document_title: str,
    max_words: int = DEFAULT_CHUNK_MAX_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    """Break a section into overlapping word windows, each embedded with a contextual header."""
    if not 0 <= overlap_words < max_words:
        raise ValueError(
            f"overlap_words must be at least 0 and below max_words, got {overlap_words} and {max_words}"
        )
    words = section.content.split()
    header = _build_contextual_header(section, document_title)
    step = max_words - overlap_words

    chunks: list[Chunk] = []
    for start in range(0, len(words), step):
        content = " ".join(words[start : start + max_words])
        chunks.append(
            Chunk(
                index=len(chunks),
                content=content,
                embedded_text=f"{header}\n\n{content}",
            )
        )
        if start + max_words >= len(words):
            break
    return chunks


def _build_contextual_header(section: Section, document_title: str) -> str:
    """Title, parent headings and clause number, so a chunk still says what it's about on its own."""
    parts = [document_title, *section.heading_trail]
    if section.path:
        parts.append(section.path)
    return HEADER_SEPARATOR.join(part for part in parts if part)
