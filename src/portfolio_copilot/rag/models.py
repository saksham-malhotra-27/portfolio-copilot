"""Shared data models for the RAG layer."""

from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    """A parent piece of a circular: one numbered clause, or the preamble before the first one."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    # Clause number such as "17.8.1"; empty for the preamble.
    path: str
    heading: str | None
    # Headings of this clause and its parent clauses, outermost first.
    heading_trail: tuple[str, ...] = ()
    content: str


class Chunk(BaseModel):
    """A small searchable piece of a section."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    content: str
    # The content with its contextual header on top; this is what gets embedded.
    embedded_text: str
