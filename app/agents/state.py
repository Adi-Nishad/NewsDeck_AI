"""Data passed between the agents, and the LangGraph state that carries it."""

import operator
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class ChunkRef(BaseModel):
    """A retrieved passage together with the article it came from."""

    chunk_id: int
    article_id: str
    title: str
    source: str
    url: str
    published_at: datetime
    chunk_index: int
    text: str
    score: float = 0.0


# --- Planner -------------------------------------------------------------------------------


class SectionPlan(BaseModel):
    title: str = Field(description="Short slide title, under 75 characters")
    question: str = Field(description="The one question this section answers")
    search_query: str = Field(description="Search query to find evidence for this section")


class DeckOutline(BaseModel):
    title: str = Field(description="Deck title, under 90 characters")
    sections: list[SectionPlan] = Field(min_length=1)


# --- Writer --------------------------------------------------------------------------------


class BulletDraft(BaseModel):
    text: str = Field(description="One factual claim, at most 35 words, without citation markers")
    chunk_ids: list[int] = Field(description="IDs of the passages that support the claim")


class SectionContent(BaseModel):
    """What the writer model returns."""

    bullets: list[BulletDraft] = Field(description="3 to 5 bullets, fewer if evidence is thin")
    speaker_notes: str = Field(description="Two to four sentences of context for the presenter")
    gap: str | None = Field(None, description="What the evidence does not cover, if it is thin")


class SectionDraft(SectionContent):
    index: int
    title: str
    failed: bool = False


# --- Citation checker ----------------------------------------------------------------------


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partially_supported"
    UNSUPPORTED = "unsupported"


class CheckResult(BaseModel):
    """What the checker model returns."""

    verdict: Verdict
    reason: str = Field(description="One sentence explaining the verdict")


class CheckedBullet(BaseModel):
    text: str
    chunk_ids: list[int]
    verdict: Verdict
    reason: str


class CheckedSection(BaseModel):
    index: int
    title: str
    bullets: list[CheckedBullet]
    speaker_notes: str = ""
    gap: str | None = None
    failed: bool = False


class FlaggedClaim(BaseModel):
    """A claim removed from the deck because its sources do not back it."""

    section_title: str
    text: str
    chunk_ids: list[int]
    reason: str


# --- Graph state ---------------------------------------------------------------------------


def merge_chunks(left: list[ChunkRef], right: list[ChunkRef]) -> list[ChunkRef]:
    """Parallel writers each add evidence, and the same passage can turn up more than once."""
    return list({chunk.chunk_id: chunk for chunk in [*left, *right]}.values())


class DeckState(TypedDict):
    job_id: str | None
    topic: str
    date_from: date
    date_to: date
    num_sections: int
    retrieved: Annotated[list[ChunkRef], merge_chunks]
    outline: DeckOutline | None
    sections: Annotated[list[SectionDraft], operator.add]
    checked_sections: list[CheckedSection]
    needs_review: list[FlaggedClaim]
    errors: Annotated[list[str], operator.add]
