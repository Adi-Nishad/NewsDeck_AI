"""Decides what goes on which slide. The deck, the report and the trace all read this one plan,
so a citation number means the same source in every output."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from app.agents.state import CheckedSection, ChunkRef, DeckState, Verdict

SOURCES_PER_SLIDE = 8
CHARS_PER_LINE = 60  # the text column beside the evidence panel
LINES_PER_SLIDE = 15
FAILED_TEXT = "Section could not be generated."
EMPTY_TEXT = "No claim in this section could be verified against the sources."


@dataclass
class Source:
    number: int
    title: str
    publisher: str
    published: date
    url: str


@dataclass
class Bullet:
    text: str
    sources: list[Source] = field(default_factory=list)
    chunk_ids: list[int] = field(default_factory=list)
    verdict: Verdict | None = None  # None for placeholder text that makes no claim
    reason: str = ""


@dataclass
class Section:
    title: str
    bullets: list[Bullet]
    notes: str
    gap: str | None


@dataclass
class Slide:
    kind: str  # title | agenda | overview | section | review | sources
    title: str
    bullets: list[Bullet] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    notes: str = ""
    number: int = 0  # section number, for section slides


@dataclass
class Overview:
    """Counts for the summary slide. All are computed from the checked claims."""

    verified: int
    removed: int
    articles: int
    claims_by_publisher: list[tuple[str, int]]


@dataclass
class Deck:
    title: str
    topic: str
    date_from: date
    date_to: date
    generated_on: date
    sections: list[Section]
    review: list[Bullet]
    sources: list[Source]
    slides: list[Slide]
    overview: Overview


_FIGURE = re.compile(
    r"[£$€]\s?\d[\d,.]*\d?(?:\s?(?:bn|billion|million|trillion|[mk])\b)?"
    r"|\d[\d,.]*\s?(?:%|per ?cent\b|(?:million|billion|trillion)\b)",
    re.I,
)


def key_figure(text: str) -> str | None:
    """The first amount or percentage in a claim, exactly as the claim words it."""
    match = _FIGURE.search(text)
    return match.group(0).strip(" .,") if match else None


def summarize(sections: list[Section], review: list[Bullet], sources: list[Source]) -> Overview:
    claims = [b for s in sections for b in s.bullets if b.verdict is not None]
    publishers = Counter(p for b in claims for p in {s.publisher for s in b.sources})
    return Overview(len(claims), len(review), len(sources), publishers.most_common(6))


def _paginate(bullets: list[Bullet]) -> list[list[Bullet]]:
    """Split bullets over slides by their estimated height in lines."""
    pages: list[list[Bullet]] = [[]]
    used = 0.0
    for bullet in bullets:
        marker = 5 * len(bullet.sources)
        reason = math.ceil(len(bullet.reason) / CHARS_PER_LINE) if bullet.reason else 0
        # Half a line on top covers the paragraph spacing.
        height = math.ceil((len(bullet.text) + marker) / CHARS_PER_LINE) + reason + 0.5
        if pages[-1] and used + height > LINES_PER_SLIDE:
            pages.append([])
            used = 0.0
        pages[-1].append(bullet)
        used += height
    return pages


def _titled(title: str, page: int) -> str:
    return title if page == 0 else f"{title} (continued)"


def _notes(section: CheckedSection, bullets: list[Bullet]) -> str:
    parts = [section.speaker_notes] if section.speaker_notes else []
    evidence = []
    for bullet in bullets:
        if bullet.verdict is None:
            continue
        markers = " ".join(f"[{s.number}]" for s in bullet.sources)
        label = "PARTIALLY SUPPORTED" if bullet.verdict is Verdict.PARTIAL else "Supported"
        evidence.append(f"- {label} {markers} {bullet.text}\n  Checker: {bullet.reason}")
    if evidence:
        parts.append("Evidence check:\n" + "\n".join(evidence))
    if section.gap:
        parts.append(f"Evidence gap: {section.gap}")
    return "\n\n".join(parts)


def build_layout(state: DeckState, generated_on: date | None = None) -> Deck:
    chunks: dict[int, ChunkRef] = {chunk.chunk_id: chunk for chunk in state["retrieved"]}
    by_article: dict[str, Source] = {}

    def cite(chunk_ids: list[int]) -> list[Source]:
        """Number articles in order of first appearance."""
        cited = {}
        for chunk in (chunks[i] for i in chunk_ids):
            source = by_article.setdefault(
                chunk.article_id,
                Source(
                    number=len(by_article) + 1,
                    title=chunk.title,
                    publisher=chunk.source,
                    published=chunk.published_at.date(),
                    url=chunk.url,
                ),
            )
            cited[source.number] = source
        return [cited[number] for number in sorted(cited)]

    title = state["outline"].title
    slides = [
        Slide("title", title),
        Slide("agenda", "Agenda", [Bullet(s.title) for s in state["checked_sections"]]),
        Slide("overview", "Evidence at a glance"),
    ]
    sections = []
    for number, checked in enumerate(state["checked_sections"], start=1):
        bullets = [
            Bullet(b.text, cite(b.chunk_ids), b.chunk_ids, b.verdict) for b in checked.bullets
        ]
        pages = _paginate(bullets)  # before the reasons are attached: they only go in the notes
        for bullet, source in zip(bullets, checked.bullets, strict=True):
            bullet.reason = source.reason
        if not bullets:
            text = FAILED_TEXT if checked.failed else checked.gap or EMPTY_TEXT
            bullets = [Bullet(text)]
            pages = [bullets]
        sections.append(Section(checked.title, bullets, checked.speaker_notes, checked.gap))
        for page, content in enumerate(pages):
            slides.append(
                Slide(
                    "section",
                    _titled(checked.title, page),
                    content,
                    notes=_notes(checked, content),
                    number=number,
                )
            )

    review = [
        Bullet(
            claim.text,
            chunk_ids=[i for i in claim.chunk_ids if i in chunks],
            verdict=Verdict.UNSUPPORTED,
            reason=claim.reason,
        )
        for claim in state["needs_review"]
    ]
    if review:
        for page, content in enumerate(_paginate(review)):
            slides.append(
                Slide(
                    "review",
                    _titled("Needs Review", page),
                    content,
                    notes="These claims were removed from the deck because the citation checker "
                    "could not verify them. Do not present them as fact.",
                )
            )

    sources = list(by_article.values())
    for start in range(0, len(sources), SOURCES_PER_SLIDE):
        page = start // SOURCES_PER_SLIDE
        slides.append(
            Slide(
                "sources",
                _titled("Sources", page),
                sources=sources[start : start + SOURCES_PER_SLIDE],
            )
        )
    return Deck(
        title=title,
        topic=state["topic"],
        date_from=state["date_from"],
        date_to=state["date_to"],
        generated_on=generated_on or datetime.now(UTC).date(),
        sections=sections,
        review=review,
        sources=sources,
        slides=slides,
        overview=summarize(sections, review, sources),
    )
