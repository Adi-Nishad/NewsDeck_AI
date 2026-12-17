"""Planner agent: turns a topic and the retrieved coverage into a deck outline."""

import logging

from app.agents.deps import Deps
from app.agents.prompts import UNTRUSTED
from app.agents.state import ChunkRef, DeckOutline, DeckState
from app.textutils import shorten

logger = logging.getLogger(__name__)

SYSTEM = f"""You plan briefing decks from news coverage.

Design an outline with exactly the number of sections requested. Rules:
- Base every section on the articles provided. Do not plan sections they cannot support.
- Sections must not overlap: each answers a different question.
- Order them so the deck tells a story, from what happened to what it means.
- Make each search_query specific: names, terms and events, not generic words.

{UNTRUSTED}"""


def summarize_articles(chunks: list[ChunkRef]) -> str:
    """One entry per article: its title and the start of its best-ranked passage."""
    best: dict[str, ChunkRef] = {}
    for chunk in chunks:
        best.setdefault(chunk.article_id, chunk)
    return "\n".join(
        f"<article>\n{c.title}\n({c.source}, {c.published_at:%Y-%m-%d}) "
        f"{shorten(c.text.replace(chr(10), ' '), 350)}\n</article>"
        for c in best.values()
    )


async def plan_deck(state: DeckState, deps: Deps) -> DeckOutline:
    count = state["num_sections"]
    prompt = (
        f"Topic: {state['topic']}\n"
        f"Date range: {state['date_from']} to {state['date_to']}\n"
        f"Number of sections: {count}\n\n"
        f"{summarize_articles(state['retrieved'])}"
    )
    outline: DeckOutline = await deps.chat(
        [{"role": "user", "content": prompt}],
        agent="planner",
        job_id=state["job_id"],
        system=SYSTEM,
        response_model=DeckOutline,
    )
    if len(outline.sections) != count:
        logger.warning("Planner returned %d sections, wanted %d", len(outline.sections), count)
    return outline.model_copy(update={"sections": outline.sections[:count]})
