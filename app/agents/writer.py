"""Writer agent: drafts one section from its own focused search."""

from datetime import date
from typing import TypedDict

from app.agents.deps import Deps
from app.agents.prompts import UNTRUSTED, format_passages
from app.agents.state import ChunkRef, SectionContent, SectionDraft, SectionPlan

PASSAGES_PER_SECTION = 10
MAX_BULLETS = 5

SYSTEM = f"""You write one section of a news briefing deck, using only the passages provided.

Rules:
- Write 3 to 5 bullets. Each is one specific factual claim of at most 35 words.
- Every bullet must list in chunk_ids the id of each passage that supports it. Use only ids
  that appear in the passages.
- Use nothing from outside the passages. Copy names, numbers and dates exactly as written.
- Attribute opinions and allegations to whoever made them.
- If the passages do not support 3 bullets, write fewer and say what is missing in `gap`.
  Never fill space with unsupported content.
- Do not put citation markers in the bullet text; they are added later.

{UNTRUSTED}"""


class WriterTask(TypedDict):
    """Input for one parallel writer, sent by the graph."""

    job_id: str | None
    topic: str
    date_from: date
    date_to: date
    index: int
    plan: SectionPlan


async def write_section(task: WriterTask, deps: Deps) -> tuple[SectionDraft, list[ChunkRef]]:
    plan = task["plan"]
    evidence = await deps.search(
        plan.search_query, task["date_from"], task["date_to"], k=PASSAGES_PER_SECTION
    )
    if not evidence:
        gap = "No articles in the date range address this question."
        draft = SectionDraft(
            index=task["index"], title=plan.title, bullets=[], speaker_notes="", gap=gap
        )
        return draft, []
    prompt = (
        f"Deck topic: {task['topic']}\n"
        f"Section: {plan.title}\n"
        f"Question: {plan.question}\n\n"
        f"{format_passages(evidence)}"
    )
    content: SectionContent = await deps.chat(
        [{"role": "user", "content": prompt}],
        agent="writer",
        job_id=task["job_id"],
        system=SYSTEM,
        response_model=SectionContent,
    )
    # Trim rather than reject: one bullet too many is no reason to lose the section.
    draft = SectionDraft(
        index=task["index"],
        title=plan.title,
        bullets=content.bullets[:MAX_BULLETS],
        speaker_notes=content.speaker_notes,
        gap=content.gap,
    )
    return draft, evidence
