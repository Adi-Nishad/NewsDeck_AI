"""Deck jobs: run the graph in the background and persist everything it produces."""

import asyncio
import logging
import re
import uuid
from datetime import UTC, datetime

from sqlalchemy import update

from app.agents.deps import Deps
from app.agents.graph import run_graph
from app.agents.state import DeckState, Verdict
from app.config import get_settings
from app.db.models import DeckCitation, DeckJob
from app.db.session import session_scope
from app.output.layout import Deck, build_layout
from app.output.pptx_builder import build_pptx
from app.output.report_builder import build_report

logger = logging.getLogger(__name__)
_tasks: set[asyncio.Task] = set()


def citation_rows(job_id: uuid.UUID, deck: Deck) -> list[DeckCitation]:
    """The audit trail: one row per bullet and cited chunk, on the slide where it appears."""
    return [
        DeckCitation(
            job_id=job_id,
            slide_index=slide_index,
            bullet_index=bullet_index,
            bullet_text=bullet.text,
            chunk_id=chunk_id,
            verified=bullet.verdict is not Verdict.UNSUPPORTED,
            verdict=bullet.verdict.value,
            checker_reason=bullet.reason,
        )
        for slide_index, slide in enumerate(deck.slides, start=1)
        for bullet_index, bullet in enumerate(slide.bullets, start=1)
        if bullet.verdict is not None
        for chunk_id in (dict.fromkeys(bullet.chunk_ids) or [None])
    ]


def file_stem(topic: str, job_id: uuid.UUID) -> str:
    """A readable file name. The short ID keeps a second run from overwriting the first."""
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower())[:60].strip("_") or "deck"
    return f"{slug}_{job_id.hex[:6]}"


async def assemble_deck(state: DeckState) -> None:
    """The graph's last node: write both files, then the citations and file paths."""
    job_id = uuid.UUID(state["job_id"])
    deck = build_layout(state)
    folder = get_settings().output_dir
    stem = file_stem(state["topic"], job_id)
    pptx_path, report_path = folder / f"{stem}.pptx", folder / f"{stem}.md"

    def write_files() -> None:
        folder.mkdir(parents=True, exist_ok=True)
        build_pptx(deck, pptx_path)
        build_report(deck, report_path)

    await asyncio.to_thread(write_files)
    async with session_scope() as session:
        session.add_all(citation_rows(job_id, deck))
        await session.execute(
            update(DeckJob)
            .where(DeckJob.id == job_id)
            .values(pptx_path=str(pptx_path), report_path=str(report_path))
        )


async def _set_job(job_id: uuid.UUID, **values) -> None:
    async with session_scope() as session:
        await session.execute(update(DeckJob).where(DeckJob.id == job_id).values(**values))


async def run_job(job: DeckJob, deps: Deps | None = None) -> None:
    deps = deps or Deps(assemble=assemble_deck)
    try:
        await _set_job(job.id, status="running")
        state = await run_graph(
            topic=job.topic,
            date_from=job.date_from,
            date_to=job.date_to,
            num_sections=job.num_sections,
            job_id=str(job.id),
            deps=deps,
        )
        if all(section.failed for section in state["checked_sections"]):
            raise RuntimeError("Every section failed. " + " ".join(state["errors"]))
        # A finished deck can still carry errors from a section that could not be written.
        error = "\n".join(state["errors"]) or None
        await _set_job(job.id, status="done", error=error, finished_at=datetime.now(UTC))
    except Exception as exc:
        logger.exception("Deck job %s failed", job.id)
        await _set_job(job.id, status="failed", error=str(exc), finished_at=datetime.now(UTC))


async def create_job(**fields) -> DeckJob:
    job = DeckJob(id=uuid.uuid4(), status="queued", **fields)
    async with session_scope() as session:
        session.add(job)
    return job


def start_job(job: DeckJob) -> asyncio.Task:
    task = asyncio.create_task(run_job(job))
    _tasks.add(task)  # the event loop itself keeps only a weak reference
    task.add_done_callback(_tasks.discard)
    return task


async def fail_interrupted_jobs() -> None:
    """Jobs live in this process, so any still marked active at startup died with the last one."""
    async with session_scope() as session:
        await session.execute(
            update(DeckJob)
            .where(DeckJob.status.in_(["queued", "running"]))
            .values(
                status="failed",
                error="Interrupted by a server restart",
                finished_at=datetime.now(UTC),
            )
        )
