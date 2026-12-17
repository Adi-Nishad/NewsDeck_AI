"""Create decks, follow their progress, download them and audit their citations."""

import asyncio
import uuid
from datetime import date, datetime
from itertools import groupby
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Article, Chunk, DeckCitation, DeckJob
from app.db.session import session_scope
from app.jobs import create_job, start_job

router = APIRouter(prefix="/decks", tags=["decks"])

MAX_RANGE_DAYS = 90
PPTX_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


class DeckRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=200, pattern=r"^[^\r\n]*\S[^\r\n]*$")
    date_from: date
    date_to: date
    num_sections: int = Field(4, ge=2, le=8)

    @model_validator(mode="after")
    def check_range(self) -> "DeckRequest":
        if self.date_to < self.date_from:
            raise ValueError("date_to must not be before date_from")
        if (self.date_to - self.date_from).days > MAX_RANGE_DAYS:
            raise ValueError(f"The date range may cover at most {MAX_RANGE_DAYS} days")
        return self


class DeckCreated(BaseModel):
    job_id: uuid.UUID


class DeckStatus(BaseModel):
    job_id: uuid.UUID
    topic: str
    date_from: date
    date_to: date
    status: Literal["queued", "running", "done", "failed"]
    num_sections: int
    flagged_claims: int
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class CitedPassage(BaseModel):
    chunk_id: int
    article_title: str
    article_url: str
    paragraph: int
    text: str


class BulletTrace(BaseModel):
    slide: int
    bullet: int
    text: str
    verified: bool
    verdict: str
    checker_reason: str
    citations: list[CitedPassage]


async def get_job(session: AsyncSession, job_id: uuid.UUID) -> DeckJob:
    job = await session.get(DeckJob, job_id)
    if job is None:
        raise HTTPException(404, "No such deck job")
    return job


@router.post("", status_code=202)
async def create_deck(request: DeckRequest) -> DeckCreated:
    """Queue a deck and return at once; poll `GET /decks/{job_id}` for progress."""
    job = await create_job(**request.model_dump())
    start_job(job)
    return DeckCreated(job_id=job.id)


@router.get("/{job_id}")
async def deck_status(job_id: uuid.UUID) -> DeckStatus:
    async with session_scope() as session:
        job = await get_job(session, job_id)
        flagged = (
            select(DeckCitation.slide_index, DeckCitation.bullet_index)
            .where(DeckCitation.job_id == job_id, DeckCitation.verified.is_(False))
            .distinct()
            .subquery()
        )
        flagged_claims = await session.scalar(select(func.count()).select_from(flagged))
    return DeckStatus(
        job_id=job.id,
        topic=job.topic,
        date_from=job.date_from,
        date_to=job.date_to,
        status=job.status,
        num_sections=job.num_sections,
        flagged_claims=flagged_claims,
        error=job.error,
        created_at=job.created_at,
        finished_at=job.finished_at,
    )


@router.get("/{job_id}/download")
async def download(job_id: uuid.UUID, format: Literal["pptx", "md"] = "pptx") -> FileResponse:
    async with session_scope() as session:
        job = await get_job(session, job_id)
    if job.status != "done":
        raise HTTPException(409, f"The deck is not ready: its status is '{job.status}'")
    path = Path(job.pptx_path if format == "pptx" else job.report_path)
    if not await asyncio.to_thread(path.is_file):
        raise HTTPException(410, "The file is no longer on disk")
    media_type = PPTX_TYPE if format == "pptx" else "text/markdown"
    return FileResponse(path, media_type=media_type, filename=f"newsdeck-{job_id}.{format}")


@router.get("/{job_id}/trace")
async def trace(job_id: uuid.UUID) -> list[BulletTrace]:
    """For every bullet: the passages it cites and what the checker decided."""
    query = (
        select(DeckCitation, Chunk, Article)
        .outerjoin(Chunk, DeckCitation.chunk_id == Chunk.id)
        .outerjoin(Article, Chunk.article_id == Article.id)
        .where(DeckCitation.job_id == job_id)
        .order_by(DeckCitation.slide_index, DeckCitation.bullet_index, DeckCitation.id)
    )
    async with session_scope() as session:
        await get_job(session, job_id)
        rows = (await session.execute(query)).all()

    result = []
    for (slide, number), group in groupby(rows, lambda r: (r[0].slide_index, r[0].bullet_index)):
        citations = list(group)
        first = citations[0][0]
        result.append(
            BulletTrace(
                slide=slide,
                bullet=number,
                text=first.bullet_text,
                verified=first.verified,
                verdict=first.verdict,
                checker_reason=first.checker_reason,
                citations=[
                    CitedPassage(
                        chunk_id=chunk.id,
                        article_title=article.title,
                        article_url=article.url,
                        paragraph=chunk.chunk_index,
                        text=chunk.text,
                    )
                    for _, chunk, article in citations
                    if chunk is not None
                ],
            )
        )
    return result
