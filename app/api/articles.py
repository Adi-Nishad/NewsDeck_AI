"""Browse and search stored articles."""

import uuid
from datetime import UTC, date, datetime, time, timedelta

from fastapi import APIRouter, Query
from pydantic import BaseModel
from sqlalchemy import func, or_, select

from app.db.models import Article, Chunk, Source
from app.db.session import session_scope

router = APIRouter(prefix="/articles", tags=["articles"])


class ArticleOut(BaseModel):
    id: uuid.UUID
    title: str
    source: str
    url: str
    author: str | None
    published_at: datetime
    word_count: int


@router.get("")
async def list_articles(
    q: str | None = Query(None, max_length=200, description="Full-text search"),
    date_from: date | None = Query(None, alias="from"),
    date_to: date | None = Query(None, alias="to"),
    limit: int = Query(20, ge=1, le=100),
) -> list[ArticleOut]:
    """Newest first, optionally filtered by words and publication date (inclusive)."""
    query = (
        select(Article, Source.name).join(Source).order_by(Article.published_at.desc()).limit(limit)
    )
    if q:
        terms = func.websearch_to_tsquery("english", q)
        query = query.where(
            or_(
                func.to_tsvector("english", Article.title).op("@@")(terms),
                Article.id.in_(select(Chunk.article_id).where(Chunk.tsv.op("@@")(terms))),
            )
        )
    if date_from:
        query = query.where(Article.published_at >= datetime.combine(date_from, time.min, UTC))
    if date_to:
        end = datetime.combine(date_to, time.min, UTC) + timedelta(days=1)
        query = query.where(Article.published_at < end)
    async with session_scope() as session:
        rows = (await session.execute(query)).all()
    return [
        ArticleOut(
            id=article.id,
            title=article.title,
            source=source,
            url=article.url,
            author=article.author,
            published_at=article.published_at,
            word_count=article.word_count,
        )
        for article, source in rows
    ]
