"""Semantic search with pgvector."""

from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import Select, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.state import ChunkRef
from app.db.models import Article, Chunk, Source


def chunk_query(date_from: date, date_to: date) -> Select:
    """Chunks of articles published in the range, both days included (UTC)."""
    start = datetime.combine(date_from, time.min, UTC)
    end = datetime.combine(date_to, time.min, UTC) + timedelta(days=1)
    return (
        select(
            Chunk.id.label("chunk_id"),
            Article.id.label("article_id"),
            Article.title,
            Source.name.label("source"),
            Article.canonical_url.label("url"),  # readers do not need tracking parameters
            Article.published_at,
            Chunk.chunk_index,
            Chunk.text,
        )
        .join(Article, Chunk.article_id == Article.id)
        .join(Source, Article.source_id == Source.id)
        .where(Article.published_at >= start, Article.published_at < end)
    )


def to_refs(rows) -> list[ChunkRef]:
    return [ChunkRef(**{**row, "article_id": str(row["article_id"])}) for row in rows.mappings()]


async def vector_search(
    session: AsyncSession, embedding: list[float], date_from: date, date_to: date, limit: int = 50
) -> list[ChunkRef]:
    # The date filter is applied to what the HNSW scan returns, so scan well past `limit`.
    await session.execute(text("SET LOCAL hnsw.ef_search = 400"))
    query = (
        chunk_query(date_from, date_to)
        .order_by(Chunk.embedding.cosine_distance(embedding))
        .limit(limit)
    )
    return to_refs(await session.execute(query))
