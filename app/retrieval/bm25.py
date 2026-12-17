"""Keyword search: BM25 over the recent chunks in the date range."""

import asyncio
from datetime import date

from rank_bm25 import BM25Okapi
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.state import ChunkRef
from app.db.models import Article, Chunk
from app.retrieval.vector import chunk_query, to_refs
from app.textutils import tokenize

MAX_CANDIDATES = 2000


def rank_bm25(query: str, chunks: list[ChunkRef], limit: int = 50) -> list[ChunkRef]:
    """Best matches first. Chunks sharing no term with the query are left out entirely."""
    terms = set(tokenize(query))
    corpus = [tokenize(f"{chunk.title} {chunk.text}") for chunk in chunks]
    if not terms or not any(corpus):
        return []
    scores = BM25Okapi(corpus).get_scores(sorted(terms))
    # Match on terms, not on score > 0: BM25Okapi can score a common term at or below zero.
    hits = [i for i, tokens in enumerate(corpus) if not terms.isdisjoint(tokens)]
    hits.sort(key=lambda i: -scores[i])
    return [chunks[i] for i in hits[:limit]]


async def bm25_search(
    session: AsyncSession, query: str, date_from: date, date_to: date, limit: int = 50
) -> list[ChunkRef]:
    candidates = to_refs(
        await session.execute(
            chunk_query(date_from, date_to)
            .order_by(Article.published_at.desc(), Chunk.id)
            .limit(MAX_CANDIDATES)
        )
    )
    return await asyncio.to_thread(rank_bm25, query, candidates, limit)
