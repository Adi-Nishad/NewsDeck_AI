"""Hybrid retrieval: semantic and keyword rankings merged with Reciprocal Rank Fusion."""

from collections import Counter, defaultdict
from datetime import date

from app.agents.state import ChunkRef
from app.db.session import session_scope
from app.llm import embeddings
from app.retrieval.bm25 import bm25_search
from app.retrieval.vector import vector_search

RRF_K = 60
CANDIDATES = 50
MAX_PER_ARTICLE = 3


def reciprocal_rank_fusion(rankings: list[list[ChunkRef]]) -> list[ChunkRef]:
    """Score = sum of 1 / (60 + rank). Uses ranks only, so the two score scales never mix."""
    scores: dict[int, float] = defaultdict(float)
    chunks: dict[int, ChunkRef] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] += 1 / (RRF_K + rank)
            chunks[chunk.chunk_id] = chunk
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [chunks[i].model_copy(update={"score": scores[i]}) for i in ordered]


def diversify(chunks: list[ChunkRef], k: int, max_per_article: int = MAX_PER_ARTICLE):
    """Keep the order, but let no single article dominate the evidence."""
    used: Counter[str] = Counter()
    kept = []
    for chunk in chunks:
        if len(kept) == k:
            break
        if used[chunk.article_id] < max_per_article:
            used[chunk.article_id] += 1
            kept.append(chunk)
    return kept


async def hybrid_search(query: str, date_from: date, date_to: date, k: int = 20) -> list[ChunkRef]:
    embedding = await embeddings.embed_query(query)
    async with session_scope() as session:
        semantic = await vector_search(session, embedding, date_from, date_to, CANDIDATES)
        keyword = await bm25_search(session, query, date_from, date_to, CANDIDATES)
    return diversify(reciprocal_rank_fusion([semantic, keyword]), k)
