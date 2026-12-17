"""Hybrid search has to find what either method alone would miss."""

from datetime import date

import pytest

from app.db.session import session_scope
from app.llm import embeddings
from app.retrieval.bm25 import bm25_search
from app.retrieval.hybrid import diversify, hybrid_search, reciprocal_rank_fusion
from app.retrieval.vector import vector_search
from tests.factories import FROM, TO, make_chunk, store_articles

JOBS = "The carmaker will lay off 4,000 staff as demand for its vehicles weakens."
ACRONYM = "Officials said the ZXQ-9 protocol enters force next spring across member states."
CORPUS = {
    "Carmaker cuts": [JOBS],
    "Protocol": [ACRONYM],
    "Weather": ["Heavy rain is forecast for the northern coast over the weekend."],
    "Football": ["The home side won the final after a late penalty in extra time."],
    "Recipe": ["Simmer the tomatoes slowly with garlic until the sauce thickens."],
}

# A hand-made "semantic" space: each axis is a concept, whatever words express it. As with a
# real embedding model, an unknown code like ZXQ-9 means nothing to it.
CONCEPTS = [
    {"lay", "staff", "job", "losses", "redundancies", "workforce"},
    {"carmaker", "vehicles", "automotive", "manufacturer"},
    {"rain", "coast", "forecast"},
    {"penalty", "final", "won"},
    {"tomatoes", "garlic", "sauce"},
    {"officials", "protocol", "states"},
]


def concept_vector(text):
    words = set(text.lower().replace(".", "").split())
    vector = [float(len(words & concept)) for concept in CONCEPTS]
    return (vector if any(vector) else [0.1, 0.1, 1.0, 1.0, 1.0, 0.0]) + [0.0] * 1018


@pytest.fixture
async def corpus(db, monkeypatch):
    async def embed(texts):
        return [concept_vector(t) for t in texts]

    monkeypatch.setattr(embeddings, "embed_texts", embed)
    monkeypatch.setattr("tests.factories.embed_texts", embed)
    await store_articles(CORPUS)


async def top_results(query):
    async with session_scope() as session:
        semantic = await vector_search(session, concept_vector(query), FROM, TO, 1)
        keyword = await bm25_search(session, query, FROM, TO, 1)
    hybrid = await hybrid_search(query, FROM, TO, k=3)
    return [c.text for c in semantic], [c.text for c in keyword], [c.text for c in hybrid]


async def test_exact_term_is_found_only_by_keyword_search(corpus):
    semantic, keyword, hybrid = await top_results("ZXQ-9")
    assert semantic != [ACRONYM]
    assert keyword == [ACRONYM]
    assert ACRONYM in hybrid


async def test_paraphrase_is_found_only_by_vector_search(corpus):
    semantic, keyword, hybrid = await top_results("automotive manufacturer workforce redundancies")
    assert semantic == [JOBS]
    assert keyword == []
    assert hybrid[0] == JOBS


async def test_date_range_is_inclusive_and_enforced(corpus):
    assert await hybrid_search("ZXQ-9", date(2025, 6, 10), date(2025, 6, 10))
    assert await hybrid_search("ZXQ-9", date(2025, 6, 11), date(2025, 6, 30)) == []


def test_fusion_rewards_agreement():
    a, b, c = (make_chunk(i, "text") for i in (1, 2, 3))
    fused = reciprocal_rank_fusion([[a, b], [b, c]])
    assert [x.chunk_id for x in fused] == [2, 1, 3]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_diversify_caps_chunks_per_article():
    chunks = [make_chunk(i, "text", article="same") for i in range(5)]
    chunks.append(make_chunk(9, "text", article="other"))
    assert [c.chunk_id for c in diversify(chunks, k=5)] == [0, 1, 2, 9]
