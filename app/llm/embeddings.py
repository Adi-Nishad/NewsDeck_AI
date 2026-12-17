"""Text embeddings: Titan on Bedrock, a local BGE model, or an offline hash for tests."""

import asyncio
import hashlib
import math
from functools import lru_cache

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from app.config import get_settings
from app.db.models import EMBED_DIM
from app.llm.bedrock import titan_embed
from app.llm.errors import TransientLLMError
from app.textutils import tokenize

LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_CONCURRENCY = 8


def hash_embed(text: str) -> list[float]:
    """Hashed bag of words. Captures shared vocabulary only, not meaning."""
    vector = [0.0] * EMBED_DIM
    for token in tokenize(text):
        digest = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big")
        vector[digest % EMBED_DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        vector[0] = norm = 1.0
    return [x / norm for x in vector]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(multiplier=1, max=20),
    retry=retry_if_exception_type(TransientLLMError),
    reraise=True,
)
async def _titan(text: str) -> list[float]:
    model_id = get_settings().bedrock_embed_model_id
    return await titan_embed(text, model_id=model_id, dimensions=EMBED_DIM)


@lru_cache
def _local_model():
    from sentence_transformers import SentenceTransformer  # optional dependency

    return SentenceTransformer(LOCAL_MODEL)


def _embed_local(texts: list[str]) -> list[list[float]]:
    vectors = _local_model().encode(texts, normalize_embeddings=True).tolist()
    # BGE-small has 384 dimensions. Zero-padding to the column width keeps cosines unchanged.
    return [v + [0.0] * (EMBED_DIM - len(v)) for v in vectors]


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch, preserving order. Vectors from different providers must not be mixed."""
    if not texts:
        return []
    provider = get_settings().effective_embed_provider
    if provider == "fake":
        return [hash_embed(t) for t in texts]
    if provider == "local":
        return await asyncio.to_thread(_embed_local, texts)

    # Titan V2 takes one text per request, so a batch is a bounded fan-out.
    semaphore = asyncio.Semaphore(EMBED_CONCURRENCY)

    async def one(text: str) -> list[float]:
        async with semaphore:
            return await _titan(text)

    return await asyncio.gather(*(one(t) for t in texts))


async def embed_query(text: str) -> list[float]:
    return (await embed_texts([text]))[0]
