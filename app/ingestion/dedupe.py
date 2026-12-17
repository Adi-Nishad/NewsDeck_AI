"""Three levels of de-duplication: URL, exact content, near-duplicate."""

import hashlib
import re
from datetime import datetime, timedelta
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Article, Chunk

NEAR_DUPLICATE_SIMILARITY = 0.95
NEAR_DUPLICATE_WINDOW = timedelta(days=7)

_TRACKING_PARAMS = {
    "fbclid", "gclid", "igshid", "mc_cid", "mc_eid", "ref", "ref_src", "cmpid", "ocid",
    "at_medium", "at_campaign", "ftag", "guccounter",
}  # fmt: skip


def canonicalize_url(url: str) -> str:
    """The same story reached through different links should produce the same string."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    default_port = {"http": 80, "https": 443}.get(scheme)
    if parts.port and parts.port != default_port:
        host = f"{host}:{parts.port}"
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_PARAMS
    ]
    return urlunsplit((scheme, host, parts.path.rstrip("/"), urlencode(sorted(query)), ""))


def content_hash(text: str) -> str:
    """SHA-256 of the words alone, so case, spacing and punctuation do not matter."""
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.lower())).encode()).hexdigest()


def mean_vector(vectors: list[list[float]]) -> list[float]:
    return [sum(column) / len(vectors) for column in zip(*vectors, strict=True)]


async def existing_urls(session: AsyncSession, canonical_urls: list[str]) -> set[str]:
    query = select(Article.canonical_url).where(Article.canonical_url.in_(canonical_urls))
    return set(await session.scalars(query))


async def hash_exists(session: AsyncSession, digest: str) -> bool:
    return bool(await session.scalar(select(Article.id).where(Article.content_hash == digest)))


async def has_near_duplicate(
    session: AsyncSession, embedding: list[float], published_at: datetime
) -> bool:
    """Is there a stored article from the same week whose mean chunk embedding is this close?"""
    mean_embedding = func.avg(Chunk.embedding, type_=Chunk.embedding.type)
    distance = mean_embedding.cosine_distance(embedding)
    query = (
        select(Article.id)
        .join(Chunk)
        .where(
            Article.published_at.between(
                published_at - NEAR_DUPLICATE_WINDOW, published_at + NEAR_DUPLICATE_WINDOW
            )
        )
        .group_by(Article.id)
        .having(distance < 1 - NEAR_DUPLICATE_SIMILARITY)
        .limit(1)
    )
    return await session.scalar(query) is not None
