"""Builders for test data."""

import uuid
from datetime import UTC, date, datetime

from app.agents.state import ChunkRef
from app.db.models import Article, Chunk, Source
from app.db.session import session_scope
from app.ingestion.dedupe import content_hash
from app.llm.embeddings import embed_texts

DAY = date(2025, 6, 10)
FROM, TO = date(2025, 6, 1), date(2025, 6, 30)


def make_chunk(chunk_id: int, text: str, article: str | None = None, **kwargs) -> ChunkRef:
    article = article or f"article-{chunk_id}"
    fields = {
        "chunk_id": chunk_id,
        "article_id": article,
        "title": f"Title of {article}",
        "source": "Test Wire",
        "url": f"https://news.test/{article}",
        "published_at": datetime(2025, 6, 10, tzinfo=UTC),
        "chunk_index": 0,
        "text": text,
    }
    return ChunkRef(**{**fields, **kwargs})


async def store_articles(articles: dict[str, list[str]], day: date = DAY) -> None:
    """Insert {title: [chunk text, ...]} as articles published on `day`."""
    async with session_scope() as session:
        source = Source(name="Test Wire", type="rss", url=f"https://news.test/{uuid.uuid4()}")
        session.add(source)
        await session.flush()
        for title, texts in articles.items():
            content = "\n\n".join(texts)
            vectors = await embed_texts(texts)
            url = f"https://news.test/{uuid.uuid4()}"
            session.add(
                Article(
                    source_id=source.id,
                    url=url,
                    canonical_url=url,
                    title=title,
                    published_at=datetime(day.year, day.month, day.day, 12, tzinfo=UTC),
                    content=content,
                    content_hash=content_hash(content),
                    word_count=len(content.split()),
                    chunks=[
                        Chunk(chunk_index=i, text=t, token_count=len(t.split()), embedding=v)
                        for i, (t, v) in enumerate(zip(texts, vectors, strict=True))
                    ],
                )
            )
