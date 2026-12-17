"""The ingestion run: fetch, extract, clean, de-duplicate, chunk, embed, store."""

import asyncio
import logging
from dataclasses import dataclass

import httpx
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError

from app.config import Settings, get_settings
from app.db.models import Article, Chunk, Source
from app.db.session import session_scope
from app.ingestion import dedupe
from app.ingestion.chunker import chunk_text
from app.ingestion.extract import RobotsCache, fetch_article_text
from app.ingestion.newsapi import fetch_newsapi
from app.ingestion.rss import FeedItem, fetch_feed, load_feeds
from app.llm.embeddings import embed_texts
from app.textutils import estimate_tokens

logger = logging.getLogger(__name__)


class IngestReport(BaseModel):
    fetched: int = 0
    new: int = 0
    duplicates_url: int = 0
    duplicates_content: int = 0
    duplicates_near: int = 0
    too_short: int = 0
    failed: int = 0
    failed_feeds: list[str] = []


@dataclass
class PreparedArticle:
    item: FeedItem
    canonical_url: str
    content: str
    digest: str
    chunks: list[str]
    embeddings: list[list[float]]


async def run_ingestion(
    topic: str | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> IngestReport:
    """Ingest every enabled feed, plus NewsAPI when a key and a topic are available."""
    settings = get_settings()
    report = IngestReport()
    semaphore = asyncio.Semaphore(settings.ingest_concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": settings.ingest_user_agent},
        timeout=settings.ingest_timeout_seconds,
        follow_redirects=True,
        transport=transport,
    ) as client:
        items = await _collect(client, settings, semaphore, topic, report)
        report.fetched = len(items)
        fresh = await _drop_known_urls(items, report)
        robots = RobotsCache(client, settings.ingest_user_agent)

        async def prepare(canonical_url: str, item: FeedItem) -> PreparedArticle | None:
            async with semaphore:
                return await _prepare(client, robots, settings, canonical_url, item, report)

        prepared = await asyncio.gather(
            *(prepare(url, item) for url, item in fresh.items()), return_exceptions=True
        )

    # Stored one at a time, so copies within the same run are compared with each other too.
    for (url, _), result in zip(fresh.items(), prepared, strict=True):
        if isinstance(result, BaseException):
            logger.error("Could not process %s", url, exc_info=result)
            report.failed += 1
        elif result is not None:
            await _store(result, report)
    logger.info("Ingestion finished: %s", report.model_dump())
    return report


async def _collect(
    client: httpx.AsyncClient,
    settings: Settings,
    semaphore: asyncio.Semaphore,
    topic: str | None,
    report: IngestReport,
) -> list[FeedItem]:
    async def bounded(request) -> list[FeedItem]:
        async with semaphore:
            return await request

    limit = settings.ingest_max_per_feed
    requests = {
        feed.name: fetch_feed(client, feed, limit) for feed in load_feeds(settings.feeds_path)
    }
    if settings.newsapi_key and topic:
        requests["NewsAPI"] = fetch_newsapi(
            client, api_key=settings.newsapi_key, topic=topic, limit=limit
        )
    results = await asyncio.gather(*map(bounded, requests.values()), return_exceptions=True)
    items = []
    for name, result in zip(requests, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning("Feed %s failed: %r", name, result)
            report.failed_feeds.append(name)
        else:
            items.extend(result)
    return items


async def _drop_known_urls(items: list[FeedItem], report: IngestReport) -> dict[str, FeedItem]:
    unique: dict[str, FeedItem] = {}
    for item in items:
        unique.setdefault(dedupe.canonicalize_url(item.url), item)
    async with session_scope() as session:
        known = await dedupe.existing_urls(session, list(unique))
    fresh = {url: item for url, item in unique.items() if url not in known}
    report.duplicates_url = len(items) - len(fresh)
    return fresh


async def _prepare(
    client: httpx.AsyncClient,
    robots: RobotsCache,
    settings: Settings,
    canonical_url: str,
    item: FeedItem,
    report: IngestReport,
) -> PreparedArticle | None:
    content = await fetch_article_text(client, robots, item.url, item.summary_html)
    if len(content.split()) < settings.ingest_min_words:
        report.too_short += 1
        return None
    digest = dedupe.content_hash(content)
    async with session_scope() as session:
        if await dedupe.hash_exists(session, digest):  # before paying for embeddings
            report.duplicates_content += 1
            return None
    chunks = chunk_text(content)
    embeddings = await embed_texts(chunks)
    return PreparedArticle(item, canonical_url, content, digest, chunks, embeddings)


async def _store(article: PreparedArticle, report: IngestReport) -> None:
    item = article.item
    try:
        async with session_scope() as session:
            if await dedupe.hash_exists(session, article.digest):
                report.duplicates_content += 1
                return
            mean = dedupe.mean_vector(article.embeddings)
            if await dedupe.has_near_duplicate(session, mean, item.published_at):
                report.duplicates_near += 1
                return
            await session.execute(
                insert(Source)
                .values(
                    name=item.source_name,
                    type=item.source_type,
                    url=item.source_url,
                    enabled=True,
                )
                .on_conflict_do_nothing()
            )
            source_id = await session.scalar(select(Source.id).where(Source.url == item.source_url))
            session.add(
                Article(
                    source_id=source_id,
                    url=item.url,
                    canonical_url=article.canonical_url,
                    title=item.title,
                    author=item.author,
                    published_at=item.published_at,
                    content=article.content,
                    content_hash=article.digest,
                    language="en",
                    word_count=len(article.content.split()),
                    chunks=[
                        Chunk(
                            chunk_index=index,
                            text=text,
                            token_count=estimate_tokens(text),
                            embedding=embedding,
                        )
                        for index, (text, embedding) in enumerate(
                            zip(article.chunks, article.embeddings, strict=True)
                        )
                    ],
                )
            )
    except IntegrityError:  # another run stored the same story first
        report.duplicates_url += 1
        return
    except Exception:
        logger.exception("Could not store %s", article.canonical_url)
        report.failed += 1
        return
    report.new += 1
