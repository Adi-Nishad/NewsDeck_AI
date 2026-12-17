"""Read RSS/Atom feeds."""

import logging
from calendar import timegm
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import feedparser
import httpx
import yaml
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class Feed(BaseModel):
    name: str
    url: str
    enabled: bool = True


@dataclass
class FeedItem:
    """A story announced by a source, before its page has been downloaded."""

    source_name: str
    source_type: str
    source_url: str
    url: str
    title: str
    published_at: datetime
    author: str | None = None
    summary_html: str = ""


def load_feeds(path: Path) -> list[Feed]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [feed for feed in map(Feed.model_validate, data["feeds"]) if feed.enabled]


def parse_feed(feed: Feed, body: bytes, limit: int) -> list[FeedItem]:
    now = datetime.now(UTC)
    items = []
    for entry in feedparser.parse(body).entries[:limit]:
        if not entry.get("link") or not entry.get("title"):
            continue
        stamp = entry.get("published_parsed") or entry.get("updated_parsed")
        published = datetime.fromtimestamp(timegm(stamp), UTC) if stamp else now
        # Some feeds carry the full article body, which beats the summary as a fallback.
        full = entry.get("content") or [{}]
        items.append(
            FeedItem(
                source_name=feed.name,
                source_type="rss",
                source_url=feed.url,
                url=entry.link,
                title=entry.title.strip(),
                published_at=min(published, now),
                author=entry.get("author"),
                summary_html=full[0].get("value") or entry.get("summary", ""),
            )
        )
    return items


async def fetch_feed(client: httpx.AsyncClient, feed: Feed, limit: int) -> list[FeedItem]:
    response = await client.get(feed.url)
    response.raise_for_status()
    return parse_feed(feed, response.content, limit)
