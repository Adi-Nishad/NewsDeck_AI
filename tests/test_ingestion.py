"""The whole ingestion run against a mocked web: no network."""

from datetime import UTC, datetime
from email.utils import format_datetime

import httpx
import pytest
from sqlalchemy import func, select

from app.config import get_settings
from app.db.models import Article, Chunk
from app.db.session import session_scope
from app.ingestion.newsapi import parse_response
from app.ingestion.pipeline import run_ingestion

STORY = [
    f"Regulators published detail{i} guidance{i} covering provider{i} duties in region{i}, and "
    f"officials{i} said enforcement{i} would follow within month{i}."
    for i in range(15)
]


def body(*extra):
    """About 250 words. One extra word leaves the embedding nearly identical."""
    return [*STORY, *extra]


OTHER = [
    f"Chipmaker quarterly revenue item{i} grew because datacentre{i} orders." for i in range(30)
]

PAGES = {
    "/original": body(),
    "/same-text": body(),
    "/syndicated": body("Additional reporting by Reuters."),
    "/different": OTHER,
    "/stub": ["Too short to keep."],
    "/private": OTHER,
}


def feed_xml():
    stamp = format_datetime(datetime.now(UTC))
    links = ["/original", "/original?utm_source=rss", *list(PAGES)[1:], "/broken"]
    items = "".join(
        f"<item><title>Story {i}</title><link>https://news.test{link}</link>"
        f"<pubDate>{stamp}</pubDate><description>Short summary</description></item>"
        for i, link in enumerate(links)
    )
    return f"<rss version='2.0'><channel><title>T</title>{items}</channel></rss>"


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.host == "down.test":
        return httpx.Response(500)
    if request.url.path == "/feed":
        return httpx.Response(200, text=feed_xml())
    if request.url.path == "/robots.txt":
        return httpx.Response(200, text="User-agent: *\nDisallow: /private")
    if request.url.path in PAGES:
        paragraphs = "".join(f"<p>{p}</p>" for p in PAGES[request.url.path])
        return httpx.Response(
            200, text=f"<html><body><article>{paragraphs}</article></body></html>"
        )
    return httpx.Response(404)


@pytest.fixture
def feeds(tmp_path, monkeypatch):
    path = tmp_path / "feeds.yaml"
    path.write_text(
        "feeds:\n"
        "  - {name: Test Wire, url: 'https://news.test/feed'}\n"
        "  - {name: Down, url: 'https://down.test/feed'}\n"
        "  - {name: Paused, url: 'https://off.test/feed', enabled: false}\n"
    )
    monkeypatch.setattr(get_settings(), "feeds_path", path)


async def test_ingestion_dedupes_on_three_levels(db, feeds):
    transport = httpx.MockTransport(handler)
    report = await run_ingestion(transport=transport)
    assert report.model_dump() == {
        "fetched": 8,
        "new": 2,  # /original and /different
        "duplicates_url": 1,  # the utm_source link
        "duplicates_content": 1,  # /same-text
        "duplicates_near": 1,  # /syndicated
        "too_short": 3,  # /stub, /broken (404) and /private (robots.txt) have only a summary
        "failed": 0,
        "failed_feeds": ["Down"],
    }
    async with session_scope() as session:
        assert await session.scalar(select(func.count()).select_from(Article)) == 2
        assert await session.scalar(select(func.count()).select_from(Chunk)) >= 2

    # Only the two stored URLs are known; everything else is judged afresh, and rejected again.
    second = await run_ingestion(transport=transport)
    assert (second.new, second.duplicates_url) == (0, 3)


def test_newsapi_response_is_parsed():
    articles = [
        {
            "source": {"name": "Example"},
            "url": "https://example.com/a",
            "title": " Headline ",
            "publishedAt": "2025-01-02T03:04:05Z",
            "description": None,
        },
        {"url": None, "title": "No link", "publishedAt": "2025-01-02T03:04:05Z"},
    ]
    (item,) = parse_response({"articles": articles})
    assert item.title == "Headline"
    assert item.published_at == datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)
