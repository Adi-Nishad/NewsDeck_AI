"""Optional NewsAPI.org source, searched by topic. Used only when NEWSAPI_KEY is set."""

from datetime import datetime

import httpx

from app.ingestion.rss import FeedItem

ENDPOINT = "https://newsapi.org/v2/everything"


def parse_response(payload: dict) -> list[FeedItem]:
    return [
        FeedItem(
            source_name=(article.get("source") or {}).get("name") or "NewsAPI",
            source_type="newsapi",
            source_url=f"newsapi:{(article.get('source') or {}).get('name') or 'unknown'}",
            url=article["url"],
            title=article["title"].strip(),
            published_at=datetime.fromisoformat(article["publishedAt"]),
            author=article.get("author"),
            summary_html=article.get("description") or "",
        )
        for article in payload.get("articles", [])
        if article.get("url") and article.get("title") and article.get("publishedAt")
    ]


async def fetch_newsapi(
    client: httpx.AsyncClient, *, api_key: str, topic: str, limit: int
) -> list[FeedItem]:
    response = await client.get(
        ENDPOINT,
        params={"q": topic, "language": "en", "sortBy": "publishedAt", "pageSize": limit},
        headers={"X-Api-Key": api_key},
    )
    response.raise_for_status()
    return parse_response(response.json())
