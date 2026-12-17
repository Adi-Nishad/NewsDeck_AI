"""Download article pages politely and reduce them to clean text."""

import asyncio
import html
import logging
import re
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura

logger = logging.getLogger(__name__)

_BOILERPLATE = re.compile(
    r"^(subscribe|sign up|sign in|log in|read more|read next|related:|advertisement|share this|"
    r"follow us|click here|all rights reserved|©|copyright ©|"
    r"(we|this (web)?site) uses? cookies|accept (all )?cookies|by (signing|subscribing))",
    re.I,
)
_TAG = re.compile(r"<[^>]+>")
_BLOCK_END = re.compile(r"</(p|div|li|h\d|blockquote)>|<br\s*/?>", re.I)


class RobotsCache:
    """Answers "may we fetch this URL?", reading each host's robots.txt once."""

    def __init__(self, client: httpx.AsyncClient, user_agent: str) -> None:
        self._client = client
        self._user_agent = user_agent
        self._rules: dict[str, asyncio.Task[RobotFileParser]] = {}

    async def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._rules:
            self._rules[origin] = asyncio.create_task(self._load(origin))
        return (await self._rules[origin]).can_fetch(self._user_agent, url)

    async def _load(self, origin: str) -> RobotFileParser:
        rules = RobotFileParser()
        try:
            response = await self._client.get(f"{origin}/robots.txt")
        except httpx.HTTPError:
            rules.disallow_all = True
            return rules
        # RFC 9309: a missing file allows everything, a server error allows nothing.
        if response.status_code >= 500 or response.status_code in (401, 403):
            rules.disallow_all = True
        elif response.status_code >= 400:
            rules.allow_all = True
        else:
            rules.parse(response.text.splitlines())
        return rules


def clean_text(text: str) -> str:
    """Normalise whitespace and drop boilerplate lines. Paragraphs end up separated by \\n\\n."""
    paragraphs = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" -•|")
        is_boilerplate = len(line) < 200 and _BOILERPLATE.match(line)
        if line and not is_boilerplate:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def html_to_text(fragment: str) -> str:
    return clean_text(html.unescape(_TAG.sub(" ", _BLOCK_END.sub("\n", fragment))))


def extract_article(page: str) -> str:
    text = trafilatura.extract(page, include_comments=False, include_tables=False)
    return clean_text(text or "")


async def fetch_article_text(
    client: httpx.AsyncClient, robots: RobotsCache, url: str, fallback_html: str
) -> str:
    """Main text of a page, or the feed's own text when the page is unavailable or yields less."""
    fallback = html_to_text(fallback_html)
    if not await robots.allowed(url):
        logger.info("robots.txt disallows %s; using the feed text", url)
        return fallback
    try:
        response = await client.get(url)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.info("Could not fetch %s (%s); using the feed text", url, exc)
        return fallback
    text = await asyncio.to_thread(extract_article, response.text)
    return max(text, fallback, key=len)
