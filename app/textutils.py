"""Small text helpers shared by ingestion, retrieval and the agents."""

import re

STOPWORDS = frozenset(
    """a about after all also an and any are as at be been but by can could did do does for from
    had has have he her his how i if in into is it its just may more most new no not of on one or
    our out over said say says she so some such than that the their them then there these they
    this to up was we were what when where which who why will with would you your""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-'’&][a-z0-9]+)*")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])")


def tokenize(text: str) -> list[str]:
    """Lowercase content words. Keeps internal punctuation, so "gpt-4.1" stays one token."""
    tokens = (re.sub(r"['’]s$", "", t) for t in _TOKEN.findall(text.lower()))
    return [t for t in tokens if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def estimate_tokens(text: str) -> int:
    """About 1.3 tokens per English word; close enough for sizing chunks."""
    return round(len(text.split()) * 1.3)


def shorten(text: str, limit: int) -> str:
    """Trim to `limit` characters on a word boundary."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-–") + "…"
