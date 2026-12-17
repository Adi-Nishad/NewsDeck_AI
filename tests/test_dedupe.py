import pytest

from app.ingestion.chunker import chunk_text
from app.ingestion.dedupe import canonicalize_url, content_hash
from app.ingestion.extract import clean_text, html_to_text
from app.textutils import estimate_tokens


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://WWW.Example.com/Story/", "https://www.example.com/Story"),
        ("https://example.com/a?utm_source=x&utm_medium=y", "https://example.com/a"),
        ("https://example.com/a?id=7&fbclid=abc", "https://example.com/a?id=7"),
        ("https://example.com/a?b=2&a=1", "https://example.com/a?a=1&b=2"),
        ("https://example.com:443/a#comments", "https://example.com/a"),
        ("https://example.com:8443/a", "https://example.com:8443/a"),
    ],
)
def test_canonicalize_url(url, expected):
    assert canonicalize_url(url) == expected


def test_content_hash_ignores_formatting():
    assert content_hash("Hello,  World!\n") == content_hash("hello world")
    assert content_hash("hello world") != content_hash("hello there")


def test_clean_text_drops_boilerplate_and_keeps_paragraphs():
    raw = "First   paragraph.\nSubscribe to our newsletter\n\nSecond paragraph.\nRead more"
    assert clean_text(raw) == "First paragraph.\n\nSecond paragraph."


def test_html_to_text():
    assert html_to_text("<p>One &amp; two</p><p>Three</p>") == "One & two\n\nThree"


def test_chunks_respect_the_limit_and_overlap():
    paragraphs = [f"Paragraph {i} has {'word ' * 60}here. Closing line {i}." for i in range(8)]
    chunks = chunk_text("\n\n".join(paragraphs), max_tokens=200)
    assert len(chunks) > 1
    assert all(estimate_tokens(c) <= 200 * 1.2 for c in chunks)
    assert chunks[1].startswith("Closing line 1.")


def test_oversized_paragraph_is_split():
    paragraph = " ".join(f"Sentence number {i} says something short." for i in range(100))
    assert len(chunk_text(paragraph, max_tokens=100)) > 5
