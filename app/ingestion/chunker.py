"""Split an article into passages small enough to cite."""

from app.textutils import estimate_tokens, split_sentences

MAX_TOKENS = 300


def _units(text: str, max_tokens: int) -> list[str]:
    """Paragraphs, with any oversized paragraph broken into sentences."""
    units = []
    for paragraph in filter(None, (p.strip() for p in text.split("\n\n"))):
        if estimate_tokens(paragraph) <= max_tokens:
            units.append(paragraph)
        else:
            units.extend(split_sentences(paragraph))
    return units


def chunk_text(text: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Merge paragraphs up to about `max_tokens`.

    Each chunk after the first starts with the last sentence of the one before it, so a statement
    that leans on the previous paragraph keeps some context.
    """
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for unit in _units(text, max_tokens):
        tokens = estimate_tokens(unit)
        if current and size + tokens > max_tokens:
            chunks.append("\n".join(current))
            overlap = split_sentences(current[-1])[-1]
            # Skip the overlap when it is long enough to crowd out new text.
            current = [overlap] if estimate_tokens(overlap) <= max_tokens // 5 else []
            size = sum(map(estimate_tokens, current))
        current.append(unit)
        size += tokens
    if current:
        chunks.append("\n".join(current))
    return chunks
