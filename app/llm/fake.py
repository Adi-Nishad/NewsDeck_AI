"""Deterministic offline stand-in for a model: no network, no AWS, no cost.

It is *extractive*. The fake writer copies whole sentences out of the passages it was given, and
the fake checker scores word overlap. That is enough to run the entire pipeline end to end and to
test it, but the prose is only as good as the source sentences.
"""

import json
import re

from app.llm.bedrock import ModelReply
from app.textutils import shorten, split_sentences, tokenize

_PASSAGE = re.compile(r'<passage id="(\d+)"[^>]*>\n(.*?)\n</passage>', re.S)
_ARTICLE = re.compile(r"<article>\n(.*?)\n", re.S)
BULLETS_PER_SECTION = 4


def _field(prompt: str, name: str) -> str:
    match = re.search(rf"^{name}: (.*)$", prompt, re.M)
    return match.group(1).strip() if match else ""


def _plan(prompt: str) -> dict:
    topic = _field(prompt, "Topic")
    count = int(_field(prompt, "Number of sections") or 3)
    titles = list(dict.fromkeys(_ARTICLE.findall(prompt)))
    sections = []
    for i in range(count):
        title = titles[i] if i < len(titles) else f"{topic}: further coverage ({i + 1})"
        sections.append(
            {
                "title": shorten(title, 75),
                "question": f"What does the coverage report about: {title}?",
                "search_query": title,
            }
        )
    return {"title": shorten(f"{topic}: news briefing", 90), "sections": sections}


def _write(prompt: str) -> dict:
    query = set(tokenize(_field(prompt, "Section") + " " + _field(prompt, "Question")))
    candidates: dict[str, tuple[float, int]] = {}
    for rank, (chunk_id, text) in enumerate(_PASSAGE.findall(prompt)):
        for sentence in split_sentences(text.replace("\n", " ")):
            complete = sentence[0].isupper() and sentence[-1] in ".!?"
            if not complete or not 60 <= len(sentence) <= 240:
                continue
            overlap = len(query & set(tokenize(sentence)))
            if overlap:
                # Retrieval order breaks ties, and then some.
                candidates.setdefault(sentence, (overlap - 0.3 * rank, int(chunk_id)))
    best = sorted(candidates.items(), key=lambda item: -item[1][0])[:BULLETS_PER_SECTION]
    gap = None if len(best) >= 3 else "Few passages in the date range address this question."
    return {
        "bullets": [{"text": text, "chunk_ids": [chunk]} for text, (_, chunk) in best],
        "speaker_notes": f"This section draws on {len({c for _, (_, c) in best})} passage(s).",
        "gap": gap,
    }


def _check(prompt: str) -> dict:
    claim = set(tokenize(_field(prompt, "Claim")))
    source = set(tokenize(" ".join(text for _, text in _PASSAGE.findall(prompt))))
    share = len(claim & source) / len(claim) if claim else 0.0
    if share >= 0.85:
        verdict = "supported"
    elif share >= 0.6:
        verdict = "partially_supported"
    else:
        verdict = "unsupported"
    return {"verdict": verdict, "reason": f"{share:.0%} of the claim's terms are in the source."}


class FakeTransport:
    _agents = {"planner": _plan, "writer": _write, "citation_checker": _check}

    async def complete(
        self, *, model_id: str, agent: str, system: str, messages: list[dict], max_tokens: int
    ) -> ModelReply:
        prompt = messages[0]["content"]
        text = json.dumps(self._agents[agent](prompt))
        return ModelReply(text, len(prompt.split()), len(text.split()))
