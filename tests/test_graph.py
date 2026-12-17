"""The whole agent workflow with the fake LLM and an in-memory search."""

import asyncio

import pytest

from app.agents.deps import Deps
from app.agents.graph import NoArticlesError, run_graph
from app.agents.state import BulletDraft, SectionContent
from app.llm.client import LLMClient
from app.llm.errors import LLMUnavailableError
from app.llm.fake import FakeTransport
from tests.factories import FROM, TO, make_chunk

CHUNKS = [
    make_chunk(
        1,
        "The European Commission published new rules for artificial intelligence providers. "
        "Companies must document how their artificial intelligence systems were trained.",
        title="Commission publishes artificial intelligence rules",
    ),
    make_chunk(
        2,
        "Startups warned that artificial intelligence compliance costs could slow hiring. "
        "Several founders asked lawmakers for a longer transition period for startups.",
        title="Startups warn on compliance costs",
    ),
    make_chunk(
        3,
        "Regulators said fines for breaching artificial intelligence rules start next year. "
        "National agencies are hiring specialists to enforce the rules and issue fines.",
        title="Regulators prepare fines",
    ),
]


async def search(query, date_from, date_to, k=20):
    return CHUNKS[:k]


async def ignore(call):
    pass


def fake_chat():
    return LLMClient(FakeTransport(), primary_model="fake", recorder=ignore).chat


async def run(deps, sections=3):
    return await run_graph(
        topic="artificial intelligence rules",
        date_from=FROM,
        date_to=TO,
        num_sections=sections,
        deps=deps,
    )


async def test_every_bullet_in_the_result_is_cited():
    assembled = []

    async def assemble(state):
        assembled.append(state)

    state = await run(Deps(chat=fake_chat(), search=search, assemble=assemble))
    assert [s.index for s in state["checked_sections"]] == [0, 1, 2]
    bullets = [b for s in state["checked_sections"] for b in s.bullets]
    assert bullets
    assert len({b.text for b in bullets}) == len(bullets)  # no claim appears twice
    assert all(set(b.chunk_ids) <= {1, 2, 3} and b.chunk_ids for b in bullets)
    assert state["needs_review"] == [] and state["errors"] == []
    assert len(assembled) == 1


async def test_fabricated_citation_is_removed_and_flagged():
    honest = fake_chat()

    async def chat(messages, *, agent, **kwargs):
        reply = await honest(messages, agent=agent, **kwargs)
        if agent == "writer":
            section = messages[0]["content"].split("Section: ")[1].split("\n")[0]
            fabricated = BulletDraft(text=f"Repealed: {section}.", chunk_ids=[4040])
            return SectionContent(bullets=[reply.bullets[0], fabricated], speaker_notes="")
        return reply

    state = await run(Deps(chat=chat, search=search), sections=2)
    shown = [b.text for s in state["checked_sections"] for b in s.bullets]
    assert shown and not any(text.startswith("Repealed") for text in shown)
    assert len(state["needs_review"]) == 2
    assert all(f.text.startswith("Repealed") for f in state["needs_review"])
    assert "4040" in state["needs_review"][0].reason


async def test_extra_bullets_are_trimmed():
    honest = fake_chat()

    async def chat(messages, *, agent, **kwargs):
        reply = await honest(messages, agent=agent, **kwargs)
        if agent == "writer":
            reply.bullets = [
                BulletDraft(text=f"Rules, version {'abcdefgh'[i]}.", chunk_ids=[1])
                for i in range(8)
            ]
        return reply

    state = await run(Deps(chat=chat, search=search), sections=1)
    assert not state["sections"][0].failed
    assert len(state["sections"][0].bullets) == 5


async def test_one_failing_writer_does_not_sink_the_deck():
    honest = fake_chat()

    async def chat(messages, *, agent, **kwargs):
        if agent == "writer" and "Section: Startups" in messages[0]["content"]:
            raise LLMUnavailableError("both models down")
        return await honest(messages, agent=agent, **kwargs)

    state = await run(Deps(chat=chat, search=search))
    assert [s.failed for s in state["checked_sections"]] == [False, True, False]
    assert "both models down" in state["errors"][0]


async def test_writers_run_in_parallel():
    honest = fake_chat()
    running = peak = 0

    async def chat(messages, *, agent, **kwargs):
        nonlocal running, peak
        if agent == "writer":
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.02)
            running -= 1
        return await honest(messages, agent=agent, **kwargs)

    await run(Deps(chat=chat, search=search))
    assert peak == 3


async def test_empty_date_range_raises_a_helpful_error():
    async def nothing(*args, **kwargs):
        return []

    with pytest.raises(NoArticlesError, match="Run POST /ingest/run"):
        await run(Deps(chat=fake_chat(), search=nothing))
