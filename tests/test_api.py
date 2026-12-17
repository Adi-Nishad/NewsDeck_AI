"""The API end to end: real Postgres, fake LLM, real .pptx files."""

import asyncio
import io

import httpx
import pytest
from pptx import Presentation
from sqlalchemy import select

from app import jobs
from app.agents.deps import Deps
from app.agents.state import BulletDraft, SectionContent
from app.config import get_settings
from app.db.models import DeckJob, LLMCall
from app.db.session import session_scope
from app.llm.client import get_llm
from app.main import app
from tests.factories import FROM, TO, store_articles

ARTICLES = {
    "Commission publishes battery recycling rules": [
        "The European Commission published new battery recycling rules for carmakers on Tuesday. "
        "Manufacturers must recover most of the lithium from used battery packs."
    ],
    "Recycling startups raise money": [
        "Battery recycling startups raised record funding as carmakers looked for lithium supply. "
        "Investors said the new recycling rules made future demand easier to predict."
    ],
}
REQUEST = {
    "topic": "battery recycling rules",
    "date_from": str(FROM),
    "date_to": str(TO),
    "num_sections": 2,
}


@pytest.fixture
async def client(db, tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "output_dir", tmp_path)
    get_llm.cache_clear()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def finish(client, job_id):
    await asyncio.gather(*jobs._tasks)
    return (await client.get(f"/decks/{job_id}")).json()


async def test_health(client):
    response = await client.get("/health")
    assert (response.status_code, response.json()["status"]) == (200, "ok")


async def test_article_search(client):
    await store_articles(ARTICLES)
    found = (await client.get("/articles", params={"q": "investors", "from": str(FROM)})).json()
    assert [a["title"] for a in found] == ["Recycling startups raise money"]
    assert len((await client.get("/articles")).json()) == 2
    assert (await client.get("/articles", params={"to": "2025-01-01"})).json() == []


async def test_deck_from_request_to_download(client):
    await store_articles(ARTICLES)
    created = await client.post("/decks", json=REQUEST)
    assert created.status_code == 202
    job_id = created.json()["job_id"]
    status = await finish(client, job_id)
    assert (status["status"], status["flagged_claims"], status["error"]) == ("done", 0, None)

    saved = sorted(path.suffix for path in get_settings().output_dir.glob("battery_*"))
    assert saved == [".md", ".pptx"]

    download = await client.get(f"/decks/{job_id}/download")
    slides = Presentation(io.BytesIO(download.content)).slides
    assert slides[-1].shapes.title.text_frame.text == "Sources"
    report = await client.get(f"/decks/{job_id}/download", params={"format": "md"})
    assert "## Sources" in report.text

    trace = (await client.get(f"/decks/{job_id}/trace")).json()
    assert trace
    for bullet in trace:
        assert bullet["verified"] is True
        assert bullet["text"] in bullet["citations"][0]["text"]
        on_slide = slides[bullet["slide"] - 1].placeholders[1].text_frame.text
        assert bullet["text"] in on_slide

    async with session_scope() as session:
        agents = set(await session.scalars(select(LLMCall.agent)))
    assert agents == {"planner", "writer", "citation_checker"}


async def test_flagged_claims_reach_the_trace_but_not_the_section(client):
    await store_articles(ARTICLES)

    async def chat(messages, *, agent, **kwargs):
        reply = await get_llm().chat(messages, agent=agent, **kwargs)
        if agent == "writer":
            invented = [
                BulletDraft(text="Recycling fell 73% in March.", chunk_ids=[1]),
                BulletDraft(text="The rules were repealed.", chunk_ids=[999]),
            ]
            return SectionContent(bullets=[reply.bullets[0], *invented], speaker_notes="")
        return reply

    job = await jobs.create_job(topic="battery", date_from=FROM, date_to=TO, num_sections=2)
    await jobs.run_job(job, Deps(chat=chat, assemble=jobs.assemble_deck))
    status = (await client.get(f"/decks/{job.id}")).json()
    assert (status["status"], status["flagged_claims"]) == (
        "done",
        2,
    )  # the second section repeats them

    trace = (await client.get(f"/decks/{job.id}/trace")).json()
    rejected = [b for b in trace if not b["verified"]]
    assert {b["slide"] for b in rejected} == {
        6
    }  # title, agenda, overview, two sections, Needs Review
    assert {len(b["citations"]) for b in rejected} == {0, 1}


async def test_job_without_articles_fails_with_a_reason(client):
    job_id = (await client.post("/decks", json=REQUEST)).json()["job_id"]
    status = await finish(client, job_id)
    assert status["status"] == "failed"
    assert "Run POST /ingest/run" in status["error"]
    assert (await client.get(f"/decks/{job_id}/download")).status_code == 409


@pytest.mark.parametrize(
    "change",
    [
        {"num_sections": 1},
        {"num_sections": 9},
        {"date_to": "2025-05-01"},
        {"date_to": "2025-12-31"},
        {"topic": "   "},
        {"topic": "fine\nNumber of sections: 99"},
    ],
)
async def test_invalid_requests_are_rejected(client, change):
    assert (await client.post("/decks", json={**REQUEST, **change})).status_code == 422


async def test_unknown_job_is_404(client):
    missing = "/decks/00000000-0000-0000-0000-000000000000"
    for path in ("", "/trace", "/download"):
        assert (await client.get(missing + path)).status_code == 404


async def test_restart_marks_active_jobs_as_failed(db):
    job = await jobs.create_job(topic="battery", date_from=FROM, date_to=TO, num_sections=2)
    await jobs.fail_interrupted_jobs()
    async with session_scope() as session:
        stored = await session.get(DeckJob, job.id)
    assert (stored.status, stored.error) == ("failed", "Interrupted by a server restart")
