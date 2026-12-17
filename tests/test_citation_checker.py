import pytest

from app.agents.citation_checker import check_bullet, proper_nouns_in, screen_notes
from app.agents.deps import Deps
from app.agents.state import BulletDraft, CheckResult, Verdict
from app.llm.errors import LLMUnavailableError
from tests.factories import make_chunk

SOURCE = make_chunk(
    1, "Acme Corp said on 3 June that revenue rose 12% to $1,200 million. Shares in Paris gained."
)


def checker(verdict=Verdict.SUPPORTED, error=None):
    """Deps whose model always gives the same verdict, plus a record of the calls made."""
    calls = []

    async def chat(messages, **_):
        calls.append(messages[0]["content"])
        if error:
            raise error
        return CheckResult(verdict=verdict, reason="model says so")

    return Deps(chat=chat), calls


async def check(text, chunk_ids, deps):
    return await check_bullet(BulletDraft(text=text, chunk_ids=chunk_ids), {1: SOURCE}, None, deps)


@pytest.mark.parametrize(
    ("text", "chunk_ids", "reason"),
    [
        ("Revenue rose 12%.", [], "no citation"),
        ("Revenue rose 12%.", [999], "never retrieved: 999"),
        ("Revenue rose 12%.", [1, 999], "never retrieved: 999"),
        ("Revenue rose 15%.", [1], "Figure not found in the cited source: 15"),
    ],
)
async def test_deterministic_failures_need_no_model_call(text, chunk_ids, reason):
    deps, calls = checker()
    result = await check(text, chunk_ids, deps)
    assert result.verdict is Verdict.UNSUPPORTED
    assert reason in result.reason
    assert calls == []


async def test_supported_claim_passes_and_number_formatting_is_ignored():
    deps, calls = checker()
    result = await check("Acme revenue reached $1200 million.", [1], deps)
    assert result.verdict is Verdict.SUPPORTED
    assert "<passage id=" in calls[0]


async def test_unknown_name_caps_the_verdict():
    deps, _ = checker()
    result = await check("Shares in Berlin gained.", [1], deps)
    assert result.verdict is Verdict.PARTIAL
    assert "berlin" in result.reason


async def test_model_verdict_is_respected():
    deps, _ = checker(Verdict.UNSUPPORTED)
    assert (await check("Shares in Paris fell.", [1], deps)).verdict is Verdict.UNSUPPORTED


async def test_claim_is_rejected_when_the_checker_is_down():
    deps, _ = checker(error=LLMUnavailableError("down"))
    result = await check("Shares in Paris gained.", [1], deps)
    assert result.verdict is Verdict.UNSUPPORTED
    assert "unavailable" in result.reason


def test_proper_nouns_skip_sentence_openers():
    assert proper_nouns_in("Shares in Paris rose. Meanwhile the EU's ruling hit Acme.") == {
        "paris",
        "eu",
        "acme",
    }


def test_notes_lose_sentences_with_unsourced_figures():
    notes = "Revenue rose 12%. Analysts expect 40% next year."
    assert screen_notes(notes, [SOURCE]) == "Revenue rose 12%."
