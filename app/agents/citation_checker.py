"""Citation checker: nothing reaches a slide unless its cited passages back it up.

Cheap deterministic checks run first. They catch invented sources and invented figures with
certainty and without a model call. Whatever survives is judged by the LLM.
"""

import asyncio
import logging
import re

from app.agents.deps import Deps
from app.agents.prompts import UNTRUSTED, format_passages
from app.agents.state import (
    BulletDraft,
    CheckedBullet,
    CheckedSection,
    CheckResult,
    ChunkRef,
    DeckState,
    FlaggedClaim,
    SectionDraft,
    Verdict,
)
from app.llm.errors import LLMError
from app.textutils import split_sentences

logger = logging.getLogger(__name__)

SYSTEM = f"""You are a strict fact checker. Decide whether a claim is fully supported by the
passages it cites.

- supported: the passages state everything in the claim.
- partially_supported: the core is stated, but a detail is missing, stronger or vaguer than
  the source.
- unsupported: the passages do not state it, or contradict it.

Judge only against the passages, not against your own knowledge. When in doubt, choose the
stricter verdict.

{UNTRUSTED}"""

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W_]+(?:[.&'’\-][^\W_]+)*")


def numbers_in(text: str) -> set[str]:
    return {match.replace(",", "") for match in _NUMBER.findall(text)}


def _bare(word: str) -> str:
    return re.sub(r"['’]s$", "", word.lower())


def proper_nouns_in(text: str) -> set[str]:
    """Capitalised words, except an ordinary word that merely opens a sentence."""
    found = set()
    for sentence in split_sentences(text):
        for position, word in enumerate(_WORD.findall(sentence)):
            is_acronym = len(word) > 1 and word.isupper()
            if word[0].isupper() and (position > 0 or is_acronym):
                found.add(_bare(word))
    return found


def missing_terms(text: str, chunks: list[ChunkRef]) -> tuple[set[str], set[str]]:
    """Numbers and names in `text` that appear nowhere in the passages or their headlines."""
    source = " ".join(f"{chunk.title} {chunk.text}" for chunk in chunks)
    words = {_bare(word) for word in _WORD.findall(source)}
    return numbers_in(text) - numbers_in(source), proper_nouns_in(text) - words


async def check_bullet(
    bullet: BulletDraft, retrieved: dict[int, ChunkRef], job_id: str | None, deps: Deps
) -> CheckedBullet:
    def result(verdict: Verdict, reason: str) -> CheckedBullet:
        return CheckedBullet(
            text=bullet.text, chunk_ids=bullet.chunk_ids, verdict=verdict, reason=reason
        )

    if not bullet.chunk_ids:
        return result(Verdict.UNSUPPORTED, "The claim has no citation.")
    unknown = [i for i in bullet.chunk_ids if i not in retrieved]
    if unknown:
        listed = ", ".join(map(str, unknown))
        return result(Verdict.UNSUPPORTED, f"Cites a passage that was never retrieved: {listed}.")

    chunks = [retrieved[i] for i in dict.fromkeys(bullet.chunk_ids)]
    numbers, names = missing_terms(bullet.text, chunks)
    if numbers:
        listed = ", ".join(sorted(numbers))
        return result(Verdict.UNSUPPORTED, f"Figure not found in the cited source: {listed}.")

    prompt = f"Claim: {' '.join(bullet.text.split())}\n\n{format_passages(chunks)}"
    try:
        check: CheckResult = await deps.chat(
            [{"role": "user", "content": prompt}],
            agent="citation_checker",
            job_id=job_id,
            system=SYSTEM,
            response_model=CheckResult,
        )
    except LLMError as exc:
        logger.warning("Checker unavailable: %s", exc)
        return result(Verdict.UNSUPPORTED, "Could not be verified: the checker was unavailable.")
    # A name may be a fair rewording ("EU" for "European Union"), so it only caps the verdict.
    if names and check.verdict is Verdict.SUPPORTED:
        listed = ", ".join(sorted(names))
        return result(Verdict.PARTIAL, f"Name not found verbatim in the cited source: {listed}.")
    return result(check.verdict, check.reason)


def screen_notes(notes: str, chunks: list[ChunkRef]) -> str:
    """Speaker notes are not cited line by line, so drop sentences with unsourced figures."""
    kept = [s for s in split_sentences(notes) if not missing_terms(s, chunks)[0]]
    return " ".join(kept)


async def check_section(
    draft: SectionDraft, retrieved: dict[int, ChunkRef], job_id: str | None, deps: Deps
) -> tuple[CheckedSection, list[FlaggedClaim]]:
    results = await asyncio.gather(
        *(check_bullet(bullet, retrieved, job_id, deps) for bullet in draft.bullets)
    )
    kept = [bullet for bullet in results if bullet.verdict is not Verdict.UNSUPPORTED]
    flagged = [
        FlaggedClaim(
            section_title=draft.title,
            text=bullet.text,
            chunk_ids=bullet.chunk_ids,
            reason=bullet.reason,
        )
        for bullet in results
        if bullet.verdict is Verdict.UNSUPPORTED
    ]
    cited = [retrieved[i] for bullet in kept for i in bullet.chunk_ids]
    section = CheckedSection(
        index=draft.index,
        title=draft.title,
        bullets=kept,
        speaker_notes=screen_notes(draft.speaker_notes, cited),
        gap=draft.gap,
        failed=draft.failed,
    )
    return section, flagged


def drop_repeats(drafts: list[SectionDraft]) -> list[SectionDraft]:
    """Parallel writers cannot see each other's work; keep only the first use of a claim."""
    seen: set[str] = set()
    result = []
    for draft in drafts:
        bullets = []
        for bullet in draft.bullets:
            key = " ".join(bullet.text.lower().split())
            if key not in seen:
                seen.add(key)
                bullets.append(bullet)
        update: dict = {"bullets": bullets}
        if draft.bullets and not bullets:
            update["gap"] = "The available evidence is already covered in an earlier section."
        result.append(draft.model_copy(update=update))
    return result


async def check_citations(
    state: DeckState, deps: Deps
) -> tuple[list[CheckedSection], list[FlaggedClaim]]:
    retrieved = {chunk.chunk_id: chunk for chunk in state["retrieved"]}
    drafts = drop_repeats(sorted(state["sections"], key=lambda draft: draft.index))
    results = await asyncio.gather(
        *(check_section(draft, retrieved, state["job_id"], deps) for draft in drafts)
    )
    return [section for section, _ in results], [f for _, flagged in results for f in flagged]
