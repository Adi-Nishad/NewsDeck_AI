"""Generate a deck from the command line, using whatever providers .env configures.

    python scripts/demo.py "battery recycling" --days 7 --sections 4

The deck and its Markdown report are saved in the project's output/ folder.

--plant-false-claims makes the first writer also submit two invented bullets, to show the
citation checker catching them. The resulting deck has a Needs Review slide.
"""

import argparse
import asyncio
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents.deps import Deps
from app.agents.state import BulletDraft
from app.db.models import DeckJob
from app.db.session import get_engine, session_scope
from app.jobs import assemble_deck, create_job, run_job
from app.llm.client import chat


def sabotaged_chat():
    planted = False

    async def wrapper(messages, *, agent, **kwargs):
        nonlocal planted
        reply = await chat(messages, agent=agent, **kwargs)
        if agent == "writer" and not planted and reply.bullets:
            planted = True
            real_id = reply.bullets[0].chunk_ids
            reply.bullets = [
                *reply.bullets[:3],
                BulletDraft(text="PLANTED: 9,999 organisations were affected.", chunk_ids=real_id),
                BulletDraft(text="PLANTED: All charges were dropped.", chunk_ids=[99999999]),
            ]
        return reply

    return wrapper


async def main(args: argparse.Namespace) -> int:
    today = datetime.now(UTC).date()
    job = await create_job(
        topic=args.topic,
        date_from=today - timedelta(days=args.days),
        date_to=today,
        num_sections=args.sections,
    )
    writer_chat = sabotaged_chat() if args.plant_false_claims else chat
    await run_job(job, Deps(chat=writer_chat, assemble=assemble_deck))
    async with session_scope() as session:
        done = await session.get(DeckJob, job.id)
    await get_engine().dispose()
    if done.status != "done":
        print(f"Failed: {done.error}", file=sys.stderr)
        return 1
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(done.pptx_path, args.out.with_suffix(".pptx"))
        shutil.copy(done.report_path, args.out.with_suffix(".md"))
    saved = args.out.with_suffix(".pptx") if args.out else Path(done.pptx_path)
    print(f"\nDeck saved to:   {saved}\nReport saved to: {saved.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("topic")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--sections", type=int, default=4, choices=range(2, 9))
    parser.add_argument("--out", type=Path, help="Also copy the results to OUT.pptx and OUT.md")
    parser.add_argument("--plant-false-claims", action="store_true")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
