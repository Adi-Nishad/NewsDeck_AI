"""The LangGraph workflow.

START -> retrieve -> planner -> writer (one per section, in parallel)
      -> citation_checker -> assemble -> END
"""

import logging
from datetime import date

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents.citation_checker import check_citations
from app.agents.deps import Deps
from app.agents.planner import plan_deck
from app.agents.state import DeckState, SectionDraft
from app.agents.writer import WriterTask, write_section
from app.config import get_settings

logger = logging.getLogger(__name__)


class NoArticlesError(Exception):
    """Nothing is stored for the requested date range."""


def build_graph(deps: Deps | None = None):
    deps = deps or Deps()

    async def retrieve(state: DeckState) -> dict:
        chunks = await deps.search(state["topic"], state["date_from"], state["date_to"], k=20)
        if not chunks:
            raise NoArticlesError(
                f"No stored articles between {state['date_from']} and {state['date_to']}. "
                "Run POST /ingest/run, or widen the date range."
            )
        return {"retrieved": chunks}

    async def planner(state: DeckState) -> dict:
        return {"outline": await plan_deck(state, deps)}

    def fan_out(state: DeckState) -> list[Send]:
        return [
            Send(
                "writer",
                WriterTask(
                    job_id=state["job_id"],
                    topic=state["topic"],
                    date_from=state["date_from"],
                    date_to=state["date_to"],
                    index=index,
                    plan=plan,
                ),
            )
            for index, plan in enumerate(state["outline"].sections)
        ]

    async def writer(task: WriterTask) -> dict:
        try:
            draft, evidence = await write_section(task, deps)
        except Exception as exc:  # one broken section must not sink the deck
            title = task["plan"].title
            logger.exception("Writer failed for section %r", title)
            draft = SectionDraft(
                index=task["index"], title=title, bullets=[], speaker_notes="", failed=True
            )
            return {"sections": [draft], "errors": [f"Section '{title}': {exc}"]}
        return {"sections": [draft], "retrieved": evidence}

    async def citation_checker(state: DeckState) -> dict:
        checked, flagged = await check_citations(state, deps)
        return {"checked_sections": checked, "needs_review": flagged}

    async def assemble(state: DeckState) -> dict:
        await deps.assemble(state)
        return {}

    graph = StateGraph(DeckState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("planner", planner)
    graph.add_node("writer", writer)
    graph.add_node("citation_checker", citation_checker)
    graph.add_node("assemble", assemble)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "planner")
    graph.add_conditional_edges("planner", fan_out, ["writer"])
    graph.add_edge("writer", "citation_checker")
    graph.add_edge("citation_checker", "assemble")
    graph.add_edge("assemble", END)
    return graph.compile()


async def run_graph(
    *,
    topic: str,
    date_from: date,
    date_to: date,
    num_sections: int,
    job_id: str | None = None,
    deps: Deps | None = None,
) -> DeckState:
    initial = DeckState(
        job_id=job_id,
        topic=topic,
        date_from=date_from,
        date_to=date_to,
        num_sections=num_sections,
        retrieved=[],
        outline=None,
        sections=[],
        checked_sections=[],
        needs_review=[],
        errors=[],
    )
    config = {"max_concurrency": get_settings().llm_max_concurrency}
    return await build_graph(deps).ainvoke(initial, config=config)
