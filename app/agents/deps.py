"""What the graph needs from the outside world, passed in so tests can replace any of it."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

from app.agents.state import ChunkRef, DeckState
from app.llm.client import chat
from app.retrieval.hybrid import hybrid_search


class Search(Protocol):
    async def __call__(
        self, query: str, date_from: date, date_to: date, k: int = 20
    ) -> list[ChunkRef]: ...


async def no_assembly(state: DeckState) -> None:
    """Default when the caller only wants the checked sections."""


@dataclass
class Deps:
    chat: Callable[..., Awaitable[Any]] = chat
    search: Search = hybrid_search
    assemble: Callable[[DeckState], Awaitable[None]] = no_assembly
