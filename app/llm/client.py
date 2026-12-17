"""The one entry point agents use to talk to a model.

Order of events for a call: try the primary model, retrying transient errors with exponential
backoff; if it still fails, do the same with the backup model. Every attempt is recorded.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from app.config import get_settings
from app.db.models import LLMCall
from app.db.session import session_scope
from app.llm.bedrock import BedrockTransport, ModelReply
from app.llm.errors import (
    LLMError,
    LLMUnavailableError,
    StructuredOutputError,
    TransientLLMError,
)
from app.llm.fake import FakeTransport

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
MAX_ATTEMPTS = 3


class Transport(Protocol):
    async def complete(
        self, *, model_id: str, agent: str, system: str, messages: list[dict], max_tokens: int
    ) -> ModelReply: ...


Recorder = Callable[[dict[str, Any]], Awaitable[None]]


async def record_to_db(call: dict[str, Any]) -> None:
    """Persist one attempt. Observability must never break the call it observes."""
    try:
        async with session_scope() as session:
            session.add(LLMCall(**call))
    except Exception:
        logger.exception("Could not write an llm_calls row")


def parse_structured(text: str, model: type[T]) -> T:
    """Read the JSON object in a reply, tolerating code fences or prose around it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise StructuredOutputError("The reply contained no JSON object")
    try:
        return model.model_validate_json(text[start : end + 1])
    except ValidationError as exc:
        raise StructuredOutputError(str(exc)) from exc


class LLMClient:
    def __init__(
        self,
        transport: Transport,
        *,
        primary_model: str,
        backup_model: str = "",
        max_concurrency: int = 4,
        max_tokens: int = 4096,
        timeout: float = 60.0,
        backoff: float = 1.0,
        recorder: Recorder = record_to_db,
    ) -> None:
        self._transport = transport
        self._models = [m for m in (primary_model, backup_model) if m]
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._backoff = backoff
        self._record = recorder

    async def chat(
        self,
        messages: list[dict],
        *,
        agent: str,
        job_id: str | None = None,
        system: str = "",
        response_model: type[T] | None = None,
    ) -> Any:
        """Return the reply text, or a validated `response_model` instance when one is given."""
        if not self._models:
            raise LLMUnavailableError(
                "No model configured: set BEDROCK_PRIMARY_MODEL_ID, or LLM_PROVIDER=fake"
            )
        if response_model:
            schema = json.dumps(response_model.model_json_schema())
            system = (
                f"{system}\n\nReply with a single JSON object matching this JSON Schema, "
                f"and nothing else:\n{schema}"
            ).strip()

        failures = []
        for index, model_id in enumerate(self._models):
            call = {
                "model_id": model_id,
                "agent": agent,
                "job_id": uuid.UUID(job_id) if job_id else None,
                "was_fallback": index > 0,
            }
            try:
                if response_model:
                    return await self._structured(messages, system, response_model, call)
                return await self._with_retries(messages, system, call)
            except LLMError as exc:
                logger.warning("Model %s failed for agent %s: %s", model_id, agent, exc)
                failures.append(f"{model_id}: {exc}")
        raise LLMUnavailableError("All models failed. " + " | ".join(failures))

    async def _structured(
        self, messages: list[dict], system: str, model: type[T], call: dict[str, Any]
    ) -> T:
        text = await self._with_retries(messages, system, call)
        try:
            return parse_structured(text, model)
        except StructuredOutputError as exc:
            repair = [
                *messages,
                {"role": "assistant", "content": text or "(empty)"},
                {
                    "role": "user",
                    "content": f"That reply was invalid:\n{exc}\n\nReturn only the corrected JSON.",
                },
            ]
            return parse_structured(await self._with_retries(repair, system, call), model)

    async def _with_retries(self, messages: list[dict], system: str, call: dict[str, Any]) -> str:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(MAX_ATTEMPTS),
            wait=wait_random_exponential(multiplier=self._backoff, max=20),
            retry=retry_if_exception_type(TransientLLMError),
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                number = attempt.retry_state.attempt_number
                return await self._attempt(messages, system, call, number)
        raise AssertionError("unreachable: tenacity either returns or raises")

    async def _attempt(
        self, messages: list[dict], system: str, call: dict[str, Any], number: int
    ) -> str:
        reply, error = ModelReply(""), None
        async with self._semaphore:
            started = time.perf_counter()
            try:
                reply = await asyncio.wait_for(
                    self._transport.complete(
                        model_id=call["model_id"],
                        agent=call["agent"],
                        system=system,
                        messages=messages,
                        max_tokens=self._max_tokens,
                    ),
                    self._timeout,
                )
            except TimeoutError as exc:
                error = f"Timed out after {self._timeout}s"
                raise TransientLLMError(error) from exc
            except LLMError as exc:
                error = str(exc)
                raise
            finally:
                await self._record(
                    {
                        **call,
                        "attempt": number,
                        "input_tokens": reply.input_tokens,
                        "output_tokens": reply.output_tokens,
                        "latency_ms": round((time.perf_counter() - started) * 1000),
                        "error": error,
                    }
                )
        return reply.text


@lru_cache
def get_llm() -> LLMClient:
    settings = get_settings()
    limits = {
        "max_concurrency": settings.llm_max_concurrency,
        "max_tokens": settings.llm_max_tokens,
        "timeout": settings.llm_timeout_seconds,
    }
    if settings.llm_provider == "fake":
        return LLMClient(FakeTransport(), primary_model="fake-extractive", **limits)
    return LLMClient(
        BedrockTransport(),
        primary_model=settings.bedrock_primary_model_id,
        backup_model=settings.bedrock_backup_model_id,
        **limits,
    )


async def chat(
    messages: list[dict],
    *,
    agent: str,
    job_id: str | None = None,
    system: str = "",
    response_model: type[T] | None = None,
) -> Any:
    """Module-level convenience used by every agent."""
    return await get_llm().chat(
        messages, agent=agent, job_id=job_id, system=system, response_model=response_model
    )
