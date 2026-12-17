"""Retries, failover and structured output, against a scripted transport."""

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError
from pydantic import BaseModel
from sqlalchemy import select

from app.db.models import LLMCall
from app.db.session import session_scope
from app.llm.bedrock import ModelReply, classify_error
from app.llm.client import LLMClient
from app.llm.errors import LLMError, LLMUnavailableError, TransientLLMError

ASK = [{"role": "user", "content": "hi"}]


class Answer(BaseModel):
    value: int


class ScriptedTransport:
    """Replays a list of outcomes per model: a string is a reply, an exception is raised."""

    def __init__(self, **script):
        self.script = {model: list(outcomes) for model, outcomes in script.items()}
        self.requests = []

    async def complete(self, *, model_id, messages, **_):
        self.requests.append((model_id, messages))
        outcome = self.script[model_id].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return ModelReply(outcome, 10, 5)


def make_client(transport, **kwargs):
    calls = []

    async def record(call):
        calls.append(call)

    options = {"recorder": record, "backoff": 0, **kwargs}
    client = LLMClient(transport, primary_model="primary", backup_model="backup", **options)
    return client, calls


async def test_transient_error_is_retried_on_the_same_model():
    client, calls = make_client(ScriptedTransport(primary=[TransientLLMError("slow down"), "ok"]))
    assert await client.chat(ASK, agent="writer") == "ok"
    assert [(c["attempt"], c["error"]) for c in calls] == [(1, "slow down"), (2, None)]
    assert not any(c["was_fallback"] for c in calls)


async def test_failover_after_three_transient_errors():
    transport = ScriptedTransport(primary=[TransientLLMError("busy")] * 3, backup=["ok"])
    client, calls = make_client(transport)
    assert await client.chat(ASK, agent="writer") == "ok"
    assert [c["model_id"] for c in calls] == ["primary"] * 3 + ["backup"]
    assert calls[-1]["was_fallback"] is True


async def test_permanent_error_fails_over_without_retrying():
    client, calls = make_client(ScriptedTransport(primary=[LLMError("bad id")], backup=["ok"]))
    assert await client.chat(ASK, agent="writer") == "ok"
    assert [c["model_id"] for c in calls] == ["primary", "backup"]


async def test_all_models_failing_raises():
    transport = ScriptedTransport(primary=[LLMError("a")], backup=[LLMError("b")])
    client, _ = make_client(transport)
    with pytest.raises(LLMUnavailableError, match="primary: a | backup: b"):
        await client.chat(ASK, agent="writer")


async def test_invalid_json_is_repaired_with_the_error_message():
    transport = ScriptedTransport(primary=['{"value": "x"}', '```json\n{"value": 7}\n```'])
    client, _ = make_client(transport)
    assert await client.chat(ASK, agent="planner", response_model=Answer) == Answer(value=7)
    repair_prompt = transport.requests[1][1][-1]["content"]
    assert "valid integer" in repair_prompt


async def test_invalid_json_twice_fails_over():
    transport = ScriptedTransport(primary=["nope", "nope"], backup=['{"value": 1}'])
    client, calls = make_client(transport)
    assert (await client.chat(ASK, agent="planner", response_model=Answer)).value == 1
    assert calls[-1]["was_fallback"] is True


def test_bedrock_errors_are_classified():
    def client_error(code, status):
        response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
        return ClientError(response, "Converse")

    assert isinstance(classify_error(client_error("ThrottlingException", 429)), TransientLLMError)
    assert isinstance(classify_error(client_error("Whatever", 503)), TransientLLMError)
    assert isinstance(classify_error(ReadTimeoutError(endpoint_url="x")), TransientLLMError)
    wrong_model_id = classify_error(client_error("ValidationException", 400))
    assert not isinstance(wrong_model_id, TransientLLMError)


async def test_calls_are_written_to_the_database(db):
    transport = ScriptedTransport(primary=[LLMError("bad id")], backup=["ok"])
    client = LLMClient(transport, primary_model="primary", backup_model="backup")
    await client.chat(ASK, agent="writer")
    async with session_scope() as session:
        rows = (await session.scalars(select(LLMCall).order_by(LLMCall.id))).all()
    assert [(r.model_id, r.was_fallback, r.error) for r in rows] == [
        ("primary", False, "bad id"),
        ("backup", True, None),
    ]
