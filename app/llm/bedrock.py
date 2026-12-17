"""Thin async wrapper around the boto3 Bedrock runtime client."""

import asyncio
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from app.config import get_settings
from app.llm.errors import LLMError, TransientLLMError

TRANSIENT_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "ModelNotReadyException",
}
TRANSIENT_NETWORK = (
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)


@dataclass
class ModelReply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@lru_cache
def get_bedrock_client() -> Any:
    settings = get_settings()
    session = boto3.Session(
        profile_name=settings.aws_profile or None, region_name=settings.aws_region
    )
    # Retries are handled by tenacity, where they are logged, so botocore's own are off.
    config = Config(
        read_timeout=settings.llm_timeout_seconds,
        connect_timeout=10,
        retries={"total_max_attempts": 1},
        max_pool_connections=max(10, settings.llm_max_concurrency),
    )
    return session.client("bedrock-runtime", config=config)


def classify_error(exc: Exception) -> LLMError:
    """Map a boto3 exception to "retry this model" or "give up on this model"."""
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
        if code in TRANSIENT_CODES or status >= 500:
            return TransientLLMError(str(exc))
    elif isinstance(exc, TRANSIENT_NETWORK):
        return TransientLLMError(str(exc))
    return LLMError(str(exc))


async def _call(method: str, **kwargs: Any) -> dict:
    def run() -> dict:
        return getattr(get_bedrock_client(), method)(**kwargs)

    try:
        return await asyncio.to_thread(run)
    except (ClientError, BotoCoreError) as exc:
        raise classify_error(exc) from exc


class BedrockTransport:
    """Chat completions through the Converse API, which is the same for every model family."""

    async def complete(
        self, *, model_id: str, agent: str, system: str, messages: list[dict], max_tokens: int
    ) -> ModelReply:
        request: dict[str, Any] = {
            "modelId": model_id,
            "messages": [
                {"role": m["role"], "content": [{"text": m["content"]}]} for m in messages
            ],
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if system:
            request["system"] = [{"text": system}]
        response = await _call("converse", **request)
        blocks = response["output"]["message"]["content"]
        usage = response.get("usage", {})
        return ModelReply(
            text="".join(block.get("text", "") for block in blocks),
            input_tokens=usage.get("inputTokens"),
            output_tokens=usage.get("outputTokens"),
        )


async def titan_embed(text: str, *, model_id: str, dimensions: int) -> list[float]:
    body = json.dumps({"inputText": text, "dimensions": dimensions, "normalize": True})
    response = await _call("invoke_model", modelId=model_id, body=body)
    payload = await asyncio.to_thread(response["body"].read)
    return json.loads(payload)["embedding"]
