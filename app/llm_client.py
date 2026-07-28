"""Thin wrapper around LiteLLM - the only module that talks to model providers.

LiteLLM handles provider auth (reading e.g. OPENAI_API_KEY / ANTHROPIC_API_KEY
from the environment) and the network call itself. We intentionally keep this
layer very thin: no retries, no routing, no payload rewriting - just forward
and return, per the "intercept, measure, pass along" mandate.
"""

from collections.abc import AsyncIterator
from typing import Any

import litellm


async def call_llm(payload: dict[str, Any]) -> Any:
    """Non-streaming completion call. Returns a litellm ModelResponse."""
    return await litellm.acompletion(**payload)


async def call_llm_stream(payload: dict[str, Any]) -> AsyncIterator[Any]:
    """Streaming completion call. Yields litellm ModelResponse chunks."""
    response = await litellm.acompletion(**payload)
    async for chunk in response:
        yield chunk


def safe_get_provider(model: str | None) -> str | None:
    """Best-effort provider lookup for telemetry - never raises."""
    if not model:
        return None
    try:
        return litellm.get_llm_provider(model)[1]
    except Exception:  # noqa: BLE001
        return None
