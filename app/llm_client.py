"""Thin wrapper around LiteLLM - the only module that talks to model providers.

LiteLLM handles provider auth (reading e.g. OPENAI_API_KEY / ANTHROPIC_API_KEY
from the environment) and the network call itself. We intentionally keep this
layer very thin: no retries, no routing, no payload rewriting - just forward
and return, per the "intercept, measure, pass along" mandate.

If `LITELLM_PROXY_BASE_URL` is configured, calls are routed through a
deployed LiteLLM Proxy Server (see `litellm-proxy/`) instead of straight to
the provider - this is how the shared Redis cache, virtual keys, and budgets
get applied. When unset, behavior is unchanged: LiteLLM's SDK talks to
providers directly using this service's own provider credentials.
"""

from collections.abc import AsyncIterator
from typing import Any

import litellm

from app.config import get_settings


def _proxy_kwargs() -> dict[str, Any]:
    """Extra kwargs to route a call through the deployed LiteLLM Proxy Server,
    or an empty dict if proxy routing isn't configured (direct-to-provider)."""
    settings = get_settings()
    if not settings.litellm_proxy_base_url:
        return {}
    kwargs: dict[str, Any] = {
        "api_base": settings.litellm_proxy_base_url,
        # The deployed LiteLLM Proxy always speaks the OpenAI-compatible
        # /v1/chat/completions API regardless of the underlying provider for
        # a given virtual model name (e.g. "gemini-flash-lite" is really
        # Google under the hood) - without this, the SDK tries to infer a
        # provider from the model name itself and fails with "LLM Provider
        # NOT provided" for any name it doesn't recognize as a known model.
        "custom_llm_provider": "openai",
    }
    if settings.litellm_proxy_api_key:
        kwargs["api_key"] = settings.litellm_proxy_api_key
    return kwargs


async def call_llm(payload: dict[str, Any]) -> Any:
    """Non-streaming completion call. Returns a litellm ModelResponse."""
    return await litellm.acompletion(**payload, **_proxy_kwargs())


async def call_llm_stream(payload: dict[str, Any]) -> AsyncIterator[Any]:
    """Streaming completion call. Yields litellm ModelResponse chunks."""
    response = await litellm.acompletion(**payload, **_proxy_kwargs())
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
