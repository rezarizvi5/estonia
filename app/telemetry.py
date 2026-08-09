"""Asynchronous telemetry persistence - the core value of the product.

Writing telemetry must never break or slow down the client-facing response.
Callers schedule `log_completion` as a background task (via FastAPI's
`BackgroundTasks` for normal responses, or Starlette's `BackgroundTask` attached
to a `StreamingResponse`) so it runs *after* the response has already been sent.
Any failure here is caught and logged, never raised.
"""

import logging
from typing import Any

import litellm

from app.config import get_settings
from app.db import AsyncSessionLocal
from app.models import RequestLog

logger = logging.getLogger(__name__)


def compute_cost(completion_response: Any) -> float | None:
    """Best-effort cost calculation. Not all provider/model pairs are in
    LiteLLM's pricing map, so we degrade gracefully to `None` rather than
    fail the request."""
    try:
        return litellm.completion_cost(completion_response=completion_response)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not compute cost for response: %s", exc)
        return None


async def log_completion(
    *,
    tenant: str,
    endpoint: str,
    requested_model: str,
    stream: bool,
    latency_ms: float,
    request_payload: dict[str, Any] | None,
    status: str = "success",
    response_model: str | None = None,
    provider: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    cost_usd: float | None = None,
    response_payload: dict[str, Any] | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    http_status: int | None = None,
    optimization_mode: str | None = None,
    optimization_techniques: list[str] | None = None,
    tokens_before_optimization: int | None = None,
    tokens_after_optimization: int | None = None,
    tokens_saved: int | None = None,
    cost_saved_usd: float | None = None,
    optimized_messages: list[dict[str, Any]] | None = None,
) -> None:
    settings = get_settings()

    entry = RequestLog(
        tenant=tenant,
        endpoint=endpoint,
        requested_model=requested_model,
        response_model=response_model,
        provider=provider,
        stream=stream,
        status=status,
        error_type=error_type,
        error_message=error_message,
        http_status=http_status,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        request_payload=request_payload if settings.log_request_body else None,
        response_payload=response_payload if settings.log_response_body else None,
        optimization_mode=optimization_mode,
        optimization_techniques=(
            ",".join(optimization_techniques) if optimization_techniques else None
        ),
        tokens_before_optimization=tokens_before_optimization,
        tokens_after_optimization=tokens_after_optimization,
        tokens_saved=tokens_saved,
        cost_saved_usd=cost_saved_usd,
        # Same privacy gate as request bodies - optimized messages are prompt
        # content too.
        optimized_messages=optimized_messages if settings.log_request_body else None,
    )

    try:
        async with AsyncSessionLocal() as session:
            session.add(entry)
            await session.commit()
    except Exception:  # noqa: BLE001
        logger.exception("Failed to persist telemetry for tenant=%s model=%s", tenant, requested_model)
