"""Efficiency Resolver - an OpenAI-compatible LLM proxy.

Sequence per request, exactly as specified:
  1. Receive the request on an OpenAI-compatible endpoint.
  2. Start the clock.
  3. Forward the prompt to LiteLLM (which authenticates & calls the real provider).
  4. Receive the LLM response (text + token usage) from LiteLLM.
  5. Stop the clock / compute latency.
  6. Asynchronously log request, response, tokens, cost, and latency.
  7. Return the LLM's output to the client, unmodified.
"""

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

import litellm

from app.auth import get_tenant
from app.config import get_settings
from app.db import init_db
from app.llm_client import call_llm, call_llm_stream, safe_get_provider
from app.optimize import OptimizationResult, optimize_messages
from app.schemas import ChatCompletionRequest
from app.telemetry import compute_cost, log_completion

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ENDPOINT_PATH = "/v1/chat/completions"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    logger.info("Efficiency Resolver started - telemetry DB ready.")
    yield


app = FastAPI(title="Efficiency Resolver", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def _extract_usage(response: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None
    return (
        getattr(usage, "prompt_tokens", None),
        getattr(usage, "completion_tokens", None),
        getattr(usage, "total_tokens", None),
    )


def _exception_status_code(exc: Exception) -> int:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return 500


def _opt_log_kwargs(opt_result: OptimizationResult) -> dict[str, Any]:
    """Optimizer fields to splice into every log_completion(...) call, so
    shadow-mode savings (and the optimized message list) are visible in
    telemetry regardless of whether the request succeeded, failed, or streamed."""
    return {
        "optimization_mode": opt_result.mode,
        "optimization_techniques": opt_result.techniques_applied,
        "tokens_before_optimization": opt_result.tokens_before,
        "tokens_after_optimization": opt_result.tokens_after,
        "tokens_saved": opt_result.tokens_saved,
        "cost_saved_usd": opt_result.cost_saved_usd,
        "optimized_messages": opt_result.optimized_messages,
    }


@app.post(ENDPOINT_PATH)
async def chat_completions(
    request: ChatCompletionRequest,
    background_tasks: BackgroundTasks,
    tenant: str = Depends(get_tenant),
) -> Any:
    # Pass every field the client sent straight through to LiteLLM, untouched
    # (except messages, which the optimizer may rewrite - only in "live"
    # mode; "off"/"shadow" leave payload["messages"] exactly as the client
    # sent it).
    payload = request.model_dump(exclude_none=True)

    settings = get_settings()
    opt_result = optimize_messages(
        payload.get("model", ""),
        payload.get("messages", []),
        settings.optimization_mode,
        min_messages=settings.optimization_min_messages,
        history_window=settings.optimization_history_window,
    )
    payload["messages"] = opt_result.messages_to_send

    start = time.perf_counter()

    if payload.get("stream"):
        return await _handle_streaming(payload, tenant, opt_result)
    return await _handle_non_streaming(payload, tenant, start, background_tasks, opt_result)


async def _handle_non_streaming(
    payload: dict[str, Any],
    tenant: str,
    start: float,
    background_tasks: BackgroundTasks,
    opt_result: OptimizationResult,
) -> JSONResponse:
    try:
        response = await call_llm(payload)
    except Exception as exc:  # noqa: BLE001 - LiteLLM raises many provider-specific errors
        latency_ms = (time.perf_counter() - start) * 1000
        status_code = _exception_status_code(exc)
        # Note: background_tasks added here would never run, since FastAPI only
        # attaches them to the Response it builds for a normal return - not to
        # the Response its exception handlers build for a raised HTTPException.
        # We await this directly instead; it's a single fast local DB write, so
        # it adds negligible latency to the (already-failed) error response.
        await log_completion(
            tenant=tenant,
            endpoint=ENDPOINT_PATH,
            requested_model=payload.get("model", "unknown"),
            stream=False,
            latency_ms=latency_ms,
            request_payload=payload,
            status="error",
            error_type=type(exc).__name__,
            error_message=str(exc),
            http_status=status_code,
            **_opt_log_kwargs(opt_result),
        )
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - start) * 1000
    prompt_tokens, completion_tokens, total_tokens = _extract_usage(response)
    cost_usd = compute_cost(response)
    response_dict = response.model_dump()

    background_tasks.add_task(
        log_completion,
        tenant=tenant,
        endpoint=ENDPOINT_PATH,
        requested_model=payload.get("model", "unknown"),
        response_model=getattr(response, "model", None),
        provider=safe_get_provider(payload.get("model")),
        stream=False,
        latency_ms=latency_ms,
        request_payload=payload,
        status="success",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        response_payload=response_dict,
        **_opt_log_kwargs(opt_result),
    )

    return JSONResponse(content=response_dict)


async def _handle_streaming(
    payload: dict[str, Any], tenant: str, opt_result: OptimizationResult
) -> StreamingResponse:
    start = time.perf_counter()
    collected_chunks: list[Any] = []
    error_state: dict[str, Any] = {}

    async def event_generator():
        try:
            async for chunk in call_llm_stream(payload):
                collected_chunks.append(chunk)
                yield f"data: {json.dumps(chunk.model_dump())}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:  # noqa: BLE001
            error_state["exc"] = exc
            error_payload = {"error": {"message": str(exc), "type": type(exc).__name__}}
            yield f"data: {json.dumps(error_payload)}\n\n"

    async def finalize() -> None:
        latency_ms = (time.perf_counter() - start) * 1000
        exc = error_state.get("exc")

        if exc is not None:
            await log_completion(
                tenant=tenant,
                endpoint=ENDPOINT_PATH,
                requested_model=payload.get("model", "unknown"),
                stream=True,
                latency_ms=latency_ms,
                request_payload=payload,
                status="error",
                error_type=type(exc).__name__,
                error_message=str(exc),
                http_status=_exception_status_code(exc),
                **_opt_log_kwargs(opt_result),
            )
            return

        prompt_tokens = completion_tokens = total_tokens = None
        cost_usd = None
        response_model = None
        response_dict = None
        try:
            if collected_chunks:
                full_response = litellm.stream_chunk_builder(
                    collected_chunks, messages=payload.get("messages")
                )
                if full_response is not None:
                    prompt_tokens, completion_tokens, total_tokens = _extract_usage(full_response)
                    cost_usd = compute_cost(full_response)
                    response_model = getattr(full_response, "model", None)
                    response_dict = full_response.model_dump()
        except Exception:  # noqa: BLE001
            logger.exception("Failed to reconstruct streamed response for telemetry")

        await log_completion(
            tenant=tenant,
            endpoint=ENDPOINT_PATH,
            requested_model=payload.get("model", "unknown"),
            response_model=response_model,
            provider=safe_get_provider(payload.get("model")),
            stream=True,
            latency_ms=latency_ms,
            request_payload=payload,
            status="success",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            response_payload=response_dict,
            **_opt_log_kwargs(opt_result),
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        background=BackgroundTask(finalize),
    )
