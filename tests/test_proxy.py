from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.config import get_settings
from app.db import AsyncSessionLocal
from app.main import app
from app.models import RequestLog

VALID_HEADERS = {"Authorization": "Bearer sk-proxy-test-123"}


class _FakeUsage:
    def __init__(self, prompt_tokens=12, completion_tokens=8, total_tokens=20):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class _FakeResponse:
    """Stand-in for a litellm.ModelResponse, mimicking the bits we rely on."""

    def __init__(self, model="claude-3-5-sonnet-20241022", content="Hello there!"):
        self.model = model
        self.usage = _FakeUsage()
        self._content = content

    def model_dump(self):
        return {
            "id": "chatcmpl-fake123",
            "object": "chat.completion",
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": self._content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            },
        }


async def _post_chat(client: AsyncClient, payload: dict, headers: dict | None = None):
    if headers is None:
        headers = VALID_HEADERS
    return await client.post("/v1/chat/completions", json=payload, headers=headers)


async def test_missing_auth_is_rejected():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await _post_chat(
            client,
            {"model": "claude-3-5-sonnet-20241022", "messages": [{"role": "user", "content": "hi"}]},
            headers={},
        )
    assert resp.status_code == 401


async def test_invalid_api_key_is_rejected():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await _post_chat(
            client,
            {"model": "claude-3-5-sonnet-20241022", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer wrong-key"},
        )
    assert resp.status_code == 401


async def test_successful_completion_is_passed_through_and_logged():
    fake_response = _FakeResponse()

    with patch("app.main.call_llm", new=AsyncMock(return_value=fake_response)):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await _post_chat(
                client,
                {
                    "model": "claude-3-5-sonnet-20241022",
                    "messages": [{"role": "user", "content": "Say hi"}],
                },
            )

    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "Hello there!"
    assert body["usage"]["total_tokens"] == 20

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(RequestLog))
        logs = result.scalars().all()

    assert len(logs) == 1
    log = logs[0]
    assert log.tenant == "test_tenant"
    assert log.status == "success"
    assert log.prompt_tokens == 12
    assert log.completion_tokens == 8
    assert log.total_tokens == 20
    assert log.requested_model == "claude-3-5-sonnet-20241022"
    assert log.latency_ms >= 0
    assert log.request_payload["messages"][0]["content"] == "Say hi"
    assert log.response_payload["choices"][0]["message"]["content"] == "Hello there!"


async def test_provider_error_is_surfaced_and_logged():
    class FakeAuthError(Exception):
        status_code = 401

    with patch("app.main.call_llm", new=AsyncMock(side_effect=FakeAuthError("bad upstream key"))):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await _post_chat(
                client,
                {
                    "model": "claude-3-5-sonnet-20241022",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )

    assert resp.status_code == 401

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(RequestLog))
        logs = result.scalars().all()

    assert len(logs) == 1
    assert logs[0].status == "error"
    assert logs[0].error_type == "FakeAuthError"
    assert logs[0].http_status == 401


async def test_shadow_mode_leaves_provider_call_unchanged_but_logs_savings():
    """Default settings are optimization_mode="shadow" - the optimizer must
    compute and log hypothetical savings without changing what the provider
    actually receives."""
    fake_response = _FakeResponse()
    captured_payload: dict = {}

    async def _capture_call_llm(payload):
        captured_payload.update(payload)
        return fake_response

    messy_content = "Say hi\n\n\n\nplease   and   thanks"

    with patch("app.main.call_llm", new=_capture_call_llm):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await _post_chat(
                client,
                {
                    # A model litellm has pricing data for, so cost_saved_usd
                    # is populated below (unlike the "claude-3-5-sonnet..."
                    # name used elsewhere in this file, which litellm's
                    # pricing map doesn't recognize - a known, separate gap).
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": messy_content}],
                },
            )

    assert resp.status_code == 200
    # Provider received the client's original, unmodified message.
    assert captured_payload["messages"][0]["content"] == messy_content

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(RequestLog))
        logs = result.scalars().all()

    assert len(logs) == 1
    log = logs[0]
    assert log.optimization_mode == "shadow"
    assert log.optimization_techniques == "whitespace_normalization"
    assert log.tokens_saved is not None and log.tokens_saved > 0
    assert log.tokens_before_optimization > log.tokens_after_optimization
    assert log.cost_saved_usd is not None
    # Original vs optimized prompt text both available for comparison.
    assert log.request_payload["messages"][0]["content"] == messy_content
    assert log.optimized_messages is not None
    assert log.optimized_messages[0]["content"] == "Say hi\n\nplease and thanks"


async def test_live_mode_sends_optimized_messages_to_provider():
    settings = get_settings()
    original_mode = settings.optimization_mode
    settings.optimization_mode = "live"

    fake_response = _FakeResponse()
    captured_payload: dict = {}

    async def _capture_call_llm(payload):
        captured_payload.update(payload)
        return fake_response

    messy_content = "Say hi\n\n\n\nplease   and   thanks"

    try:
        with patch("app.main.call_llm", new=_capture_call_llm):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await _post_chat(
                    client,
                    {
                        "model": "claude-3-5-sonnet-20241022",
                        "messages": [{"role": "user", "content": messy_content}],
                    },
                )
    finally:
        settings.optimization_mode = original_mode

    assert resp.status_code == 200
    # Provider received the *optimized* message, not the client's original.
    assert captured_payload["messages"][0]["content"] == "Say hi\n\nplease and thanks"

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(RequestLog))
        logs = result.scalars().all()

    assert len(logs) == 1
    assert logs[0].optimization_mode == "live"


async def test_off_mode_skips_optimization_entirely():
    settings = get_settings()
    original_mode = settings.optimization_mode
    settings.optimization_mode = "off"

    fake_response = _FakeResponse()

    try:
        with patch("app.main.call_llm", new=AsyncMock(return_value=fake_response)):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await _post_chat(
                    client,
                    {
                        "model": "claude-3-5-sonnet-20241022",
                        "messages": [{"role": "user", "content": "Say hi\n\n\n\nplease"}],
                    },
                )
    finally:
        settings.optimization_mode = original_mode

    assert resp.status_code == 200

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(RequestLog))
        logs = result.scalars().all()

    assert len(logs) == 1
    log = logs[0]
    assert log.optimization_mode == "off"
    assert log.optimization_techniques is None
    assert log.tokens_saved is None
    assert log.cost_saved_usd is None
