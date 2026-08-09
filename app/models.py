"""ORM models for the telemetry store."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RequestLog(Base):
    """One row per proxied LLM request - the core value of the product."""

    __tablename__ = "request_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)

    tenant: Mapped[str] = mapped_column(String(128), index=True, default="default")

    # Which endpoint was hit, e.g. "/v1/chat/completions".
    endpoint: Mapped[str] = mapped_column(String(128), default="/v1/chat/completions")

    requested_model: Mapped[str] = mapped_column(String(256))
    response_model: Mapped[str | None] = mapped_column(String(256), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)

    stream: Mapped[bool] = mapped_column(Boolean, default=False)

    status: Mapped[str] = mapped_column(String(16), default="success")  # success | error
    error_type: Mapped[str | None] = mapped_column(String(256), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)

    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float)

    request_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    response_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Phase 2: token/context optimizer (see app/optimize.py). "shadow" mode
    # still populates tokens_before/after/saved even though the *actual*
    # request sent to the provider was unchanged - these reflect what the
    # optimizer *would* have done, not what happened to prompt_tokens above.
    optimization_mode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    optimization_techniques: Mapped[str | None] = mapped_column(String(256), nullable=True)
    tokens_before_optimization: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_after_optimization: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_saved: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_saved_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Post-optimization messages (always populated in shadow/live when request
    # bodies are logged), so shadow mode can compare original vs optimized text
    # without flipping to live. Distinct from request_payload, which reflects
    # what was actually sent to the provider.
    optimized_messages: Mapped[list | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
