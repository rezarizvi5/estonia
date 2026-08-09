"""Prompt/context token-reduction logic - Phase 2 of the roadmap and the
product's core optimization IP.

Two deterministic, rule-based techniques (no extra LLM calls, no
summarization risk):

  1. Whitespace normalization - collapse redundant blank lines / runs of
     whitespace inside string `content` fields. Never touches non-string
     content (e.g. multimodal content-part lists), which is left as-is.
  2. Conversation-history windowing - once a conversation has more than
     `OPTIMIZATION_MIN_MESSAGES` non-system messages, keep only the most
     recent `OPTIMIZATION_HISTORY_WINDOW` of them. All system-role messages
     are always kept regardless of position, and a small synthetic system
     note is inserted so the model knows history was trimmed rather than
     silently missing.

Runs in one of three modes:
  - "off":    skip entirely - zero computation, nothing logged.
  - "shadow": compute the optimized messages + hypothetical savings for
              telemetry, but `messages_to_send` is still the client's
              original, unmodified messages (default - proves value before
              it can affect what the provider actually sees).
  - "live":   `messages_to_send` is the optimized version, so real prompt
              tokens sent to the provider are reduced.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import litellm

logger = logging.getLogger(__name__)

HISTORY_OMITTED_NOTE = "[Earlier conversation history omitted to save tokens.]"

# Collapse 2+ blank lines (with any trailing whitespace on each) down to one,
# and collapse runs of horizontal whitespace/tabs down to a single space.
_BLANK_LINES_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
_HORIZONTAL_WS_RE = re.compile(r"[ \t]{2,}")


@dataclass
class OptimizationResult:
    mode: str  # "off" | "shadow" | "live"
    techniques_applied: list[str] = field(default_factory=list)
    # What the provider actually receives (original in off/shadow, optimized in live).
    messages_to_send: list[dict[str, Any]] = field(default_factory=list)
    # Always the post-optimization message list when mode is shadow/live (even if
    # techniques_applied is empty), so callers can compare original vs optimized
    # text without flipping to live. None when mode is off.
    optimized_messages: list[dict[str, Any]] | None = None
    tokens_before: int | None = None
    tokens_after: int | None = None
    tokens_saved: int | None = None
    cost_saved_usd: float | None = None


def _normalize_whitespace(content: str) -> str:
    collapsed = _BLANK_LINES_RE.sub("\n\n", content)
    collapsed = _HORIZONTAL_WS_RE.sub(" ", collapsed)
    return collapsed.strip()


def _apply_whitespace_normalization(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Returns (new_messages, changed). Only rewrites messages whose
    `content` is a plain string and whose normalized form actually differs,
    so untouched messages keep their original dict (no needless copies)."""
    changed = False
    result: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            normalized = _normalize_whitespace(content)
            if normalized != content:
                changed = True
                result.append({**msg, "content": normalized})
                continue
        result.append(msg)
    return result, changed


def _apply_history_windowing(
    messages: list[dict[str, Any]],
    min_messages: int,
    window: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Keeps all system-role messages plus the most recent `window`
    non-system messages, if there are more than `min_messages` non-system
    messages to begin with. Inserts a synthetic note so the model is aware
    history was trimmed. No-op (returns the input unchanged) below the
    threshold."""
    non_system_indices = [i for i, m in enumerate(messages) if m.get("role") != "system"]
    if len(non_system_indices) <= min_messages:
        return messages, False

    keep_indices = set(i for i, m in enumerate(messages) if m.get("role") == "system")
    keep_indices.update(non_system_indices[-window:] if window > 0 else [])

    windowed = [m for i, m in enumerate(messages) if i in keep_indices]

    # Insert the note right after any leading system message(s), so it
    # reads naturally as context for what follows.
    insert_at = 0
    for m in windowed:
        if m.get("role") == "system":
            insert_at += 1
        else:
            break
    windowed.insert(insert_at, {"role": "system", "content": HISTORY_OMITTED_NOTE})

    return windowed, True


def _count_tokens(model: str, messages: list[dict[str, Any]]) -> int | None:
    try:
        return litellm.token_counter(model=model, messages=messages)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not count tokens for model=%s: %s", model, exc)
        return None


def _estimate_cost_saved(model: str, tokens_saved: int) -> float | None:
    if tokens_saved <= 0:
        return 0.0
    try:
        prompt_cost, _completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=tokens_saved, completion_tokens=0
        )
        return prompt_cost
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not estimate cost saved for model=%s: %s", model, exc)
        return None


def optimize_messages(
    model: str,
    messages: list[dict[str, Any]],
    mode: str,
    *,
    min_messages: int,
    history_window: int,
) -> OptimizationResult:
    """Single entry point: computes the optimized version of `messages` and
    the savings it would produce, per the mode's rules described above.
    Never raises - degrades to a no-op/None-filled result on failure so
    optimization can never break the request it's trying to improve."""
    if mode not in ("off", "shadow", "live"):
        logger.warning("Unknown optimization mode %r, treating as 'off'", mode)
        mode = "off"

    if mode == "off":
        return OptimizationResult(mode="off", messages_to_send=messages)

    techniques_applied: list[str] = []

    optimized, ws_changed = _apply_whitespace_normalization(messages)
    if ws_changed:
        techniques_applied.append("whitespace_normalization")

    optimized, hw_changed = _apply_history_windowing(optimized, min_messages, history_window)
    if hw_changed:
        techniques_applied.append("history_windowing")

    tokens_before = _count_tokens(model, messages)
    tokens_after = _count_tokens(model, optimized) if techniques_applied else tokens_before

    tokens_saved: int | None = None
    cost_saved_usd: float | None = None
    if tokens_before is not None and tokens_after is not None:
        tokens_saved = max(tokens_before - tokens_after, 0)
        cost_saved_usd = _estimate_cost_saved(model, tokens_saved)

    messages_to_send = optimized if mode == "live" else messages

    return OptimizationResult(
        mode=mode,
        techniques_applied=techniques_applied,
        messages_to_send=messages_to_send,
        optimized_messages=optimized,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_saved=tokens_saved,
        cost_saved_usd=cost_saved_usd,
    )
