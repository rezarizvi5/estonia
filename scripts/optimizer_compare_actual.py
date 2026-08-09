#!/usr/bin/env python3
"""Side-by-side ACTUAL token comparison: unoptimized vs optimized.

Unlike `optimizer_demo.py` (local tokenizer estimates only), this script
makes two real provider calls for the same conversation:

  1. Unoptimized messages  -> real usage.prompt_tokens from the provider
  2. Optimized messages    -> real usage.prompt_tokens from the provider

The client's "shadow mode" product path only bills the unoptimized call;
this script is the way to measure what live mode would actually save in
provider-billed tokens, without flipping the server to live.

Uses the same routing as the FastAPI service:
  - If LITELLM_PROXY_BASE_URL (+ optional LITELLM_PROXY_API_KEY) are set,
    calls go through the deployed gateway.
  - Otherwise LiteLLM talks to providers directly (OPENAI_API_KEY, etc.).

Usage:
    export LITELLM_PROXY_BASE_URL=https://litellm-proxy-production-6ac4.up.railway.app
    export LITELLM_PROXY_API_KEY=sk-...

    python3 scripts/optimizer_compare_actual.py --prompt "Write   a    haiku\\n\\n\\n\\nabout    tokens."
    python3 scripts/optimizer_compare_actual.py --messages my_convo.json --model gemini-flash-lite
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from app.config import get_settings  # noqa: E402
from app.llm_client import call_llm  # noqa: E402
from app.optimize import optimize_messages  # noqa: E402


def _load_messages(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.messages and args.prompt:
        raise SystemExit("--messages and --prompt are mutually exclusive - pick one")
    if args.messages:
        return json.loads(Path(args.messages).read_text())
    if args.prompt:
        messages: list[dict[str, Any]] = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        content = args.prompt.replace("\\n", "\n").replace("\\t", "\t")
        messages.append({"role": "user", "content": content})
        return messages
    raise SystemExit("Provide --prompt or --messages (required for live provider calls)")


def _usage(response: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None
    return (
        getattr(usage, "prompt_tokens", None),
        getattr(usage, "completion_tokens", None),
        getattr(usage, "total_tokens", None),
    )


def _content(response: Any) -> str:
    try:
        return response.choices[0].message.content or ""
    except Exception:  # noqa: BLE001
        return "(could not extract content)"


def _truncate(text: str, width: int = 72) -> str:
    text = text.replace("\n", "\\n")
    return text if len(text) <= width else text[: width - 3] + "..."


async def _run(args: argparse.Namespace) -> None:
    settings = get_settings()
    messages = _load_messages(args)

    opt = optimize_messages(
        args.model,
        messages,
        "shadow",
        min_messages=settings.optimization_min_messages,
        history_window=settings.optimization_history_window,
    )
    optimized = opt.optimized_messages or messages

    print(f"Model: {args.model}")
    if settings.litellm_proxy_base_url:
        print(f"Route: gateway ({settings.litellm_proxy_base_url})")
    else:
        print("Route: direct-to-provider")
    print(f"Techniques: {opt.techniques_applied or '(none)'}")
    print()
    print("Local tokenizer estimates (not provider-billed):")
    print(f"  tokens before: {opt.tokens_before}")
    print(f"  tokens after:  {opt.tokens_after}")
    print(f"  tokens saved:  {opt.tokens_saved}")
    print()

    print("--- Calling provider with UNOPTIMIZED messages ---")
    unopt_resp = await call_llm({"model": args.model, "messages": messages})
    unopt_prompt, unopt_completion, unopt_total = _usage(unopt_resp)

    print("--- Calling provider with OPTIMIZED messages ---")
    opt_resp = await call_llm({"model": args.model, "messages": optimized})
    opt_prompt, opt_completion, opt_total = _usage(opt_resp)

    saved = None
    pct = None
    if unopt_prompt is not None and opt_prompt is not None:
        saved = unopt_prompt - opt_prompt
        if unopt_prompt > 0:
            pct = 100.0 * saved / unopt_prompt

    print()
    print("=" * 64)
    print(f"{'':22} {'UNOPTIMIZED':>14} {'OPTIMIZED':>14} {'DELTA':>10}")
    print("-" * 64)
    print(
        f"{'prompt_tokens (actual)':22} "
        f"{str(unopt_prompt):>14} {str(opt_prompt):>14} "
        f"{('' if saved is None else str(saved)):>10}"
    )
    print(
        f"{'completion_tokens':22} "
        f"{str(unopt_completion):>14} {str(opt_completion):>14}"
    )
    print(
        f"{'total_tokens':22} "
        f"{str(unopt_total):>14} {str(opt_total):>14}"
    )
    if pct is not None:
        print(f"{'prompt token savings':22} {pct:>13.1f}%")
    print("=" * 64)
    print()
    print(f"Unoptimized reply: {_truncate(_content(unopt_resp))}")
    print(f"Optimized reply:   {_truncate(_content(opt_resp))}")
    print()
    print("Note: two real provider calls were made. Shadow mode on the server")
    print("only makes one (unoptimized); use this script when you need actual")
    print("billed tokens for both sides.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="gemini-flash-lite")
    parser.add_argument("--messages", default=None, help="JSON file of {role, content} messages")
    parser.add_argument("--prompt", default=None, help="Single user message")
    parser.add_argument("--system", default=None, help="Optional system message with --prompt")
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
