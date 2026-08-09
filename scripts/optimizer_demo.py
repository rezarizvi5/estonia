#!/usr/bin/env python3
"""Local, offline demo of the Phase 2 optimizer (app/optimize.py).

For a conversation (a canned example, or your own JSON file), shows what
each OPTIMIZATION_MODE would send to the provider plus the token/cost
savings involved. No API keys, no network calls, no deployed gateway
required - litellm's token counter and pricing map both work offline.

Usage:
    # Built-in example conversation (messy whitespace + long history)
    python3 scripts/optimizer_demo.py

    # A single prompt, straight from the command line
    python3 scripts/optimizer_demo.py --prompt "Hello   there\n\n\n\nhow are you?"
    python3 scripts/optimizer_demo.py --prompt "What's 2+2?" --system "You are terse."

    # A full conversation
    python3 scripts/optimizer_demo.py --messages path/to/conversation.json
    python3 scripts/optimizer_demo.py --model gpt-4o-mini --min-messages 4 --history-window 2

`--messages` expects a JSON file containing a list of
`{"role": ..., "content": ...}` objects, e.g.:
    [
      {"role": "system", "content": "You are helpful."},
      {"role": "user", "content": "Hello   there\\n\\n\\n\\nhow are you?"}
    ]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.optimize import optimize_messages  # noqa: E402

EXAMPLE_CONVERSATION = [
    {"role": "system", "content": "You are a terse, helpful assistant."},
    {"role": "user", "content": "What's the capital of France?"},
    {"role": "assistant", "content": "Paris."},
    {"role": "user", "content": "What about Germany?"},
    {"role": "assistant", "content": "Berlin."},
    {"role": "user", "content": "And Italy?"},
    {"role": "assistant", "content": "Rome."},
    {"role": "user", "content": "Spain?"},
    {"role": "assistant", "content": "Madrid."},
    {"role": "user", "content": "Portugal?"},
    {"role": "assistant", "content": "Lisbon."},
    {"role": "user", "content": "Netherlands?"},
    {"role": "assistant", "content": "Amsterdam."},
    {
        "role": "user",
        "content": "Great,    thanks!\n\n\n\n\nOne   more   question -   what's    the   capital   of   Japan?",
    },
]


def _truncate(text: str, width: int = 80) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _print_messages(label: str, messages: list[dict]) -> None:
    print(f"--- {label} ({len(messages)} messages) ---")
    for m in messages:
        print(f"  [{m.get('role')}] {_truncate(repr(m.get('content')))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name for token counting/pricing (default: gpt-4o-mini)")
    parser.add_argument("--messages", type=Path, default=None, help="Path to a JSON file of {role, content} messages")
    parser.add_argument("--prompt", default=None, help="A single user message, as a quick alternative to --messages")
    parser.add_argument("--system", default=None, help="Optional system message to pair with --prompt")
    parser.add_argument("--min-messages", type=int, default=12, help="Non-system message count that triggers windowing")
    parser.add_argument("--history-window", type=int, default=8, help="How many recent non-system messages survive windowing")
    args = parser.parse_args()

    if args.messages and args.prompt:
        parser.error("--messages and --prompt are mutually exclusive - pick one")

    if args.messages:
        messages = json.loads(args.messages.read_text())
    elif args.prompt:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        # "\n"/"\t" typed on a shell command line arrive as literal
        # backslash-n/backslash-t characters, not real newlines/tabs - turn
        # them into the real characters so --prompt "a\n\nb" behaves the
        # same as a real newline typed into a JSON file. (Targeted replace,
        # not a full unicode_escape decode, so non-ASCII text in the prompt
        # is left untouched.)
        content = args.prompt.replace("\\n", "\n").replace("\\t", "\t")
        messages.append({"role": "user", "content": content})
    else:
        messages = EXAMPLE_CONVERSATION

    print(f"Model: {args.model}  (min_messages={args.min_messages}, history_window={args.history_window})")
    print()
    _print_messages("INPUT", messages)
    print()

    for mode in ("off", "shadow", "live"):
        result = optimize_messages(
            args.model,
            messages,
            mode,
            min_messages=args.min_messages,
            history_window=args.history_window,
        )
        print(f"=== mode={mode} ===")
        print(f"  techniques applied: {result.techniques_applied or '(none)'}")
        print(f"  tokens before: {result.tokens_before}")
        print(f"  tokens after:  {result.tokens_after}")
        print(f"  tokens saved:  {result.tokens_saved}")
        if result.cost_saved_usd is not None:
            print(f"  cost saved:    ${result.cost_saved_usd:.8f}")
        else:
            print("  cost saved:    n/a (model not in litellm's pricing map)")
        if mode in ("shadow", "live") and result.optimized_messages is not None:
            print()
            _print_messages(
                "SENT TO PROVIDER (unchanged in shadow; optimized in live)",
                result.messages_to_send,
            )
            print()
            _print_messages(
                "OPTIMIZED (computed always; only sent in live)",
                result.optimized_messages,
            )
        print()


if __name__ == "__main__":
    main()
