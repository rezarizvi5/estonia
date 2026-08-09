from app.optimize import HISTORY_OMITTED_NOTE, optimize_messages

MODEL = "gpt-4o-mini"


def _msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def test_off_mode_is_a_complete_noop():
    messages = [_msg("user", "Hello    there\n\n\n\nhow are you?")]

    result = optimize_messages(MODEL, messages, "off", min_messages=1, history_window=1)

    assert result.mode == "off"
    assert result.techniques_applied == []
    assert result.messages_to_send is messages
    assert result.optimized_messages is None
    assert result.tokens_before is None
    assert result.tokens_after is None
    assert result.tokens_saved is None
    assert result.cost_saved_usd is None


def test_shadow_mode_computes_savings_but_leaves_original_messages_untouched():
    messages = [
        _msg("system", "You are helpful."),
        _msg("user", "Hello   there\n\n\n\nhow are you today?"),
    ]

    result = optimize_messages(MODEL, messages, "shadow", min_messages=10, history_window=8)

    assert result.mode == "shadow"
    assert "whitespace_normalization" in result.techniques_applied
    # Shadow mode must never change what's actually sent to the provider.
    assert result.messages_to_send == messages
    assert result.messages_to_send is messages
    # But the optimized text is still available for comparison.
    assert result.optimized_messages is not None
    assert result.optimized_messages != messages
    assert result.optimized_messages[1]["content"] == "Hello there\n\nhow are you today?"
    assert result.tokens_before is not None
    assert result.tokens_after is not None
    assert result.tokens_after < result.tokens_before
    assert result.tokens_saved == result.tokens_before - result.tokens_after
    assert result.cost_saved_usd is not None
    assert result.cost_saved_usd >= 0


def test_live_mode_sends_the_optimized_messages():
    messages = [
        _msg("system", "You are helpful."),
        _msg("user", "Hello   there\n\n\n\nhow are you today?"),
    ]

    result = optimize_messages(MODEL, messages, "live", min_messages=10, history_window=8)

    assert result.mode == "live"
    assert result.messages_to_send != messages
    assert result.messages_to_send[1]["content"] == "Hello there\n\nhow are you today?"
    assert result.optimized_messages == result.messages_to_send


def test_whitespace_normalization_is_a_noop_when_nothing_to_collapse():
    messages = [_msg("user", "Hello there, how are you?")]

    result = optimize_messages(MODEL, messages, "shadow", min_messages=10, history_window=8)

    assert result.techniques_applied == []
    assert result.tokens_before == result.tokens_after
    assert result.tokens_saved == 0
    assert result.cost_saved_usd == 0.0


def test_history_windowing_is_a_noop_below_threshold():
    messages = [_msg("system", "sys")] + [_msg("user", f"turn {i}") for i in range(5)]

    result = optimize_messages(MODEL, messages, "live", min_messages=10, history_window=3)

    assert "history_windowing" not in result.techniques_applied
    assert result.messages_to_send == messages


def test_history_windowing_keeps_system_messages_and_only_the_most_recent_window():
    messages = [_msg("system", "sys")] + [_msg("user", f"turn {i}") for i in range(10)]

    result = optimize_messages(MODEL, messages, "live", min_messages=5, history_window=3)

    assert "history_windowing" in result.techniques_applied
    sent = result.messages_to_send

    # system message preserved, immediately followed by the omission note.
    assert sent[0] == _msg("system", "sys")
    assert sent[1] == {"role": "system", "content": HISTORY_OMITTED_NOTE}

    # Only the last 3 non-system turns survive, in original order.
    remaining = sent[2:]
    assert [m["content"] for m in remaining] == ["turn 7", "turn 8", "turn 9"]
    assert result.tokens_after < result.tokens_before
    assert result.tokens_saved is not None and result.tokens_saved > 0


def test_history_windowing_without_leading_system_message():
    messages = [_msg("user", f"turn {i}") for i in range(10)]

    result = optimize_messages(MODEL, messages, "live", min_messages=5, history_window=4)

    sent = result.messages_to_send
    assert sent[0] == {"role": "system", "content": HISTORY_OMITTED_NOTE}
    assert [m["content"] for m in sent[1:]] == ["turn 6", "turn 7", "turn 8", "turn 9"]


def test_unknown_mode_degrades_to_off_without_raising():
    messages = [_msg("user", "hi")]

    result = optimize_messages(MODEL, messages, "bogus-mode", min_messages=1, history_window=1)

    assert result.mode == "off"
    assert result.messages_to_send is messages
