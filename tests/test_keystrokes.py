"""Keystroke processing tests."""

from __future__ import annotations

import pytest

from hcsd.keystrokes import (
    calculate_gross_wpm,
    calculate_net_wpm,
    compute_hold_durations,
    parse_events,
    process_keystrokes,
    replay_trace,
)
from tests.conftest import make_backspace, make_events


def test_parse_events_validates_and_sorts():
    raw = [
        {"key": "b", "event_type": "keydown", "timestamp_ms": 200},
        {"key": "a", "event_type": "keydown", "timestamp_ms": 100},
        {"key": "x", "event_type": "keypress", "timestamp_ms": 50},
        {"key": "", "event_type": "keydown", "timestamp_ms": 60},
        {"key": "c", "event_type": "keydown", "timestamp_ms": float("nan")},
        {"key": "d", "event_type": "keyup", "timestamp_ms": "not-a-number"},
        "not-a-mapping",
    ]
    events, issues = parse_events(raw)
    assert [event.key for event in events] == ["a", "b"]
    assert len(issues) == 5


def test_process_keystrokes_reconstructs_text_and_timing():
    events = make_events("ab", start_ms=1000, interval_ms=200, hold_ms=50)
    stats, trace = process_keystrokes(events)
    assert trace.text == "ab"
    assert stats.keydown_count == 2
    assert stats.keyup_count == 2
    assert stats.char_keystroke_count == 2
    assert stats.typing_keydown_count == 2
    assert stats.elapsed_seconds == pytest.approx(0.2)
    assert stats.iki_ms == [pytest.approx(200.0)]
    assert stats.hold_duration_mean_ms == pytest.approx(50.0)


def test_backspace_trace_and_repeated_corrections():
    events = make_events("ab", interval_ms=100)
    events.append({"key": "Backspace", "event_type": "keydown", "timestamp_ms": 400})
    events.append({"key": "Backspace", "event_type": "keydown", "timestamp_ms": 500})
    events.extend(make_events("c", start_ms=600, interval_ms=100)[:1])
    stats, trace = process_keystrokes(events)
    assert trace.text == "c"
    assert len(trace.backspaces) == 2
    assert trace.backspaces[0]["removed_char"] == "b"
    assert trace.backspaces[0]["position"] == 1
    assert stats.repeated_correction_count == 1
    assert stats.backspace_count == 2


def test_hold_pairing_ignores_missing_keyup():
    events = [{"key": "a", "event_type": "keydown", "timestamp_ms": 0}]
    assert compute_hold_durations(parse_events(events)[0]) == []


def test_delete_is_counted_without_changing_text():
    events = make_events("ab", interval_ms=100)
    events.append({"key": "Delete", "event_type": "keydown", "timestamp_ms": 500})
    stats, trace = process_keystrokes(events)
    assert trace.text == "ab"
    assert stats.delete_count == 1
    assert stats.correction_actions_count == 1


def test_wpm_formulas_guard_zero_elapsed():
    assert calculate_gross_wpm(25, 60.0) == pytest.approx(5.0)
    assert calculate_net_wpm(20, 60.0) == pytest.approx(4.0)
    assert calculate_gross_wpm(10, 0.0) == 0.0
    assert calculate_net_wpm(-5, 60.0) == 0.0


def test_empty_events_produce_zero_stats():
    stats, trace = process_keystrokes([])
    assert trace.text == ""
    assert stats.iki_ms == []
    assert stats.elapsed_seconds == 0.0
    assert stats.iki_mean_ms == 0.0
