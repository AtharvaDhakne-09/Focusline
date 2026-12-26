"""Shared test helpers for HCSD research tests."""

from __future__ import annotations

import pytest


def make_events(
    text: str,
    *,
    start_ms: float = 0.0,
    interval_ms: float = 180.0,
    hold_ms: float = 40.0,
    include_keyup: bool = True,
) -> list[dict]:
    """Build a linear typing stream for a text string."""
    events: list[dict] = []
    timestamp = start_ms
    for char in text:
        key = "Enter" if char == "\n" else char
        events.append({"key": key, "event_type": "keydown", "timestamp_ms": timestamp, "char": char})
        if include_keyup:
            events.append(
                {"key": key, "event_type": "keyup", "timestamp_ms": timestamp + hold_ms, "char": char}
            )
        timestamp += interval_ms
    return events


def make_backspace(timestamp_ms: float) -> list[dict]:
    return [
        {"key": "Backspace", "event_type": "keydown", "timestamp_ms": timestamp_ms},
        {"key": "Backspace", "event_type": "keyup", "timestamp_ms": timestamp_ms + 40.0},
    ]


@pytest.fixture
def simple_events() -> list[dict]:
    return make_events("the cat")
