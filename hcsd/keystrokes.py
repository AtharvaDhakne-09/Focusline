"""Keystroke event processing.

The module turns raw keydown/keyup event records captured inside the isolated
typing component into timing statistics. It does not perform reference-text
error alignment (see :mod:`hcsd.errors`) and does not use future information.

Event schema (dict)::

    {"key": "a", "event_type": "keydown", "timestamp_ms": 1234.5,
     "code": "KeyA", "session_id": "S1"}

Supported keys for text reconstruction: single printable characters, ``Enter``
(appends newline), and ``Backspace`` (removes the previous character). The
linear-typing assumption for reconstruction is documented in
``docs/LIMITATIONS.md``; ``Delete`` and arrow-key navigation are counted as
correction/navigation actions where relevant but are not used to reconstruct
text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median, pstdev
from typing import Any, Iterable, Sequence

from .config import (
    BURST_THRESHOLD_MS,
    LONG_PAUSE_THRESHOLD_MS,
    PAUSE_THRESHOLD_MS,
)

KEYUP_GRACE_MS = 60_000.0
MAX_HOLD_MS = 10_000.0
MIN_SESSION_ELAPSED_S = 0.001

TYPING_KEYS = frozenset({"Backspace", "Delete", "Enter", "Tab"})


def is_printable_key(key: str) -> bool:
    """Return True for a single printable character key."""
    return isinstance(key, str) and len(key) == 1 and key.isprintable()


def is_typing_key(key: str) -> bool:
    """Keys that count as typing actions for IKI calculations."""
    return is_printable_key(key) or key in TYPING_KEYS


def is_character_key(key: str) -> bool:
    """Keys that produce a character in the reconstructed text."""
    return is_printable_key(key) or key == "Enter"


@dataclass(frozen=True)
class KeyEvent:
    key: str
    event_type: str
    timestamp_ms: float
    code: str = ""
    session_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "event_type": self.event_type,
            "timestamp_ms": self.timestamp_ms,
            "code": self.code,
            "session_id": self.session_id,
        }


@dataclass
class TraceResult:
    """Result of replaying keydown events in linear typing order."""

    text: str = ""
    char_timestamps_ms: list[float] = field(default_factory=list)
    char_event_indices: list[int] = field(default_factory=list)
    # Each backspace: position (index removed), removed_char, timestamp_ms,
    # typed_timestamp_ms, removed_event_index.
    backspaces: list[dict[str, Any]] = field(default_factory=list)
    delete_count: int = 0
    typing_keydown_indices: list[int] = field(default_factory=list)
    typing_keydown_timestamps_ms: list[float] = field(default_factory=list)
    char_keydown_event_indices: list[int] = field(default_factory=list)


@dataclass
class KeystrokeStats:
    """Timing and action statistics derived solely from keystroke events."""

    events_total: int = 0
    keydown_count: int = 0
    keyup_count: int = 0
    ignored_event_count: int = 0
    typing_keydown_count: int = 0
    char_keystroke_count: int = 0
    typed_chars: int = 0
    elapsed_seconds: float = 0.0
    iki_ms: list[float] = field(default_factory=list)
    hold_ms: list[float] = field(default_factory=list)
    iki_mean_ms: float = 0.0
    iki_median_ms: float = 0.0
    iki_std_ms: float = 0.0
    iki_min_ms: float = 0.0
    iki_max_ms: float = 0.0
    pause_frequency: float = 0.0
    long_pause_frequency: float = 0.0
    hold_duration_mean_ms: float = 0.0
    hold_duration_median_ms: float = 0.0
    time_between_words_mean_ms: float = 0.0
    time_between_words_median_ms: float = 0.0
    pause_p50_ms: float = 0.0
    pause_p90_ms: float = 0.0
    pause_iqr_ms: float = 0.0
    burst_fraction: float = 0.0
    burst_mean_length: float = 0.0
    burst_max_length: int = 0
    rhythm_variability_cv: float = 0.0
    backspace_count: int = 0
    delete_count: int = 0
    repeated_correction_count: int = 0
    correction_actions_count: int = 0
    issues: list[str] = field(default_factory=list)


def parse_events(raw_events: Iterable[dict[str, Any]]) -> tuple[list[KeyEvent], list[str]]:
    """Validate, normalise and sort raw event dictionaries by timestamp.

    Invalid records are dropped and described in the returned issues list.
    Ties are broken by original order (stable sort).
    """
    parsed: list[KeyEvent] = []
    issues: list[str] = []
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, dict):
            issues.append(f"row {index}: not a mapping")
            continue
        key = raw.get("key")
        event_type = raw.get("event_type")
        timestamp = raw.get("timestamp_ms")
        if not isinstance(key, str) or not key:
            issues.append(f"row {index}: missing key")
            continue
        if event_type not in ("keydown", "keyup"):
            issues.append(f"row {index}: invalid event_type {event_type!r}")
            continue
        try:
            timestamp_f = float(timestamp)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            issues.append(f"row {index}: invalid timestamp_ms")
            continue
        if timestamp_f != timestamp_f or timestamp_f in (float("inf"), float("-inf")):
            issues.append(f"row {index}: non-finite timestamp_ms")
            continue
        parsed.append(
            KeyEvent(
                key=key,
                event_type=event_type,
                timestamp_ms=timestamp_f,
                code=str(raw.get("code", "") or ""),
                session_id=str(raw.get("session_id", "") or ""),
            )
        )
    parsed.sort(key=lambda event: event.timestamp_ms)
    return parsed, issues


def _safe_quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _consecutive_runs(mask: Sequence[bool]) -> list[int]:
    runs: list[int] = []
    current = 0
    for flag in mask:
        if flag:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def replay_trace(events: Sequence[KeyEvent]) -> TraceResult:
    """Replay keydown events linearly to reconstruct text and timings.

    Only single printable characters, Enter, Backspace and Delete are
    interpreted. Modifier keys are ignored. ``Delete`` is counted but does not
    alter the reconstructed text because cursor position is not tracked.
    """
    result = TraceResult()
    chars: list[str] = []
    times: list[float] = []
    event_indices: list[int] = []

    for index, event in enumerate(events):
        if event.event_type != "keydown":
            continue
        key = event.key
        if key == "Backspace":
            if chars:
                removed_char = chars.pop()
                removed_time = times.pop()
                removed_event = event_indices.pop()
                result.backspaces.append(
                    {
                        "position": len(chars),
                        "removed_char": removed_char,
                        "timestamp_ms": event.timestamp_ms,
                        "typed_timestamp_ms": removed_time,
                        "removed_event_index": removed_event,
                    }
                )
            else:
                result.backspaces.append(
                    {
                        "position": 0,
                        "removed_char": "",
                        "timestamp_ms": event.timestamp_ms,
                        "typed_timestamp_ms": None,
                        "removed_event_index": None,
                    }
                )
            continue
        if key == "Delete":
            result.delete_count += 1
            continue
        if not is_character_key(key):
            continue
        char = "\n" if key == "Enter" else key
        chars.append(char)
        times.append(event.timestamp_ms)
        event_indices.append(index)

    result.text = "".join(chars)
    result.char_timestamps_ms = times
    result.char_event_indices = event_indices
    return result


def compute_hold_durations(events: Sequence[KeyEvent]) -> list[float]:
    """Pair keydown and keyup events per key and return valid hold durations."""
    keyup_queues: dict[str, list[float]] = {}
    for event in events:
        if event.event_type == "keyup":
            keyup_queues.setdefault(event.key, []).append(event.timestamp_ms)

    durations: list[float] = []
    for event in events:
        if event.event_type != "keydown":
            continue
        queue = keyup_queues.get(event.key)
        if not queue:
            continue
        # Find the earliest unconsumed keyup at or after the keydown.
        while queue and queue[0] < event.timestamp_ms:
            queue.pop(0)
        if not queue:
            continue
        gap = queue[0] - event.timestamp_ms
        if gap > KEYUP_GRACE_MS:
            continue
        queue.pop(0)
        if 0 <= gap <= MAX_HOLD_MS:
            durations.append(float(gap))
    return durations


def process_keystrokes(raw_events: Iterable[dict[str, Any]]) -> tuple[KeystrokeStats, TraceResult]:
    """Process raw events into keystroke timing statistics and a text trace."""
    raw_list = list(raw_events)
    events, issues = parse_events(raw_list)
    stats = KeystrokeStats(issues=list(issues))
    stats.events_total = len(raw_list)
    stats.keydown_count = sum(1 for event in events if event.event_type == "keydown")
    stats.keyup_count = sum(1 for event in events if event.event_type == "keyup")

    trace = replay_trace(events)
    stats.typing_keydown_count = sum(
        1 for event in events if event.event_type == "keydown" and is_typing_key(event.key)
    )
    stats.char_keystroke_count = len(trace.char_event_indices)
    stats.typed_chars = len(trace.text)
    stats.backspace_count = len(trace.backspaces)
    stats.delete_count = trace.delete_count
    stats.correction_actions_count = stats.backspace_count + stats.delete_count

    typing_times = [
        event.timestamp_ms
        for event in events
        if event.event_type == "keydown" and is_typing_key(event.key)
    ]
    stats.elapsed_seconds = (
        max(0.0, (typing_times[-1] - typing_times[0]) / 1000.0) if len(typing_times) >= 2 else 0.0
    )

    iki = [typing_times[i] - typing_times[i - 1] for i in range(1, len(typing_times))]
    iki = [float(value) for value in iki if value >= 0]
    stats.iki_ms = iki
    if iki:
        stats.iki_mean_ms = _mean(iki)
        stats.iki_median_ms = float(median(iki))
        stats.iki_std_ms = float(pstdev(iki)) if len(iki) > 1 else 0.0
        stats.iki_min_ms = float(min(iki))
        stats.iki_max_ms = float(max(iki))
        stats.pause_frequency = sum(1 for value in iki if value >= PAUSE_THRESHOLD_MS) / len(iki)
        stats.long_pause_frequency = sum(
            1 for value in iki if value >= LONG_PAUSE_THRESHOLD_MS
        ) / len(iki)
        stats.pause_p50_ms = _safe_quantile(iki, 0.50)
        stats.pause_p90_ms = _safe_quantile(iki, 0.90)
        stats.pause_iqr_ms = _safe_quantile(iki, 0.75) - _safe_quantile(iki, 0.25)
        stats.rhythm_variability_cv = stats.iki_std_ms / max(1.0, stats.iki_mean_ms)

        burst_mask = [value <= BURST_THRESHOLD_MS for value in iki]
        stats.burst_fraction = sum(burst_mask) / len(burst_mask)
        runs = _consecutive_runs(burst_mask)
        if runs:
            # A run of k short intervals spans k+1 keystrokes.
            stats.burst_mean_length = float(sum(run + 1 for run in runs) / len(runs))
            stats.burst_max_length = int(max(run + 1 for run in runs))

    hold = compute_hold_durations(events)
    stats.hold_ms = hold
    if hold:
        stats.hold_duration_mean_ms = _mean(hold)
        stats.hold_duration_median_ms = float(median(hold))

    # Time between words: IKI following a space keydown (space -> next key).
    boundary: list[float] = []
    for index in range(1, len(events)):
        current = events[index]
        previous = events[index - 1]
        if (
            current.event_type == "keydown"
            and previous.event_type == "keydown"
            and previous.key == " "
            and is_typing_key(current.key)
        ):
            gap = current.timestamp_ms - previous.timestamp_ms
            if gap >= 0:
                boundary.append(float(gap))
    if boundary:
        stats.time_between_words_mean_ms = _mean(boundary)
        stats.time_between_words_median_ms = float(median(boundary))

    # Repeated correction: consecutive backspace keydowns (runs of length >= 2).
    backspace_run = 0
    repeated_runs = 0
    for event in events:
        if event.event_type != "keydown":
            continue
        if event.key == "Backspace":
            backspace_run += 1
        else:
            if backspace_run >= 2:
                repeated_runs += 1
            backspace_run = 0
    if backspace_run >= 2:
        repeated_runs += 1
    stats.repeated_correction_count = repeated_runs

    return stats, trace


def calculate_gross_wpm(char_keystrokes: int, elapsed_seconds: float) -> float:
    """Gross words per minute using the standard 5-character word."""
    if elapsed_seconds <= MIN_SESSION_ELAPSED_S:
        return 0.0
    return (char_keystrokes / 5.0) / (elapsed_seconds / 60.0)


def calculate_net_wpm(correct_chars: int, elapsed_seconds: float) -> float:
    """Net words per minute using correctly typed characters only."""
    if elapsed_seconds <= MIN_SESSION_ELAPSED_S:
        return 0.0
    return (max(0, correct_chars) / 5.0) / (elapsed_seconds / 60.0)


def calculate_chars_per_minute(char_keystrokes: int, elapsed_seconds: float) -> float:
    if elapsed_seconds <= MIN_SESSION_ELAPSED_S:
        return 0.0
    return char_keystrokes / (elapsed_seconds / 60.0)
