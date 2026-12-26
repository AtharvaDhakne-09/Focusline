"""Feature engineering for keystroke sessions and causal real-time inference.

See ``docs/FEATURE_DICTIONARY.md`` for every feature definition, measurement
window and leakage rule.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Iterable, Mapping, Sequence

from .baseline import BaselineProfile, baseline_deviation_features
from .errors import ErrorAnalysis, analyze_errors, summarize_errors
from .keystrokes import (
    KeyEvent,
    calculate_chars_per_minute,
    calculate_gross_wpm,
    calculate_net_wpm,
    is_character_key,
    is_typing_key,
    parse_events,
    process_keystrokes,
)

SHIFT_SYMBOLS = set('~!@#$%^&*()_+{}|:"<>?')


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def _hold_by_event_index(events: Sequence[KeyEvent]) -> dict[int, float]:
    """Map keydown event index to its key hold duration (ms)."""
    queues: dict[str, list[float]] = {}
    for event in events:
        if event.event_type == "keyup":
            queues.setdefault(event.key, []).append(event.timestamp_ms)
    holds: dict[int, float] = {}
    for index, event in enumerate(events):
        if event.event_type != "keydown":
            continue
        queue = queues.get(event.key)
        if not queue:
            continue
        while queue and queue[0] < event.timestamp_ms:
            queue.pop(0)
        if not queue:
            continue
        gap = queue[0] - event.timestamp_ms
        if gap > 60_000:
            continue
        queue.pop(0)
        if 0 <= gap <= 10_000:
            holds[index] = float(gap)
    return holds


def _session_error_features(
    analysis: ErrorAnalysis,
    stats: Any,
) -> dict[str, Any]:
    summary = analysis.summary()
    typed_chars = max(1, stats.typed_chars or stats.char_keystroke_count or 1)
    return {
        "edit_distance": analysis.edit_distance,
        "char_accuracy": _round(analysis.char_accuracy),
        "word_accuracy": _round(analysis.word_accuracy),
        "error_rate": (
            _round(1.0 - analysis.char_accuracy) if analysis.char_accuracy is not None else None
        ),
        "errors_per_100_chars": (
            _round(100.0 * (1.0 - analysis.char_accuracy))
            if analysis.char_accuracy is not None
            else None
        ),
        "word_edit_distance": analysis.word_edit_distance,
        "reference_words": analysis.reference_words,
        "error_count": summary["error_count"],
        "corrected_error_count": summary["corrected_error_count"],
        "uncorrected_error_count": summary["uncorrected_error_count"],
        "insertion_count": summary["insertion_count"],
        "deletion_count": summary["deletion_count"],
        "substitution_count": summary["substitution_count"],
        "transposition_count": summary["transposition_count"],
        "spacing_count": summary["spacing_count"],
        "capitalization_count": summary["capitalization_count"],
        "punctuation_count": summary["punctuation_count"],
        "word_level_count": summary["word_level_count"],
        "error_correction_latency_mean_ms": _round(summary["error_correction_latency_mean_ms"]),
        "error_correction_latency_median_ms": _round(
            summary["error_correction_latency_median_ms"]
        ),
        "corrected_uncorrected_ratio": _round(summary["corrected_uncorrected_ratio"]),
        "consecutive_error_frequency": _round(summary["consecutive_error_frequency"]),
        "error_clustering_max": summary["error_clustering_max"],
        "backspace_frequency": _round(stats.backspace_count / typed_chars),
        "delete_frequency": _round(stats.delete_count / typed_chars),
        "correction_frequency": _round(stats.correction_actions_count / typed_chars),
    }


def extract_session_features(
    raw_events: Iterable[dict[str, Any]] | Sequence[KeyEvent],
    *,
    reference_text: str | None = None,
    typed_text: str | None = None,
    session_id: str | None = None,
    participant_id: str | None = None,
    condition: str | None = None,
    phase: str | None = None,
    task_type: str = "copy_typing",
    interruption: Mapping[str, Any] | None = None,
    baseline: BaselineProfile | Mapping[str, Any] | None = None,
    include_error_objects: bool = False,
) -> dict[str, Any]:
    """Extract the full session-level feature row for one typing session.

    ``raw_events`` may be raw dictionaries or already-parsed ``KeyEvent``
    objects. For free typing (``reference_text is None``) correctness features
    are ``None`` (or marked provisional) rather than invented.
    """
    if isinstance(raw_events, Sequence) and raw_events and isinstance(raw_events[0], KeyEvent):
        parsed_events = list(raw_events)  # type: ignore[arg-type]
        raw_list = [event.as_dict() for event in parsed_events]
    else:
        raw_list = list(raw_events)  # type: ignore[arg-type]
        parsed_events, _ = parse_events(raw_list)

    stats, trace = process_keystrokes(raw_list)
    final_text = typed_text if typed_text is not None else trace.text

    analysis = analyze_errors(
        reference_text,
        final_text,
        parsed_events,
        session_id=session_id,
        participant_id=participant_id,
        condition=condition,
    )

    elapsed = stats.elapsed_seconds
    gross_wpm = calculate_gross_wpm(stats.char_keystroke_count, elapsed)
    if analysis.char_accuracy is not None and reference_text is not None:
        correct_chars = int(round(analysis.char_accuracy * len(reference_text)))
        net_wpm = calculate_net_wpm(correct_chars, elapsed)
    else:
        net_wpm = None
    chars_per_minute = calculate_chars_per_minute(stats.typed_chars, elapsed)
    reference_words = len(reference_text.split()) if reference_text else 0
    mean_word_completion = (
        elapsed / reference_words if reference_words > 0 and elapsed > 0 else None
    )

    features: dict[str, Any] = {
        "session_id": session_id,
        "participant_id": participant_id,
        "condition": condition,
        "phase": phase,
        "task_type": task_type,
        "dataset_source": "real",
        "keystrokes_count": stats.keydown_count,
        "typing_keydown_count": stats.typing_keydown_count,
        "char_keystroke_count": stats.char_keystroke_count,
        "typed_chars": stats.typed_chars,
        "elapsed_seconds": _round(elapsed),
        # Temporal
        "iki_mean_ms": _round(stats.iki_mean_ms),
        "iki_median_ms": _round(stats.iki_median_ms),
        "iki_std_ms": _round(stats.iki_std_ms),
        "iki_min_ms": _round(stats.iki_min_ms),
        "iki_max_ms": _round(stats.iki_max_ms),
        "pause_frequency": _round(stats.pause_frequency),
        "long_pause_frequency": _round(stats.long_pause_frequency),
        "hold_duration_mean_ms": _round(stats.hold_duration_mean_ms),
        "hold_duration_median_ms": _round(stats.hold_duration_median_ms),
        "time_between_words_mean_ms": _round(stats.time_between_words_mean_ms),
        "time_between_words_median_ms": _round(stats.time_between_words_median_ms),
        "pause_p50_ms": _round(stats.pause_p50_ms),
        "pause_p90_ms": _round(stats.pause_p90_ms),
        "pause_iqr_ms": _round(stats.pause_iqr_ms),
        # Performance
        "gross_wpm": _round(gross_wpm),
        "net_wpm": _round(net_wpm),
        "chars_per_minute": _round(chars_per_minute),
        "mean_word_completion_seconds": _round(mean_word_completion),
        # Behavioural
        "rhythm_variability_cv": _round(stats.rhythm_variability_cv),
        "burst_fraction": _round(stats.burst_fraction),
        "burst_mean_length": _round(stats.burst_mean_length),
        "burst_max_length": stats.burst_max_length,
        "backspace_count": stats.backspace_count,
        "delete_count": stats.delete_count,
        "correction_actions_count": stats.correction_actions_count,
        "repeated_correction_count": stats.repeated_correction_count,
        "provisional": analysis.provisional if reference_text is None else False,
        "reference_available": reference_text is not None,
        "issues": stats.issues,
    }
    features.update(_session_error_features(analysis, stats))
    features["reference_length"] = len(reference_text) if reference_text is not None else None

    # Interruption metadata (only fields supplied by the protocol).
    if interruption:
        for key in (
            "interruption_category",
            "interruption_duration_seconds",
            "time_since_interruption_seconds",
            "time_to_resume_seconds",
            "interruption_task_complexity_1_5",
            "interruption_cognitive_demand_1_5",
            "interruption_count",
            "interruption_expectedness",
            "self_reported_cognitive_demand_1_5",
        ):
            features[key] = interruption.get(key)
    else:
        for key in (
            "interruption_category",
            "interruption_duration_seconds",
            "time_since_interruption_seconds",
            "time_to_resume_seconds",
            "interruption_task_complexity_1_5",
            "interruption_cognitive_demand_1_5",
            "interruption_count",
            "interruption_expectedness",
            "self_reported_cognitive_demand_1_5",
        ):
            features[key] = None

    # Baseline deviations (only when a baseline is available).
    if baseline is not None:
        features.update(baseline_deviation_features(features, baseline))

    if include_error_objects:
        features["_error_analysis"] = analysis
    return features


def extract_causal_character_rows(
    raw_events: Iterable[dict[str, Any]] | Sequence[KeyEvent],
    *,
    session_id: str | None = None,
    baseline: BaselineProfile | Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compute causal per-character features for real-time error detection.

    Each returned row corresponds to one character-producing keydown and uses
    only information available at that keydown (no future IKIs, no final text,
    no correction status). The row's ``event_index`` indexes the parsed, sorted
    event list and can be joined with :func:`hcsd.errors.character_labels`.
    """
    if isinstance(raw_events, Sequence) and raw_events and isinstance(raw_events[0], KeyEvent):
        events = list(raw_events)  # type: ignore[arg-type]
    else:
        events, _ = parse_events(raw_events)  # type: ignore[arg-type]

    if not events:
        return []

    holds = _hold_by_event_index(events)
    baseline_iki = None
    if baseline is not None:
        if isinstance(baseline, BaselineProfile):
            baseline_iki = baseline.iki_mean_ms
        else:
            baseline_iki = baseline.get("iki_mean_ms")

    rows: list[dict[str, Any]] = []
    iki_history: deque[float] = deque(maxlen=20)
    recent_keys: deque[str] = deque(maxlen=20)
    last_typing_ts: float | None = None
    previous_hold: float = 0.0
    previous_char: str | None = None
    position_in_word = 0
    first_ts: float | None = None

    for index, event in enumerate(events):
        if event.event_type != "keydown" or not is_typing_key(event.key):
            continue
        if first_ts is None:
            first_ts = event.timestamp_ms
        if last_typing_ts is not None:
            iki = max(0.0, event.timestamp_ms - last_typing_ts)
        else:
            iki = 0.0
        iki_history.append(iki)
        recent_window_5 = list(iki_history)[-5:]

        if is_character_key(event.key):
            char = "\n" if event.key == "Enter" else event.key
            key = event.key
            hold = holds.get(index, 0.0)
            mean_5 = sum(recent_window_5) / len(recent_window_5)
            var_5 = sum((value - mean_5) ** 2 for value in recent_window_5) / len(recent_window_5)
            row = {
                "event_index": index,
                "session_id": session_id,
                "char": char,
                "timestamp_ms": event.timestamp_ms,
                "iki_prev_ms": round(iki, 4),
                "iki_log": round(float(math.log1p(iki)), 4),
                "hold_ms": round(float(hold), 4),
                "prev_hold_ms": round(float(previous_hold), 4),
                "rolling_iki_mean_5_ms": round(mean_5, 4),
                "rolling_iki_std_5_ms": round(var_5 ** 0.5, 4),
                "iki_ratio_to_rolling_ms": round(iki / max(1.0, mean_5), 4),
                "rolling_iki_mean_20_ms": round(
                    sum(iki_history) / len(iki_history), 4
                ),
                "position_in_word": int(position_in_word),
                "prev_char_is_space": int(previous_char == " "),
                "is_space": int(char == " "),
                "is_uppercase": int(char.isupper() or char in SHIFT_SYMBOLS),
                "recent_backspace_count_5": sum(
                    1 for value in list(recent_keys)[-5:] if value == "Backspace"
                ),
                "recent_backspace_count_20": sum(
                    1 for value in recent_keys if value == "Backspace"
                ),
                "time_since_session_start_s": round(
                    max(0.0, (event.timestamp_ms - first_ts) / 1000.0), 4
                ),
                "baseline_iki_mean_ms": round(float(baseline_iki), 4)
                if baseline_iki is not None
                else None,
                "iki_ratio_to_baseline": (
                    round(iki / max(1.0, float(baseline_iki)), 4)
                    if baseline_iki not in (None, 0)
                    else None
                ),
            }
            rows.append(row)
            previous_hold = hold
            if char == " ":
                position_in_word = 0
            else:
                position_in_word += 1
            previous_char = char

        recent_keys.append(event.key)
        last_typing_ts = event.timestamp_ms

    return rows


CAUSAL_FEATURE_NAMES: tuple[str, ...] = (
    "iki_prev_ms",
    "iki_log",
    "hold_ms",
    "prev_hold_ms",
    "rolling_iki_mean_5_ms",
    "rolling_iki_std_5_ms",
    "iki_ratio_to_rolling_ms",
    "rolling_iki_mean_20_ms",
    "position_in_word",
    "prev_char_is_space",
    "is_space",
    "is_uppercase",
    "recent_backspace_count_5",
    "recent_backspace_count_20",
    "time_since_session_start_s",
    "iki_ratio_to_baseline",
)


def causal_feature_vector(row: Mapping[str, Any]) -> list[float]:
    """Return the fixed-order causal feature vector, using 0.0 for missing."""
    values: list[float] = []
    for name in CAUSAL_FEATURE_NAMES:
        raw = row.get(name)
        values.append(0.0 if raw is None else float(raw))
    return values
