"""Session feature, baseline and causal (no-future-leakage) tests."""

from __future__ import annotations

from hcsd.baseline import baseline_deviation_features, compute_baseline
from hcsd.features import extract_causal_character_rows, extract_session_features
from tests.conftest import make_events


def test_session_features_for_correct_typing():
    features = extract_session_features(
        make_events("the cat", interval_ms=200, hold_ms=50),
        reference_text="the cat",
        typed_text="the cat",
        session_id="S1",
        participant_id="P1",
    )
    assert features["typed_chars"] == 7
    assert features["elapsed_seconds"] == 1.2
    assert features["char_accuracy"] == 1.0
    assert features["error_rate"] == 0.0
    assert features["error_count"] == 0
    assert features["gross_wpm"] > 0
    assert features["net_wpm"] > 0
    assert features["hold_duration_mean_ms"] == 50.0
    assert features["provisional"] is False
    assert features["reference_available"] is True
    assert features["dataset_source"] == "real"


def test_free_typing_features_are_provisional_and_none_accuracy():
    features = extract_session_features(
        make_events("hello", interval_ms=200), reference_text=None, typed_text=None
    )
    assert features["provisional"] is True
    assert features["reference_available"] is False
    assert features["char_accuracy"] is None
    assert features["error_rate"] is None
    assert features["net_wpm"] is None


def test_errors_are_measured_for_mistyped_submission():
    features = extract_session_features(
        make_events("the cta", interval_ms=200),
        reference_text="the cat",
        typed_text="the cta",
    )
    assert features["transposition_count"] == 1
    assert features["edit_distance"] == 2
    assert features["char_accuracy"] < 1.0
    assert features["net_wpm"] is not None


def test_causal_character_rows_do_not_use_future_events():
    early = make_events("abc", interval_ms=200, hold_ms=50)
    later = make_events("def", start_ms=50_000, interval_ms=900, hold_ms=200)
    rows_early = extract_causal_character_rows(early)
    rows_with_future = extract_causal_character_rows(early + later)
    assert len(rows_early) == 3
    assert rows_with_future[:3] == rows_early
    assert [row["char"] for row in rows_early] == ["a", "b", "c"]


def test_causal_rows_ignore_final_submission():
    events = make_events("ab", interval_ms=200)
    first = extract_causal_character_rows(events)
    second = extract_causal_character_rows(events)
    assert first == second
    assert all("label" not in row for row in first)


def test_baseline_computation_and_deviations():
    features_one = extract_session_features(
        make_events("the cat", interval_ms=200), reference_text="the cat"
    )
    features_two = extract_session_features(
        make_events("the cat", interval_ms=250), reference_text="the cat"
    )
    baseline = compute_baseline("P1", [features_one, features_two], created_at="2026-01-01T00:00:00Z")
    assert baseline.participant_id == "P1"
    assert baseline.sessions_used == 2
    assert baseline.wpm > 0
    assert baseline.accuracy == 1.0
    assert baseline.feature_medians["iki_mean_ms"] > 0
    assert "iki_mean_ms" in baseline.feature_mads

    slower = extract_session_features(
        make_events("the cat", interval_ms=400), reference_text="the cat"
    )
    deviations = baseline_deviation_features(slower, baseline)
    assert deviations["speed_change_percent"] < 0
    assert deviations["error_rate_change"] == 0.0
    assert deviations["accuracy_degradation"] == 0.0
    assert "iki_mean_ms_zscore" in deviations


def test_baseline_requires_sessions():
    try:
        compute_baseline("P1", [])
    except ValueError as exc:
        assert "baseline session" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_missing_baseline_values_yield_none_not_fabricated():
    baseline = {"wpm": 0, "accuracy": 0.9, "error_rate": 0.1, "pause_p50_ms": None}
    deviations = baseline_deviation_features({}, baseline)
    assert deviations["speed_change_percent"] is None
    assert deviations["accuracy_degradation"] is None
    assert deviations["pause_deviation_ms"] is None
