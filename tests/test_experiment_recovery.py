"""Experiment protocol and provisional recovery assessment tests."""

from __future__ import annotations

from hcsd.config import CONDITIONS
from hcsd.experiment import (
    RecoveryCriteria,
    assess_recovery,
    condition_for_trial,
    generate_condition_order,
    time_to_resume_seconds,
)


def test_condition_order_is_counterbalanced_and_stable():
    order = generate_condition_order("participant-1")
    assert sorted(order) == sorted(CONDITIONS)
    assert len(order) == len(CONDITIONS)
    assert generate_condition_order("participant-1") == order
    assert condition_for_trial("participant-1", 0) == order[0]
    assert condition_for_trial("participant-1", len(CONDITIONS)) == order[0]
    offsets = {generate_condition_order(f"p-{i}")[0] for i in range(30)}
    assert len(offsets) > 1


def test_time_to_resume_handles_missing_and_negative():
    assert time_to_resume_seconds(None, 1000) is None
    assert time_to_resume_seconds(1000, None) is None
    assert time_to_resume_seconds(1000, 2500) == 1.5
    assert time_to_resume_seconds(2000, 1000) == 0.0


def _window(speed: float, acc: float, pause: float = 0.1):
    return {
        "speed_change_percent": speed,
        "accuracy_degradation": acc,
        "pause_after_s": pause,
        "pause_baseline_s": 0.2,
    }


def test_recovery_requires_consecutive_windows():
    windows = [
        _window(-25.0, 0.10),
        _window(-5.0, 0.01),
        _window(2.0, 0.0),
        _window(0.0, 0.0),
    ]
    result = assess_recovery(windows)
    assert result.recovered is True
    assert result.recovery_window == 2
    assert result.consecutive_required == 2
    assert result.censored_at_window == 4
    assert result.windows[0]["within_tolerance"] is False
    assert result.windows[1]["within_tolerance"] is True


def test_recovery_censored_when_never_within_tolerance():
    windows = [_window(-30.0, 0.05), _window(-12.0, 0.01), _window(-20.0, 0.0)]
    result = assess_recovery(windows)
    assert result.recovered is False
    assert result.recovery_window is None
    assert result.censored_at_window == 3


def test_recovery_to_dict_is_json_compatible():
    result = assess_recovery([_window(0.0, 0.0), _window(0.0, 0.0)])
    payload = result.to_dict()
    assert payload["recovered"] is True
    assert payload["criteria"]["speed_tolerance_percent"] == 10.0
    assert isinstance(payload["windows"], list)


def test_custom_criteria_can_disable_consecutive_requirement():
    criteria = RecoveryCriteria(consecutive_windows=1)
    result = assess_recovery([_window(-20.0, 0.0), _window(-1.0, 0.0)], criteria=criteria)
    assert result.recovered is True
    assert result.recovery_window == 2


def test_pause_criterion_is_conservative():
    result = assess_recovery([_window(0.0, 0.0, pause=5.0), _window(0.0, 0.0, pause=5.0)])
    assert result.recovered is False


def test_missing_values_fail_criteria():
    result = assess_recovery([{"speed_change_percent": None, "accuracy_degradation": 0.0}])
    assert result.recovered is False
