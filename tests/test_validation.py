"""Participant-level validation, metrics and statistics tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hcsd.validation import (
    binary_error_detection_metrics,
    bootstrap_ci,
    classification_metrics,
    detection_session_metrics,
    group_kfold_indices,
    group_shuffle_indices,
    holm_correction,
    leave_one_subject_out_indices,
    regression_metrics,
)


def test_group_splits_have_no_participant_overlap():
    groups = [f"P{i // 3}" for i in range(30)]
    for train_idx, test_idx in group_kfold_indices(groups, n_splits=5):
        train_groups = {groups[i] for i in train_idx}
        test_groups = {groups[i] for i in test_idx}
        assert train_groups.isdisjoint(test_groups)
        assert train_idx.size + test_idx.size == len(groups)

    train_idx, test_idx = group_shuffle_indices(groups, test_size=0.2, random_state=7)
    assert {groups[i] for i in train_idx}.isdisjoint({groups[i] for i in test_idx})


def test_loso_holds_out_exactly_one_participant():
    groups = ["A", "A", "B", "B", "C"]
    folds = list(leave_one_subject_out_indices(groups))
    assert len(folds) == 3
    for train_idx, test_idx in folds:
        held = {groups[i] for i in test_idx}
        assert len(held) == 1
        assert set(groups[i] for i in train_idx).isdisjoint(held)
        assert test_idx.size == groups.count(next(iter(held)))


def test_grouped_folds_require_two_participants():
    try:
        group_kfold_indices(["A", "A"], n_splits=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for a single group")


def test_regression_metrics_and_perfect_prediction():
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["MAE"] == 0.0
    assert metrics["R2"] == 1.0
    imperfect = regression_metrics([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert math.isnan(imperfect["R2"])


def test_classification_metrics_include_macro_and_per_class():
    y_true = ["a", "b", "a", "b", "a"]
    y_pred = ["a", "b", "b", "b", "a"]
    metrics = classification_metrics(y_true, y_pred, labels=["a", "b"])
    assert metrics["accuracy"] == 0.8
    assert 0.0 <= metrics["f1_macro"] <= 1.0
    assert metrics["f1_weighted"] >= metrics["f1_macro"]
    assert metrics["per_class"]["a"]["recall"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["a"]["precision"] == 1.0
    assert metrics["per_class"]["b"]["recall"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 1], [0, 2]]


def test_binary_error_detection_metrics():
    metrics = binary_error_detection_metrics(
        [0, 0, 0, 1, 1], [0, 1, 1, 1, 1], y_score=[0.1, 0.7, 0.6, 0.9, 0.8]
    )
    assert metrics["tp"] == 2
    assert metrics["fp"] == 2
    assert metrics["tn"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["false_positive_rate"] == 2 / 3
    assert metrics["roc_auc"] == 1.0


def test_detection_session_metrics_aggregates_per_session():
    metrics = detection_session_metrics(
        [
            {"session_id": "s1", "tp": 2, "fp": 1, "fn": 0, "latency_ms": 300},
            {"session_id": "s2", "tp": 0, "fp": 1, "fn": 2, "latency_ms": 500},
        ]
    )
    assert metrics["sessions"] == 2
    assert metrics["errors_detected_per_session"] == 1.0
    assert metrics["false_alarms_per_session"] == 1.0
    assert metrics["missed_errors_per_session"] == 1.0
    assert metrics["detection_latency_mean_ms"] == 400.0
    assert metrics["total_tp"] == 2


def test_holm_correction_is_monotonic_and_bounded():
    corrected = holm_correction({"a": 0.01, "b": 0.04, "c": 0.5, "d": None})
    assert corrected["a"] == 0.03
    assert corrected["b"] == 0.08
    assert corrected["c"] == 0.5
    assert corrected["d"] is None


def test_bootstrap_ci_brackets_estimate():
    result = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_bootstrap=500, seed=42)
    assert result["estimate"] == 3.0
    assert result["ci_low"] <= result["estimate"] <= result["ci_high"]
    assert result["n"] == 5
    empty = bootstrap_ci([])
    assert math.isnan(empty["estimate"])
