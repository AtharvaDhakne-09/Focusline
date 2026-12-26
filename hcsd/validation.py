"""Validation splitters, metrics and statistical analysis.

All model validation is participant-grouped. Preprocessing must live inside
scikit-learn pipelines fitted on training folds only.
"""

from __future__ import annotations

import math
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    median_absolute_error,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut

from .config import RANDOM_STATE

# ---------------------------------------------------------------------------
# Splitters
# ---------------------------------------------------------------------------


def group_kfold_indices(
    groups: Sequence[Any], n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Participant-grouped K-fold indices, capped at the number of groups."""
    unique = len(set(groups))
    if unique < 2:
        raise ValueError("At least two participants are required for grouped CV.")
    splitter = GroupKFold(n_splits=min(n_splits, unique))
    dummy = np.zeros((len(groups), 1))
    return list(splitter.split(dummy, groups=np.asarray(groups)))


def group_shuffle_indices(
    groups: Sequence[Any], test_size: float = 0.2, random_state: int = RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray]:
    """Participant-disjoint train/test split indices."""
    unique = len(set(groups))
    if unique < 2:
        raise ValueError("At least two participants are required for a split.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dummy = np.zeros((len(groups), 1))
    return next(splitter.split(dummy, groups=np.asarray(groups)))


def leave_one_subject_out_indices(groups: Sequence[Any]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) holding out one participant at a time."""
    groups_array = np.asarray(groups)
    splitter = LeaveOneGroupOut()
    dummy = np.zeros((len(groups_array), 1))
    yield from splitter.split(dummy, groups=groups_array)


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.size == 0:
        return {
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "R2": float("nan"),
            "median_absolute_error": float("nan"),
            "p90_absolute_error": float("nan"),
            "n": 0,
        }
    residual = pred - true
    mse = float(np.mean(residual**2))
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(math.sqrt(mse)),
        "R2": float(r2),
        "median_absolute_error": float(median_absolute_error(true, pred)),
        "p90_absolute_error": float(np.quantile(np.abs(residual), 0.90)),
        "n": int(true.size),
    }


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    y_proba: np.ndarray | None = None,
    labels: Sequence[Any] | None = None,
    class_order: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Compute the full classification metric set requested for the study."""
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    label_list = list(labels) if labels is not None else sorted(set(true.tolist()) | set(pred.tolist()))
    if len(true) == 0:
        return {"n": 0}

    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=label_list, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        true, pred, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(true, pred, average="weighted", zero_division=0)
    cm = confusion_matrix(true, pred, labels=label_list)

    false_positive_rates: dict[str, float] = {}
    false_negative_rates: dict[str, float] = {}
    per_class: dict[str, dict[str, float]] = {}
    for index, label in enumerate(label_list):
        tp = cm[index, index]
        fp = int(cm[:, index].sum() - tp)
        fn = int(cm[index, :].sum() - tp)
        tn = int(len(true) - tp - fp - fn)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        false_positive_rates[str(label)] = float(fpr)
        false_negative_rates[str(label)] = float(fnr)
        per_class[str(label)] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "false_positive_rate": float(fpr),
            "false_negative_rate": float(fnr),
        }

    result: dict[str, Any] = {
        "n": int(len(true)),
        "accuracy": float(accuracy_score(true, pred)),
        "precision_macro": float(macro_p),
        "recall_macro": float(macro_r),
        "f1_macro": float(macro_f1),
        "f1_weighted": float(weighted_f1),
        "precision_weighted": float(precision_score(true, pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(true, pred, average="weighted", zero_division=0)),
        "false_positive_rate_macro": float(np.mean(list(false_positive_rates.values()))),
        "false_negative_rate_macro": float(np.mean(list(false_negative_rates.values()))),
        "confusion_matrix": cm.tolist(),
        "labels": [str(label) for label in label_list],
        "per_class": per_class,
        "false_positive_rates": false_positive_rates,
        "false_negative_rates": false_negative_rates,
    }

    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=float)
        classes = list(class_order) if class_order is not None else label_list
        present = [c for c in classes if c in set(true.tolist())]
        if len(present) >= 2 and proba.ndim == 2:
            present_indices = [classes.index(c) for c in present if c in classes]
            y_bin = np.array([[1 if y == c else 0 for c in present] for y in true])
            proba_subset = proba[:, present_indices]
            try:
                roc_auc = roc_auc_score(y_bin, proba_subset, average="macro")
                pr_auc = average_precision_score(y_bin, proba_subset, average="macro")
                result["roc_auc_ovr_macro"] = float(roc_auc)
                result["pr_auc_macro"] = float(pr_auc)
            except ValueError:
                result["roc_auc_ovr_macro"] = None
                result["pr_auc_macro"] = None
            if len(present) == 2:
                try:
                    positive_index = classes.index(present[1]) if present[1] in classes else 1
                    result["roc_auc"] = float(roc_auc_score(y_bin[:, 1], proba[:, positive_index]))
                    result["pr_auc"] = float(
                        average_precision_score(y_bin[:, 1], proba[:, positive_index])
                    )
                    fpr, tpr, _ = roc_curve(y_bin[:, 1], proba[:, positive_index])
                    prec, rec, _ = precision_recall_curve(y_bin[:, 1], proba[:, positive_index])
                    result["_roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
                    result["_pr_curve"] = {"precision": prec.tolist(), "recall": rec.tolist()}
                except ValueError:
                    pass
    return result


def binary_error_detection_metrics(
    y_true_binary: Sequence[int],
    y_pred_binary: Sequence[int],
    y_score: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Binary error-vs-correct metrics including FPR and FNR."""
    true = np.asarray(y_true_binary, dtype=int)
    pred = np.asarray(y_pred_binary, dtype=int)
    tp = int(np.sum((true == 1) & (pred == 1)))
    fp = int(np.sum((true == 0) & (pred == 1)))
    fn = int(np.sum((true == 1) & (pred == 0)))
    tn = int(np.sum((true == 0) & (pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    result: dict[str, Any] = {
        "n": int(true.size),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive_rate": float(recall),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
    }
    if y_score is not None and len(set(true.tolist())) == 2:
        try:
            result["roc_auc"] = float(roc_auc_score(true, y_score))
            result["pr_auc"] = float(average_precision_score(true, y_score))
            fpr_curve, tpr_curve, _ = roc_curve(true, y_score)
            prec_curve, rec_curve, _ = precision_recall_curve(true, y_score)
            result["roc_curve"] = {"fpr": fpr_curve.tolist(), "tpr": tpr_curve.tolist()}
            result["pr_curve"] = {
                "precision": prec_curve.tolist(),
                "recall": rec_curve.tolist(),
            }
        except ValueError:
            pass
    return result


def detection_session_metrics(session_results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Aggregate per-session detection results.

    Each row: ``session_id``, ``tp``, ``fp``, ``fn``, optional ``latency_ms``.
    Reports errors detected per session, false alarms per session and latency.
    """
    if not session_results:
        return {
            "sessions": 0,
            "errors_detected_per_session": 0.0,
            "false_alarms_per_session": 0.0,
            "missed_errors_per_session": 0.0,
            "detection_latency_mean_ms": float("nan"),
            "detection_latency_median_ms": float("nan"),
        }
    n = len(session_results)
    tp = sum(float(row.get("tp", 0)) for row in session_results)
    fp = sum(float(row.get("fp", 0)) for row in session_results)
    fn = sum(float(row.get("fn", 0)) for row in session_results)
    latencies: list[float] = []
    for row in session_results:
        value = row.get("latency_ms")
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            latencies.append(float(value))
    return {
        "sessions": int(n),
        "errors_detected_per_session": tp / n,
        "false_alarms_per_session": fp / n,
        "missed_errors_per_session": fn / n,
        "detection_latency_mean_ms": float(np.mean(latencies)) if latencies else float("nan"),
        "detection_latency_median_ms": float(np.median(latencies)) if latencies else float("nan"),
        "total_tp": int(tp),
        "total_fp": int(fp),
        "total_fn": int(fn),
    }


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    statistic: str = "mean",
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = RANDOM_STATE,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval for a mean or median."""
    clean = np.asarray([float(v) for v in values if v is not None and not np.isnan(float(v))])
    if clean.size == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, clean.size, size=(n_bootstrap, clean.size))
    samples = clean[indices]
    stats_values = samples.mean(axis=1) if statistic == "mean" else np.median(samples, axis=1)
    point = clean.mean() if statistic == "mean" else np.median(clean)
    return {
        "estimate": float(point),
        "ci_low": float(np.quantile(stats_values, alpha / 2)),
        "ci_high": float(np.quantile(stats_values, 1 - alpha / 2)),
        "n": int(clean.size),
    }


def cohens_d_paired(before: Sequence[float], after: Sequence[float]) -> float:
    """Paired Cohen's d (mean difference / SD of differences)."""
    a = np.asarray(before, dtype=float)
    b = np.asarray(after, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if a.size < 2:
        return float("nan")
    diff = b - a
    sd = float(np.std(diff, ddof=1))
    if sd == 0:
        return 0.0 if np.mean(diff) == 0 else float(np.sign(np.mean(diff)) * float("inf"))
    return float(np.mean(diff) / sd)


def rank_biserial_from_wilcoxon(before: Sequence[float], after: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation derived from signed ranks."""
    a = np.asarray(before, dtype=float)
    b = np.asarray(after, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    diff = b[mask] - a[mask]
    diff = diff[diff != 0]
    if diff.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff))
    positive = float(ranks[diff > 0].sum())
    negative = float(ranks[diff < 0].sum())
    total = positive + negative
    return (positive - negative) / total if total else 0.0


def wilcoxon_paired(before: Sequence[float], after: Sequence[float]) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test with effect size."""
    a = np.asarray(before, dtype=float)
    b = np.asarray(after, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if a.size < 2:
        return {"n": int(a.size), "p_value": None, "statistic": None, "effect_size": None}
    try:
        result = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        p_value = float(result.pvalue)
        statistic = float(result.statistic)
    except ValueError:
        p_value = None
        statistic = None
    return {
        "n": int(a.size),
        "mean_before": float(np.mean(a)),
        "mean_after": float(np.mean(b)),
        "mean_difference": float(np.mean(b - a)),
        "p_value": p_value,
        "statistic": statistic,
        "effect_size": float(rank_biserial_from_wilcoxon(a, b)),
        "cohens_d": float(cohens_d_paired(a, b)),
    }


def kruskal_test(samples: Sequence[Sequence[float]]) -> dict[str, Any]:
    groups = [np.asarray([v for v in sample if v is not None and not np.isnan(float(v))], dtype=float) for sample in samples]
    groups = [g for g in groups if g.size > 0]
    if len(groups) < 2:
        return {"n_groups": len(groups), "p_value": None, "statistic": None}
    try:
        result = stats.kruskal(*groups)
        return {"n_groups": len(groups), "p_value": float(result.pvalue), "statistic": float(result.statistic)}
    except ValueError:
        return {"n_groups": len(groups), "p_value": None, "statistic": None}


def friedman_test(samples: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Friedman test for complete repeated-measures blocks (same participants)."""
    arrays = [np.asarray(sample, dtype=float) for sample in samples]
    if len(arrays) < 3:
        return {"n_groups": len(arrays), "p_value": None, "statistic": None}
    length = len(arrays[0])
    if any(len(array) != length for array in arrays) or length < 2:
        return {"n_groups": len(arrays), "p_value": None, "statistic": None}
    try:
        result = stats.friedmanchisquare(*arrays)
        return {"n_groups": len(arrays), "n_blocks": length, "p_value": float(result.pvalue), "statistic": float(result.statistic)}
    except ValueError:
        return {"n_groups": len(arrays), "p_value": None, "statistic": None}


def holm_correction(p_values: Mapping[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni step-down corrected p-values."""
    valid = {key: value for key, value in p_values.items() if value is not None and not math.isnan(value)}
    ordered = sorted(valid.items(), key=lambda item: item[1])
    m = len(ordered)
    corrected: dict[str, float | None] = {key: None for key in p_values}
    running = 0.0
    for index, (key, p_value) in enumerate(ordered):
        adjusted = min(1.0, max(running, (m - index) * p_value))
        running = adjusted
        corrected[key] = adjusted
    return corrected


def paired_condition_comparison(
    before: Sequence[float], after: Sequence[float], *, seed: int = RANDOM_STATE
) -> dict[str, Any]:
    """Comprehensive paired comparison with bootstrap CI and effect size."""
    a = np.asarray(before, dtype=float)
    b = np.asarray(after, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    diff = b - a
    test = wilcoxon_paired(a, b)
    ci = bootstrap_ci(diff.tolist(), statistic="mean", seed=seed)
    return {
        "n": int(diff.size),
        "mean_before": float(np.mean(a)) if a.size else None,
        "mean_after": float(np.mean(b)) if b.size else None,
        "mean_difference": float(np.mean(diff)) if diff.size else None,
        "difference_ci": ci,
        **test,
    }


def repeated_measures_summary(
    frame_rows: Sequence[Mapping[str, Any]],
    *,
    value_key: str,
    condition_key: str = "condition",
    participant_key: str = "participant_id",
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Condition summary, Kruskal-Wallis, and paired control comparisons.

    Rows are trial-level observations. Per-condition descriptive CIs use
    bootstrap; comparisons against the control condition are paired by
    participant when both conditions exist for that participant and are
    corrected with Holm's method.
    """
    from collections import defaultdict

    by_condition: dict[str, list[float]] = defaultdict(list)
    by_participant_condition: dict[tuple[str, str], float] = {}
    for row in frame_rows:
        value = row.get(value_key)
        condition = row.get(condition_key)
        participant = row.get(participant_key)
        if value is None or condition is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(numeric):
            continue
        by_condition[str(condition)].append(numeric)
        if participant is not None:
            by_participant_condition[(str(participant), str(condition))] = numeric

    summaries = {
        condition: {
            "n": len(values),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "ci_mean": bootstrap_ci(values, statistic="mean", seed=seed),
        }
        for condition, values in sorted(by_condition.items())
    }
    kruskal = kruskal_test(list(by_condition.values()))
    control = "No interruption"
    comparisons: dict[str, Any] = {}
    p_values: dict[str, float | None] = {}
    if control in by_condition:
        participants = sorted({p for (p, c) in by_participant_condition if c == control})
        for condition in sorted(by_condition):
            if condition == control:
                continue
            paired = [
                (by_participant_condition[(p, control)], by_participant_condition[(p, condition)])
                for p in participants
                if (p, condition) in by_participant_condition
            ]
            if len(paired) >= 2:
                before = [pair[0] for pair in paired]
                after = [pair[1] for pair in paired]
                comparison = paired_condition_comparison(before, after, seed=seed)
                comparison["control_mean"] = float(np.mean(before))
                comparison["condition_mean"] = float(np.mean(after))
                comparisons[condition] = comparison
                p_values[condition] = comparison.get("p_value")
    corrected = holm_correction(p_values)
    for condition, adjusted in corrected.items():
        if condition in comparisons:
            comparisons[condition]["p_value_holm"] = adjusted
    return {
        "value_key": value_key,
        "by_condition": summaries,
        "kruskal": kruskal,
        "control": control,
        "comparisons_vs_control": comparisons,
    }
