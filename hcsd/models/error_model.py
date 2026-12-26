"""Model A — real-time typing error detection and classification.

Two distinct components are exposed:

1. **Deterministic alignment/correction detector** (:mod:`hcsd.errors`) which
   finds actual character/word errors in submitted text and traces corrected
   errors from the keydown stream. It works on real participant text without
   training.
2. **Causal ML error classifier** trained on per-character keydown features
   using only information available at the keydown (no future IKIs, no final
   text, no correction status). It predicts ``correct`` or an error category.

Deletions (missing characters) produce no keydown and are therefore detected by
alignment only; the ML classifier cannot detect them at keydown time. This
limitation is explicit and not hidden.

Current evaluation uses labelled synthetic keystroke streams (pipeline
validation). Real-participant evaluation is pending real data collection.
"""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ..config import RANDOM_STATE
from ..errors import analyze_errors, character_labels
from ..features import CAUSAL_FEATURE_NAMES, causal_feature_vector, extract_causal_character_rows
from ..keystrokes import process_keystrokes, parse_events
from ..simulation import load_keystroke_dataset
from ..validation import (
    binary_error_detection_metrics,
    classification_metrics,
    detection_session_metrics,
    group_shuffle_indices,
)
from .common import dataset_meta, ensure_columns
from .registry import save_bundle

FIXED_CLASS_ORDER = [
    "correct",
    "insertion",
    "substitution",
    "transposition",
    "capitalization",
    "spacing",
    "punctuation",
    "word_level",
    "deletion",
]


class LinearSVCSoftmax(LinearSVC):
    """LinearSVC exposing uncalibrated softmax scores as ``predict_proba``.

    Scores are monotone transforms of the SVM decision function and are NOT
    probability-calibrated; they are used for ranking (ROC/PR) only. This avoids
    calibration failing on rare error classes in small folds.
    """

    def predict_proba(self, X):  # noqa: N802 - sklearn naming convention
        scores = self.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        exponentiated = np.exp(scores)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def build_character_dataset(
    sessions: Sequence[dict[str, Any]],
    events_by_session: dict[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    """Create one causal feature row per labelled character keydown."""
    # Participant baseline mean IKI from baseline/normal sessions (no post leakage).
    baseline_iki: dict[str, list[float]] = {}
    for session in sessions:
        if session.get("phase") in ("baseline", "normal"):
            events = events_by_session.get(session["session_id"], [])
            if events:
                stats, _ = process_keystrokes(events)
                if stats.iki_mean_ms > 0:
                    baseline_iki.setdefault(session["participant_id"], []).append(
                        stats.iki_mean_ms
                    )
    baseline_mean = {
        participant: float(np.mean(values))
        for participant, values in baseline_iki.items()
    }

    rows: list[dict[str, Any]] = []
    for session in sessions:
        session_id = session["session_id"]
        events = events_by_session.get(session_id, [])
        if not events or not session.get("reference_text"):
            continue
        participant_id = session["participant_id"]
        baseline = {"iki_mean_ms": baseline_mean.get(participant_id)}
        causal_rows = extract_causal_character_rows(
            events, session_id=session_id, baseline=baseline
        )
        labels = character_labels(session["reference_text"], events)
        label_map = {label["event_index"]: label for label in labels}
        for row in causal_rows:
            label = label_map.get(row["event_index"])
            if label is None:
                continue
            record = {
                "session_id": session_id,
                "participant_id": participant_id,
                "condition": session.get("condition"),
                "phase": session.get("phase"),
                "anomaly": bool(session.get("anomaly", False)),
                "event_index": row["event_index"],
                "char": row["char"],
                "label": label["label"],
                "operation": label["operation"],
                "corrected": bool(label["corrected"]),
                "position": int(label["position"]),
            }
            vector = causal_feature_vector(row)
            for name, value in zip(CAUSAL_FEATURE_NAMES, vector):
                record[name] = value
            record["baseline_iki_mean_ms"] = 0.0 if baseline["iki_mean_ms"] is None else float(baseline["iki_mean_ms"])
            rows.append(record)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No labelled causal character rows could be built.")
    return frame


def candidate_models() -> dict[str, Pipeline]:
    preprocessing = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    return {
        "logistic_regression": Pipeline(
            preprocessing
            + [
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "linear_svm": Pipeline(
            preprocessing
            + [
                (
                    "model",
                    LinearSVCSoftmax(class_weight="balanced", random_state=RANDOM_STATE),
                )
            ]
        ),
    }


def _aligned_proba(pipeline: Pipeline, X: pd.DataFrame, classes: list[str]) -> np.ndarray:
    raw = pipeline.predict_proba(X)
    model_classes = list(pipeline.named_steps["model"].classes_)
    aligned = np.zeros((raw.shape[0], len(classes)))
    for column, label in enumerate(model_classes):
        if label in classes:
            aligned[:, classes.index(label)] = raw[:, column]
    return aligned


def evaluate_alignment_detector(
    sessions: Sequence[dict[str, Any]],
    events_by_session: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compare the deterministic alignment/correction detector to synthetic ground truth.

    Ground truth is injected simulated errors, which are not real participant
    labels. This evaluates the detector implementation (pipeline validation).
    """
    session_rows: list[dict[str, Any]] = []
    total_tp = total_fp = total_fn = 0
    for session in sessions:
        session_id = session["session_id"]
        events = events_by_session.get(session_id, [])
        if not events:
            continue
        analysis = analyze_errors(
            session["reference_text"],
            session["submitted_text"],
            events,
            session_id=session_id,
            participant_id=session["participant_id"],
            condition=session.get("condition"),
        )
        detected_uncorrected = [r for r in analysis.records if r.correction_status == "uncorrected"]
        detected_corrected = [r for r in analysis.records if r.correction_status == "corrected"]
        ground_truth = session.get("ground_truth_errors", [])
        gt_uncorrected = [e for e in ground_truth if not e.get("corrected")]
        gt_corrected = [e for e in ground_truth if e.get("corrected")]

        # Match uncorrected errors by position (with +/-1 tolerance for alignment ambiguity).
        def match(detected: list[Any], expected: list[dict[str, Any]]) -> tuple[int, int, int]:
            used: set[int] = set()
            tp = 0
            for record in detected:
                for index, item in enumerate(expected):
                    if index in used:
                        continue
                    if abs(int(record.position) - int(item.get("position", -999))) <= 1:
                        used.add(index)
                        tp += 1
                        break
            return tp, len(detected) - tp, len(expected) - tp

        tp_u, fp_u, fn_u = match(detected_uncorrected, gt_uncorrected)
        tp_c, fp_c, fn_c = match(detected_corrected, gt_corrected)
        tp = tp_u + tp_c
        fp = fp_u + fp_c
        fn = fn_u + fn_c
        total_tp += tp
        total_fp += fp
        total_fn += fn

        latencies = [
            record.correction_latency_ms
            for record in detected_corrected
            if record.correction_latency_ms is not None
        ]
        session_end_ms = max(float(event["timestamp_ms"]) for event in events)
        uncorrected_latencies = [
            max(0.0, session_end_ms - float(record.detection_timestamp_ms))
            for record in detected_uncorrected
            if record.detection_timestamp_ms is not None
        ]
        session_rows.append(
            {
                "session_id": session_id,
                "participant_id": session["participant_id"],
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "latency_ms": float(np.mean(latencies)) if latencies else None,
                "uncorrected_detection_latency_ms": (
                    float(np.mean(uncorrected_latencies)) if uncorrected_latencies else None
                ),
            }
        )

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    corrected_rows = [
        {
            "session_id": row["session_id"],
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "latency_ms": row["latency_ms"],
        }
        for row in session_rows
        if row["latency_ms"] is not None
    ]
    return {
        "error_level": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "by_session": detection_session_metrics(session_rows),
        "corrected_error_latency": detection_session_metrics(corrected_rows),
        "label_source": "injected synthetic errors (not human ground truth)",
    }


def train_error_model(
    output_dir: Path,
    *,
    sessions: Sequence[dict[str, Any]] | None = None,
    events_by_session: dict[str, list[dict[str, Any]]] | None = None,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    if sessions is None or events_by_session is None:
        from ..config import SYNTHETIC_KEYSTROKE_DIR

        sessions, events_by_session, _ = load_keystroke_dataset(SYNTHETIC_KEYSTROKE_DIR)
    frame = build_character_dataset(sessions, events_by_session)
    ensure_columns(frame, list(CAUSAL_FEATURE_NAMES), "character dataset")

    participants = sorted(frame["participant_id"].unique())
    train_idx, test_idx = group_shuffle_indices(participants, test_size=0.25, random_state=seed)
    train_participants = set(np.asarray(participants)[train_idx].tolist())
    test_participants = set(np.asarray(participants)[test_idx].tolist())
    train_df = frame[frame["participant_id"].isin(train_participants)].reset_index(drop=True)
    test_df = frame[frame["participant_id"].isin(test_participants)].reset_index(drop=True)

    observed_classes = [c for c in FIXED_CLASS_ORDER if c in set(train_df["label"].unique())]
    extra_classes = sorted(set(train_df["label"].unique()) - set(observed_classes))
    classes = observed_classes + extra_classes

    X_train = train_df[list(CAUSAL_FEATURE_NAMES)].astype(float)
    y_train = train_df["label"]
    X_test = test_df[list(CAUSAL_FEATURE_NAMES)].astype(float)
    y_test = test_df["label"]

    cv_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    n_splits = min(5, train_df["participant_id"].nunique())
    splitter = GroupKFold(n_splits=n_splits)
    for name, pipeline in candidate_models().items():
        fold_f1: list[float] = []
        for fit_idx, val_idx in splitter.split(X_train, y_train, groups=train_df["participant_id"]):
            fold_model = copy.deepcopy(pipeline)
            fold_model.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            pred = fold_model.predict(X_train.iloc[val_idx])
            fold_f1.append(
                float(
                    f1_score(
                        y_train.iloc[val_idx],
                        pred,
                        average="macro",
                        labels=sorted(set(y_train.iloc[val_idx].tolist()) | set(pred.tolist())),
                        zero_division=0,
                    )
                )
            )
        cv_row = {
            "model": name,
            "cv_macro_f1": float(np.mean(fold_f1)),
            "cv_macro_f1_std": float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else 0.0,
            "folds": n_splits,
        }
        cv_rows.append(cv_row)
        if best is None or cv_row["cv_macro_f1"] > best["cv_macro_f1"]:
            best = {**cv_row, "pipeline": pipeline, "model": name}

    assert best is not None
    final_model = best["pipeline"]
    final_model.fit(X_train, y_train)
    test_pred = final_model.predict(X_test)
    test_proba = _aligned_proba(final_model, X_test, classes)

    test_metrics = classification_metrics(
        y_test,
        test_pred,
        y_proba=test_proba,
        labels=classes,
        class_order=classes,
    )
    train_pred = final_model.predict(X_train)
    train_metrics = classification_metrics(y_train, train_pred, labels=classes)

    correct_index = classes.index("correct") if "correct" in classes else None
    error_score = (
        1.0 - test_proba[:, correct_index] if correct_index is not None else np.zeros(len(test_df))
    )
    y_test_binary = (y_test != "correct").astype(int).to_numpy()
    pred_binary = (test_pred != "correct").astype(int)
    binary_argmax = binary_error_detection_metrics(y_test_binary, pred_binary, error_score)
    binary_threshold = binary_error_detection_metrics(
        y_test_binary, (error_score >= 0.5).astype(int), error_score
    )

    # Per-session real-time detection metrics.
    eval_frame = test_df.copy()
    eval_frame["predicted_label"] = test_pred
    eval_frame["error_probability"] = error_score
    for index, label in enumerate(classes):
        eval_frame[f"proba_{label}"] = test_proba[:, index]
    session_rows_argmax: list[dict[str, Any]] = []
    session_rows_threshold: list[dict[str, Any]] = []
    for session_id, group in eval_frame.groupby("session_id"):
        true_error = (group["label"] != "correct").to_numpy()
        pred_error_argmax = (group["predicted_label"] != "correct").to_numpy()
        pred_error_threshold = (group["error_probability"] >= 0.5).to_numpy()
        for target_list, pred_error in (
            (session_rows_argmax, pred_error_argmax),
            (session_rows_threshold, pred_error_threshold),
        ):
            target_list.append(
                {
                    "session_id": session_id,
                    "tp": int(np.sum(true_error & pred_error)),
                    "fp": int(np.sum(~true_error & pred_error)),
                    "fn": int(np.sum(true_error & ~pred_error)),
                    "latency_ms": 0.0,  # prediction at keydown by construction
                }
            )
    real_time_detection = {
        "argmax": detection_session_metrics(session_rows_argmax),
        "threshold_0_5": detection_session_metrics(session_rows_threshold),
        "latency_definition": "Model prediction is made at the character keydown; causal detection latency is 0 ms by construction",
    }

    # Permutation importance on a bounded stratified subsample of held-out rows.
    rng = np.random.default_rng(seed)
    if len(X_test) > 3000:
        sample_idx = rng.choice(len(X_test), size=3000, replace=False)
        X_explain = X_test.iloc[sample_idx]
        y_explain = y_test.iloc[sample_idx]
    else:
        X_explain, y_explain = X_test, y_test
    importance = permutation_importance(
        final_model,
        X_explain,
        y_explain,
        scoring="f1_macro",
        n_repeats=3,
        random_state=seed,
        n_jobs=-1,
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": list(CAUSAL_FEATURE_NAMES),
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    alignment_detector = evaluate_alignment_detector(sessions, events_by_session)

    output_dir.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(output_dir / "cv_results.csv", index=False)
    eval_frame[
        [
            "session_id",
            "participant_id",
            "condition",
            "event_index",
            "char",
            "label",
            "predicted_label",
            "error_probability",
            "corrected",
            "position",
        ]
    ].to_csv(output_dir / "predictions.csv", index=False)

    metrics = {
        "selected": {
            "model": best["model"],
            "cv_macro_f1": best["cv_macro_f1"],
            "cv_macro_f1_std": best["cv_macro_f1_std"],
        },
        "label_distribution_train": {str(k): int(v) for k, v in Counter(y_train).items()},
        "label_distribution_test": {str(k): int(v) for k, v in Counter(y_test).items()},
        "test_multiclass": test_metrics,
        "train_multiclass": train_metrics,
        "test_binary_error_detection": {
            "argmax": binary_argmax,
            "threshold_0_5": binary_threshold,
        },
        "real_time_detection": real_time_detection,
        "alignment_detector_synthetic_validation": alignment_detector,
        "cv": cv_rows,
        "feature_importance_top10": importance_df.head(10).to_dict(orient="records"),
        "limitations": [
            "Deletions produce no keydown; only the alignment detector can find them.",
            "ML evaluation uses synthetic injected errors, not human ground truth.",
            "For free typing without a reference text, correctness labels are provisional.",
        ],
    }
    feature_schema = {
        "model_name": "error_classifier",
        "features": list(CAUSAL_FEATURE_NAMES),
        "classes": classes,
        "causal": True,
        "label_source": "hcsd.errors.character_labels (reference alignment + correction trace)",
        "prediction_point": "character keydown",
    }
    metadata = {
        "dataset": dataset_meta(
            synthetic=True,
            source="data/synthetic/keystroke_sim (simulated keystroke streams with injected errors)",
            extra={
                "train_participants": len(train_participants),
                "test_participants": len(test_participants),
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "human_empirical_evidence": False,
            },
        ),
        "validation": "participant-disjoint 75/25 split + participant-grouped GroupKFold CV",
        "evaluation_status": "synthetic_pipeline_validation_only",
        "real_data_evaluation": "pending",
        "deterministic_detector": "hcsd.errors alignment + correction trace (works on real data without training)",
        "random_state": seed,
    }
    save_bundle(
        output_dir,
        model_name="error_classifier",
        models={"error_classifier": final_model},
        metadata=metadata,
        feature_schema=feature_schema,
        metrics=metrics,
        predictions=None,
    )
    return metrics
