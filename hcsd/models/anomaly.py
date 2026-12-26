"""Model E — anomaly detection relative to a participant's own baseline.

An anomaly is flagged as *unusual typing behaviour*, not automatically labelled
as an interruption-induced error. Candidate detectors:

- Isolation Forest (population reference distribution)
- One-Class SVM (population reference distribution)
- Statistical robust z-score detector using the participant's baseline medians
  and MADs

Evaluation uses the labelled synthetic keystroke streams (held-out simulated
participants; anomalous vs non-anomalous post sessions). Real evaluation is
pending real participant data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from ..baseline import compute_baseline
from ..config import RANDOM_STATE
from ..features import extract_session_features
from ..simulation import load_keystroke_dataset
from ..validation import binary_error_detection_metrics, group_kfold_indices
from .common import dataset_meta, ensure_columns
from .registry import save_bundle

ABSOLUTE_FEATURES: list[str] = [
    "iki_mean_ms",
    "iki_std_ms",
    "iki_median_ms",
    "pause_p50_ms",
    "pause_p90_ms",
    "pause_frequency",
    "long_pause_frequency",
    "rhythm_variability_cv",
    "hold_duration_mean_ms",
    "burst_fraction",
    "net_wpm",
    "char_accuracy",
    "error_rate",
    "correction_frequency",
    "backspace_frequency",
]
DEVIATION_FEATURES: list[str] = [
    "speed_change_percent",
    "accuracy_degradation",
    "error_rate_change",
    "pause_deviation_ms",
    "iki_rhythm_deviation",
    "iki_mean_ms_zscore",
    "iki_std_ms_zscore",
    "pause_p50_ms_zscore",
    "pause_p90_ms_zscore",
    "rhythm_variability_cv_zscore",
    "correction_frequency_zscore",
]
MODEL_FEATURES: list[str] = ABSOLUTE_FEATURES + DEVIATION_FEATURES


def build_keystroke_session_table(
    sessions: Sequence[dict[str, Any]],
    events_by_session: dict[str, list[dict[str, Any]]],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compute session features for every synthetic keystroke session."""
    # First pass: raw session features without baseline.
    raw_features: dict[str, dict[str, Any]] = {}
    for session in sessions:
        session_id = session["session_id"]
        events = events_by_session.get(session_id, [])
        if not events:
            continue
        features = extract_session_features(
            events,
            reference_text=session.get("reference_text"),
            typed_text=session.get("submitted_text"),
            session_id=session_id,
            participant_id=session.get("participant_id"),
            condition=session.get("condition"),
            phase=session.get("phase"),
            interruption=session.get("interruption"),
        )
        features["anomaly"] = bool(session.get("anomaly", False))
        features["severity"] = float(session.get("severity", 0.0))
        raw_features[session_id] = features

    # Second pass: per-participant baseline from baseline/normal phases.
    baselines: dict[str, dict[str, Any]] = {}
    by_participant: dict[str, list[dict[str, Any]]] = {}
    for session in sessions:
        if session["session_id"] not in raw_features:
            continue
        if session.get("phase") in ("baseline", "normal"):
            by_participant.setdefault(session["participant_id"], []).append(
                raw_features[session["session_id"]]
            )
    for participant_id, rows in by_participant.items():
        profile = compute_baseline(participant_id, rows)
        baselines[participant_id] = profile.to_dict()

    rows: list[dict[str, Any]] = []
    for session in sessions:
        session_id = session["session_id"]
        if session_id not in raw_features:
            continue
        features = raw_features[session_id]
        base = baselines.get(session.get("participant_id"))
        if base:
            from ..baseline import baseline_deviation_features

            features.update(baseline_deviation_features(features, base))
        rows.append(features)
    return pd.DataFrame(rows), baselines


def statistical_anomaly_score(
    row: dict[str, Any], baseline: dict[str, Any], threshold: float = 3.5
) -> dict[str, Any]:
    """Robust z-score detector against a participant's own baseline."""
    from ..baseline import baseline_deviation_features

    deviations = baseline_deviation_features(row, baseline)
    z_keys = [key for key in deviations if key.endswith("_zscore")]
    absolute_max = 0.0
    if not z_keys:
        # Baseline profile may lack medians/mads (e.g. single session) -> use deviation fields.
        z_values: list[float] = []
    else:
        z_values = [abs(float(deviations[key])) for key in z_keys if deviations[key] is not None]
    absolute_max = max(z_values) if z_values else 0.0
    return {
        "anomaly_score": float(absolute_max),
        "is_anomaly": bool(absolute_max > threshold),
        "threshold": threshold,
    }


def anomaly_features_to_matrix(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    ensure_columns(frame, MODEL_FEATURES, "anomaly features")
    return frame[MODEL_FEATURES].astype(float)


def train_anomaly_model(
    sessions: Sequence[dict[str, Any]],
    events_by_session: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    *,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    table, baselines = build_keystroke_session_table(sessions, events_by_session)
    if table.empty:
        raise ValueError("No keystroke sessions available for anomaly training.")

    reference = table[table["phase"].isin(["baseline", "normal"])].copy()
    post = table[table["phase"] == "post"].copy()
    if reference.empty or post.empty:
        raise ValueError("Need baseline/normal and post sessions for anomaly evaluation.")
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_frame = post.reset_index(drop=True).copy()
    y_true = eval_frame["anomaly"].astype(int).to_numpy()
    participant_folds = group_kfold_indices(
        eval_frame["participant_id"], n_splits=min(5, eval_frame["participant_id"].nunique())
    )

    iso_scores = np.zeros(len(eval_frame))
    iso_pred = np.zeros(len(eval_frame), dtype=int)
    svm_scores = np.zeros(len(eval_frame))
    svm_pred = np.zeros(len(eval_frame), dtype=int)

    for fit_idx, val_idx in participant_folds:
        val_participants = set(eval_frame.iloc[val_idx]["participant_id"].tolist())
        fold_reference = reference[~reference["participant_id"].isin(val_participants)].copy()
        preprocess = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        fit_matrix = preprocess.fit_transform(anomaly_features_to_matrix(fold_reference))
        fit_matrix = scaler.fit_transform(fit_matrix)
        eval_matrix = scaler.transform(
            preprocess.transform(anomaly_features_to_matrix(eval_frame.iloc[val_idx]))
        )

        isolation = IsolationForest(
            n_estimators=300,
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        )
        isolation.fit(fit_matrix)
        # Threshold at the 95th percentile of reference-session anomaly scores
        # (controls the alarm rate without using post-session labels).
        iso_threshold = float(np.quantile(-isolation.decision_function(fit_matrix), 0.95))
        iso_scores[val_idx] = -isolation.decision_function(eval_matrix)
        iso_pred[val_idx] = (iso_scores[val_idx] > iso_threshold).astype(int)

        ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
        ocsvm.fit(fit_matrix)
        svm_threshold = float(np.quantile(-ocsvm.decision_function(fit_matrix), 0.95))
        svm_scores[val_idx] = -ocsvm.decision_function(eval_matrix)
        svm_pred[val_idx] = (svm_scores[val_idx] > svm_threshold).astype(int)

    # Statistical participant-level detector (no training; uses each participant's own baseline).
    stat_scores: list[float] = []
    stat_pred: list[int] = []
    for _, row in eval_frame.iterrows():
        baseline = baselines.get(str(row["participant_id"]), {})
        result = statistical_anomaly_score(row.to_dict(), baseline, threshold=3.5)
        stat_scores.append(result["anomaly_score"])
        stat_pred.append(int(result["is_anomaly"]))
    stat_scores_array = np.asarray(stat_scores)

    # Final deployment artifacts fitted on all reference sessions.
    preprocess = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    fit_matrix = preprocess.fit_transform(anomaly_features_to_matrix(reference))
    fit_matrix = scaler.fit_transform(fit_matrix)
    final_isolation = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    ).fit(fit_matrix)
    final_ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(fit_matrix)

    metrics_by_model = {
        "isolation_forest": binary_error_detection_metrics(y_true, iso_pred, iso_scores),
        "one_class_svm": binary_error_detection_metrics(y_true, svm_pred, svm_scores),
        "statistical_robust_z": binary_error_detection_metrics(
            y_true, np.asarray(stat_pred), stat_scores_array
        ),
    }
    # Select the detector with highest PR-AUC (synthetic validation only).
    selected_name = max(
        metrics_by_model,
        key=lambda name: metrics_by_model[name].get("pr_auc", 0.0) or 0.0,
    )

    predictions = eval_frame[
        ["session_id", "participant_id", "condition", "anomaly", "severity"]
    ].copy()
    predictions["isolation_forest_score"] = iso_scores
    predictions["isolation_forest_prediction"] = iso_pred
    predictions["one_class_svm_score"] = svm_scores
    predictions["one_class_svm_prediction"] = svm_pred
    predictions["statistical_score"] = stat_scores_array
    predictions["statistical_prediction"] = stat_pred
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    feature_schema = {
        "model_name": "anomaly",
        "features": MODEL_FEATURES,
        "absolute_features": ABSOLUTE_FEATURES,
        "deviation_features": DEVIATION_FEATURES,
        "selected_model": selected_name,
        "statistical_threshold": 3.5,
        "binary_threshold": "95th percentile of reference-session anomaly scores (Isolation Forest / One-Class SVM); fixed 3.5 robust-z for statistical detector",
        "threshold_free_metrics": "ROC-AUC and PR-AUC are threshold-free and more informative than fixed-threshold F1 when positives are rare",
    }
    metrics = {
        "selected": selected_name,
        "by_model": metrics_by_model,
        "evaluation": {
            "cross_validation": "participant-grouped GroupKFold (5 folds); out-of-fold scores on all post sessions",
            "fold_count": len(participant_folds),
            "reference_sessions_for_final_fit": int(len(reference)),
            "evaluation_sessions": int(len(eval_frame)),
            "positive_anomaly_sessions": int(y_true.sum()),
            "negative_sessions": int((y_true == 0).sum()),
            "label_definition": "synthetic simulator anomaly flag (strongly slowed and error-elevated sessions); NOT proof of interruption causation",
        },
        "note": "An anomaly flag means unusual behaviour relative to baseline/population reference; it is not an interruption-induced error diagnosis. Only 16 synthetic positive anomaly sessions exist, so uncertainty is substantial.",
    }
    metadata = {
        "dataset": dataset_meta(
            synthetic=True,
            source="data/synthetic/keystroke_sim (simulated keystroke streams)",
            extra={"human_empirical_evidence": False},
        ),
        "validation": "participant-grouped GroupKFold out-of-fold evaluation; final artifacts fitted on all reference sessions",
        "evaluation_status": "synthetic_pipeline_validation_only",
        "real_data_evaluation": "pending",
        "random_state": seed,
    }
    pipeline_bundle = {
        "isolation_forest": Pipeline(
            [
                ("imputer", preprocess),
                ("scaler", scaler),
                ("model", final_isolation),
            ]
        ),
        "one_class_svm": Pipeline(
            [
                ("imputer", preprocess),
                ("scaler", scaler),
                ("model", final_ocsvm),
            ]
        ),
    }
    # Preprocessing is already fitted; the pipeline is ready for direct inference.
    save_bundle(
        output_dir,
        model_name="anomaly",
        models=pipeline_bundle,
        metadata=metadata,
        feature_schema=feature_schema,
        metrics=metrics,
        predictions=predictions,
    )
    return metrics
