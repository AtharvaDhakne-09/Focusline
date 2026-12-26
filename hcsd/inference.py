"""Inference helpers connecting v2 model artifacts to the research API.

All prediction functions require explicit versioned bundles loaded through
:mod:`hcsd.models.registry`. No silent fallback to legacy artifacts occurs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .baseline import BaselineProfile, baseline_deviation_features
from .config import MODEL_OUTPUT_DIR
from .errors import analyze_errors, character_labels
from .features import (
    CAUSAL_FEATURE_NAMES,
    causal_feature_vector,
    extract_causal_character_rows,
    extract_session_features,
)
from .models.anomaly import MODEL_FEATURES as ANOMALY_FEATURES, statistical_anomaly_score
from .models.common import ensure_columns
from .models.impact import aligned_proba
from .models.registry import load_bundle

MODEL_KEYS: tuple[str, ...] = (
    "error_classifier",
    "degradation",
    "impact",
    "recovery",
    "anomaly",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating,)):
        return _json_safe(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def load_v2_bundles(models_dir: Path | str = MODEL_OUTPUT_DIR) -> dict[str, dict[str, Any]]:
    """Load every v2 bundle. Raises ``ModelLoadError`` on missing/corrupt artifacts."""
    root = Path(models_dir)
    return {key: load_bundle(root / key, expected_model_name=key) for key in MODEL_KEYS}


def bundle_overview(bundles: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    overview: list[dict[str, Any]] = []
    for key, bundle in bundles.items():
        meta = bundle.get("metadata", {})
        overview.append(
            {
                "model_key": key,
                "model_name": meta.get("model_name"),
                "model_version": meta.get("model_version"),
                "schema_version": meta.get("schema_version"),
                "trained_at": meta.get("trained_at"),
                "synthetic": meta.get("dataset", {}).get("synthetic"),
                "dataset_source": meta.get("dataset", {}).get("source"),
                "evaluation_status": meta.get("evaluation_status"),
                "real_data_evaluation": meta.get("real_data_evaluation"),
                "validation": meta.get("validation"),
            }
        )
    return overview


def _baseline_dict(baseline: BaselineProfile | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if baseline is None:
        return None
    if isinstance(baseline, BaselineProfile):
        return baseline.to_dict()
    return dict(baseline)


def _anomaly_prediction(
    bundle: dict[str, Any],
    features: dict[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    deviations = baseline_deviation_features(features, baseline)
    row = {**features, **deviations}
    frame = pd.DataFrame([{name: row.get(name) for name in ANOMALY_FEATURES}])
    frame = frame.astype(float)
    models = bundle["models"]
    schema = bundle["feature_schema"]
    result: dict[str, Any] = {
        "available": True,
        "note": "Anomaly means unusual typing behaviour relative to baseline; it is not proof of an interruption-caused error.",
        "warning_threshold_note": "Isolation Forest and One-Class SVM use the saved models; statistical detector uses a fixed robust-z threshold on baseline deviations.",
    }
    iso = models.get("isolation_forest")
    if iso is not None:
        score = float(-iso.decision_function(frame)[0])
        prediction = bool(iso.predict(frame)[0] == -1)
        result["isolation_forest"] = {"score": score, "is_anomaly": prediction}
    ocsvm = models.get("one_class_svm")
    if ocsvm is not None:
        score = float(-ocsvm.decision_function(frame)[0])
        prediction = bool(ocsvm.predict(frame)[0] == -1)
        result["one_class_svm"] = {"score": score, "is_anomaly": prediction}
    stat = statistical_anomaly_score(
        row, dict(baseline), threshold=float(schema.get("statistical_threshold", 3.5))
    )
    result["statistical_robust_z"] = stat
    result["selected_model"] = schema.get("selected_model")
    flag_keys = [
        key
        for key in ("isolation_forest", "one_class_svm", "statistical_robust_z")
        if key in result and isinstance(result[key], dict) and "is_anomaly" in result[key]
    ]
    result["flagged_any"] = any(bool(result[key]["is_anomaly"]) for key in flag_keys)
    return result


def _error_classifier_predictions(
    bundle: dict[str, Any],
    raw_events: Sequence[dict[str, Any]],
    reference_text: str,
    *,
    session_id: str | None,
    baseline: Mapping[str, Any] | None,
) -> dict[str, Any]:
    model = bundle["models"]["error_classifier"]
    schema = bundle["feature_schema"]
    classes = list(schema["classes"])
    baseline_iki = baseline.get("iki_mean_ms") if baseline else None
    rows = extract_causal_character_rows(
        raw_events,
        session_id=session_id,
        baseline={"iki_mean_ms": baseline_iki} if baseline_iki is not None else None,
    )
    if not rows:
        return {"available": True, "predictions": [], "summary": {"characters": 0}}
    labels = {item["event_index"]: item for item in character_labels(reference_text, raw_events)}
    X = pd.DataFrame(
        [causal_feature_vector(row) for row in rows], columns=list(CAUSAL_FEATURE_NAMES)
    )
    predicted = model.predict(X)
    proba = model.predict_proba(X)
    model_classes = list(model.named_steps["model"].classes_)
    aligned = np.zeros((len(rows), len(classes)))
    for column, label in enumerate(model_classes):
        if label in classes:
            aligned[:, classes.index(label)] = proba[:, column]
    correct_index = classes.index("correct") if "correct" in classes else None
    predictions: list[dict[str, Any]] = []
    true_errors = 0
    predicted_errors = 0
    hits = 0
    for index, row in enumerate(rows):
        true_label = labels.get(row["event_index"], {}).get("label")
        error_probability = (
            float(1.0 - aligned[index, correct_index]) if correct_index is not None else None
        )
        pred_label = str(predicted[index])
        if true_label is not None:
            true_is_error = true_label != "correct"
            pred_is_error = pred_label != "correct"
            true_errors += int(true_is_error)
            predicted_errors += int(pred_is_error)
            hits += int(true_is_error and pred_is_error)
        predictions.append(
            {
                "event_index": int(row["event_index"]),
                "char": row["char"],
                "timestamp_ms": row["timestamp_ms"],
                "true_label": true_label,
                "corrected": labels.get(row["event_index"], {}).get("corrected"),
                "predicted_label": pred_label,
                "error_probability": error_probability,
                "probabilities": {
                    label: float(aligned[index, column]) for column, label in enumerate(classes)
                },
            }
        )
    precision = hits / predicted_errors if predicted_errors else None
    recall = hits / true_errors if true_errors else None
    return {
        "available": True,
        "label_source": "alignment reference labels (not interruption causation)",
        "predictions": predictions,
        "summary": {
            "characters": len(rows),
            "true_errors_alignment": true_errors,
            "predicted_errors": predicted_errors,
            "true_positive_error_predictions": hits,
            "precision_vs_alignment": precision,
            "recall_vs_alignment": recall,
        },
    }


def analyze_session(
    raw_events: Sequence[Mapping[str, Any]],
    *,
    reference_text: str | None = None,
    submitted_text: str | None = None,
    session_id: str | None = None,
    participant_id: str | None = None,
    condition: str | None = None,
    phase: str | None = None,
    task_type: str = "copy_typing",
    interruption: Mapping[str, Any] | None = None,
    baseline: BaselineProfile | Mapping[str, Any] | None = None,
    bundles: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all session-level analyses: features, errors, anomaly and Model A predictions."""
    events = [dict(event) for event in raw_events]
    baseline_data = _baseline_dict(baseline)
    features = extract_session_features(
        events,
        reference_text=reference_text,
        typed_text=submitted_text,
        session_id=session_id,
        participant_id=participant_id,
        condition=condition,
        phase=phase,
        task_type=task_type,
        interruption=interruption,
        baseline=baseline_data,
        include_error_objects=True,
    )
    analysis = features.pop("_error_analysis")
    final_submitted = submitted_text
    if final_submitted is None:
        # Reconstruct linear typing text for display/storage only when not supplied.
        _, final_submitted = _reconstruct(events)
    error_records = [record.to_dict() for record in analysis.records]
    error_summary = analysis.summary()
    deviations = (
        baseline_deviation_features(features, baseline_data) if baseline_data is not None else {}
    )

    result: dict[str, Any] = {
        "session_id": session_id,
        "participant_id": participant_id,
        "reference_available": reference_text is not None,
        "provisional": bool(features.get("provisional")),
        "submitted_text_reconstructed": final_submitted,
        "features": features,
        "baseline_deviations": deviations,
        "errors": error_records,
        "error_summary": error_summary,
        "alignment": {
            "edit_distance": analysis.edit_distance,
            "char_accuracy": analysis.char_accuracy,
            "word_accuracy": analysis.word_accuracy,
            "word_edit_distance": analysis.word_edit_distance,
            "reference_words": analysis.reference_words,
        },
        "anomaly": None,
        "error_classifier": None,
    }

    if bundles:
        anomaly_bundle = bundles.get("anomaly")
        if anomaly_bundle is not None:
            if baseline_data is not None:
                result["anomaly"] = _anomaly_prediction(anomaly_bundle, features, baseline_data)
            else:
                result["anomaly"] = {
                    "available": False,
                    "reason": "At least one completed baseline session is required for baseline-relative anomaly detection.",
                }
        error_bundle = bundles.get("error_classifier")
        if error_bundle is not None:
            if reference_text is not None:
                result["error_classifier"] = _error_classifier_predictions(
                    error_bundle,
                    events,
                    reference_text,
                    session_id=session_id,
                    baseline=baseline_data,
                )
            else:
                result["error_classifier"] = {
                    "available": False,
                    "reason": "Reference text is required for alignment-supervised character error predictions.",
                }
    return _json_safe(result)


def _reconstruct(raw_events: Sequence[Mapping[str, Any]]) -> tuple[Any, str]:
    from .keystrokes import process_keystrokes

    stats, trace = process_keystrokes(raw_events)
    return stats, trace.text


def predict_degradation(bundle: dict[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    schema = bundle["feature_schema"]
    predictions: dict[str, float] = {}
    for target, target_schema in schema["targets"].items():
        features = target_schema["features"]
        missing = [name for name in features if name not in context]
        if missing:
            raise ValueError(f"degradation input is missing required fields: {missing}")
        frame = pd.DataFrame([{name: context[name] for name in features}])
        model = bundle["models"][target]
        predictions[target] = float(model.predict(frame)[0])
    return _json_safe(
        {
            "predictions": predictions,
            "target_columns": {name: spec["target_column"] for name, spec in schema["targets"].items()},
            "model_name": bundle["metadata"]["model_name"],
            "model_version": bundle["metadata"]["model_version"],
            "synthetic_training_data": bundle["metadata"].get("dataset", {}).get("synthetic"),
        }
    )


def predict_impact_context(bundle: dict[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    schema = bundle["feature_schema"]
    features = schema["features"]
    missing = [name for name in features if name not in context]
    if missing:
        raise ValueError(f"impact input is missing required fields: {missing}")
    frame = pd.DataFrame([{name: context[name] for name in features}])
    model = bundle["models"]["impact"]
    predicted = model.predict(frame[features])
    proba = aligned_proba(model, frame[features], schema["classes"])
    return _json_safe(
        {
            "predicted_label": predicted[0],
            "probabilities": {
                label: float(proba[0, index]) for index, label in enumerate(schema["classes"])
            },
            "classes": schema["classes"],
            "thresholds": schema.get("thresholds"),
            "model_name": bundle["metadata"]["model_name"],
            "model_version": bundle["metadata"]["model_version"],
            "synthetic_training_data": bundle["metadata"].get("dataset", {}).get("synthetic"),
            "note": "Impact labels are derived from training control quantiles and are provisional; thresholds are not clinical cut-offs.",
        }
    )


def predict_recovery_context(bundle: dict[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    schema = bundle["feature_schema"]
    features = schema["features"]
    missing = [name for name in features if name not in context]
    if missing:
        raise ValueError(f"recovery input is missing required fields: {missing}")
    frame = pd.DataFrame([{name: context[name] for name in features}])
    model = bundle["models"]["recovery"]
    median = float(model.predict_median(frame)[0])
    survival = model.predict_survival(frame, [1.0, 3.0, 6.0])[0]
    return _json_safe(
        {
            "predicted_median_recovery_windows": median,
            "predicted_survival": {
                "window_1": float(survival[0]),
                "window_3": float(survival[1]),
                "window_6": float(survival[2]),
            },
            "criteria": schema.get("recovery_criteria"),
            "model_name": bundle["metadata"]["model_name"],
            "model_version": bundle["metadata"]["model_version"],
            "synthetic_training_data": bundle["metadata"].get("dataset", {}).get("synthetic"),
            "note": "Recovery is operationally defined by provisional criteria; survival is right-censored at window 6.",
        }
    )
