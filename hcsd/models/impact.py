"""Model C — interruption impact classification.

Categories are derived from a composite baseline-relative degradation score
computed from window-1 speed and error-rate changes. Thresholds are the control
("No interruption") distribution quantiles [50th, 75th, 90th] fitted on the
training split only:

- ``no_significant_degradation``: score <= q50 of control
- ``low_degradation``: q50 < score <= q75
- ``moderate_degradation``: q75 < score <= q90
- ``high_degradation``: score > q90

These thresholds are provisional, data-derived definitions for the synthetic
dataset, not universal clinical cut-offs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..config import IMPACT_LABELS, RANDOM_STATE
from ..validation import classification_metrics, group_kfold_indices
from .common import (
    GROUP_COLUMN,
    build_pipeline,
    dataset_meta,
    ensure_columns,
    feature_modes,
)
from .degradation import clone_pipeline
from .registry import save_bundle

REQUIRED_COLUMNS = [
    "window1_speed_change_percent_vs_baseline",
    "window1_error_rate_change_vs_baseline",
    "baseline_error_rate",
    "condition",
]


def degradation_score(frame: pd.DataFrame) -> np.ndarray:
    """Composite baseline-relative degradation score (higher = worse)."""
    speed_change = frame["window1_speed_change_percent_vs_baseline"].astype(float).to_numpy()
    error_change = frame["window1_error_rate_change_vs_baseline"].astype(float).to_numpy()
    baseline_error = np.maximum(frame["baseline_error_rate"].astype(float).to_numpy(), 0.01)
    speed_drop = np.maximum(0.0, -speed_change) / 100.0
    error_increase = np.maximum(0.0, error_change) / baseline_error
    return 0.5 * (speed_drop / 0.25) + 0.5 * (error_increase / 1.0)


def fit_thresholds(training: pd.DataFrame) -> list[float]:
    control = training[training["condition"] == "No interruption"]
    reference = control if len(control) >= 10 else training
    scores = degradation_score(reference)
    return [float(v) for v in np.quantile(scores, [0.50, 0.75, 0.90])]


def assign_labels(scores: np.ndarray, thresholds: list[float]) -> np.ndarray:
    t0, t1, t2 = thresholds
    labels = []
    for score in scores:
        if score <= t0:
            labels.append(IMPACT_LABELS[0])
        elif score <= t1:
            labels.append(IMPACT_LABELS[1])
        elif score <= t2:
            labels.append(IMPACT_LABELS[2])
        else:
            labels.append(IMPACT_LABELS[3])
    return np.asarray(labels, dtype=object)


def candidate_models(mode: str) -> dict[str, Pipeline]:
    spec = feature_modes()[mode]
    return {
        "logistic_regression": build_pipeline(
            spec["numeric"],
            spec["categorical"],
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE),
        ),
        "random_forest": build_pipeline(
            spec["numeric"],
            spec["categorical"],
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "gradient_boosting": build_pipeline(
            spec["numeric"],
            spec["categorical"],
            GradientBoostingClassifier(
                n_estimators=150,
                max_depth=2,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
            ),
        ),
    }


def aligned_proba(pipeline: Pipeline, features: pd.DataFrame, class_order: list[str]) -> np.ndarray:
    raw = pipeline.predict_proba(features)
    classes = list(pipeline.named_steps["model"].classes_)
    aligned = np.zeros((raw.shape[0], len(class_order)))
    for column, label in enumerate(classes):
        if label in class_order:
            aligned[:, class_order.index(label)] = raw[:, column]
    return aligned


def train_impact_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    ensure_columns(train, REQUIRED_COLUMNS + [GROUP_COLUMN], "training data")
    ensure_columns(test, REQUIRED_COLUMNS + [GROUP_COLUMN], "test data")
    if set(train[GROUP_COLUMN]) & set(test[GROUP_COLUMN]):
        raise ValueError("Participant leakage detected between train and test.")

    modes = feature_modes()
    groups_train = train[GROUP_COLUMN]
    cv_splits = group_kfold_indices(groups_train, n_splits=5)
    cv_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    global_thresholds = fit_thresholds(train)
    global_labels = assign_labels(degradation_score(train), global_thresholds)

    for mode, spec in modes.items():
        for name, pipeline in candidate_models(mode).items():
            fold_scores: list[float] = []
            fold_accuracy: list[float] = []
            for fit_idx, val_idx in cv_splits:
                fit_frame = train.iloc[fit_idx].copy()
                val_frame = train.iloc[val_idx].copy()
                thresholds = fit_thresholds(fit_frame)
                fit_labels = assign_labels(degradation_score(fit_frame), thresholds)
                val_labels = assign_labels(degradation_score(val_frame), thresholds)
                model = clone_pipeline(pipeline)
                model.fit(fit_frame[spec["features"]], fit_labels)
                pred = model.predict(val_frame[spec["features"]])
                metrics = classification_metrics(
                    val_labels, pred, labels=list(IMPACT_LABELS)
                )
                fold_scores.append(float(metrics["f1_macro"]))
                fold_accuracy.append(float(metrics["accuracy"]))
            cv_row = {
                "mode": mode,
                "model": name,
                "cv_macro_f1": float(np.mean(fold_scores)),
                "cv_macro_f1_std": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
                "cv_accuracy": float(np.mean(fold_accuracy)),
                "folds": len(fold_scores),
            }
            cv_rows.append(cv_row)
            if best is None or cv_row["cv_macro_f1"] > best["cv_macro_f1"]:
                best = {**cv_row, "pipeline": pipeline, "features": spec["features"], "mode": mode, "model": name}

    assert best is not None
    thresholds = fit_thresholds(train)
    train_labels = assign_labels(degradation_score(train), thresholds)
    test_labels = assign_labels(degradation_score(test), thresholds)

    # Majority baseline.
    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(np.zeros((len(train), 1)), train_labels)
    majority_pred = majority.predict(np.zeros((len(test), 1)))
    baseline_metrics = classification_metrics(
        test_labels, majority_pred, labels=list(IMPACT_LABELS)
    )

    final_model = clone_pipeline(best["pipeline"])
    final_model.fit(train[best["features"]], train_labels)
    test_pred = final_model.predict(test[best["features"]])
    proba = aligned_proba(final_model, test[best["features"]], list(IMPACT_LABELS))
    test_metrics = classification_metrics(
        test_labels,
        test_pred,
        y_proba=proba,
        labels=list(IMPACT_LABELS),
        class_order=list(IMPACT_LABELS),
    )
    train_pred = final_model.predict(train[best["features"]])
    train_metrics = classification_metrics(train_labels, train_pred, labels=list(IMPACT_LABELS))

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(output_dir / "cv_results.csv", index=False)
    predictions = test[[GROUP_COLUMN, "trial_id", "condition"]].copy()
    predictions["impact_label"] = test_labels
    predictions["degradation_score"] = degradation_score(test)
    predictions["predicted_label"] = test_pred
    for index, label in enumerate(IMPACT_LABELS):
        predictions[f"proba_{label}"] = proba[:, index]
    predictions["majority_baseline"] = majority_pred
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    metrics = {
        "selected": {
            "mode": best["mode"],
            "model": best["model"],
            "cv_macro_f1": best["cv_macro_f1"],
            "cv_accuracy": best["cv_accuracy"],
        },
        "thresholds": thresholds,
        "threshold_definition": "control-condition score quantiles [0.50, 0.75, 0.90] on training data",
        "test": test_metrics,
        "train": train_metrics,
        "majority_baseline_test": baseline_metrics,
        "cv": cv_rows,
        "label_counts_test": {label: int(np.sum(test_labels == label)) for label in IMPACT_LABELS},
        "label_counts_train": {label: int(np.sum(train_labels == label)) for label in IMPACT_LABELS},
    }
    feature_schema = {
        "model_name": "impact",
        "modes": modes,
        "selected_mode": best["mode"],
        "features": best["features"],
        "numeric_features": modes[best["mode"]]["numeric"],
        "categorical_features": modes[best["mode"]]["categorical"],
        "classes": list(IMPACT_LABELS),
        "thresholds": thresholds,
    }
    metadata = {
        "dataset": dataset_meta(
            synthetic=True,
            source="data/synthetic/trial_dataset (supplied HCSD synthetic trial dataset)",
            extra={
                "train_participants": int(train[GROUP_COLUMN].nunique()),
                "test_participants": int(test[GROUP_COLUMN].nunique()),
                "human_empirical_evidence": False,
            },
        ),
        "target_definition": "composite degradation score thresholds from control distribution (provisional)",
        "validation": {
            "cv": "participant-grouped GroupKFold; thresholds refitted inside each fold",
            "test": "participant-disjoint held-out test file; thresholds fitted on training only",
        },
        "evaluation_status": "synthetic_pipeline_validation_only",
        "real_data_evaluation": "pending",
        "random_state": RANDOM_STATE,
    }
    save_bundle(
        output_dir,
        model_name="impact",
        models={"impact": final_model},
        metadata=metadata,
        feature_schema=feature_schema,
        metrics=metrics,
        predictions=predictions,
    )
    return metrics


def predict_impact(bundle: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    """Predict impact classes with a validated impact bundle."""
    pipeline = bundle["models"]["impact"]
    schema = bundle["feature_schema"]
    features = schema["features"]
    ensure_columns(frame, features, "impact input")
    pred = pipeline.predict(frame[features])
    proba = aligned_proba(pipeline, frame[features], schema["classes"])
    return {"predicted_label": pred.tolist(), "probabilities": proba.tolist(), "classes": schema["classes"]}
