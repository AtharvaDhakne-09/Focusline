"""Model B — post-interruption typing performance degradation regression.

Targets (existing synthetic trial dataset):
- ``window1_speed_change_percent_vs_baseline``
- ``window1_error_rate_change_vs_baseline``

Feature modes are kept separate: ``early`` (pre-state + interruption
characteristics) and ``duration`` (adds interruption duration). Selection is
done only with participant-grouped CV on training participants; the held-out
test participants are evaluated once. Dataset is synthetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from ..config import RANDOM_STATE
from ..validation import (
    group_kfold_indices,
    leave_one_subject_out_indices,
    regression_metrics,
)
from .common import (
    GROUP_COLUMN,
    build_pipeline,
    condition_mean_baseline,
    dataset_meta,
    ensure_columns,
    feature_modes,
)
from .registry import MODEL_VERSION, save_bundle, utc_now

TARGETS = {
    "speed_change_percent": "window1_speed_change_percent_vs_baseline",
    "error_rate_change": "window1_error_rate_change_vs_baseline",
}


def candidate_models(mode: str) -> dict[str, Pipeline]:
    spec = feature_modes()[mode]
    return {
        "ridge": build_pipeline(spec["numeric"], spec["categorical"], Ridge(alpha=1.0)),
        "random_forest": build_pipeline(
            spec["numeric"],
            spec["categorical"],
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "gradient_boosting": build_pipeline(
            spec["numeric"],
            spec["categorical"],
            GradientBoostingRegressor(
                n_estimators=150,
                max_depth=2,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
            ),
        ),
    }


def train_degradation_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
    *,
    run_loso: bool = True,
) -> dict[str, Any]:
    modes = feature_modes()
    for target_col in TARGETS.values():
        ensure_columns(train, [target_col, GROUP_COLUMN, "condition"], "training data")
        ensure_columns(test, [target_col, GROUP_COLUMN, "condition"], "test data")
    overlap = set(train[GROUP_COLUMN]) & set(test[GROUP_COLUMN])
    if overlap:
        raise ValueError(f"Participant leakage detected: {len(overlap)} shared IDs")

    groups_train = train[GROUP_COLUMN]
    cv_splits = group_kfold_indices(groups_train, n_splits=5)

    cv_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    loso_rows: list[dict[str, Any]] = []
    selected_models: dict[str, Pipeline] = {}
    selected_meta: dict[str, Any] = {}
    predictions = test[[GROUP_COLUMN, "trial_id", "condition"]].copy()
    for target_col in TARGETS.values():
        predictions[target_col] = test[target_col].astype(float).to_numpy()

    for target_name, target_col in TARGETS.items():
        y_train = train[target_col].astype(float)
        y_test = test[target_col].astype(float)
        predictions[f"{target_name}_actual"] = y_test.to_numpy()

        dummy = DummyRegressor(strategy="median")
        dummy.fit(np.zeros((len(train), 1)), y_train)
        dummy_pred = dummy.predict(np.zeros((len(test), 1)))
        cond_pred = condition_mean_baseline(train, target_col, test)
        for baseline_name, pred in (
            ("dummy_training_median", dummy_pred),
            ("condition_average", cond_pred),
        ):
            metrics = regression_metrics(y_test, pred)
            test_rows.append({"target": target_name, "mode": "baseline", "model": baseline_name, **metrics})
        predictions[f"{target_name}_condition_baseline"] = cond_pred

        best: dict[str, Any] | None = None
        mode_predictions: dict[str, np.ndarray] = {}
        for mode, spec in modes.items():
            candidates = candidate_models(mode)
            for name, model in candidates.items():
                fold_mae: list[float] = []
                fold_r2: list[float] = []
                for fit_idx, val_idx in cv_splits:
                    fold_model = clone_pipeline(model)
                    fold_model.fit(train.iloc[fit_idx][spec["features"]], y_train.iloc[fit_idx])
                    fold_pred = fold_model.predict(train.iloc[val_idx][spec["features"]])
                    fold_metrics = regression_metrics(y_train.iloc[val_idx], fold_pred)
                    fold_mae.append(fold_metrics["MAE"])
                    fold_r2.append(fold_metrics["R2"])
                cv_row = {
                    "target": target_name,
                    "mode": mode,
                    "model": name,
                    "cv_mae": float(np.mean(fold_mae)),
                    "cv_mae_std": float(np.std(fold_mae, ddof=1)) if len(fold_mae) > 1 else 0.0,
                    "cv_r2": float(np.nanmean(fold_r2)),
                    "cv_folds": len(fold_mae),
                }
                cv_rows.append(cv_row)
                if best is None or cv_row["cv_mae"] < best["cv_mae"]:
                    best = {**cv_row, "pipeline": model, "features": spec["features"], "mode": mode, "model": name}

        assert best is not None
        # Refit selected candidate on all training participants, evaluate once on held-out participants.
        final_model = clone_pipeline(best["pipeline"])
        final_model.fit(train[best["features"]], y_train)
        test_pred = final_model.predict(test[best["features"]])
        mode_predictions[best["mode"]] = test_pred
        selected_models[target_name] = final_model
        predictions[f"{target_name}_prediction"] = test_pred
        predictions[f"{target_name}_prediction_mode"] = best["mode"]

        test_metrics = regression_metrics(y_test, test_pred)
        train_pred = final_model.predict(train[best["features"]])
        train_metrics = regression_metrics(y_train, train_pred)
        test_rows.append(
            {
                "target": target_name,
                "mode": best["mode"],
                "model": best["model"],
                "split": "test",
                **test_metrics,
            }
        )
        selected_meta[target_name] = {
            "selected_mode": best["mode"],
            "selected_model": best["model"],
            "cv_mae": best["cv_mae"],
            "cv_r2": best["cv_r2"],
            "test_metrics": test_metrics,
            "train_metrics": train_metrics,
            "feature_mode": best["mode"],
            "features": best["features"],
            "numeric_features": modes[best["mode"]]["numeric"],
            "categorical_features": modes[best["mode"]]["categorical"],
        }

        if run_loso:
            loso_mae: list[float] = []
            loso_r2: list[float] = []
            for fit_idx, val_idx in leave_one_subject_out_indices(groups_train):
                fold_model = clone_pipeline(best["pipeline"])
                fold_model.fit(train.iloc[fit_idx][best["features"]], y_train.iloc[fit_idx])
                fold_pred = fold_model.predict(train.iloc[val_idx][best["features"]])
                fold_metrics = regression_metrics(y_train.iloc[val_idx], fold_pred)
                loso_mae.append(fold_metrics["MAE"])
                loso_r2.append(fold_metrics["R2"])
            loso_rows.append(
                {
                    "target": target_name,
                    "mode": best["mode"],
                    "model": best["model"],
                    "loso_folds": len(loso_mae),
                    "loso_mae_mean": float(np.mean(loso_mae)),
                    "loso_mae_std": float(np.std(loso_mae, ddof=1)),
                    "loso_r2_mean": float(np.nanmean(loso_r2)),
                    "loso_r2_std": float(np.nanstd(loso_r2, ddof=1)),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    cv_df = pd.DataFrame(cv_rows)
    test_df = pd.DataFrame(test_rows)
    loso_df = pd.DataFrame(loso_rows)
    cv_df.to_csv(output_dir / "cv_results.csv", index=False)
    test_df.to_csv(output_dir / "test_metrics.csv", index=False)
    if not loso_df.empty:
        loso_df.to_csv(output_dir / "loso_results.csv", index=False)

    feature_schema = {
        "model_name": "degradation",
        "modes": modes,
        "targets": {
            name: {
                "target_column": TARGETS[name],
                "selected_mode": selected_meta[name]["selected_mode"],
                "features": selected_meta[name]["features"],
                "numeric_features": selected_meta[name]["numeric_features"],
                "categorical_features": selected_meta[name]["categorical_features"],
            }
            for name in TARGETS
        },
    }
    metrics = {
        "targets": {
            name: {
                "selected": {
                    "mode": selected_meta[name]["selected_mode"],
                    "model": selected_meta[name]["selected_model"],
                    "cv_mae": selected_meta[name]["cv_mae"],
                    "cv_r2": selected_meta[name]["cv_r2"],
                    "test": selected_meta[name]["test_metrics"],
                    "train": selected_meta[name]["train_metrics"],
                }
            }
            for name in TARGETS
        },
        "cv": cv_rows,
        "loso": loso_rows,
        "test_rows": test_rows,
    }
    metadata = {
        "dataset": dataset_meta(
            synthetic=True,
            source="data/synthetic/trial_dataset (supplied HCSD synthetic trial dataset)",
            extra={
                "train_participants": int(train[GROUP_COLUMN].nunique()),
                "test_participants": int(test[GROUP_COLUMN].nunique()),
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "participant_overlap": 0,
                "human_empirical_evidence": False,
            },
        ),
        "targets": {
            name: {
                "target_column": TARGETS[name],
                "selected_mode": selected_meta[name]["selected_mode"],
                "selected_model": selected_meta[name]["selected_model"],
            }
            for name in TARGETS
        },
        "validation": {
            "cv": "participant-grouped GroupKFold (5 folds)",
            "test": "participant-disjoint held-out test file",
            "loso": "leave-one-subject-out on training participants" if run_loso else "not run",
        },
        "evaluation_status": "synthetic_pipeline_validation_only",
        "real_data_evaluation": "pending",
        "random_state": RANDOM_STATE,
    }
    save_bundle(
        output_dir,
        model_name="degradation",
        models=selected_models,
        metadata=metadata,
        feature_schema=feature_schema,
        metrics=metrics,
        predictions=predictions,
    )
    return {
        "selected": {
            name: {
                "mode": selected_meta[name]["selected_mode"],
                "model": selected_meta[name]["selected_model"],
                "test": selected_meta[name]["test_metrics"],
            }
            for name in TARGETS
        },
        "test_metrics": test_rows,
        "cv_rows": cv_rows,
        "loso_rows": loso_rows,
    }


def clone_pipeline(pipeline: Pipeline) -> Pipeline:
    """Deep-copy a scikit-learn pipeline without refitting."""
    import copy

    return copy.deepcopy(pipeline)
