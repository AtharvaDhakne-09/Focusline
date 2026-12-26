"""Shared feature lists and pipeline builders for trial-level models."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..config import RANDOM_STATE  # re-exported default seed

NUMERIC_EARLY: list[str] = [
    "sleep_hours",
    "sleep_quality_1_5",
    "pre_fatigue_1_5",
    "pre_stress_1_5",
    "pre_focus_1_5",
    "task_familiarity_1_5",
    "expected_difficulty_1_5",
    "baseline_typing_wpm",
    "baseline_error_rate",
    "baseline_pause_seconds",
    "interruption_urgency_1_5",
    "interruption_relevance_1_5",
    "interruption_cognitive_demand_1_5",
    "emotional_disturbance_1_5",
]
CATEGORICAL_EARLY: list[str] = [
    "condition",
    "task_type",
    "environment",
    "deadline_pressure",
    "interruption_type",
    "interruption_expectedness",
]
DURATION_FEATURE = "interruption_duration_seconds"
GROUP_COLUMN = "participant_id"


def build_preprocessor(
    numeric_features: Sequence[str], categorical_features: Sequence[str], *, scale: bool = True
) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(numeric_features)),
            ("categorical", categorical, list(categorical_features)),
        ],
        remainder="drop",
    )


def build_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    estimator: Any,
    *,
    scale: bool = True,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocessing", build_preprocessor(numeric_features, categorical_features, scale=scale)),
            ("model", estimator),
        ]
    )


def feature_modes() -> dict[str, dict[str, list[str]]]:
    """Early (pre/post start) and duration-aware feature sets."""
    return {
        "early": {
            "numeric": list(NUMERIC_EARLY),
            "categorical": list(CATEGORICAL_EARLY),
            "features": list(NUMERIC_EARLY) + list(CATEGORICAL_EARLY),
        },
        "duration": {
            "numeric": list(NUMERIC_EARLY) + [DURATION_FEATURE],
            "categorical": list(CATEGORICAL_EARLY),
            "features": list(NUMERIC_EARLY) + list(CATEGORICAL_EARLY) + [DURATION_FEATURE],
        },
    }


def condition_mean_baseline(
    train: pd.DataFrame, target: str, evaluation: pd.DataFrame
) -> np.ndarray:
    """Condition-average baseline fitted on training rows only."""
    global_mean = float(train[target].mean())
    means = train.groupby("condition")[target].mean().to_dict()
    return np.asarray(
        [float(means.get(condition, global_mean)) for condition in evaluation["condition"]],
        dtype=float,
    )


def ensure_columns(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def dataset_meta(*, synthetic: bool, source: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "synthetic": synthetic,
        "source": source,
        "human_empirical_evidence": False,
    }
    if extra:
        meta.update(extra)
    return meta
