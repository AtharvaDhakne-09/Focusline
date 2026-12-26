"""Model D — recovery behaviour analysis (right-censored survival model).

Recovery is assessed operationally on the six post-interruption windows using
:class:`hcsd.experiment.RecoveryCriteria`. A trial that never satisfies the
criterion is right-censored at the last observed window. A Weibull accelerated
failure time (AFT) model is fitted with L2 regularisation; Kaplan-Meier curves
with Greenwood confidence intervals describe recovery by condition.

Because the target is right-censored, survival analysis is more appropriate
than ordinary regression on recovered trials only (which would be biased).
All current results are from the synthetic dataset.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..config import RANDOM_STATE
from ..experiment import RecoveryCriteria, assess_recovery
from ..validation import (
    group_kfold_indices,
    leave_one_subject_out_indices,
    regression_metrics,
)
from .common import (
    GROUP_COLUMN,
    build_preprocessor,
    dataset_meta,
    ensure_columns,
    feature_modes,
)
from .registry import save_bundle

WINDOW_COUNT = 6


def build_recovery_targets(frame: pd.DataFrame, criteria: RecoveryCriteria | None = None) -> pd.DataFrame:
    """Add operational recovery time and censoring indicator columns."""
    active = criteria or RecoveryCriteria()
    required = ["baseline_pause_seconds"]
    for window in range(1, WINDOW_COUNT + 1):
        required.append(f"window{window}_speed_change_percent_vs_baseline")
        required.append(f"window{window}_error_rate_change_vs_baseline")
        required.append(f"window{window}_post_pause_seconds")
    ensure_columns(frame, required, "recovery input")

    windows_list: list[list[dict[str, Any]]] = []
    times: list[float] = []
    events: list[int] = []
    recovered_windows: list[float] = []
    baseline_pause = frame["baseline_pause_seconds"].astype(float).to_numpy()

    for row_index in range(len(frame)):
        row = frame.iloc[row_index]
        windows: list[dict[str, Any]] = []
        for window in range(1, WINDOW_COUNT + 1):
            windows.append(
                {
                    "window": window,
                    "speed_change_percent": float(row[f"window{window}_speed_change_percent_vs_baseline"]),
                    "accuracy_degradation": float(row[f"window{window}_error_rate_change_vs_baseline"]),
                    "pause_after_s": float(row[f"window{window}_post_pause_seconds"]),
                    "pause_baseline_s": float(baseline_pause[row_index]),
                }
            )
        assessment = assess_recovery(windows, criteria=active)
        windows_list.append(windows)
        if assessment.recovered and assessment.recovery_window is not None:
            times.append(float(assessment.recovery_window))
            events.append(1)
            recovered_windows.append(float(assessment.recovery_window))
        else:
            times.append(float(WINDOW_COUNT))
            events.append(0)
            recovered_windows.append(float("nan"))

    out = frame.copy()
    out["recovery_time_windows"] = times
    out["recovery_event"] = events
    out["recovery_observed"] = [event == 1 for event in events]
    return out


class WeibullAFT:
    """Right-censored Weibull accelerated failure time model with L2 penalty."""

    def __init__(
        self,
        numeric_features: Sequence[str],
        categorical_features: Sequence[str],
        l2: float = 1.0,
    ) -> None:
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.l2 = float(l2)
        self.preprocessor_ = None
        self.beta_: np.ndarray | None = None
        self.sigma_: float | None = None
        self.optimizer_result_: Any = None

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        assert self.preprocessor_ is not None
        transformed = np.asarray(self.preprocessor_.transform(frame), dtype=float)
        return np.column_stack([np.ones(len(transformed)), transformed])

    def fit(
        self, frame: pd.DataFrame, time: Sequence[float], event: Sequence[int]
    ) -> "WeibullAFT":
        self.preprocessor_ = build_preprocessor(
            self.numeric_features, self.categorical_features, scale=True
        )
        design = np.asarray(
            self.preprocessor_.fit_transform(frame[self.numeric_features + self.categorical_features]),
            dtype=float,
        )
        design = np.column_stack([np.ones(len(design)), design])
        t = np.maximum(np.asarray(time, dtype=float), 1e-6)
        e = np.asarray(event, dtype=float)
        log_t = np.log(t)
        n_params = design.shape[1]
        l2 = self.l2

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            beta = theta[:n_params]
            log_sigma = theta[n_params]
            sigma = float(np.exp(np.clip(log_sigma, -6.0, 6.0)))
            z = (log_t - design @ beta) / sigma
            z_clipped = np.clip(z, -50.0, 50.0)
            exp_z = np.exp(z_clipped)
            log_lik = np.where(
                e == 1,
                -log_sigma - log_t + z_clipped - exp_z,
                -exp_z,
            )
            penalty = 0.5 * l2 * float(np.sum(beta[1:] ** 2))
            nll = -(float(np.sum(log_lik)) - penalty) / len(t)

            # Analytic gradient.
            d_dz = e - exp_z
            grad_beta = (design.T @ (d_dz / sigma)) / len(t)
            grad_beta[1:] += (l2 / len(t)) * beta[1:]
            grad_log_sigma = -float(np.sum(-e + d_dz * (-z_clipped))) / len(t)
            gradient = np.concatenate([grad_beta, [grad_log_sigma]])
            return nll, gradient

        initial = np.zeros(n_params + 1)
        result = optimize.minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 500, "ftol": 1e-10},
        )
        if not np.isfinite(result.x).all():
            raise RuntimeError("Weibull AFT optimisation failed to converge to finite parameters.")
        self.optimizer_result_ = result
        self.beta_ = result.x[:n_params]
        self.sigma_ = float(np.exp(np.clip(result.x[n_params], -6.0, 6.0)))
        return self

    def _predict_lambda(self, frame: pd.DataFrame) -> np.ndarray:
        if self.beta_ is None or self.preprocessor_ is None:
            raise RuntimeError("Model is not fitted.")
        design = self._design(frame)
        return np.exp(design @ self.beta_)

    def predict_median(self, frame: pd.DataFrame) -> np.ndarray:
        lam = self._predict_lambda(frame)
        assert self.sigma_ is not None
        return lam * (np.log(2.0) ** self.sigma_)

    def predict_mean(self, frame: pd.DataFrame) -> np.ndarray:
        lam = self._predict_lambda(frame)
        assert self.sigma_ is not None
        return lam * stats.gamma(1.0 + self.sigma_).mean()

    def predict_survival(self, frame: pd.DataFrame, times: Sequence[float]) -> np.ndarray:
        lam = self._predict_lambda(frame)
        assert self.sigma_ is not None
        shape = 1.0 / self.sigma_
        out = np.zeros((len(frame), len(times)))
        for index, value in enumerate(times):
            out[:, index] = np.exp(-np.power(np.maximum(value, 0.0) / lam, shape))
        return out


def concordance_index(time: Sequence[float], event: Sequence[int], predicted: Sequence[float]) -> float:
    """Harrell's C-index for right-censored survival data."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    p = np.asarray(predicted, dtype=float)
    n = len(t)
    concordant = 0.0
    comparable = 0
    for i in range(n):
        for j in range(i + 1, n):
            if t[i] == t[j]:
                continue
            if t[i] < t[j]:
                earlier, later = i, j
            else:
                earlier, later = j, i
            if e[earlier] != 1:
                continue
            comparable += 1
            if p[earlier] < p[later]:
                concordant += 1.0
            elif p[earlier] == p[later]:
                concordant += 0.5
    return concordant / comparable if comparable else float("nan")


def kaplan_meier(time: Sequence[float], event: Sequence[int]) -> list[dict[str, Any]]:
    """Kaplan-Meier survival estimate with Greenwood confidence intervals."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    unique_event_times = sorted(set(t[e == 1].tolist()))
    survival = 1.0
    greenwood_sum = 0.0
    rows: list[dict[str, Any]] = [{"time": 0.0, "at_risk": int(len(t)), "events": 0, "survival": 1.0, "ci_low": 1.0, "ci_high": 1.0}]
    for value in unique_event_times:
        at_risk = int(np.sum(t >= value))
        events = int(np.sum((t == value) & (e == 1)))
        if at_risk <= 0:
            continue
        survival *= 1.0 - events / at_risk
        if at_risk > events:
            greenwood_sum += events / (at_risk * (at_risk - events))
        se = survival * np.sqrt(greenwood_sum) if greenwood_sum > 0 else 0.0
        ci_low = max(0.0, survival - 1.96 * se)
        ci_high = min(1.0, survival + 1.96 * se)
        rows.append(
            {
                "time": float(value),
                "at_risk": at_risk,
                "events": events,
                "survival": float(survival),
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
            }
        )
    return rows


def train_recovery_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    complete: pd.DataFrame,
    output_dir: Path,
    *,
    criteria: RecoveryCriteria | None = None,
    run_loso: bool = False,
) -> dict[str, Any]:
    active_criteria = criteria or RecoveryCriteria()
    train_targets = build_recovery_targets(train, active_criteria)
    test_targets = build_recovery_targets(test, active_criteria)
    complete_targets = build_recovery_targets(complete, active_criteria)

    modes = feature_modes()
    groups_train = train_targets[GROUP_COLUMN]
    cv_splits = group_kfold_indices(groups_train, n_splits=5)

    cv_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for mode, spec in modes.items():
        c_index_folds: list[float] = []
        for fit_idx, val_idx in cv_splits:
            fit_frame = train_targets.iloc[fit_idx]
            val_frame = train_targets.iloc[val_idx]
            model = WeibullAFT(spec["numeric"], spec["categorical"])
            model.fit(
                fit_frame[spec["features"]],
                fit_frame["recovery_time_windows"],
                fit_frame["recovery_event"],
            )
            pred = model.predict_median(val_frame[spec["features"]])
            c_index_folds.append(
                concordance_index(
                    val_frame["recovery_time_windows"],
                    val_frame["recovery_event"],
                    pred,
                )
            )
        cv_row = {
            "mode": mode,
            "model": "weibull_aft",
            "cv_c_index": float(np.nanmean(c_index_folds)),
            "cv_c_index_std": float(np.nanstd(c_index_folds, ddof=1)) if len(c_index_folds) > 1 else 0.0,
            "folds": len(c_index_folds),
        }
        cv_rows.append(cv_row)
        if best is None or cv_row["cv_c_index"] > best["cv_c_index"]:
            best = {**cv_row, "mode": mode, "features": spec["features"], "numeric": spec["numeric"], "categorical": spec["categorical"]}

    assert best is not None
    final_model = WeibullAFT(best["numeric"], best["categorical"])
    final_model.fit(
        train_targets[best["features"]],
        train_targets["recovery_time_windows"],
        train_targets["recovery_event"],
    )
    test_pred = final_model.predict_median(test_targets[best["features"]])
    train_pred = final_model.predict_median(train_targets[best["features"]])
    test_c = concordance_index(
        test_targets["recovery_time_windows"], test_targets["recovery_event"], test_pred
    )
    train_c = concordance_index(
        train_targets["recovery_time_windows"], train_targets["recovery_event"], train_pred
    )

    # Baseline: constant training median time (ties => C-index ~0.5).
    train_median_time = float(np.median(train_targets["recovery_time_windows"]))
    constant_pred = np.full(len(test_targets), train_median_time)
    baseline_c = concordance_index(
        test_targets["recovery_time_windows"], test_targets["recovery_event"], constant_pred
    )

    recovered_mask = test_targets["recovery_event"].to_numpy() == 1
    regression_on_recovered = (
        regression_metrics(
            test_targets["recovery_time_windows"].to_numpy()[recovered_mask],
            test_pred[recovered_mask],
        )
        if recovered_mask.any()
        else {"MAE": None, "RMSE": None, "R2": None, "median_absolute_error": None, "p90_absolute_error": None, "n": 0}
    )

    loso_rows: list[dict[str, Any]] = []
    if run_loso:
        c_values: list[float] = []
        for fit_idx, val_idx in leave_one_subject_out_indices(groups_train):
            fit_frame = train_targets.iloc[fit_idx]
            val_frame = train_targets.iloc[val_idx]
            model = WeibullAFT(best["numeric"], best["categorical"])
            model.fit(fit_frame[best["features"]], fit_frame["recovery_time_windows"], fit_frame["recovery_event"])
            pred = model.predict_median(val_frame[best["features"]])
            c_values.append(concordance_index(val_frame["recovery_time_windows"], val_frame["recovery_event"], pred))
        loso_rows.append(
            {
                "mode": best["mode"],
                "model": "weibull_aft",
                "loso_c_index_mean": float(np.nanmean(c_values)),
                "loso_c_index_std": float(np.nanstd(c_values, ddof=1)) if len(c_values) > 1 else 0.0,
                "folds": len(c_values),
            }
        )

    # Kaplan-Meier curves by condition on the complete synthetic dataset.
    km_rows: list[dict[str, Any]] = []
    for condition, frame in complete_targets.groupby("condition"):
        for row in kaplan_meier(frame["recovery_time_windows"], frame["recovery_event"]):
            km_rows.append({"condition": condition, **row})
    km_csv = pd.DataFrame(km_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(output_dir / "cv_results.csv", index=False)
    km_csv.to_csv(output_dir / "kaplan_meier_by_condition.csv", index=False)
    target_summary = (
        complete_targets.groupby("condition")["recovery_time_windows"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    target_summary["recovered_fraction"] = (
        complete_targets.groupby("condition")["recovery_event"].mean().reindex(target_summary["condition"]).to_numpy()
    )
    target_summary.to_csv(output_dir / "recovery_target_summary.csv", index=False)

    predictions = test_targets[[GROUP_COLUMN, "trial_id", "condition"]].copy()
    predictions["recovery_time_windows"] = test_targets["recovery_time_windows"].to_numpy()
    predictions["recovery_event"] = test_targets["recovery_event"].to_numpy()
    predictions["predicted_median_windows"] = test_pred
    predictions["predicted_survival_1"] = final_model.predict_survival(test_targets[best["features"]], [1.0])[:, 0]
    predictions["predicted_survival_3"] = final_model.predict_survival(test_targets[best["features"]], [3.0])[:, 0]
    predictions["predicted_survival_6"] = final_model.predict_survival(test_targets[best["features"]], [6.0])[:, 0]
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    metrics = {
        "selected": {
            "mode": best["mode"],
            "model": "weibull_aft",
            "cv_c_index": best["cv_c_index"],
        },
        "test": {
            "c_index": float(test_c),
            "constant_median_baseline_c_index": float(baseline_c),
            "train_c_index": float(train_c),
            "recovered_n": int(recovered_mask.sum()),
            "censored_n": int((~recovered_mask).sum()),
            "regression_on_recovered_only": regression_on_recovered,
        },
        "loso": loso_rows,
        "cv": cv_rows,
        "recovery_criteria": asdict(active_criteria),
        "note": "MAE/RMSE on recovered trials only are biased by censoring; C-index is the primary metric.",
    }
    feature_schema = {
        "model_name": "recovery",
        "modes": modes,
        "selected_mode": best["mode"],
        "features": best["features"],
        "numeric_features": best["numeric"],
        "categorical_features": best["categorical"],
        "window_count": WINDOW_COUNT,
        "recovery_criteria": asdict(active_criteria),
    }
    metadata = {
        "dataset": dataset_meta(
            synthetic=True,
            source="data/synthetic/trial_dataset (supplied HCSD synthetic trial dataset, 6 post windows)",
            extra={"human_empirical_evidence": False},
        ),
        "target_definition": "operational recovery window from provisional baseline-relative tolerance criteria; right-censored at window 6",
        "validation": {
            "cv": "participant-grouped GroupKFold (C-index)",
            "test": "participant-disjoint held-out test file",
            "loso": "participant-leave-one-out on training participants" if run_loso else "not run",
        },
        "evaluation_status": "synthetic_pipeline_validation_only",
        "real_data_evaluation": "pending",
        "model_type": "Weibull AFT survival model (L2 regularised)",
        "random_state": RANDOM_STATE,
    }
    save_bundle(
        output_dir,
        model_name="recovery",
        models={"recovery": final_model},
        metadata=metadata,
        feature_schema=feature_schema,
        metrics=metrics,
        predictions=predictions,
    )
    return metrics
