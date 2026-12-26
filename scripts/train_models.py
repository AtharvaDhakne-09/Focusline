"""Train all five HCSD research models on the synthetic datasets.

This script performs *pipeline validation only*. Every artifact is explicitly
marked synthetic and real-data evaluation is pending real participant data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcsd.config import MODEL_OUTPUT_DIR, SYNTHETIC_KEYSTROKE_DIR  # noqa: E402
from hcsd.datasets import load_trial_datasets  # noqa: E402
from hcsd.models.anomaly import train_anomaly_model  # noqa: E402
from hcsd.models.degradation import train_degradation_models  # noqa: E402
from hcsd.models.error_model import train_error_model  # noqa: E402
from hcsd.models.impact import train_impact_model  # noqa: E402
from hcsd.models.recovery import train_recovery_model  # noqa: E402
from hcsd.simulation import load_keystroke_dataset  # noqa: E402

ALL_MODELS = ["A", "B", "C", "D", "E"]
MODEL_DIRS = {
    "A": "error_classifier",
    "B": "degradation",
    "C": "impact",
    "D": "recovery",
    "E": "anomaly",
}


def _summary_for_model(model: str, metrics: dict) -> dict:
    if model == "A":
        return {
            "selected": metrics["selected"],
            "test_accuracy": metrics["test_multiclass"]["accuracy"],
            "test_f1_macro": metrics["test_multiclass"]["f1_macro"],
            "test_f1_weighted": metrics["test_multiclass"]["f1_weighted"],
            "binary_error_f1_argmax": metrics["test_binary_error_detection"]["argmax"]["f1"],
            "binary_error_pr_auc": metrics["test_binary_error_detection"]["argmax"].get("pr_auc"),
            "alignment_error_f1": metrics["alignment_detector_synthetic_validation"]["error_level"]["f1"],
        }
    if model == "B":
        return {
            "selected": {
                name: {
                    "mode": info["mode"],
                    "model": info["model"],
                    "test_MAE": info["test"]["MAE"],
                    "test_R2": info["test"]["R2"],
                }
                for name, info in metrics["selected"].items()
            }
        }
    if model == "C":
        return {
            "selected": metrics["selected"],
            "test_accuracy": metrics["test"]["accuracy"],
            "test_f1_macro": metrics["test"]["f1_macro"],
            "majority_baseline_f1_macro": metrics["majority_baseline_test"]["f1_macro"],
        }
    if model == "D":
        return {"selected": metrics["selected"], "test": metrics["test"]}
    if model == "E":
        compact = {
            name: {
                key: value
                for key, value in values.items()
                if key not in {"roc_curve", "pr_curve"}
            }
            for name, values in metrics["by_model"].items()
        }
        return {"selected": metrics["selected"], "by_model": compact}
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    parser.add_argument("--output-dir", type=Path, default=MODEL_OUTPUT_DIR)
    parser.add_argument("--skip-loso", action="store_true")
    args = parser.parse_args()

    complete, train, test = load_trial_datasets()
    results: dict[str, dict] = {}
    timings: dict[str, float] = {}
    keystroke_cache = None

    def get_keystrokes():
        nonlocal keystroke_cache
        if keystroke_cache is None:
            keystroke_cache = load_keystroke_dataset(SYNTHETIC_KEYSTROKE_DIR)
        return keystroke_cache

    for model in args.models:
        started = time.perf_counter()
        output_dir = args.output_dir / MODEL_DIRS[model]
        print(f"[{model}] training -> {output_dir}", flush=True)
        if model == "A":
            sessions, events_by_session, _ = get_keystrokes()
            metrics = train_error_model(
                output_dir, sessions=sessions, events_by_session=events_by_session
            )
        elif model == "B":
            metrics = train_degradation_models(
                train, test, output_dir, run_loso=not args.skip_loso
            )
        elif model == "C":
            metrics = train_impact_model(train, test, output_dir)
        elif model == "D":
            metrics = train_recovery_model(
                train, test, complete, output_dir, run_loso=not args.skip_loso
            )
        elif model == "E":
            sessions, events_by_session, _ = get_keystrokes()
            metrics = train_anomaly_model(sessions, events_by_session, output_dir)
        else:
            raise ValueError(model)
        elapsed = time.perf_counter() - started
        timings[model] = elapsed
        results[model] = _summary_for_model(model, metrics)
        print(f"[{model}] done in {elapsed:.1f}s", flush=True)

    summary_path = args.output_dir / "training_summary.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "synthetic_pipeline_validation_only": True,
                "real_data_evaluation": "pending",
                "timings_seconds": timings,
                "results": results,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, default=str))
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
