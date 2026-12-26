"""Evaluate saved HCSD v2 model artifacts and produce tables, figures and report.

All results are synthetic pipeline-validation results. Real participant data is
not available yet and these numbers must never be presented as human empirical
evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hcsd.config import MODEL_OUTPUT_DIR  # noqa: E402
from hcsd.datasets import load_trial_datasets  # noqa: E402
from hcsd.models.registry import load_bundle  # noqa: E402
from hcsd.validation import repeated_measures_summary  # noqa: E402

MODEL_DIRS = {
    "error_classifier": "A",
    "degradation": "B",
    "impact": "C",
    "recovery": "D",
    "anomaly": "E",
}
CONDITION_OUTCOMES = [
    "window1_speed_change_percent_vs_baseline",
    "window1_error_rate_change_vs_baseline",
    "window1_post_typing_wpm",
    "window1_post_error_rate",
]


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(numeric):
        return "NA"
    return f"{numeric:.{digits}f}"


def _condition_stats(complete: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    stats: dict[str, dict] = {}
    rows: list[dict] = []
    for outcome in CONDITION_OUTCOMES:
        if outcome not in complete.columns:
            continue
        result = repeated_measures_summary(
            complete[[outcome, "condition", "participant_id"]].to_dict(orient="records"),
            value_key=outcome,
        )
        stats[outcome] = result
        for condition, summary in result["by_condition"].items():
            comparison = result["comparisons_vs_control"].get(condition, {})
            rows.append(
                {
                    "outcome": outcome,
                    "condition": condition,
                    "n": summary["n"],
                    "mean": summary["mean"],
                    "median": summary["median"],
                    "sd": summary["sd"],
                    "ci_low": summary["ci_mean"]["ci_low"],
                    "ci_high": summary["ci_mean"]["ci_high"],
                    "mean_diff_vs_control": comparison.get("mean_difference"),
                    "p_value_wilcoxon": comparison.get("p_value"),
                    "p_value_holm": comparison.get("p_value_holm"),
                    "rank_biserial": comparison.get("effect_size"),
                    "cohens_d": comparison.get("cohens_d"),
                }
            )
    return stats, pd.DataFrame(rows)


def _plot_condition_degradation(condition_table: pd.DataFrame, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    outcomes = [
        ("window1_speed_change_percent_vs_baseline", "Speed change vs baseline (%)"),
        ("window1_error_rate_change_vs_baseline", "Error-rate change vs baseline"),
    ]
    for axis, (outcome, title) in zip(axes, outcomes):
        subset = condition_table[condition_table["outcome"] == outcome]
        subset = subset.sort_values("mean", ascending=True)
        means = subset["mean"].to_numpy()
        lower = means - subset["ci_low"].to_numpy()
        upper = subset["ci_high"].to_numpy() - means
        axis.barh(subset["condition"], means, xerr=[lower, upper], color="#4c72b0", alpha=0.85)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(title)
        axis.set_xlabel("Mean (95% bootstrap CI)")
        axis.grid(axis="x", alpha=0.25)
        axis.tick_params(axis="y", labelsize=8)
    fig.suptitle(
        "Synthetic trial dataset: window-1 change from baseline by interruption condition (not human data)",
        fontsize=10,
    )
    fig.savefig(figures / "condition_degradation.png", dpi=160)
    plt.close(fig)


def _plot_recovery(recovery_dir: Path, figures: Path) -> None:
    km_path = recovery_dir / "kaplan_meier_by_condition.csv"
    if not km_path.exists():
        return
    km = pd.read_csv(km_path)
    fig, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for condition, frame in km.groupby("condition"):
        frame = frame.sort_values("time")
        axis.step(frame["time"], frame["survival"], where="post", label=condition)
        axis.fill_between(
            frame["time"], frame["ci_low"], frame["ci_high"], step="post", alpha=0.08
        )
    axis.set_xlabel("Post-interruption window")
    axis.set_ylabel("Proportion not yet recovered (KM)")
    axis.set_ylim(0, 1.02)
    axis.set_xticks(range(0, 7))
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    axis.set_title("Synthetic trial dataset: operational recovery by condition (provisional criteria)")
    fig.savefig(figures / "recovery_kaplan_meier.png", dpi=160)
    plt.close(fig)


def _plot_error_model(bundle: dict, figures: Path) -> None:
    metrics = bundle["metrics"]
    multiclass = metrics["test_multiclass"]
    cm = np.asarray(multiclass["confusion_matrix"], dtype=float)
    labels = multiclass["labels"]
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    fig, axis = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axis.set_yticklabels(labels, fontsize=8)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Model A held-out participant character classification (row-normalized)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                axis.text(
                    j,
                    i,
                    f"{int(cm[i, j])}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if normalized[i, j] > 0.5 else "black",
                )
    fig.savefig(figures / "error_confusion_matrix.png", dpi=160)
    plt.close(fig)

    binary = metrics["test_binary_error_detection"]["argmax"]
    if "roc_curve" in binary and "pr_curve" in binary:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        axes[0].plot(binary["roc_curve"]["fpr"], binary["roc_curve"]["tpr"], color="#c44e52")
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=0.8)
        axes[0].set_title(f"Error vs correct ROC (AUC={_fmt(binary.get('roc_auc'))})")
        axes[0].set_xlabel("False positive rate")
        axes[0].set_ylabel("True positive rate")
        axes[1].plot(binary["pr_curve"]["recall"], binary["pr_curve"]["precision"], color="#4c72b0")
        axes[1].set_title(f"Error vs correct PR (AP={_fmt(binary.get('pr_auc'))})")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.suptitle("Model A causal keydown error detector on held-out synthetic participants", fontsize=10)
        fig.savefig(figures / "error_roc_pr.png", dpi=160)
        plt.close(fig)

    top = metrics.get("feature_importance_top10", [])
    if top:
        frame = pd.DataFrame(top).sort_values("importance_mean")
        fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
        axis.barh(
            frame["feature"],
            frame["importance_mean"],
            xerr=frame["importance_std"],
            color="#55a868",
            alpha=0.85,
        )
        axis.set_xlabel("Permutation importance (macro-F1 decrease)")
        axis.set_title("Model A: top causal keydown features (held-out participants)")
        axis.tick_params(axis="y", labelsize=8)
        axis.grid(axis="x", alpha=0.25)
        fig.savefig(figures / "error_feature_importance.png", dpi=160)
        plt.close(fig)


def _plot_anomaly(predictions_path: Path, figures: Path) -> None:
    if not predictions_path.exists():
        return
    frame = pd.read_csv(predictions_path)
    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for label, name in ((0, "Non-anomalous"), (1, "Anomalous")):
        subset = frame[frame["anomaly"].astype(int) == label]
        axis.hist(
            subset["isolation_forest_score"],
            bins=20,
            alpha=0.55,
            label=f"{name} (n={len(subset)})",
            density=True,
        )
    axis.set_xlabel("Isolation Forest anomaly score (higher = more anomalous)")
    axis.set_ylabel("Density")
    axis.set_title("Model E out-of-fold anomaly scores on synthetic post sessions")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.savefig(figures / "anomaly_scores.png", dpi=160)
    plt.close(fig)


def _plot_degradation_predictions(predictions_path: Path, figures: Path) -> None:
    if not predictions_path.exists():
        return
    frame = pd.read_csv(predictions_path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for axis, target, label in zip(
        axes,
        ["speed_change_percent", "error_rate_change"],
        ["Speed change (%)", "Error-rate change"],
    ):
        actual = frame[f"{target}_actual"].astype(float)
        predicted = frame[f"{target}_prediction"].astype(float)
        axis.scatter(actual, predicted, s=14, alpha=0.6, color="#4c72b0")
        low = float(min(actual.min(), predicted.min()))
        high = float(max(actual.max(), predicted.max()))
        axis.plot([low, high], [low, high], linestyle="--", color="gray", linewidth=0.8)
        axis.set_xlabel(f"Actual {label}")
        axis.set_ylabel(f"Predicted {label}")
        axis.set_title(label)
        axis.grid(alpha=0.25)
    fig.suptitle("Model B held-out test participants: predicted vs actual degradation", fontsize=10)
    fig.savefig(figures / "degradation_actual_vs_predicted.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODEL_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    models_dir = args.models_dir
    evaluation_dir = args.output_dir or (models_dir / "evaluation")
    figures_dir = evaluation_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    bundles: dict[str, dict] = {}
    for model_key, letter in MODEL_DIRS.items():
        artifact_dir = models_dir / model_key
        if not artifact_dir.exists():
            print(f"[skip] {model_key} artifact missing at {artifact_dir}")
            continue
        bundle = load_bundle(artifact_dir, expected_model_name=model_key)
        bundles[model_key] = bundle
        print(f"[loaded] Model {letter}: {model_key} (version {bundle['metadata']['model_version']})")

    complete, _, _ = load_trial_datasets()
    condition_stats, condition_table = _condition_stats(complete)
    condition_table.to_csv(evaluation_dir / "condition_summary.csv", index=False)
    (evaluation_dir / "condition_statistics.json").write_text(
        json.dumps(condition_stats, indent=2, default=str), encoding="utf-8"
    )
    _plot_condition_degradation(condition_table, figures_dir)

    summary_rows: list[dict] = []
    markdown_lines: list[str] = [
        "# HCSD v2 synthetic model evaluation summary",
        "",
        "**Status: synthetic pipeline-validation only. These are not human empirical results.**",
        "Real participant data has not been collected yet; every artifact is marked",
        "`synthetic_pipeline_validation_only` with `real_data_evaluation: pending`.",
        "",
        "## Model A - error detection/classification (synthetic keystroke streams)",
        "",
    ]

    if "error_classifier" in bundles:
        bundle = bundles["error_classifier"]
        m = bundle["metrics"]
        selected = m["selected"]
        test_m = m["test_multiclass"]
        binary = m["test_binary_error_detection"]["argmax"]
        align = m["alignment_detector_synthetic_validation"]
        summary_rows.extend(
            [
                {
                    "model": "A",
                    "component": "causal error classifier (selected)",
                    "metric": "held-out accuracy / macro-F1 / weighted-F1",
                    "value": f"{_fmt(test_m['accuracy'])} / {_fmt(test_m['f1_macro'])} / {_fmt(test_m['f1_weighted'])}",
                },
                {
                    "model": "A",
                    "component": f"causal error classifier ({selected['model']})",
                    "metric": "binary error-vs-correct F1 / ROC-AUC / PR-AUC",
                    "value": f"{_fmt(binary['f1'])} / {_fmt(binary.get('roc_auc'))} / {_fmt(binary.get('pr_auc'))}",
                },
                {
                    "model": "A",
                    "component": "alignment/correction detector (rule-based)",
                    "metric": "synthetic error-level precision / recall / F1",
                    "value": f"{_fmt(align['error_level']['precision'])} / {_fmt(align['error_level']['recall'])} / {_fmt(align['error_level']['f1'])}",
                },
            ]
        )
        markdown_lines.extend(
            [
                f"- Selected causal classifier (participant-grouped CV macro-F1): **{selected['model']}** ({_fmt(selected['cv_macro_f1'])} +/- {_fmt(selected['cv_macro_f1_std'])})",
                f"- Held-out participant character rows (n={test_m['n']}): accuracy {_fmt(test_m['accuracy'])}, macro-F1 {_fmt(test_m['f1_macro'])}, weighted-F1 {_fmt(test_m['f1_weighted'])}, ROC-AUC (OvR macro) {_fmt(test_m.get('roc_auc_ovr_macro'))}",
                f"- Binary error-vs-correct (argmax): F1 {_fmt(binary['f1'])}, precision {_fmt(binary['precision'])}, recall {_fmt(binary['recall'])}, ROC-AUC {_fmt(binary.get('roc_auc'))}, PR-AUC {_fmt(binary.get('pr_auc'))}",
                f"- Real-time detection: {_fmt(m['real_time_detection']['argmax']['errors_detected_per_session'])} errors/session, {_fmt(m['real_time_detection']['argmax']['false_alarms_per_session'])} false alarms/session, latency 0 ms by construction",
                f"- Deterministic alignment/correction detector vs injected synthetic errors: precision {_fmt(align['error_level']['precision'])}, recall {_fmt(align['error_level']['recall'])}, F1 {_fmt(align['error_level']['f1'])}; corrected-error latency mean {_fmt(align['corrected_error_latency']['detection_latency_mean_ms'])} ms, median {_fmt(align['corrected_error_latency']['detection_latency_median_ms'])} ms",
                "- Deletions produce no keydown and are only detectable by alignment; rare classes (punctuation, insertion) have very few synthetic examples.",
                "",
            ]
        )
        _plot_error_model(bundle, figures_dir)

    if "degradation" in bundles:
        bundle = bundles["degradation"]
        m = bundle["metrics"]
        markdown_lines.extend(["## Model B - post-interruption degradation regression", ""])
        for target in ("speed_change_percent", "error_rate_change"):
            selected = m["targets"][target]["selected"]
            baseline_rows = [
                row
                for row in m["test_rows"]
                if row.get("target") == target and row.get("model") == "condition_average"
            ]
            baseline_text = ""
            if baseline_rows:
                baseline_text = f"; condition-average baseline MAE {_fmt(baseline_rows[0].get('MAE'))}, R2 {_fmt(baseline_rows[0].get('R2'))}"
            markdown_lines.append(
                f"- `{target}`: selected **{selected['model']}** ({selected['mode']} features); test MAE {_fmt(selected['test']['MAE'])}, RMSE {_fmt(selected['test']['RMSE'])}, R2 {_fmt(selected['test']['R2'])}{baseline_text}"
            )
            summary_rows.append(
                {
                    "model": "B",
                    "component": f"{target} ({selected['model']}, {selected['mode']})",
                    "metric": "held-out MAE / RMSE / R2",
                    "value": f"{_fmt(selected['test']['MAE'])} / {_fmt(selected['test']['RMSE'])} / {_fmt(selected['test']['R2'])}",
                }
            )
        if m.get("loso"):
            markdown_lines.append(
                "- LOSO on training participants: "
                + "; ".join(
                    f"{row['target']} MAE {_fmt(row['loso_mae_mean'])} (R2 {_fmt(row['loso_r2_mean'])})"
                    for row in m["loso"]
                )
            )
        markdown_lines.append("")
        _plot_degradation_predictions(
            models_dir / "degradation" / "predictions.csv", figures_dir
        )

    if "impact" in bundles:
        bundle = bundles["impact"]
        m = bundle["metrics"]
        selected = m["selected"]
        markdown_lines.extend(["## Model C - interruption impact classification", ""])
        markdown_lines.append(
            f"- Selected **{selected['model']}** ({selected['mode']} features); held-out accuracy {_fmt(m['test']['accuracy'])}, macro-F1 {_fmt(m['test']['f1_macro'])}, weighted-F1 {_fmt(m['test']['f1_weighted'])}, ROC-AUC (OvR macro) {_fmt(m['test'].get('roc_auc_ovr_macro'))}"
        )
        markdown_lines.append(
            f"- Majority-class baseline: accuracy {_fmt(m['majority_baseline_test']['accuracy'])}, macro-F1 {_fmt(m['majority_baseline_test']['f1_macro'])}"
        )
        markdown_lines.append(
            f"- Impact thresholds (training control quantiles 50/75/90): {', '.join(_fmt(v, 4) for v in m['thresholds'])} (provisional definition, not clinical cut-offs)"
        )
        summary_rows.append(
            {
                "model": "C",
                "component": f"impact classifier ({selected['model']}, {selected['mode']})",
                "metric": "held-out accuracy / macro-F1 / weighted-F1",
                "value": f"{_fmt(m['test']['accuracy'])} / {_fmt(m['test']['f1_macro'])} / {_fmt(m['test']['f1_weighted'])}",
            }
        )
        markdown_lines.append("")

    if "recovery" in bundles:
        bundle = bundles["recovery"]
        m = bundle["metrics"]
        selected = m["selected"]
        test = m["test"]
        markdown_lines.extend(["## Model D - recovery survival analysis", ""])
        markdown_lines.append(
            f"- Selected **{selected['model']}** ({selected['mode']} features); CV C-index {_fmt(selected['cv_c_index'])}, held-out C-index {_fmt(test['c_index'])}, constant-median baseline C-index {_fmt(test['constant_median_baseline_c_index'])}"
        )
        markdown_lines.append(
            f"- Held-out recovery outcomes: {test['recovered_n']} recovered / {test['censored_n']} right-censored at window 6. Regression on recovered trials only is biased (R2 {_fmt(test['regression_on_recovered_only'].get('R2'))}) and not used as the primary metric."
        )
        markdown_lines.append(
            f"- Recovery criteria (provisional): {json.dumps(m['recovery_criteria'])}"
        )
        summary_rows.append(
            {
                "model": "D",
                "component": f"recovery Weibull AFT ({selected['mode']})",
                "metric": "CV C-index / held-out C-index / baseline C-index",
                "value": f"{_fmt(selected['cv_c_index'])} / {_fmt(test['c_index'])} / {_fmt(test['constant_median_baseline_c_index'])}",
            }
        )
        markdown_lines.append("")
        _plot_recovery(models_dir / "recovery", figures_dir)

    if "anomaly" in bundles:
        bundle = bundles["anomaly"]
        m = bundle["metrics"]
        selected_name = m["selected"]
        selected = m["by_model"][selected_name]
        markdown_lines.extend(["## Model E - anomaly detection", ""])
        markdown_lines.append(
            f"- Selected detector **{selected_name}** (by PR-AUC on out-of-fold synthetic post sessions); ROC-AUC {_fmt(selected.get('roc_auc'))}, PR-AUC {_fmt(selected.get('pr_auc'))}, F1 at reference-calibrated threshold {_fmt(selected['f1'])}, precision {_fmt(selected['precision'])}, recall {_fmt(selected['recall'])}, FPR {_fmt(selected['false_positive_rate'])}"
        )
        markdown_lines.append(
            f"- Evaluation: {m['evaluation']['evaluation_sessions']} post sessions, {m['evaluation']['positive_anomaly_sessions']} synthetic positive anomaly sessions; {m['evaluation']['cross_validation']}."
        )
        markdown_lines.append(
            "- An anomaly flag means unusual typing behaviour relative to baseline; it is **not** an interruption-induced error diagnosis."
        )
        for name, values in m["by_model"].items():
            summary_rows.append(
                {
                    "model": "E",
                    "component": f"anomaly detector ({name})",
                    "metric": "ROC-AUC / PR-AUC / F1 / FPR",
                    "value": f"{_fmt(values.get('roc_auc'))} / {_fmt(values.get('pr_auc'))} / {_fmt(values['f1'])} / {_fmt(values['false_positive_rate'])}",
                }
            )
        markdown_lines.append("")
        _plot_anomaly(models_dir / "anomaly" / "predictions.csv", figures_dir)

    markdown_lines.extend(
        [
            "## Condition-level statistics (synthetic trial dataset, n=1440 trials, 180 participants)",
            "",
            "Each participant contributed exactly one trial per condition; paired Wilcoxon signed-rank tests compare each interruption condition with the No-interruption control, with Holm correction across conditions. See `condition_summary.csv` and `condition_statistics.json`.",
            "",
            "| Outcome | Control mean | Largest condition mean | Kruskal-Wallis p |",
            "| --- | --- | --- | --- |",
        ]
    )
    for outcome, result in condition_stats.items():
        control_mean = result["by_condition"].get("No interruption", {}).get("mean")
        others = [
            (condition, values["mean"])
            for condition, values in result["by_condition"].items()
            if condition != "No interruption"
        ]
        if others:
            largest = max(others, key=lambda pair: pair[1])
        else:
            largest = ("NA", None)
        markdown_lines.append(
            f"| {outcome} | {_fmt(control_mean)} | {largest[0]} ({_fmt(largest[1])}) | {_fmt(result['kruskal'].get('p_value'), 4)} |"
        )
    markdown_lines.extend(
        [
            "",
            "## Artifact status",
            "",
            "| Model | Artifact | Version | Dataset | Evaluation status | Real-data evaluation |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for model_key, bundle in bundles.items():
        meta = bundle["metadata"]
        markdown_lines.append(
            f"| {MODEL_DIRS[model_key]} | {model_key} | {meta.get('model_version')} | synthetic={meta.get('dataset', {}).get('synthetic')} | {meta.get('evaluation_status')} | {meta.get('real_data_evaluation')} |"
        )
    markdown_lines.extend(
        [
            "",
            "## Figures",
            "",
            "- `figures/condition_degradation.png`",
            "- `figures/degradation_actual_vs_predicted.png`",
            "- `figures/error_confusion_matrix.png`",
            "- `figures/error_roc_pr.png`",
            "- `figures/error_feature_importance.png`",
            "- `figures/recovery_kaplan_meier.png`",
            "- `figures/anomaly_scores.png`",
            "",
        ]
    )

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(evaluation_dir / "model_summary.csv", index=False)
    (evaluation_dir / "summary.md").write_text("\n".join(markdown_lines), encoding="utf-8")
    print(f"Evaluation written to {evaluation_dir}")
    print(summary_frame.to_string(index=False))


if __name__ == "__main__":
    main()
