# HCSD v2 synthetic model evaluation summary

**Status: synthetic pipeline-validation only. These are not human empirical results.**
Real participant data has not been collected yet; every artifact is marked
`synthetic_pipeline_validation_only` with `real_data_evaluation: pending`.

## Model A - error detection/classification (synthetic keystroke streams)

- Selected causal classifier (participant-grouped CV macro-F1): **linear_svm** (0.299 +/- 0.038)
- Held-out participant character rows (n=3213): accuracy 0.937, macro-F1 0.287, weighted-F1 0.938, ROC-AUC (OvR macro) 0.801
- Binary error-vs-correct (argmax): F1 0.219, precision 0.210, recall 0.230, ROC-AUC 0.712, PR-AUC 0.201
- Real-time detection: 0.591 errors/session, 2.227 false alarms/session, latency 0 ms by construction
- Deterministic alignment/correction detector vs injected synthetic errors: precision 0.963, recall 0.945, F1 0.954; corrected-error latency mean 377.686 ms, median 265.639 ms
- Deletions produce no keydown and are only detectable by alignment; rare classes (punctuation, insertion) have very few synthetic examples.

## Model B - post-interruption degradation regression

- `speed_change_percent`: selected **ridge** (duration features); test MAE 4.907, RMSE 5.987, R2 0.354; condition-average baseline MAE 5.161, R2 0.259
- `error_rate_change`: selected **ridge** (duration features); test MAE 0.011, RMSE 0.014, R2 0.214; condition-average baseline MAE 0.012, R2 0.157
- LOSO on training participants: speed_change_percent MAE 4.710 (R2 0.202); error_rate_change MAE 0.011 (R2 0.033)

## Model C - interruption impact classification

- Selected **logistic_regression** (duration features); held-out accuracy 0.531, macro-F1 0.363, weighted-F1 0.544, ROC-AUC (OvR macro) 0.715
- Majority-class baseline: accuracy 0.601, macro-F1 0.188
- Impact thresholds (training control quantiles 50/75/90): 0.0536, 0.1142, 0.1899 (provisional definition, not clinical cut-offs)

## Model D - recovery survival analysis

- Selected **weibull_aft** (duration features); CV C-index 0.712, held-out C-index 0.834, constant-median baseline C-index 0.500
- Held-out recovery outcomes: 18 recovered / 270 right-censored at window 6. Regression on recovered trials only is biased (R2 -7.327) and not used as the primary metric.
- Recovery criteria (provisional): {"speed_tolerance_percent": 10.0, "accuracy_tolerance": 0.02, "pause_multiplier": 1.5, "pause_absolute_margin_s": 0.25, "consecutive_windows": 2}

## Model E - anomaly detection

- Selected detector **isolation_forest** (by PR-AUC on out-of-fold synthetic post sessions); ROC-AUC 0.983, PR-AUC 0.829, F1 at reference-calibrated threshold 0.337, precision 0.203, recall 1.000, FPR 0.492
- Evaluation: 144 post sessions, 16 synthetic positive anomaly sessions; participant-grouped GroupKFold (5 folds); out-of-fold scores on all post sessions.
- An anomaly flag means unusual typing behaviour relative to baseline; it is **not** an interruption-induced error diagnosis.

## Condition-level statistics (synthetic trial dataset, n=1440 trials, 180 participants)

Each participant contributed exactly one trial per condition; paired Wilcoxon signed-rank tests compare each interruption condition with the No-interruption control, with Holm correction across conditions. See `condition_summary.csv` and `condition_statistics.json`.

| Outcome | Control mean | Largest condition mean | Kruskal-Wallis p |
| --- | --- | --- | --- |
| window1_speed_change_percent_vs_baseline | 0.377 | Message notification (-5.551) | 0.0000 |
| window1_error_rate_change_vs_baseline | -0.001 | Cognitively demanding question (0.018) | 0.0000 |
| window1_post_typing_wpm | 49.405 | Message notification (46.739) | 0.0032 |
| window1_post_error_rate | 0.071 | Cognitively demanding question (0.091) | 0.0023 |

## Artifact status

| Model | Artifact | Version | Dataset | Evaluation status | Real-data evaluation |
| --- | --- | --- | --- | --- | --- |
| A | error_classifier | 2.0.0 | synthetic=True | synthetic_pipeline_validation_only | pending |
| B | degradation | 2.0.0 | synthetic=True | synthetic_pipeline_validation_only | pending |
| C | impact | 2.0.0 | synthetic=True | synthetic_pipeline_validation_only | pending |
| D | recovery | 2.0.0 | synthetic=True | synthetic_pipeline_validation_only | pending |
| E | anomaly | 2.0.0 | synthetic=True | synthetic_pipeline_validation_only | pending |

## Figures

- `figures/condition_degradation.png`
- `figures/degradation_actual_vs_predicted.png`
- `figures/error_confusion_matrix.png`
- `figures/error_roc_pr.png`
- `figures/error_feature_importance.png`
- `figures/recovery_kaplan_meier.png`
- `figures/anomaly_scores.png`
