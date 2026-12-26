# Model Evaluation

All numbers below come from `model_outputs/v2/evaluation/summary.md` and the
bundle `metrics.json` files. They are **synthetic pipeline-validation results
and must not be presented as human empirical findings**.

## Evaluation protocol

- **Participant-level separation:** every learned model is fit and selected
  without using held-out participants. Trials from the same participant never
  cross train/test boundaries.
- **Trial data:** synthetic HCSD trial dataset (1440 trials, 180 participants;
  train 1152 trials / 144 participants, test 288 / 36; zero participant
  overlap). Each participant has one trial per condition.
- **Keystroke data:** synthetic streams (176 sessions, 16 participants, 26,218
  events, 12,892 character labels, 584 ground-truth errors). Model E scores 144
  post sessions; 16 contain injected anomalies.
- **Grouped CV / LOSO:** GroupKFold over participants and leave-one-subject-out
  (LOSO) where feasible; metrics report mean and spread across folds.
- **Metric families:** accuracy, macro/weighted F1, per-class precision/recall/
  FPR/FNR, ROC-AUC/PR-AUC, MAE/RMSE/R2, C-index, and per-session detection
  rates/false alarms.
- **Uncertainty and statistics:** bootstrap CIs, Wilcoxon signed-rank tests
  against the no-interruption control, Holm correction. Detailed condition
  statistics are in `condition_statistics.json`.

## Model A - error classifier and alignment detector

| Component | Result |
|---|---|
| Selected causal classifier | `linear_svm` (CV macro-F1 0.299 +/- 0.038) |
| Held-out character rows (n=3213) | accuracy 0.937, macro-F1 0.287, weighted-F1 0.938, ROC-AUC OvR macro 0.801 |
| Binary error-vs-correct (argmax) | F1 0.219, precision 0.210, recall 0.230, ROC-AUC 0.712, PR-AUC 0.201 |
| Real-time session detection | 0.591 errors/session, 2.227 false alarms/session, 0 ms latency by construction |
| Alignment/correction detector vs injected synthetic errors | precision 0.963, recall 0.945, F1 0.954 |
| Correction latency (corrected errors) | mean 377.7 ms, median 265.6 ms |

Interpretation: the high accuracy is dominated by the majority `correct` class;
macro-F1 and binary error F1 are low because synthetic keystroke timing carries
weak causal signal for fine-grained error classes. The deterministic alignment
detector is much stronger but requires a reference text and observes errors
after the fact, whereas Model A is the real-time causal classifier.

Label counts in test: correct 3100, substitution 62, transposition 24, spacing
14, insertion 7, capitalization 5, punctuation 1. Deletions have no keydown and
are absent from Model A labels.

## Model B - degradation regression

| Target | Selected model/mode | Test MAE | Test RMSE | Test R2 | Condition-average baseline MAE / R2 |
|---|---|---:|---:|---:|---|
| `speed_change_percent` | ridge, duration | 4.907 | 5.987 | 0.354 | 5.161 / 0.259 |
| `error_rate_change` | ridge, duration | 0.0113 | 0.014 | 0.214 | 0.012 / 0.157 |

LOSO on training participants: speed-change MAE 4.710 (R2 0.202);
error-rate-change MAE 0.011 (R2 0.033). Both targets outperform the
condition-average baseline on held-out participants, but explain only part of
the synthetic variance.

## Model C - impact classification

- Selected `logistic_regression`, duration mode.
- Held-out accuracy 0.531, macro-F1 0.363, weighted-F1 0.544, ROC-AUC OvR macro
  0.715.
- Majority-class baseline accuracy 0.601, macro-F1 0.188. The model improves
  macro-F1 over majority guessing but is less accurate overall than always
  predicting the majority class.
- Thresholds: 0.0536 / 0.1142 / 0.1899 (training control quantiles 50/75/90).

## Model D - recovery survival analysis

- Selected `weibull_aft`, duration mode.
- CV C-index 0.712; held-out C-index 0.834; constant-median baseline 0.500.
- Held-out outcomes: 18 recovered / 270 right-censored at window 6. Only 6.25%
  of held-out trials recovered under the provisional criteria, so C-index
  precision is limited and should be interpreted cautiously.
- Regression on the 18 recovered trials only gives R2 -7.33 and is not used as
  the primary metric (strong selection bias).

## Model E - anomaly detection

| Detector | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest (selected) | 0.983 | 0.829 | 0.337 | 0.203 | 1.000 | 0.492 |
| One-Class SVM | 0.611 | 0.168 | 0.200 | 0.111 | 1.000 | 1.000 |
| Robust-z statistical | 0.864 | 0.466 | 0.219 | 0.123 | 1.000 | 0.891 |

Evaluation used 144 post sessions with 16 synthetic positives under
participant-grouped 5-fold OOF scoring and reference-calibrated 95th-percentile
thresholds. Isolation Forest separates scores well (ROC-AUC 0.983) but at the
reference threshold produces many false positives (FPR 0.492). Anomaly flags
are descriptive, not diagnostic.

## Figures

- `model_outputs/v2/evaluation/figures/condition_degradation.png`
- `model_outputs/v2/evaluation/figures/degradation_actual_vs_predicted.png`
- `model_outputs/v2/evaluation/figures/error_confusion_matrix.png`
- `model_outputs/v2/evaluation/figures/error_roc_pr.png`
- `model_outputs/v2/evaluation/figures/error_feature_importance.png`
- `model_outputs/v2/evaluation/figures/recovery_kaplan_meier.png`
- `model_outputs/v2/evaluation/figures/anomaly_scores.png`
