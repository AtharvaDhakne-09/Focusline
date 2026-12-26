# Experiment Results

**Status: synthetic data only.** Every result in this document is produced by
the deterministic synthetic data generator or the supplied synthetic trial
dataset. None is evidence about real human participants.

## Dataset summary

| Dataset | File location | Size | Participants | Provenance |
|---|---|---|---|---|
| Synthetic trial dataset | `data/synthetic/trial_dataset/` | 1440 trials x 82 columns | 180 | Supplied synthetic HCSD trial dataset; root CSVs unchanged |
| Synthetic keystroke streams | `data/synthetic/keystroke_sim/` | 176 sessions, 26,218 events, 12,892 char labels, 584 errors | 16 | `hcsd.simulation.generate_keystroke_dataset`, seed 42 |

Trial split: train 1152 trials / 144 participants, test 288 trials / 36
participants, zero participant overlap. Every participant has one trial per
condition (8 conditions).

Keystroke session phases: baseline 16, normal 16, post 128 normal + 16 anomaly.
All metadata files mark `synthetic: true`; `real_keystroke_data_present()` is
currently false.

## Condition-level effects (synthetic trials)

Each participant contributes one trial per condition, so conditions are
compared with paired Wilcoxon signed-rank tests against the no-interruption
control, with Holm correction across the seven interruption conditions.
Per-condition means/medians/CIs and effect sizes are in
`model_outputs/v2/evaluation/condition_summary.csv`; full statistics are in
`condition_statistics.json`.

| Outcome | Control mean | Largest condition mean | Kruskal-Wallis p |
|---|---:|---|---:|
| `window1_speed_change_percent_vs_baseline` | 0.377 | Unrelated computer task (-12.847) | <0.0001 |
| `window1_error_rate_change_vs_baseline` | -0.0009 | Cognitively demanding question (0.0177) | <0.0001 |
| `window1_post_typing_wpm` | 49.405 | Unrelated computer task (42.620) | 0.0032 |
| `window1_post_error_rate` | 0.0711 | Cognitively demanding question (0.0911) | 0.0023 |

All seven interruption conditions differ significantly from control on both
degradation outcomes after Holm correction. Ordered by speed-change impact
(largest degradation first): Unrelated computer task (-12.85%), Cognitively
demanding question (-12.32%), Phone call (-10.11%), Another person asking a
question (-8.58%), Social media notification (-7.14%), Email notification
(-6.14%), Message notification (-5.55%). These rankings reflect the synthetic
generator's parameters and are not findings about human interruption effects.

## Model results (held-out synthetic participants)

| Model | Primary metric | Result | Reference baseline |
|---|---|---|---|
| A - causal error classifier | Held-out macro-F1; binary error F1 | 0.287; 0.219 | Majority class; PR-AUC 0.201 |
| A - alignment detector | Error-level F1 vs injected errors | 0.954 (P 0.963, R 0.945) | Rule-based, post-hoc |
| B - speed change regression | MAE / R2 | 4.907 / 0.354 | Condition mean MAE 5.161 / R2 0.259 |
| B - error-rate change regression | MAE / R2 | 0.0113 / 0.214 | Condition mean MAE 0.012 / R2 0.157 |
| C - impact classification | Accuracy / macro-F1 | 0.531 / 0.363 | Majority accuracy 0.601 / macro-F1 0.188 |
| D - recovery survival | Held-out C-index | 0.834 (CV 0.712) | Constant median 0.500 |
| E - anomaly detection | ROC-AUC / PR-AUC / F1 | 0.983 / 0.829 / 0.337 | One-Class SVM PR-AUC 0.168 |

Key observations:

1. **Pipeline validity is demonstrated:** synthetic effects injected by the
   generator are recovered by the statistics and models, confirming the data
   flow, splits, and evaluation code work end to end.
2. **Model A is weak as a real-time classifier on synthetic streams:** macro-F1
   0.287 and 2.23 false alarms/session show that timing-only causal features
   poorly separate fine-grained error classes. Rare classes have very few
   examples. The rule-based alignment detector is strong (F1 0.954) but needs a
   reference and is not causal.
3. **Models B/C/D carry modest to moderate signal** from duration/context
   features; Model D's C-index is based on only 18 recovered trials in test.
4. **Model E's ranking performance is strong but threshold precision is poor**
   (FPR 0.492 at the reference-calibrated threshold); thresholds need task- and
   population-specific calibration.

## Reproducing

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_keystrokes.py
.\.venv\Scripts\python.exe scripts\train_models.py
.\.venv\Scripts\python.exe scripts\evaluate_models.py
.\.venv\Scripts\python.exe -m pytest -q
```

See `docs/REPRODUCIBILITY.md` for full environment and verification details.
