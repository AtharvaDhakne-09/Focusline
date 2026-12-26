# Limitations

## Evidence status

- **No real participant data exist in the repository.** Every model metric is
  synthetic pipeline validation only; bundle metadata explicitly marks
  `real_data_evaluation: pending`. Do not cite the numbers in this project as
  human empirical evidence.
- The supplied synthetic trial dataset and generated keystroke streams reflect
  their generators' assumptions. Condition rankings and effect sizes will not
  transfer to real users without new data collection.
- The original root dataset CSVs, scripts, and legacy `model_outputs/` artifacts
  are retained unchanged for backward compatibility; the legacy companion still
  depends on those synthetic-data artifacts.

## Keystroke collection and error detection

- The typing replay assumes linear typing order. `Delete` and arrow-key
  navigation are counted where relevant but do not alter reconstructed text
  because cursor position is not tracked.
- Deletions (missing reference characters) produce no keydown. They are visible
  only through reference alignment and are absent from per-keydown error labels.
- Word-level alignment is an approximation based on whitespace tokens; whole
  token insertions/deletions are split into character-level records, with the
  category priority spacing -> capitalization -> punctuation -> word_level.
- Model A uses only causal timing features at the current keydown. On synthetic
  data it performs poorly for fine-grained error classes (macro-F1 0.287;
  binary F1 0.219; 2.23 false alarms/session). Rare classes (punctuation,
  insertion, capitalization) have very few examples.
- The alignment detector depends on a known reference passage and identifies
  errors after the session; it is not a real-time detector.
- Typing errors are not by themselves evidence that an interruption caused them.

## Baselines, interruptions, and recovery

- Baseline deviation features require completed baseline sessions. With a
  single participant and few sessions, baseline medians/MADs are unstable; MAD
  of zero yields missing z-scores rather than fabricated values.
- Recovery criteria are provisional operational tolerances (speed within 10%,
  accuracy degradation <= 0.02, pause tolerance, 2 consecutive windows,
  right-censored at window 6). Different criteria change recovery labels and
  survival estimates.
- In `assess_recovery`, the final-window consecutive requirement is clipped to
  available windows, so a within-tolerance final window can satisfy recovery.
  This is documented in code and should be revisited for real-data protocols.
- Only 18 of 288 held-out synthetic trials recovered, limiting Model D's
  C-index reliability; regression on recovered trials only is biased and not
  used as the primary metric.
- Interruption duration, resumption time, and context labels in synthetic data
  are simulator outputs, not measured real-world return-to-task behaviour.
- Model B/C feature modes include "duration" and "context" variants; the
  selected duration mode may not generalize when real interruption metadata are
  richer or noisier.

## Impact labels and anomaly detection

- Impact classes are derived from training-control composite-score quantiles
  (50/75/90) and are not clinical cut-offs; threshold drift across populations
  is expected.
- Model C's accuracy (0.531) is below the majority-class baseline (0.601),
  though its macro-F1 (0.363 vs 0.188) is higher.
- Anomaly flags mean unusual behaviour relative to a baseline; they are not a
  diagnosis of interruption-induced error or cognitive state.
- Model E's Isolation Forest achieves high ROC-AUC (0.983) but a high false
  positive rate (0.492) at the reference-calibrated 95th-percentile threshold.
  Threshold selection needs prospective validation on real data.

## Application and privacy

- A normal browser page cannot read operating-system notifications. The legacy
  "Test event" simulator is labelled; real notification integration would
  require a permissioned extension or native companion, which is not included.
- The Research Lab frontend records full keystroke keydown/keyup streams
  locally in SQLite, which can incidentally capture sensitive typed content if
  a participant types outside the reference passage. Collection should remain
  limited to consenting participants in controlled copy-typing tasks; the
  delete-my-data action removes participant sessions/events/errors/features.
- Research models are not medical devices and output labels must not be
  presented as clinical or diagnostic claims.
- No XGBoost/LightGBM/SHAP dependencies were added; gradient boosting and random
  forest candidates from scikit-learn are used where applicable, and
  permutation importance is the explainability method.
- The backend keeps the legacy endpoints and their v1 artifacts for
  compatibility; this should be retired once legacy data are migrated.
