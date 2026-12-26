# HCSD v2 ML Architecture

## Purpose and status

This document describes the versioned research model layer in `hcsd/models/` and
`model_outputs/v2/`. All five models (A-E) are implemented and trained, but every
artifact is currently **synthetic pipeline validation only**. Real participant
data has not been collected, so no claim of human empirical validity is made.
Each bundle records `evaluation_status: synthetic_pipeline_validation_only` and
`real_data_evaluation: pending` in its metadata.

## Shared contract

- Registry: `hcsd/models/registry.py`; version `MODEL_VERSION = "2.0.0"`,
  `SCHEMA_VERSION = 2`.
- Artifact layout: `model_outputs/v2/<model_key>/` with `model.joblib`,
  `metadata.json`, `feature_schema.json`, `metrics.json` and optional
  `predictions.csv`.
- Bundle contents: fitted estimators, metadata, feature schema, scalars/support
  data, and the target definitions needed for inference.
- Loading is strict and fail-loud (`ModelLoadError`) for missing files, corrupt
  JSON/joblib, schema/version mismatch, model-name mismatch, or invalid status.
  The application has no silent fallback to legacy v1 artifacts.
- Inference lives in `hcsd/inference.py`. Required features are checked before
  prediction and missing fields raise `ValueError` (HTTP 422 through the API).
- Target and label definitions are documented in `docs/RESEARCH_METHODOLOGY.md`
  and `docs/FEATURE_DICTIONARY.md`.

## Model overview

| Key | Model | Task | Inputs | Prediction | Artifact directory |
|---|---|---|---|---|---|
| A | `error_classifier` | Real-time character error detection/classification | Causal per-character keystroke features at keydown | Error class + error probability | `model_outputs/v2/error_classifier/` |
| B | `degradation` | Continuous post-interruption degradation | Duration-mode interruption/pre-interruption features | `speed_change_percent`, `error_rate_change` | `model_outputs/v2/degradation/` |
| C | `impact` | Ordinal-style impact severity | Duration-mode interruption/pre-interruption features | 4-class label + probabilities | `model_outputs/v2/impact/` |
| D | `recovery` | Right-censored recovery time | Duration-mode interruption/pre-interruption features | Median windows + survival at 1, 3, 6 | `model_outputs/v2/recovery/` |
| E | `anomaly` | Baseline-relative anomaly detection | Session features + baseline deviation/z-score features | Per-detector flags and scores | `model_outputs/v2/anomaly/` |

Plus the deterministic alignment/correction detector in `hcsd/errors.py`, which
is evaluated alongside Model A and is not a learned artifact.

## Model A - causal error detection and classification

- **Supervision:** `hcsd.errors.character_labels` aligns the reference and
  reconstructed text and traces Backspace corrections, producing one label per
  character-producing keydown (`correct`, `substitution`, `insertion`,
  `transposition`, `spacing`, `capitalization`, `punctuation`).
- **Causal features:** `hcsd.features.extract_causal_character_rows` emits only
  information available at the current keydown: previous IKI, log IKI, current
  and previous hold duration, rolling IKI statistics, position in word,
  space/uppercase flags, recent backspace counts, time since start, and optional
  baseline IKI ratios. No future IKI, final text, or correction status is used.
- **Candidates:** logistic regression, random forest, and a linear SVM wrapper
  exposing uncalibrated softmax-style scores. Select the best candidate by
  participant-grouped cross-validation macro-F1.
- **Validity boundary:** deletions are missing reference characters and produce
  no keydown; they remain in the alignment error table and are not labels for
  Model A. Corrected errors are recorded by the correction trace.

## Model B - post-interruption degradation regression

- Predicts two continuous outcomes: `speed_change_percent` and
  `error_rate_change` relative to the participant baseline.
- Trains candidate regressors per target (ridge and tree/ensemble alternatives)
  under both **duration** and **context** feature modes. The mode per target is
  selected by validation performance. Current selected mode: duration, ridge.
- Output includes target columns, model name/version, and synthetic-data flag.

## Model C - interruption impact classification

- Labels are derived from training-control composite-score quantiles
  (50th/75th/90th percentiles), producing four ordered classes:
  `no_significant_degradation`, `low_degradation`, `moderate_degradation`,
  `high_degradation`.
- The exact thresholds are stored in the bundle and returned with predictions.
  They are provisional operational labels, not clinical cut-offs.
- Candidate classifiers are compared on participant-grouped CV; current
  selection is logistic regression in duration mode.

## Model D - recovery survival analysis

- Recovery is operationally defined by `RecoveryCriteria`: speed within 10% of
  baseline, accuracy degradation <= 0.02, pause within tolerance, sustained for
  2 consecutive post-interruption windows, right-censored at window 6.
- Training fits a Weibull accelerated failure time model
  (`hcsd/models/recovery.py`) with a custom censored likelihood and
  LOSO/grouped evaluation by concordance index (C-index).
- Inference reports predicted median recovery windows and survival probabilities
  at windows 1, 3, and 6.

## Model E - anomaly detection

- Evaluated against synthetic injected-anomaly post sessions (16 positives of
  144 post sessions).
- Three detectors are trained on baseline/normal reference sessions:
  Isolation Forest, One-Class SVM, and a fixed robust-z statistical detector.
  Participant-grouped out-of-fold scores on post sessions provide threshold-free
  ROC-AUC/PR-AUC; thresholds are set at the 95th percentile of the reference
  distribution.
- Selection uses PR-AUC. Anomaly means unusual typing behaviour relative to a
  participant's baseline; it is **not** proof of interruption-caused error.

## Backend integration

`hcsd/inference.py` bridges bundles to the API:

- `analyze_session` runs feature extraction, alignment/correction tracing,
  anomaly scoring (when a baseline exists), and Model A per-character scoring.
- `predict_degradation`, `predict_impact_context`, and
  `predict_recovery_context` validate and score trial-level feature payloads.
- `app/backend/v2_api.py` caches bundles at startup, exposes `/api/v2/health`,
  `/api/v2/models`, metrics, participants, sessions, events, analysis, baseline,
  analytics, and prediction endpoints. Predictions are logged to
  `prediction_log`.
- `app/backend/main.py` keeps the legacy endpoints and adds the v2 router and
  database migrations through the application lifespan.
