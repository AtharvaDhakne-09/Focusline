# HCSD Project Audit

**Date:** 2026-12-27
**Scope:** Full inspection of the repository at `C:\PROJECTS\HCSD_Research` before any modification.
**Auditor:** Implementation pass (Senior AI/ML Research Engineering)

This document records what existed at the start of the upgrade. It is a
description of the pre-existing state, not of the post-upgrade system. Where
new components are mentioned they are explicitly marked **NEW**.

---

## 1. Existing architecture

The repository is a flat collection of standalone analysis scripts plus a small
web application:

```
HCSD_Research/
├── 01_dataset_audit.py … 22_train_application_models.py   # 22 research scripts
├── HCSD_complete_dataset.csv                               # 1,440 × 82 synthetic rows
├── HCSD_train_dataset.csv                                  # 1,152 rows / 144 participants
├── HCSD_test_dataset.csv                                   #   288 rows /  36 participants
├── eda_01..03_*.png                                        # exploratory figures
├── model_outputs/                                          # 61 historical artifacts
├── app/
│   ├── backend/main.py                                     # FastAPI, 265 lines
│   ├── backend/requirements.txt
│   ├── prediction_history.sqlite3                          # 3-table SQLite prototype
│   └── frontend/                                           # React + Vite single-file SPA
└── README.md
```

There is no Python package, no `pyproject.toml`, no test suite, no CI, no
migrations directory, and no `data/` directory separating dataset provenance.

### Backend
- `app/backend/main.py` exposes a FastAPI app (version 2.0.0) with endpoints:
  `GET /api/health`, `POST /api/users`, `GET /api/users/{id}`,
  `POST /api/users/{id}/baseline`, `POST /api/events/predict`,
  `POST /api/events/{id}/complete`, `GET /api/users/{id}/history`,
  `DELETE /api/users/{id}/data`.
- Loads two pre-trained joblib bundles at import time
  (`application_models.joblib`, `production_models.joblib`).
- SQLite tables: `users`, `baselines`, `events` created inline with
  `CREATE TABLE IF NOT EXISTS` in `db()`.
- No authentication, no logging, no request validation beyond Pydantic models,
  no migration tooling.
- The prediction endpoint blends a population duration model with the user's
  own historical category means once ≥2 outcomes exist.

### Frontend
- `app/frontend/src/main.jsx` is a single 131-line file with very long JSX
  lines implementing onboarding, a labelled notification simulator, manual
  baseline entry, prediction timer, history list and a delete-data button.
- Styling in `src/styles.css` (12 KB). Dependencies: React 18, Vite 6,
  `lucide-react`, `recharts`.
- The "typing baseline" screen is a **manual number-entry form**; it does not
  collect keystrokes.

---

## 2. Existing features

| Feature | Exists? | Notes |
|---|---|---|
| Synthetic trial dataset | Yes | 180 participants × 8 conditions, 1,440 rows, 82 columns, no missing values, no duplicate trial IDs |
| EDA / target audit scripts | Yes | 01–03, 07, 12, 14–16, 19–20 |
| Leakage-aware model comparison | Yes | 06, 11, 13, 21; grouped participant splits |
| Recovery-time regression | Yes | Median baseline, random forest, ridge; early vs duration-aware feature sets |
| Application simulator models | Yes | 22: duration, window1 WPM, window1 error-rate random forests |
| Personalization from history | Yes | API blends population model with per-user category history |
| Participant profile & history UI | Yes | Minimal |
| Real keystroke collection | **No** | No keydown/keyup capture anywhere |
| Error detection / taxonomy | **No** | No alignment, no error classes, no correction tracking |
| Individual keystroke baseline | **No** | Only manually entered WPM/error rate |
| Interruption experiment phases | **No** | Only a timer simulator |
| Recovery analysis from real sessions | **No** | Only synthetic window columns |
| Explainability | Partial | `05_model_diagnostics.py` computes permutation importance on synthetic target |
| Tests | **No** | Zero test files |
| Data provenance metadata | **No** | Dataset is synthetic but not housed in a labelled `data/synthetic/` tree |

---

## 3. Existing machine learning models

| Script | Target | Models | Validation |
|---|---|---|---|
| `04_train_baseline_model.py` | `objective_recovery_time_seconds_target` | Dummy median, Random Forest | `GroupShuffleSplit` by participant (80/20) |
| `05_model_diagnostics.py` | same | Random Forest | grouped split, permutation importance |
| `06_leakage_aware_comparison.py` | same | early vs duration-aware comparison | grouped CV |
| `08_final_model_evaluation.py` | same | final candidates | held-out test |
| `10_model_robustness_analysis.py` | same | robustness slices | held-out |
| `11_compare_condition_baseline.py` | same | condition-average baseline vs models | held-out |
| `13_strict_early_feature_evaluation.py` | same | strict early features | held-out |
| `17_stage1_pre_interruption_model.py` | same | Ridge stage-1 | held-out |
| `21_train_complete_model.py` | same | Ridge + RF, early and duration modes | nested `GroupKFold`, held-out test |
| `22_train_application_models.py` | `interruption_duration_seconds`, `window1_post_typing_wpm`, `window1_post_error_rate` | Random Forest | **in-sample fit only; no evaluation** |

All saved artifacts are under `model_outputs/` and are preserved unchanged as
historical benchmarks.

Key historical metrics (synthetic test set, 288 rows / 36 unseen participants):

| Model | MAE (s) | RMSE (s) | R² |
|---|---|---|---|
| Training-median dummy | 7.705 | 9.448 | -0.003 |
| Stage-1 pre-interruption Ridge (`17`) | 7.479 | 9.288 | 0.031 |
| Strict early-feature model (`13`) | 7.572 | 9.381 | 0.011 |
| Early RF (`21`, test) | 4.702 | 6.267 | 0.559 |
| Duration-aware RF (`21`, test) | 4.376 | 5.717 | 0.633 |

These numbers are **synthetic pipeline checks**, not human evidence.

---

## 4. Dataset description

- **File(s):** `HCSD_complete_dataset.csv` (1,440 × 82),
  `HCSD_train_dataset.csv` (1,152 × 82, 144 participants),
  `HCSD_test_dataset.csv` (288 × 82, 36 participants).
- **Unit of observation:** one trial = one participant × one interruption
  condition. `participant_id` P001–P180; 8 conditions, 180 trials each.
- **Conditions:** Phone call, Email notification, Message notification, Social
  media notification, Cognitively demanding question, Unrelated computer task,
  Another person asking a question, No interruption (control).
- **Feature groups present:**
  - trial metadata (`trial_id`, `trial_order`, `condition`, `task_type`);
  - pre-interruption state (sleep, fatigue, stress, focus, familiarity,
    expected difficulty, environment, deadline pressure);
  - interruption characteristics (type, expectedness, duration, urgency,
    relevance, cognitive demand, response, emotional disturbance);
  - synthetic baseline typing values;
  - subjective recovery ratings and perceived recovery category;
  - `objective_recovery_time_seconds_target` (synthetic target) and
    `recovery_observed_before_60s`;
  - demographics/self-report questionnaire;
  - six post-interruption windows (`window1..6_post_typing_wpm`,
    `_post_error_rate`, `_post_pause_seconds`, `_correction_actions_count`,
    `_error_rate_change_vs_baseline`, `_speed_change_percent_vs_baseline`).
- **Provenance:** No collection script or raw trial records are present. The
  target and window columns are visibly generated (see `07_target_audit.py`,
  `12_investigate_target_generation.py`). The data is treated as **synthetic**
  throughout this project.
- **Granularity limitation:** no raw keystroke events, no timestamps, no typed
  text, no character-level errors. Any keystroke-level research is impossible
  from this dataset alone.

---

## 5. Current evaluation methodology

- Participant-grouped train/test split (`GroupShuffleSplit`, 80/20) and
  `GroupKFold` inside training participants. No participant overlap verified
  by assertions in `21_train_complete_model.py`.
- Regression metrics: MAE, RMSE, R², median absolute error, P90 absolute error.
- Baselines: training median and condition-average.
- No classification metrics (no classification task exists).
- No confidence intervals, effect sizes, significance tests, or multiple
  comparison correction (scripts 03 and 17 report descriptive statistics only).
- No calibration, no PR-AUC/ROC-AUC, no false alarm or latency analysis.
- No model artifact versioning beyond filenames; no feature schema saved;
  `22_train_application_models.py` produces no metrics at all.

---

## 6. Existing strengths (preserve)

1. **Participant-grouped evaluation is already respected** in the main
   training scripts (`21`, `04`, `06`, `13`). Train/test participant IDs are
   disjoint (verified: 144 vs 36, zero overlap).
2. **Leakage-aware reasoning is documented** in `21` and `11`: early features
   vs duration-aware features are compared separately, and the absence of a
   verified post-resumption timestamp is explicitly stated.
3. **Target-generation scepticism** exists (`07`, `12`, `15`, `16`): the repo
   already flags that the recovery target is synthetic.
4. **Historical outputs preserved** in `model_outputs/` with named baselines.
5. **A working, clearly labelled simulator application**: React + FastAPI,
   SQLite persistence, delete-my-data action, labelled synthetic event handling.
6. **Simple, understandable feature pipeline** that can be reused for the
   trial-level Model B/C/D/E on the existing synthetic dataset.
7. **README already distinguishes synthetic targets and absence of real
   resumption timestamps.**

---

## 7. Technical problems

1. No Python package structure, typing, docstrings, logging, or configuration.
2. No tests of any kind; no API tests; no ML pipeline tests.
3. Backend loads artifacts at import time and crashes if missing; no model
   version checking; no schema validation against incoming feature frames.
4. `22_train_application_models.py` never evaluates its models and fits on all
   rows without grouped CV.
5. SQLite schema is created inline, no migrations, no constraints/foreign keys,
   no transactions around multi-statement writes, no indexes.
6. No authentication/authorization; any caller with a user ID can read/delete.
   Acceptable for local prototype, must be documented and hardened.
7. `main.jsx` is a single monolithic file with very long lines; hard to
   maintain or test.
8. Frontend baseline is manually typed numbers, not measured behaviour.
9. `01_dataset_audit.py` error message mentions an Excel file though it reads
   CSV; `02` imports `seaborn`, which is not in requirements.
10. Reproducibility gaps: no pinned dependency lock, no seeds documented outside
    code, no artifact manifest, no run instructions for training all scripts.
11. No separation of synthetic and real data directories or metadata.
12. `model_outputs/` mixes many intermediate CSVs/PNGs with final artifacts;
    no clear artifact contract.

---

## 8. Scientific and methodological limitations

1. **No real human data at all.** Every reported score comes from a synthetic
   generator whose functional form is unknown.
2. **Task conflation.** Predicting an aggregate recovery time is not detecting
   an actual typing error. The repo has no error-detection task.
3. **No keystroke-level measurements.** IKI, hold duration, bursts, correction
   latency and character-level errors are absent.
4. **Baseline is a static synthetic column**, not an individual's measured
   distribution.
5. **Interruption conditions are not experimentally controlled**: there is no
   phase protocol, no counterbalancing record, no interruption duration log,
   no control group procedure beyond a column.
6. **The recovery target is essentially a function of interruption duration**
   (duration-aware R² ≈ 0.63 vs strict early R² ≈ 0.01). Any strong score
   reflects the generator, not cognitive science.
7. **No statistical inference**: no repeated-measures tests, no confidence
   intervals, no effect sizes, no multiplicity control.
8. **No operational definition of recovery**, so "recovery time" is whatever
   the generator emitted.
9. **No error taxonomy or annotation criteria**, so accuracy is an unexplained
   scalar.
10. **No anomaly detection** and no distinction between anomaly and error.
11. **Impact categories do not exist**; no defensible severity thresholds.
12. **Explainability is limited to permutation importance** on one synthetic
    target; no SHAP, no per-prediction explanation.
13. **Application personalization blends history heuristically** (0.35/0.65)
    with no validation that it improves anything.
14. **No privacy notice, consent record, or retention policy** beyond a delete
    endpoint.
15. **No external dataset investigation**; no licensing review.

---

## 9. Data leakage risks identified

| Risk | Where | Status |
|---|---|---|
| Post-interruption duration used to predict recovery time | `04`, `05` include `interruption_duration_seconds` in "pre" features | Identified; `21` separates early vs duration modes |
| Window features could leak target if used as inputs | `04`/`21` correctly exclude window columns | Low |
| Participant leakage | `21` asserts disjoint IDs; `22` has no split | `22` must be replaced by grouped evaluation |
| Preprocessing leakage | Pipelines fit imputer/encoder inside `Pipeline` in `21` | OK there; ad-hoc scripts risk it |
| Target leakage via target-generation formula | Target derived from duration/condition features | Inherent to synthetic data; must be labelled |
| Test-set contamination during model selection | `21` selects inside CV on train only, then evaluates once | OK |
| Application-model training on all data | `22` fits on complete dataset including future test rows | Fixed by new pipelines using grouped CV and saved held-out evaluation |
| Baseline features in existing dataset are participant constants but not derived from measured baseline | Synthetic column | Must not be treated as measured personal baseline |

---

## 10. Components to preserve

- All root CSV datasets, unchanged.
- All 22 root scripts, unchanged (historical analysis record).
- All files in `model_outputs/`, unchanged (historical benchmarks).
- `app/prediction_history.sqlite3` existing data, migrated additively.
- Existing React simulator workflow (onboarding, labelled notification
  simulator, timer, prediction history, delete-data) — preserved inside the
  upgraded UI.
- Existing FastAPI endpoints — preserved with backward-compatible contracts.
- The honest disclaimers already in README and code.

---

## 11. Components needing modification

- Backend: modularise, add DB migrations, new research tables/endpoints, model
  registry with version/schema validation, logging, consent handling.
- Frontend: restructure into components while preserving simulator; add real
  keystroke typing assessment, experiment phases, real-time error display,
  performance analysis, participant profile, research analytics.
- README: restructure around research problem, methodology, datasets,
  implemented vs planned, limitations.
- Dependencies: explicit pinned research requirements.
- Model artifact handling: versioned directory and manifest; no silent fallback.

---

## 12. Missing components that must be developed

1. `docs/` research documentation set (this audit plus methodology, feature
   dictionary, collection protocol, privacy, ML architecture, evaluation,
   results, limitations, reproducibility, final report).
2. `data/` tree with `synthetic/`, `raw/`, `processed/`, `external/` and
   dataset metadata (source, collection method, counts, synthetic flag,
   collection date, feature definitions, missingness, preprocessing history).
3. Controlled keystroke collection: keydown/keyup capture, IKI, hold duration,
   pauses, bursts, corrections, copy typing / sentence completion / free typing
   / error-correction tasks.
4. Error taxonomy and alignment pipeline (Levenshtein / sequence alignment;
   insertion, deletion, substitution, transposition, word-level, spacing,
   capitalization, punctuation, corrected/uncorrected; correction status and
   correction latency).
5. Feature engineering module with grouped features, measurement windows and
   leakage rules.
6. Individual baseline system with relative-deviation computations.
7. Interruption experiment protocol engine (baseline → normal → interruption →
   post → recovery, all 8 conditions, counterbalancing, control).
8. Separate ML models A–E with participant-level validation, classification and
   regression metrics, statistical analysis, explainability.
9. Synthetic keystroke simulator for pipeline development/testing, explicitly
   labelled non-empirical.
10. Real-data training path that activates when participant data exists and
    otherwise marks evaluations as pending.
11. Automated tests across keystroke processing, error detection, features,
    baselines, ML inference, API, database, frontend build.
12. Reproducible training/evaluation scripts with seeds, metadata, schemas.
13. Frontend research modules and meaningful visualisations.
14. `docs/FINAL_IMPLEMENTATION_REPORT.md` distinguishing what is real vs
    synthetic and what remains pending.

---

## 13. Audit conclusion

The existing repository is a useful, honest prototype for **trial-level
synthetic recovery-time regression** with a working simulator UI. It cannot
answer the stated research question because it contains **no keystroke data,
no error detection, no participant baseline measurement, and no experiment
engine**. The upgrade therefore adds a keystroke-level research core and
separate ML tasks while preserving every existing dataset, script, artifact
and endpoint as a historical benchmark.
