# HCSD Development Plan

Derived from `docs/PROJECT_AUDIT.md`. Phases are executed in order; each phase
ends with tests and a regression check.

| Phase | Scope | Primary outputs | Verification |
|---|---|---|---|
| 1 | Audit and plan | `docs/PROJECT_AUDIT.md`, this plan | Repository inventory complete |
| 2 | Methodology and definitions | `docs/RESEARCH_METHODOLOGY.md`, `docs/DATA_COLLECTION_PROTOCOL.md`, `docs/DATA_PRIVACY.md`, `docs/FEATURE_DICTIONARY.md` | Terminology consistent with implementation |
| 3 | Keystroke collection core | `hcsd/keystrokes.py`, `hcsd/simulation.py`, `data/` tree with metadata, unit tests | Synthetic keystroke streams processed deterministically |
| 4 | Error pipeline, features, baseline | `hcsd/errors.py`, `hcsd/features.py`, `hcsd/baseline.py`, `hcsd/experiment.py`, tests | Alignment categories and feature leakage tests pass |
| 5 | ML models A–E and validation | `hcsd/models/*`, `hcsd/validation.py`, `scripts/train_models.py`, `scripts/evaluate_models.py`, artifacts under `model_outputs/v2/` | Grouped CV, LOSO, metrics, explainability saved; synthetic vs real status recorded |
| 6 | Backend and database | `app/backend/database.py`, `app/backend/migrations/`, expanded API | API tests pass; old endpoints still work |
| 7 | Frontend modules | React components for dashboard, typing assessment, experiment, error detection, analysis, profile, analytics; preserved simulator | `npm run build` succeeds |
| 8 | Automated tests | `tests/` unit/API/ML/edge-case suite | Full pytest suite passes |
| 9 | Documentation and report | Remaining docs, README, `docs/FINAL_IMPLEMENTATION_REPORT.md` | Reproducibility commands verified |

## Phase gates

- No existing root dataset, script, or `model_outputs/` artifact is modified.
- New models are trained only from grouped splits; test participants are never
  used for fitting or selection.
- Synthetic and real data are never mixed silently; every dataset has metadata
  with a `synthetic: true/false` flag.
- Any task requiring real participant data is implemented and clearly marked
  pending empirical validation.
- Each phase ends with a short report: work completed, files changed, tests
  run, remaining limitations.
