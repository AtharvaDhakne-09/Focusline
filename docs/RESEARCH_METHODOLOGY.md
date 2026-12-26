# HCSD Research Methodology

**Research question.** How do cognitive interruptions influence human typing
performance, keystroke dynamics, error generation, error-correction behaviour
and recovery, and can machine learning detect actual typing errors and quantify
interruption-induced typing degradation?

**Scope note.** This document defines the experimental and analytical protocol.
It does not report empirical findings. Real participant data has not yet been
collected; all current quantitative results come from synthetic data and are
labelled as such (see `docs/EXPERIMENT_RESULTS.md` and
`docs/FINAL_IMPLEMENTATION_REPORT.md`).

---

## 1. Core distinctions

The system implements two separate research tasks and never conflates them:

- **Task A — Real-time typing error detection.** Given a reference text and
  the keystroke stream / submitted text of a single session, identify *actual*
  errors (character-level, word-level, correction events) and classify them.
- **Task B — Interruption-induced performance analysis.** Given pre-interruption
  baseline, interruption characteristics and post-interruption behaviour,
  quantify degradation and recovery. Trial-level aggregates are not error
  detection.

Predicting an aggregate error rate never counts as detecting an actual error.

## 2. Experimental stages

| Stage | Purpose | Inputs | Outputs | Key measurements |
|---|---|---|---|---|
| 1. Participant baseline | Establish individual normal typing | Consent, pseudonym, demographics (optional) | Baseline session(s), `BaselineProfile` | WPM, accuracy, error rate, IKI mean/SD, pause distribution, correction frequency, word completion time |
| 2. Normal typing collection | Confirm baseline stability without interruption | Pre-defined copy-typing passages | Normal-phase sessions | Same as baseline + rhythm variability |
| 3. Controlled interruption | Apply one condition from the condition set | Condition assignment, interruption prompt | Interruption record | Category, duration, task complexity, self-reported cognitive demand, expectedness |
| 4. Post-interruption assessment | Measure behaviour after interruption | Post-phase copy-typing passage, first keydown after resumption | Post session(s) | Time to resume, WPM, accuracy, IKI, pauses, corrections |
| 5. Real-time error detection | Detect errors as they occur | Reference text, keystroke stream | Error records, latency, alarms | Error type, position, correction status/latency, false alarms/session |
| 6. Recovery analysis | Characterise return toward baseline | Baseline profile + sequential post windows | Recovery curve, recovery window or right-censoring | Speed/accuracy/pause deviation per window, operational recovery status |
| 7. ML evaluation | Validate models without participant leakage | Saved features and labels | Model artifacts, metrics, statistical tests | Grouped CV, LOSO, held-out participants, CIs, effect sizes |

Every stage stores `participant_id` (pseudonym), `session_id`, `condition`,
timestamps and `dataset_source` (`real` or `synthetic`).

## 3. Interruption conditions

Eight conditions are supported:

1. Phone call interruption
2. Email notification
3. Message notification
4. Social media notification
5. Cognitive question
6. Unrelated computer task
7. Another person asking a question
8. No interruption (control)

**Control condition is mandatory.** Conditions are assigned with
counterbalancing / randomized order per participant (`hcsd.experiment`),
recorded as `condition_order_index` so order effects can be modelled. The
protocol does not assume equal cognitive effect across conditions.

Interruption metadata recorded per event: category, started_at, ended_at,
duration_seconds, task_complexity_1_5 (researcher rating or standardized task
definition), self_reported_cognitive_demand_1_5 (participant), expectedness,
whether the participant responded, and `resumed_at` (first keystroke after
interruption end). Time-to-resume = `resumed_at - ended_at`.

## 4. Typing tasks

- **Copy typing** (primary): participant reproduces a supplied reference
  passage exactly. Character/word accuracy is computed by alignment to the
  reference.
- **Sentence completion**: partial sentence + required completion; reference
  completion is compared for controlled scoring.
- **Free typing**: open prompt. Error annotation uses explicit criteria
  (spelling, spacing, capitalization, punctuation) and *not* every stylistic
  deviation; requires human verification for research conclusions.
- **Controlled error-correction**: passage with known inserted errors; measures
  detection/correction behaviour.

For controlled tasks, reference-vs-submitted alignment defines errors. For free
typing, alignment-only error labels are provisional and marked accordingly.

## 5. Error taxonomy

Primary categories: insertion, deletion, substitution, transposition,
word-level. Attribute labels: spacing, capitalization, punctuation.
Correction status: corrected, uncorrected.

Errors are located by Levenshtein/sequence alignment between reference and
submitted text (`hcsd.errors`). Adjacent swap pairs are merged into
transpositions. Correction events are traced from the keydown stream: a
Backspace that removes a character mismatching the reference at that position is
a corrected error, timestamped at the erroneous keydown and at the Backspace.
Correction latency = correction timestamp − detection timestamp.

**Matching errors across sources.** Character-level operations are located at
reference/typed indices. Whole-token insertions or deletions are flagged
`word_level`. A spacing error is an operation involving whitespace where the
remaining tokens match. A capitalization error is a case-only letter mismatch.
A punctuation error involves a punctuation character. The full rule order is in
`hcsd/errors.py` and `docs/FEATURE_DICTIONARY.md`.

Edit distance alone is never interpreted as evidence of interruption causation.
Causation requires the experimental design (condition assignment, control,
counterbalancing) and statistical comparison; observational alignment only
describes errors.

## 6. Baseline and deviation definitions

Each participant's baseline is computed only from their completed baseline
sessions, never from post-interruption data. Relative change:

- `speed_change_percent = 100 * (speed_after - speed_baseline) / speed_baseline`
- `accuracy_degradation = accuracy_baseline - accuracy_after`
- `pause_deviation_seconds = pause_after - pause_baseline`
- `error_rate_change = error_rate_after - error_rate_baseline`
- robust z-score `(x - median_baseline) / (1.4826 * MAD_baseline)` per feature.

A slow typist is not assumed disrupted. Models use deviation from the
individual's own distribution; population thresholds are only auxiliaries.

## 7. Operational definition of recovery (provisional)

Recovery is defined operationally, not inferred from a single score. Post-event
typing is segmented into consecutive windows (default: windows of 20 character
keystrokes or the dataset's 6 post windows). A window is **within tolerance** if
all hold:

- `|speed_change_percent| <= 10` (within 10% of baseline speed),
- `accuracy_degradation <= 0.02` (within 2 percentage points of baseline),
- `pause_after <= max(1.5 * pause_baseline, pause_baseline + 0.25 s)`.

**Recovery** occurs at window `i` if windows `i .. i+k-1` (default k = 2, or all
remaining windows if fewer) are all within tolerance. If no such window exists
the trial is **right-censored** at the last observed window. These thresholds
are configurable research parameters (`hcsd.experiment.RecoveryCriteria`) and
must be pre-registered before real-data hypothesis testing. Recovery is never
claimed complete when the criterion is not met.

## 8. Feature measurement windows and leakage rules

Features are grouped into temporal, performance, error-behaviour, behavioural
and interruption groups (`docs/FEATURE_DICTIONARY.md`). Every feature declares
its `window` (session, pre-interruption, post-interruption, rolling causal) and
`available_at` (pre_interruption, during_typing, post_interruption,
post_session).

- **Causal real-time features** may use only current and past keystrokes.
  Future IKIs, future backspaces, final correction status and final accuracy are
  forbidden in real-time detection inputs.
- **Post-interruption analysis features** may use the whole post session.
- **Trial-level trial features** use pre-state and interruption metadata; the
  duration-aware variant is separate and explicitly labelled.
- Preprocessing (imputation, scaling, one-hot encoding) is always fitted inside
  a scikit-learn `Pipeline` on training folds only.
- All grouping uses `participant_id`; no participant appears in both train and
  test.

## 9. Machine learning tasks

| Model | Task | Target | Data currently available |
|---|---|---|---|
| A | Error classification | per-character class: correct / insertion / substitution / transposition / (deletion via alignment) | Synthetic keystroke streams only (pipeline validation); real evaluation pending |
| B | Degradation regression | speed-change % and error-rate change (window 1) | Existing synthetic trial dataset |
| C | Impact classification | no significant / low / moderate / high degradation, thresholds derived from control distribution | Existing synthetic trial dataset |
| D | Recovery behaviour | right-censored recovery window (survival: Weibull AFT) + Kaplan-Meier curves | Existing synthetic 6-window columns |
| E | Anomaly detection | unusual typing session relative to baseline (Isolation Forest, robust z-score, One-Class SVM) | Synthetic keystroke sessions; real pending |

Candidate algorithms, feature sets, metrics and validation are specified in
`docs/ML_ARCHITECTURE.md` and `docs/MODEL_EVALUATION.md`.

## 10. Validation and statistics

- Participant-level `GroupKFold` for model selection; `GroupShuffleSplit` /
  fixed participant-disjoint train/test files for final evaluation;
  Leave-One-Subject-Out (LOSO) where practical.
- Classification: accuracy, precision, recall, F1, macro-F1, weighted-F1,
  confusion matrix, ROC-AUC, PR-AUC, FPR, FNR; detection latency, errors
  detected per session, false alarms per session.
- Regression: MAE, RMSE, R², median absolute error, P90 absolute error.
- Statistical analysis: bootstrap confidence intervals, effect sizes (Cohen's
  d, rank-biserial), Wilcoxon signed-rank / Friedman / Kruskal-Wallis for
  repeated-measures and between-condition comparisons, Holm correction for
  multiple comparisons. Grouping by participant is respected.
- Causality is only claimed if supported by the randomized/counterbalanced
  design and the analysis; otherwise associations are reported as such.

## 11. Current status

- Infrastructure for all stages is implemented (NEW).
- Real participant data: **not collected**.
- Synthetic data: used for pipeline development, testing, and demonstration
  only; clearly labelled as non-empirical.
- Real-data validation of Models A–E: **pending**.
