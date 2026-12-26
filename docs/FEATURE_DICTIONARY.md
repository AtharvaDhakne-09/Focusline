# HCSD Feature Dictionary

Every feature is computed in `hcsd/features.py` (session-level) or
`hcsd/features.py::causal_character_features` (real-time) and is listed below
with its definition, calculation, interpretation, measurement window and
leakage status.

**Window legend**
- `SESSION` — whole completed session (post-session analysis only)
- `CAUSAL` — computed from current and previous keystrokes only (safe for
  real-time inference)
- `PRE` — available before the interruption (or, for trial models, before the
  post phase)
- `TRIAL` — one row = one participant × condition trial

**Leakage rule.** `CAUSAL` features never use future keystrokes, final text,
final accuracy or correction status. `SESSION`/post features must never be
model inputs for a prediction made before the session ends.

---

## A. Temporal features

| Feature | Definition | Calculation | Interpretation | Window |
|---|---|---|---|---|
| `iki_mean_ms` | Mean inter-key interval | mean of differences between consecutive character-producing keydowns | overall typing speed at key level | SESSION |
| `iki_median_ms` | Median IKI | median of IKI list | central tendency robust to pauses | SESSION |
| `iki_std_ms` | SD of IKI | population SD of IKI list | timing dispersion | SESSION |
| `iki_min_ms` | Minimum IKI | min IKI | fastest consecutive key pair | SESSION |
| `iki_max_ms` | Maximum IKI | max IKI | longest gap incl. pauses | SESSION |
| `pause_frequency` | Proportion of pauses | count(IKI ≥ 500 ms) / count(IKI) | hesitation rate | SESSION |
| `long_pause_frequency` | Proportion of long pauses | count(IKI ≥ 2000 ms) / count(IKI) | attentional lapses | SESSION |
| `hold_duration_mean_ms` | Mean key hold | mean(keyup − keydown) per key | motor dwell time | SESSION |
| `hold_duration_median_ms` | Median key hold | median(keyup − keydown) | robust dwell time | SESSION |
| `time_between_words_mean_ms` | Mean boundary latency | mean IKI for keydowns immediately after whitespace | word-transition cost | SESSION |
| `time_between_words_median_ms` | Median boundary latency | median of boundary IKIs | robust word-transition cost | SESSION |
| `pause_p50_ms` | Median pause | median IKI | typical rhythm | SESSION |
| `pause_p90_ms` | 90th-percentile IKI | quantile(IKI, 0.90) | tail hesitation | SESSION |
| `pause_iqr_ms` | IKI interquartile range | q75 − q25 | rhythm spread | SESSION |

## B. Typing performance features

| Feature | Definition | Calculation | Interpretation | Window |
|---|---|---|---|---|
| `gross_wpm` | Gross words per minute | (typed_chars / 5) / (elapsed_seconds / 60) | raw speed | SESSION |
| `net_wpm` | Net words per minute | (max(correct_chars, 0) / 5) / (elapsed_min / 60) | error-adjusted speed | SESSION |
| `chars_per_minute` | Characters per minute | typed_chars / elapsed_min | raw throughput | SESSION |
| `char_accuracy` | Character-level accuracy | max(0, 1 − edit_distance / len(reference)) | correctness vs reference | SESSION |
| `word_accuracy` | Word-level accuracy | max(0, 1 − word_edit_distance / len(ref_words)) | word correctness | SESSION |
| `error_rate` | Character error rate | 1 − char_accuracy | error proportion | SESSION |
| `errors_per_100_chars` | Error frequency | 100 × (1 − char_accuracy) | normalised frequency | SESSION |
| `edit_distance` | Levenshtein distance | min insert/delete/substitute ref→typed | total errors | SESSION |
| `correction_frequency` | Correction rate | correction_actions / typed_chars | correction propensity | SESSION |
| `correction_actions_count` | Correction actions | number of Backspace + Delete keydowns | correction volume | SESSION |
| `elapsed_seconds` | Session duration | last_keydown − first_keydown (s) | time on task | SESSION |
| `char_accuracy` (free typing) | Provisional accuracy | same alignment but labelled provisional | free-typing indicator only | SESSION |

## C. Error behaviour features

| Feature | Definition | Calculation | Interpretation | Window |
|---|---|---|---|---|
| `backspace_count` | Backspaces | count(key == Backspace) | deletion actions | SESSION |
| `delete_count` | Deletes | count(key == Delete) | forward deletions | SESSION |
| `backspace_frequency` | Backspaces per char | backspace_count / typed_chars | correction load | SESSION |
| `delete_frequency` | Deletes per char | delete_count / typed_chars | forward correction load | SESSION |
| `error_correction_latency_mean_ms` | Mean correction latency | mean(correction_ts − error_ts) over corrected errors | time to notice/fix | SESSION |
| `error_correction_latency_median_ms` | Median correction latency | median of same | robust latency | SESSION |
| `corrected_error_count` | Corrected errors | transient errors removed by Backspace | errors fixed | SESSION |
| `uncorrected_error_count` | Uncorrected errors | final alignment errors | errors left in text | SESSION |
| `corrected_uncorrected_ratio` | Correction ratio | corrected / max(1, uncorrected) | whether errors are noticed | SESSION |
| `repeated_correction_count` | Repeated corrections | Backspace runs of length ≥ 2 | under/over-correction | SESSION |
| `consecutive_error_frequency` | Consecutive errors | adjacent error pairs / max(1, error_count − 1) | error propagation | SESSION |
| `error_clustering_max` | Error clustering | max errors within any 10-character span | burst of errors | SESSION |
| `insertion_count`, `deletion_count`, `substitution_count`, `transposition_count` | Taxonomy counts | from alignment | error composition | SESSION |
| `spacing_count`, `capitalization_count`, `punctuation_count`, `word_level_count` | Attribute counts | from alignment attributes | nature of errors | SESSION |

## D. Behavioural / recovery features

| Feature | Definition | Calculation | Interpretation | Window |
|---|---|---|---|---|
| `rhythm_variability_cv` | Rhythm variability | iki_std_ms / max(1, iki_mean_ms) | timing irregularity | SESSION |
| `burst_fraction` | Burst typing share | count(IKI ≤ 300 ms) / count(IKI) | fluent runs | SESSION |
| `burst_mean_length` | Mean burst length | mean length of runs of IKI ≤ 300 ms | fluency units | SESSION |
| `burst_max_length` | Longest burst | max run length | sustained fluency | SESSION |
| `pause_distribution` | Pause summary | `[pause_p50_ms, pause_p90_ms, pause_iqr_ms]` | hesitation shape | SESSION |
| `speed_change_percent` | Relative speed change | 100 × (speed − baseline_speed) / baseline_speed | degradation in speed | POST vs PRE |
| `accuracy_degradation` | Accuracy drop | baseline_accuracy − accuracy | degradation in accuracy | POST vs PRE |
| `error_rate_change` | Error-rate change | error_rate − baseline_error_rate | absolute error increase | POST vs PRE |
| `pause_deviation_ms` | Pause change | pause_after − pause_baseline | hesitation change | POST vs PRE |
| `iki_rhythm_deviation` | Rhythm change | rhythm_variability_after − baseline_rhythm | rhythm disruption | POST vs PRE |
| `feature_zscore` | Deviation z-score | (x − median_baseline) / (1.4826 × MAD_baseline) | individual deviation | POST vs PRE |
| `recovery_time_windows` | Recovery index | first window meeting tolerance criteria, else censored | recovery speed | POST (multi-window) |

## E. Interruption features

| Feature | Definition | Calculation | Interpretation | Window |
|---|---|---|---|---|
| `interruption_category` | Condition | one of the 8 categories | interruption type | PRE/TRIAL |
| `interruption_duration_seconds` | Duration away | ended_at − started_at | interruption length | PRE (after interruption ends) |
| `time_since_interruption_seconds` | Elapsed since end | t − ended_at | proximity to interruption | POST |
| `time_to_resume_seconds` | Resumption latency | first_post_keydown − ended_at | return-to-task delay | POST |
| `interruption_task_complexity_1_5` | Task complexity | researcher/standard rating 1–5 | cognitive load of interruption | PRE/TRIAL |
| `interruption_cognitive_demand_1_5` | Self-reported demand | participant rating 1–5 | perceived load | PRE/TRIAL |
| `interruption_count` | Number of interruptions | count in session | cumulative load | SESSION |
| `interruption_expectedness` | Expectedness | categorical | predictability | PRE/TRIAL |

## F. Causal real-time features (per character keydown)

Used by Model A. None use future events or final text.

| Feature | Definition | Window |
|---|---|---|
| `iki_prev_ms` | Time since previous character keydown | CAUSAL |
| `iki_log` | log1p(iki_prev_ms) | CAUSAL |
| `hold_ms` | Current key hold duration | CAUSAL |
| `prev_hold_ms` | Previous key hold duration | CAUSAL |
| `rolling_iki_mean_5_ms` | Mean of last 5 IKIs (including current) | CAUSAL |
| `rolling_iki_std_5_ms` | SD of last 5 IKIs | CAUSAL |
| `iki_ratio_to_rolling_ms` | iki_prev / max(1, rolling_iki_mean_5) | CAUSAL |
| `rolling_iki_mean_20_ms` | Mean of last 20 IKIs | CAUSAL |
| `position_in_word` | Characters since last space | CAUSAL |
| `prev_char_is_space` | Previous key was space (0/1) | CAUSAL |
| `is_space` | Current char is space (0/1) | CAUSAL |
| `is_uppercase` | Current char is uppercase/punctuation requiring shift (0/1) | CAUSAL |
| `recent_backspace_count_5` | Backspaces in last 5 keydowns | CAUSAL |
| `recent_backspace_count_20` | Backspaces in last 20 keydowns | CAUSAL |
| `time_since_session_start_s` | Seconds since first keydown | CAUSAL |
| `baseline_iki_mean_ms` | Participant baseline mean IKI (constant, if available) | PRE |
| `iki_ratio_to_baseline` | iki_prev / baseline_iki_mean | CAUSAL |

## G. Trial-level model features (existing synthetic dataset)

Pre-state numeric: `sleep_hours`, `sleep_quality_1_5`, `pre_fatigue_1_5`,
`pre_stress_1_5`, `pre_focus_1_5`, `task_familiarity_1_5`,
`expected_difficulty_1_5`, `baseline_typing_wpm`, `baseline_error_rate`,
`baseline_pause_seconds`, `interruption_urgency_1_5`,
`interruption_relevance_1_5`, `interruption_cognitive_demand_1_5`,
`emotional_disturbance_1_5`.

Pre-state categorical: `condition`, `task_type`, `environment`,
`deadline_pressure`, `interruption_type`, `interruption_expectedness`.

Duration-aware only (never in "early" feature sets):
`interruption_duration_seconds`.

Excluded from all model inputs (post-interruption or target-derived):
`window1..6_*`, `objective_recovery_time_seconds_target`,
`perceived_recovery_time_category`, post self-report ratings.
