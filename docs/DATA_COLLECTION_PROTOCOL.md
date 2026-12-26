# HCSD Data Collection Protocol

**Version:** 1.0 (infrastructure ready; real data collection pending ethics approval)

## 1. Pre-collection requirements

1. **Ethics review.** The protocol must be approved by the relevant institutional
   review board before any real participant is recruited.
2. **Informed consent.** Every participant reads and signs (or digitally
   accepts) the consent form. A consent record (`consent_given = true`,
   timestamp, protocol version) is stored with the participant pseudonym.
3. **Right to withdraw.** Participants may stop at any time and request
   deletion; the application provides a delete-my-data action and the researcher
   documents the deletion in the retention log.
4. **Pseudonymisation.** Only a pseudonym (e.g. `P001`) is stored. Display names
   must not be real names. No email, phone, IP or device identifier is stored.
5. **Isolated typing environment.** Collection happens in the controlled typing
   screen of this application. System-wide keyboard hooks are forbidden.

## 2. What is collected (and what is not)

Collected inside the typing component only:

- key identity (printable character / Backspace / Delete / Enter),
- keydown and keyup timestamps in milliseconds (relative to session start),
- optional navigation keys needed to reconstruct text,
- submitted text (controlled tasks: needed for alignment),
- task type, condition, phase, session timestamps,
- interruption metadata and self-report ratings,
- computed metrics, error records and baseline aggregates.

**Not collected:** keystrokes outside the typing component, passwords or
sensitive fields, notification message contents, clipboard, other applications,
screen content, audio/video, contact lists, precise location.

The UI states clearly what is recorded before a session starts.

## 3. Session procedure

### Stage 1 — Baseline
- Participant creates a pseudonymous profile and records consent.
- Completes at least one baseline copy-typing passage (recommended: two
  passages, 60–90 s each) with no interruption.
- System computes baseline WPM, accuracy, error rate, IKI mean/SD, pause
  distribution, correction frequency and word completion time.

### Stage 2 — Normal typing
- One copy-typing passage under the control condition to check baseline
  stability.

### Stage 3 — Controlled interruption
- The condition for the trial is taken from the participant's counterbalanced
  order (see `hcsd.experiment.generate_condition_order`). All 8 conditions
  include a no-interruption control.
- For notification conditions the interruption stimulus is delivered by the
  researcher's controlled script (the built-in simulator is a manual stand-in,
  clearly labelled).
- Researcher/participant records: start time, end time, task complexity (1–5),
  participant self-reported cognitive demand (1–5), expectedness and whether
  the participant responded.
- The participant resumes the typing task; the first post-interruption keydown
  is recorded as `resumed_at`.

### Stage 4 — Post-interruption typing
- Participant completes the post-interruption passage.
- A session may be segmented into windows (default 20 keystrokes) for recovery
  analysis.

### Stage 5 — Within-session error detection
- The alignment/correction pipeline runs on submitted text and events.
- A causal classification model may run in real time; its predictions are
  shown after the session or unobtrusively, never as blocking popups.

## 4. Interruption condition implementation notes

| Condition | Operationalisation |
|---|---|
| Phone call | Researcher-initiated scripted call to participant's phone; duration logged |
| Email notification | Controlled email to a study account, badge/sound notification |
| Message notification | Controlled message notification |
| Social media notification | Controlled social app notification |
| Cognitive question | Researcher asks a standardised reasoning question |
| Unrelated computer task | Standardised unrelated task (e.g. open file, copy value) |
| Another person asking a question | Confederate asks a scripted question |
| No interruption | Participant continues typing with no event (control) |

The stimulus implementation must be identical across participants within a
condition. Durations and task characteristics are logged, not assumed equal.

## 5. Task types

- **Copy typing:** exact reference passage; primary controlled accuracy task.
- **Sentence completion:** reference completion supplied; scored against it.
- **Free typing:** open prompt; only explicitly defined error criteria;
  provisional labels require human verification.
- **Error-correction:** passage containing known errors; measures detection
  and correction.

Passages should be matched across conditions for length and difficulty.
Passage sets are stored in `data/raw/` per study and never overwritten.

## 6. Data storage layout

```
data/
├── synthetic/        # generated only; never presented as human evidence
├── raw/              # real participant data (pseudonymous), initial empty
├── processed/        # derived features/aggregates with preprocessing history
└── external/         # third-party datasets (licensing reviewed before use)
```

Each dataset has a `metadata.json` recording source, collection method,
participant count, session count, observation count, synthetic status,
collection date, feature definitions, missing-value summary and preprocessing
history. Synthetic and real data are never merged without explicit
documentation.

## 7. Quality control

- Verify monotonic timestamps and plausible IKIs; flag missing timestamps.
- Exclude sessions with <5 character keystrokes from modelling (retain raw).
- Flag sessions with reference/text mismatch or incomplete submission.
- Automated tests cover empty input, very short sessions, long pauses, repeated
  characters, multiple corrections, missing reference, missing timestamps and
  incomplete sessions.
- Log every exclusion with reason in preprocessing history.

## 8. Retention and deletion

- Raw event data are retained only for the approved study period on the
  research machine; no cloud storage without separate approval.
- Deletion request: researcher executes the delete endpoint and records date,
  pseudonym and scope in the retention log. Backups are purged on the documented
  schedule.
- Aggregated, anonymised research statistics may be retained after deletion if
  the consent form permits it.

## 9. Status

No real participant data has been collected. The application and protocol
infrastructure are ready; empirical collection starts only after ethics
approval.
