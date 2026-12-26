# HCSD Data Privacy and Ethics

## 1. Principles

1. **Data minimisation:** collect only typing behaviour needed for the research
   question.
2. **Isolation:** keystroke capture is limited to the typing assessment component
   of this application. No global keyboard listener, no other-application
   monitoring, no system-wide hook.
3. **No sensitive input:** password fields, payment fields, secrets and message
   contents are never requested or recorded. The typing component disables
   autocomplete/spellcheck and does not read clipboard.
4. **Pseudonymity:** participants are identified by a pseudonym (e.g. `P001`).
   Display names are pseudonyms; real identities are not stored in the database.
5. **Consent:** explicit, informed, revocable consent is recorded before data
   collection.
6. **Transparency:** the UI explains what is collected before starting a task.

## 2. What is stored

| Data | Where | Purpose |
|---|---|---|
| Pseudonymous participant ID, consent flag, timestamp | SQLite `users` | Study administration |
| Key events (key, keydown/keyup timestamp ms) for typing tasks | SQLite `typing_events` | Keystroke dynamics |
| Submitted/reference text for controlled tasks | SQLite `typing_sessions` | Error alignment |
| Baseline aggregates | SQLite `baselines` | Personal baseline |
| Error records | SQLite `typing_errors` | Error analysis |
| Interruption metadata and self-reports | SQLite `interruptions` | Interruption analysis |
| Computed metrics and model predictions | SQLite tables | Analysis and explanation |
| Synthetic data | `data/synthetic/` | Pipeline development only |

Not stored: passwords, message notification contents, system-wide keylogs,
browsing history, contacts, location, audio/video.

## 3. Consent and withdrawal

- Consent version is recorded (`consent_version`, `consent_given`,
  `consented_at`).
- Participants can stop a task at any time without penalty.
- `DELETE /api/users/{user_id}/data` removes the participant's rows across all
  research tables.
- The researcher documents deletion requests and retention in a local log not
  committed to this repository.

## 4. Retention

- Raw real-participant data: retained only for the ethics-approved period on
  the approved research machine.
- Derived anonymised aggregates may be retained per consent.
- Synthetic data are not personal data and may be retained.

## 5. Security posture

- The prototype is a local research application; it is not exposed to the
  public internet. CORS is restricted to local dev origins.
- If participant accounts are deployed beyond local use, authentication and
  authorization must be added before deployment (documented limitation).
- Model artifacts contain no participant data (only fitted parameters and
  metadata).
- Backups must follow the same retention and deletion rules.

## 6. Ethical considerations

- **Burden:** sessions are short (60–120 s per task); participants may pause.
- **Deception:** none. The interruption conditions in real experiments are
  explained in the consent form at the appropriate level (participants know
  interruptions may occur and that one condition has no interruption).
- **No clinical claims:** the system is not a medical or diagnostic device and
  must not be used for employment or academic evaluation decisions.
- **Vulnerable populations:** not recruited without additional approval.
- **Data access:** only named researchers on the approved protocol.

## 7. Synthetic data disclosure

Synthetic datasets (`data/synthetic/`) are generated for software testing,
pipeline development and demonstration. They are explicitly labelled
`synthetic: true` in metadata and must never be described as human empirical
evidence or used to claim scientific validation.

## 8. Current implementation status

- Consent fields and endpoints: implemented.
- Delete-my-data endpoint across all research tables: implemented.
- Isolated typing component with no global hooks: implemented.
- Real participant collection: **pending ethics approval**.
- Authentication for remote deployment: **not implemented** (local-only
  prototype).
