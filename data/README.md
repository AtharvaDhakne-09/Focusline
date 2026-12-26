# Data Directory

Real and synthetic data are strictly separated.

- `synthetic/` — generated data for pipeline development, software testing and
  demos. Never present as empirical human evidence.
  - `synthetic/trial_dataset/` — copy of the supplied synthetic HCSD trial CSVs
    (root originals remain untouched for the historical scripts).
  - `synthetic/keystroke_sim/` — deterministic simulated keystroke streams with
    injected errors, corrections and ground-truth labels. See its `metadata.json`.
- `raw/` — real pseudonymous participant data (initial state: empty; collection
  begins after ethics approval). Never overwrite existing files.
- `processed/` — derived features and aggregates, with preprocessing history.
- `external/` — third-party datasets. Investigate licensing and collection
  methodology before integrating; none are bundled.

Every dataset directory carries a `metadata.json` recording source, collection
method, participant/session/observation counts, `synthetic` flag, collection
date, feature definitions, missing-value information and preprocessing history.
