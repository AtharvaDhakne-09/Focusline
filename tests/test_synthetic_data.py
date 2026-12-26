"""Synthetic dataset integrity and provenance tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from hcsd.datasets import real_keystroke_data_present

TRIAL_DIR = Path("data") / "synthetic" / "trial_dataset"
SIM_DIR = Path("data") / "synthetic" / "keystroke_sim"


def test_trial_dataset_is_labelled_synthetic_and_splits_are_participant_disjoint():
    metadata = json.loads((TRIAL_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["synthetic"] is True

    complete = pd.read_csv(TRIAL_DIR / "HCSD_complete_dataset.csv")
    train = pd.read_csv(TRIAL_DIR / "HCSD_train_dataset.csv")
    test = pd.read_csv(TRIAL_DIR / "HCSD_test_dataset.csv")

    assert len(complete) == 1440
    assert len(train) == 1152
    assert len(test) == 288
    assert len(complete) == len(train) + len(test)

    train_participants = set(train["participant_id"])
    test_participants = set(test["participant_id"])
    assert train_participants.isdisjoint(test_participants)
    assert len(train_participants) + len(test_participants) == 180

    assert len(train) == len(train_participants) * 8
    condition_counts = train.groupby("participant_id")["condition"].nunique()
    assert (condition_counts == 8).all()


def test_keystroke_simulation_metadata_matches_files_and_is_synthetic():
    metadata = json.loads((SIM_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["synthetic"] is True
    assert "synthetic" in metadata["warning"].lower()

    events = pd.read_csv(SIM_DIR / "events.csv")
    labels = pd.read_csv(SIM_DIR / "labels.csv")
    sessions = [json.loads(line) for line in (SIM_DIR / "sessions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    assert metadata["participant_count"] == 16
    assert metadata["session_count"] == len(sessions) == 176
    assert metadata["event_count"] == len(events) == 26218
    assert metadata["character_label_count"] == len(labels) == 12892
    assert metadata["error_count"] == 584
    assert events["session_id"].nunique() == len(sessions)
    assert set(labels["session_id"]).issubset(set(events["session_id"]))


def test_real_keystroke_data_is_not_claimed_when_absent():
    assert real_keystroke_data_present() in (False, True)
    if not real_keystroke_data_present():
        assert not (Path("data") / "real").exists()
