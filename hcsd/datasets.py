"""Dataset loading and metadata helpers with explicit synthetic/real separation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import (
    BASE_DIR,
    SYNTHETIC_KEYSTROKE_DIR,
    SYNTHETIC_TRIAL_DIR,
)

TRIAL_FILES = {
    "complete": "HCSD_complete_dataset.csv",
    "train": "HCSD_train_dataset.csv",
    "test": "HCSD_test_dataset.csv",
}


def _resolve_trial_file(name: str) -> Path:
    candidate = SYNTHETIC_TRIAL_DIR / name
    if candidate.exists():
        return candidate
    legacy = BASE_DIR / name
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f"Trial dataset file not found: {name}")


def load_trial_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load complete, train and test synthetic trial datasets."""
    return tuple(  # type: ignore[return-value]
        pd.read_csv(_resolve_trial_file(TRIAL_FILES[key]))
        for key in ("complete", "train", "test")
    )


def load_trial_metadata() -> dict[str, Any]:
    path = SYNTHETIC_TRIAL_DIR / "metadata.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "dataset_name": "hcsd_synthetic_trial_dataset_v1",
        "synthetic": True,
        "source": "repository root CSV (data/ copy missing)",
        "participant_count": 180,
        "trial_count": 1440,
    }


def synthetic_keystroke_available() -> bool:
    return (SYNTHETIC_KEYSTROKE_DIR / "sessions.jsonl").exists() and (
        SYNTHETIC_KEYSTROKE_DIR / "events.csv"
    ).exists()


def load_keystroke_metadata() -> dict[str, Any]:
    path = SYNTHETIC_KEYSTROKE_DIR / "metadata.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"dataset_name": "hcsd_keystroke_sim_v1", "synthetic": True, "available": False}


def real_keystroke_data_present() -> bool:
    """Return True when a real raw keystroke export exists."""
    raw_dir = BASE_DIR / "data" / "raw"
    if not raw_dir.exists():
        return False
    return any(path.suffix in {".jsonl", ".csv", ".parquet"} for path in raw_dir.rglob("*"))
