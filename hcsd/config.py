"""Central configuration and constants for the HCSD research system.

All paths are relative to the repository root so scripts and the API resolve
resources identically regardless of the working directory.
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# Data layout: synthetic and real participant data are kept separate.
DATA_DIR = BASE_DIR / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
SYNTHETIC_TRIAL_DIR = SYNTHETIC_DIR / "trial_dataset"
SYNTHETIC_KEYSTROKE_DIR = SYNTHETIC_DIR / "keystroke_sim"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

# Historical artifacts (never overwritten by the v2 pipelines).
LEGACY_MODEL_OUTPUT_DIR = BASE_DIR / "model_outputs"
MODEL_OUTPUT_DIR = BASE_DIR / "model_outputs" / "v2"

RANDOM_STATE = 42

CONDITIONS: tuple[str, ...] = (
    "Phone call",
    "Email notification",
    "Message notification",
    "Social media notification",
    "Cognitively demanding question",
    "Unrelated computer task",
    "Another person asking a question",
    "No interruption",
)

CONTROL_CONDITION = "No interruption"

PHASES: tuple[str, ...] = (
    "baseline",
    "normal",
    "interruption",
    "post",
    "recovery",
)

TASK_TYPES: tuple[str, ...] = (
    "copy_typing",
    "sentence_completion",
    "free_typing",
    "error_correction",
)

ERROR_CATEGORIES: tuple[str, ...] = (
    "insertion",
    "deletion",
    "substitution",
    "transposition",
    "word_level",
    "spacing",
    "capitalization",
    "punctuation",
)

ERROR_OPERATIONS: tuple[str, ...] = (
    "insertion",
    "deletion",
    "substitution",
    "transposition",
)

CORRECTION_STATUSES: tuple[str, ...] = ("uncorrected", "corrected")

IMPACT_LABELS: tuple[str, ...] = (
    "no_significant_degradation",
    "low_degradation",
    "moderate_degradation",
    "high_degradation",
)

# Timing thresholds (see docs/FEATURE_DICTIONARY.md).
PAUSE_THRESHOLD_MS = 500.0
LONG_PAUSE_THRESHOLD_MS = 2000.0
BURST_THRESHOLD_MS = 300.0
ERROR_CLUSTER_SPAN_CHARS = 10

# Provisional operational recovery criteria (docs/RESEARCH_METHODOLOGY.md).
RECOVERY_SPEED_TOLERANCE_PERCENT = 10.0
RECOVERY_ACCURACY_TOLERANCE = 0.02
RECOVERY_CONSECUTIVE_WINDOWS = 2
RECOVERY_PAUSE_MULTIPLIER = 1.5
RECOVERY_PAUSE_ABSOLUTE_MARGIN_S = 0.25

# Pre-defined copy-typing passages used by the assessment UI and simulator.
# Original text, no external citation needed.
TYPING_PASSAGES: tuple[str, ...] = (
    "Clear thinking requires steady attention and careful work across each line.",
    "The quiet room held only the sound of keys and a clock near the door.",
    "Good notes preserve the reason behind a choice long after the moment ends.",
    "A short pause can help a writer notice a mistake before it moves forward.",
    "Measure the work in small steps so progress stays visible and honest.",
    "When a task breaks, return to the last clear point and rebuild from there.",
)
