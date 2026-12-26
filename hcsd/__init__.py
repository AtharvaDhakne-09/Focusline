"""HCSD – Human Cognitive State Disruption research core."""

from __future__ import annotations

__version__ = "2.0.0"

from .baseline import BaselineProfile, baseline_deviation_features, compute_baseline
from .errors import ErrorAnalysis, ErrorRecord, align_texts, analyze_errors, summarize_errors
from .features import (
    CAUSAL_FEATURE_NAMES,
    causal_feature_vector,
    extract_causal_character_rows,
    extract_session_features,
)
from .keystrokes import KeyEvent, KeystrokeStats, process_keystrokes

__all__ = [
    "__version__",
    "BaselineProfile",
    "compute_baseline",
    "baseline_deviation_features",
    "ErrorAnalysis",
    "ErrorRecord",
    "align_texts",
    "analyze_errors",
    "summarize_errors",
    "CAUSAL_FEATURE_NAMES",
    "causal_feature_vector",
    "extract_causal_character_rows",
    "extract_session_features",
    "KeyEvent",
    "KeystrokeStats",
    "process_keystrokes",
]
