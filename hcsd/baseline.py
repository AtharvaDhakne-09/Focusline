"""Individual typing baseline computation and deviation features.

A baseline is computed only from a participant's completed baseline sessions.
Deviation features compare post-interruption behaviour against that
participant's own distribution; a slow typist is never assumed to be disrupted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from statistics import median
from typing import Any, Mapping, Sequence

from .config import RANDOM_STATE  # noqa: F401  (documented default seed location)

BASELINE_FEATURE_KEYS: tuple[str, ...] = (
    "net_wpm",
    "gross_wpm",
    "char_accuracy",
    "error_rate",
    "correction_frequency",
    "iki_mean_ms",
    "iki_std_ms",
    "iki_median_ms",
    "pause_p50_ms",
    "pause_p90_ms",
    "rhythm_variability_cv",
    "hold_duration_mean_ms",
    "time_between_words_mean_ms",
    "mean_word_completion_seconds",
    "backspace_frequency",
)


@dataclass
class BaselineProfile:
    participant_id: str
    sessions_used: int
    wpm: float
    accuracy: float
    error_rate: float
    iki_mean_ms: float
    iki_std_ms: float
    iki_median_ms: float
    pause_baseline_seconds: float
    pause_p50_ms: float
    pause_p90_ms: float
    correction_frequency: float
    word_completion_time_seconds: float
    rhythm_variability_cv: float
    feature_medians: dict[str, float] = field(default_factory=dict)
    feature_mads: dict[str, float] = field(default_factory=dict)
    created_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BaselineProfile":
        allowed = {field_name for field_name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in allowed})


def _median_mad(values: Sequence[float]) -> tuple[float, float]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return 0.0, 0.0
    med = float(median(clean))
    deviations = [abs(v - med) for v in clean]
    mad = float(median(deviations)) * 1.4826
    return med, mad


def compute_baseline(
    participant_id: str,
    session_features: Sequence[Mapping[str, Any]],
    created_at: str | None = None,
) -> BaselineProfile:
    """Compute a personal baseline from one or more baseline session feature rows."""
    valid = [row for row in session_features if row.get("elapsed_seconds", 0) is not None]
    if not valid:
        raise ValueError("At least one baseline session is required.")

    def mean_of(key: str) -> float:
        values = [float(row[key]) for row in valid if row.get(key) is not None]
        return float(sum(values) / len(values)) if values else 0.0

    medians: dict[str, float] = {}
    mads: dict[str, float] = {}
    for key in BASELINE_FEATURE_KEYS:
        values = [float(row[key]) for row in valid if row.get(key) is not None]
        med, mad = _median_mad(values)
        medians[key] = med
        mads[key] = mad

    pause_p50 = medians.get("pause_p50_ms", 0.0)
    pause_p90 = medians.get("pause_p90_ms", 0.0)
    # Pause baseline in seconds: median IKI represents typical typing rhythm.
    pause_baseline_seconds = (medians.get("iki_median_ms", pause_p50) or pause_p50) / 1000.0

    return BaselineProfile(
        participant_id=participant_id,
        sessions_used=len(valid),
        wpm=mean_of("net_wpm"),
        accuracy=mean_of("char_accuracy"),
        error_rate=mean_of("error_rate"),
        iki_mean_ms=mean_of("iki_mean_ms"),
        iki_std_ms=mean_of("iki_std_ms"),
        iki_median_ms=mean_of("iki_median_ms"),
        pause_baseline_seconds=float(pause_baseline_seconds),
        pause_p50_ms=medians.get("pause_p50_ms", 0.0),
        pause_p90_ms=medians.get("pause_p90_ms", 0.0),
        correction_frequency=mean_of("correction_frequency"),
        word_completion_time_seconds=medians.get("mean_word_completion_seconds", 0.0),
        rhythm_variability_cv=mean_of("rhythm_variability_cv"),
        feature_medians=medians,
        feature_mads=mads,
        created_at=created_at,
    )


def baseline_deviation_features(
    after: Mapping[str, Any],
    baseline: BaselineProfile | Mapping[str, Any],
) -> dict[str, Any]:
    """Compute baseline-relative deviations for a post-interruption session.

    Formulas follow docs/RESEARCH_METHODOLOGY.md. Missing values yield None
    rather than a fabricated number.
    """
    base = baseline.to_dict() if isinstance(baseline, BaselineProfile) else dict(baseline)

    def value(key: str) -> float | None:
        raw = after.get(key)
        return None if raw is None else float(raw)

    wpm_after = value("net_wpm")
    wpm_base = base.get("wpm")
    speed_change_percent = None
    if wpm_after is not None and wpm_base not in (None, 0):
        speed_change_percent = 100.0 * (wpm_after - float(wpm_base)) / float(wpm_base)

    acc_after = value("char_accuracy")
    acc_base = base.get("accuracy")
    accuracy_degradation = None
    if acc_after is not None and acc_base is not None:
        accuracy_degradation = float(acc_base) - acc_after

    err_after = value("error_rate")
    err_base = base.get("error_rate")
    error_rate_change = None
    if err_after is not None and err_base is not None:
        error_rate_change = err_after - float(err_base)

    pause_after_ms = value("pause_p50_ms")
    pause_base_ms = base.get("pause_p50_ms")
    if pause_base_ms is None and base.get("pause_baseline_seconds") is not None:
        pause_base_ms = float(base["pause_baseline_seconds"]) * 1000.0
    pause_deviation_ms = None
    if pause_after_ms is not None and pause_base_ms is not None:
        pause_deviation_ms = pause_after_ms - float(pause_base_ms)

    rhythm_after = value("rhythm_variability_cv")
    rhythm_base = base.get("rhythm_variability_cv")
    rhythm_deviation = None
    if rhythm_after is not None and rhythm_base is not None:
        rhythm_deviation = rhythm_after - float(rhythm_base)

    zscores: dict[str, float | None] = {}
    medians = base.get("feature_medians") or {}
    mads = base.get("feature_mads") or {}
    for key in (
        "iki_mean_ms",
        "iki_std_ms",
        "pause_p50_ms",
        "pause_p90_ms",
        "rhythm_variability_cv",
        "hold_duration_mean_ms",
        "correction_frequency",
    ):
        observed = after.get(key)
        med = medians.get(key)
        mad = mads.get(key)
        if observed is None or med is None or mad is None or mad <= 1e-9:
            zscores[f"{key}_zscore"] = None
        else:
            zscores[f"{key}_zscore"] = (float(observed) - float(med)) / float(mad)

    return {
        "speed_change_percent": speed_change_percent,
        "accuracy_degradation": accuracy_degradation,
        "error_rate_change": error_rate_change,
        "pause_deviation_ms": pause_deviation_ms,
        "iki_rhythm_deviation": rhythm_deviation,
        **zscores,
    }
