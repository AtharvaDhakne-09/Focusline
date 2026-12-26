"""Experimental protocol helpers: condition assignment, phases and recovery.

Implements counterbalanced condition ordering, interruption metadata handling,
and the provisional operational definition of recovery documented in
``docs/RESEARCH_METHODOLOGY.md``.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .config import (
    CONDITIONS,
    RECOVERY_ACCURACY_TOLERANCE,
    RECOVERY_CONSECUTIVE_WINDOWS,
    RECOVERY_PAUSE_ABSOLUTE_MARGIN_S,
    RECOVERY_PAUSE_MULTIPLIER,
    RECOVERY_SPEED_TOLERANCE_PERCENT,
)


@dataclass(frozen=True)
class RecoveryCriteria:
    """Operational tolerance criteria for a post-interruption window."""

    speed_tolerance_percent: float = RECOVERY_SPEED_TOLERANCE_PERCENT
    accuracy_tolerance: float = RECOVERY_ACCURACY_TOLERANCE
    pause_multiplier: float = RECOVERY_PAUSE_MULTIPLIER
    pause_absolute_margin_s: float = RECOVERY_PAUSE_ABSOLUTE_MARGIN_S
    consecutive_windows: int = RECOVERY_CONSECUTIVE_WINDOWS

    def window_within_tolerance(
        self,
        *,
        speed_change_percent: float | None,
        accuracy_degradation: float | None,
        pause_after_s: float | None,
        pause_baseline_s: float | None,
    ) -> bool:
        """Return True only when all available criteria are satisfied.

        Missing values fail the criterion conservatively (recovery is not
        claimed without evidence).
        """
        if speed_change_percent is None or abs(speed_change_percent) > self.speed_tolerance_percent:
            return False
        if accuracy_degradation is None or accuracy_degradation > self.accuracy_tolerance:
            return False
        if pause_after_s is not None and pause_baseline_s is not None:
            limit = max(
                self.pause_multiplier * pause_baseline_s,
                pause_baseline_s + self.pause_absolute_margin_s,
            )
            if pause_after_s > limit:
                return False
        return True


@dataclass
class RecoveryAssessment:
    windows: list[dict[str, Any]]
    recovered: bool
    recovery_window: int | None
    censored_at_window: int
    consecutive_required: int
    criteria: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stable_offset(participant_id: str, seed: int = 42) -> int:
    digest = hashlib.sha256(f"{seed}:{participant_id}".encode("utf-8")).hexdigest()
    return int(digest, 16) % len(CONDITIONS)


def generate_condition_order(participant_id: str, seed: int = 42) -> list[str]:
    """Counterbalanced deterministic condition order for one participant.

    The base condition list is rotated by a participant-specific stable hash so
    that different participants start at different conditions, reducing order
    effects while keeping assignment reproducible.
    """
    base = list(CONDITIONS)
    offset = _stable_offset(participant_id, seed)
    return base[offset:] + base[:offset]


def condition_for_trial(participant_id: str, trial_index: int, seed: int = 42) -> str:
    """Return the condition assigned to a participant's trial index (0-based)."""
    order = generate_condition_order(participant_id, seed)
    return order[trial_index % len(order)]


def time_to_resume_seconds(interruption_end_ms: float | None, first_post_keydown_ms: float | None) -> float | None:
    """Time from the end of an interruption to the first post keydown."""
    if interruption_end_ms is None or first_post_keydown_ms is None:
        return None
    return max(0.0, (first_post_keydown_ms - interruption_end_ms) / 1000.0)


def assess_recovery(
    windows: Sequence[Mapping[str, Any]],
    *,
    criteria: RecoveryCriteria | None = None,
) -> RecoveryAssessment:
    """Assess recovery across sequential post-interruption windows.

    Each window must provide ``speed_change_percent``, ``accuracy_degradation``
    (or ``accuracy`` and baseline accuracy) and optionally pause values. A trial
    is recovered at window ``i`` if windows ``i .. i+k-1`` (clipped to the
    available windows) are all within tolerance. Otherwise the trial is
    right-censored at the last observed window.
    """
    active = criteria or RecoveryCriteria()
    enriched: list[dict[str, Any]] = []
    flags: list[bool] = []

    for index, window in enumerate(windows, start=1):
        pause_after_s = window.get("pause_after_s")
        if pause_after_s is None and window.get("pause_p50_ms") is not None:
            pause_after_s = float(window["pause_p50_ms"]) / 1000.0
        pause_baseline_s = window.get("pause_baseline_s")
        if pause_baseline_s is None and window.get("baseline_pause_ms") is not None:
            pause_baseline_s = float(window["baseline_pause_ms"]) / 1000.0
        within = active.window_within_tolerance(
            speed_change_percent=window.get("speed_change_percent"),
            accuracy_degradation=window.get("accuracy_degradation"),
            pause_after_s=pause_after_s,
            pause_baseline_s=pause_baseline_s,
        )
        flags.append(within)
        enriched.append({**dict(window), "window": index, "within_tolerance": within})

    k = max(1, int(active.consecutive_windows))
    recovery_index: int | None = None
    for start in range(len(flags)):
        span = flags[start : start + k]
        required = min(k, len(flags) - start)
        if required >= 1 and len(span) >= required and all(span[:required]):
            recovery_index = start + 1
            break

    return RecoveryAssessment(
        windows=enriched,
        recovered=recovery_index is not None,
        recovery_window=recovery_index,
        censored_at_window=len(windows),
        consecutive_required=k,
        criteria=asdict(active),
    )
