"""Deterministic synthetic keystroke stream simulator.

**THIS MODULE IS FOR SOFTWARE TESTING AND PIPELINE DEVELOPMENT ONLY.**

The generated streams are synthetic and must never be presented as human
empirical evidence. Every output row carries ``synthetic: true`` metadata.
Real participant data follows the same event schema and can be used to retrain
every model once collected.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .config import (
    CONDITIONS,
    CONTROL_CONDITION,
    RANDOM_STATE,
    TYPING_PASSAGES,
)

# Simulated cognitive load by condition. These numbers are arbitrary generator
# parameters, not empirical findings.
CONDITION_SEVERITY: dict[str, float] = {
    "No interruption": 0.0,
    "Email notification": 0.14,
    "Message notification": 0.20,
    "Unrelated computer task": 0.24,
    "Social media notification": 0.30,
    "Phone call": 0.34,
    "Another person asking a question": 0.36,
    "Cognitively demanding question": 0.40,
}

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
PUNCT_CHARS = ".,!?;:"


@dataclass(frozen=True)
class SimulatedParticipant:
    participant_id: str
    base_iki_ms: float
    hold_ms: float
    error_rate: float
    correction_prob: float
    pause_prob: float
    pause_mean_ms: float
    anomaly_rate: float = 0.0


def make_simulated_participants(
    n_participants: int = 16,
    seed: int = RANDOM_STATE,
    prefix: str = "SIM",
) -> list[SimulatedParticipant]:
    """Create reproducible simulated participants with varied typing profiles."""
    rng = random.Random(seed)
    participants: list[SimulatedParticipant] = []
    for index in range(1, n_participants + 1):
        participants.append(
            SimulatedParticipant(
                participant_id=f"{prefix}{index:03d}",
                base_iki_ms=rng.uniform(105.0, 250.0),
                hold_ms=rng.uniform(35.0, 70.0),
                error_rate=rng.uniform(0.010, 0.035),
                correction_prob=rng.uniform(0.35, 0.80),
                pause_prob=rng.uniform(0.015, 0.05),
                pause_mean_ms=rng.uniform(450.0, 900.0),
                anomaly_rate=rng.uniform(0.0, 0.02),
            )
        )
    return participants


def _wrong_char(rng: random.Random, char: str) -> str:
    if char.isupper():
        return rng.choice(ALPHABET.upper().replace(char, "") or "X")
    if char.islower():
        return rng.choice(ALPHABET.replace(char, "") or "x")
    if char in PUNCT_CHARS:
        return rng.choice(PUNCT_CHARS.replace(char, "") or ".")
    return "x"


def simulate_session(
    participant: SimulatedParticipant,
    reference_text: str,
    *,
    session_id: str,
    condition: str = CONTROL_CONDITION,
    phase: str = "post",
    severity: float | None = None,
    anomaly: bool = False,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Simulate a keystroke stream with injected errors and correction events.

    Returns a dictionary with ``events``, ``submitted_text``, ``errors`` (ground
    truth) and ``labels`` (per-character-keydown labels). The stream is
    synthetic.
    """
    if rng is None:
        rng = random.Random(seed if seed is not None else RANDOM_STATE)
    if severity is None:
        severity = CONDITION_SEVERITY.get(condition, 0.2)
    if anomaly:
        severity = max(severity, 0.55)

    events: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    submitted: list[str] = []
    error_counter = 0

    now_ms = 1000.0
    slowdown = 1.0 + 1.25 * severity
    error_prob = min(0.32, participant.error_rate * (1.0 + 3.0 * severity) + (0.16 if anomaly else 0.0))
    pause_prob = min(0.35, participant.pause_prob * (1.0 + 3.0 * severity) + (0.12 if anomaly else 0.0))
    correction_prob = min(0.97, participant.correction_prob * (1.0 - 0.35 * severity))
    anomaly_slowdown = 1.35 if anomaly else 1.0

    def next_iki() -> float:
        iki = participant.base_iki_ms * slowdown * anomaly_slowdown
        iki *= math.exp(rng.gauss(0.0, 0.28))
        if rng.random() < pause_prob:
            iki += participant.pause_mean_ms * rng.uniform(0.8, 2.2)
        return max(25.0, iki)

    def emit_key(key: str, *, force_iki: float | None = None) -> tuple[int, float]:
        nonlocal now_ms
        now_ms += next_iki() if force_iki is None else force_iki
        hold = max(15.0, participant.hold_ms * rng.uniform(0.7, 1.35))
        event_index = len(events)
        events.append(
            {
                "session_id": session_id,
                "participant_id": participant.participant_id,
                "key": key,
                "event_type": "keydown",
                "timestamp_ms": round(now_ms, 3),
            }
        )
        events.append(
            {
                "session_id": session_id,
                "participant_id": participant.participant_id,
                "key": key,
                "event_type": "keyup",
                "timestamp_ms": round(now_ms + hold, 3),
            }
        )
        return event_index, now_ms

    def label(event_index: int, char: str, category: str, operation: str, corrected: bool, position: int) -> None:
        labels.append(
            {
                "session_id": session_id,
                "participant_id": participant.participant_id,
                "event_index": event_index,
                "char": char,
                "label": category,
                "operation": operation,
                "corrected": bool(corrected),
                "position": position,
            }
        )

    def record_error(
        category: str,
        operation: str,
        position: int,
        ref_char: str,
        typed_char: str,
        corrected: bool,
        detection_ts: float | None,
        correction_ts: float | None,
    ) -> None:
        nonlocal error_counter
        error_counter += 1
        errors.append(
            {
                "error_id": f"{session_id}-GT{error_counter:04d}",
                "category": category,
                "operation": operation,
                "position": position,
                "reference_char": ref_char,
                "typed_char": typed_char,
                "corrected": bool(corrected),
                "detection_timestamp_ms": detection_ts,
                "correction_timestamp_ms": correction_ts,
                "correction_latency_ms": (
                    correction_ts - detection_ts
                    if detection_ts is not None and correction_ts is not None
                    else None
                ),
            }
        )

    index = 0
    text = reference_text
    while index < len(text):
        char = text[index]
        roll = rng.random()

        if char.isalpha() and roll < error_prob:
            choice = rng.random()
            corrected = rng.random() < correction_prob
            if choice < 0.42:
                # substitution (or capitalization)
                if rng.random() < 0.22:
                    wrong = char.swapcase()
                    category, operation = "capitalization", "substitution"
                else:
                    wrong = _wrong_char(rng, char)
                    category, operation = "substitution", "substitution"
                event_index, wrong_ts = emit_key(wrong)
                submitted.append(wrong)
                label(event_index, wrong, category, operation, corrected, index)
                if corrected:
                    bs = emit_key("Backspace")[1]
                    submitted.pop()
                    e_fix, _ = emit_key(char)
                    submitted.append(char)
                    label(e_fix, char, "correct", "correct", False, index)
                    record_error(category, operation, index, char, wrong, True, wrong_ts, bs)
                else:
                    record_error(category, operation, index, char, wrong, False, wrong_ts, None)
                index += 1
            elif choice < 0.58:
                # insertion of an extra character
                extra = _wrong_char(rng, char)
                event_index, wrong_ts = emit_key(extra)
                submitted.append(extra)
                label(event_index, extra, "insertion", "insertion", corrected, index)
                if corrected:
                    bs = emit_key("Backspace")[1]
                    submitted.pop()
                    e_fix, _ = emit_key(char)
                    submitted.append(char)
                    label(e_fix, char, "correct", "correct", False, index)
                    record_error("insertion", "insertion", index, "", extra, True, wrong_ts, bs)
                else:
                    event_index2, _ = emit_key(char)
                    submitted.append(char)
                    label(event_index2, char, "correct", "correct", False, index)
                    record_error("insertion", "insertion", index, "", extra, False, wrong_ts, None)
                index += 1
            elif choice < 0.72 and index + 1 < len(text) and text[index + 1].isalpha() and text[index + 1] != char:
                # transposition of adjacent characters (left uncorrected)
                first, second = text[index + 1], text[index]
                e1, t1 = emit_key(first)
                submitted.append(first)
                label(e1, first, "transposition", "transposition", False, index)
                e2, _ = emit_key(second)
                submitted.append(second)
                label(e2, second, "transposition", "transposition", False, index + 1)
                record_error("transposition", "transposition", index, char + text[index + 1], first + second, False, t1, None)
                index += 2
            elif choice < 0.86:
                # deletion (missing character) - no keydown is produced.
                record_error("deletion", "deletion", index, char, "", False, None, None)
                index += 1
            else:
                # punctuation substitution for alpha position is just wrong char
                wrong = _wrong_char(rng, char)
                event_index, wrong_ts = emit_key(wrong)
                submitted.append(wrong)
                label(event_index, wrong, "substitution", "substitution", corrected, index)
                if corrected:
                    bs = emit_key("Backspace")[1]
                    submitted.pop()
                    e_fix, _ = emit_key(char)
                    submitted.append(char)
                    label(e_fix, char, "correct", "correct", False, index)
                    record_error("substitution", "substitution", index, char, wrong, True, wrong_ts, bs)
                else:
                    record_error("substitution", "substitution", index, char, wrong, False, wrong_ts, None)
                index += 1
            continue

        if char == " " and rng.random() < error_prob * 0.5:
            corrected = rng.random() < correction_prob
            if rng.random() < 0.5:
                # extra space
                e1, t1 = emit_key(" ")
                submitted.append(" ")
                label(e1, " ", "spacing", "insertion", corrected, index)
                if corrected:
                    bs = emit_key("Backspace")[1]
                    submitted.pop()
                    e2, _ = emit_key(" ")
                    submitted.append(" ")
                    label(e2, " ", "correct", "correct", False, index)
                    record_error("spacing", "insertion", index, " ", " ", True, t1, bs)
                else:
                    e2, _ = emit_key(" ")
                    submitted.append(" ")
                    label(e2, " ", "correct", "correct", False, index)
                    record_error("spacing", "insertion", index, " ", " ", False, t1, None)
                index += 1
            else:
                # missing space
                record_error("spacing", "deletion", index, " ", "", False, None, None)
                index += 1
            continue

        if char in PUNCT_CHARS and rng.random() < error_prob * 0.6:
            wrong = rng.choice(PUNCT_CHARS.replace(char, "") or ".")
            corrected = rng.random() < correction_prob
            e1, t1 = emit_key(wrong)
            submitted.append(wrong)
            label(e1, wrong, "punctuation", "substitution", corrected, index)
            if corrected:
                bs = emit_key("Backspace")[1]
                submitted.pop()
                e_fix, _ = emit_key(char)
                label(e_fix, char, "correct", "correct", False, index)
                record_error("punctuation", "substitution", index, char, wrong, True, t1, bs)
                submitted.append(char)
            else:
                record_error("punctuation", "substitution", index, char, wrong, False, t1, None)
            index += 1
            continue

        event_index, _ = emit_key(char)
        submitted.append(char)
        label(event_index, char, "correct", "correct", False, index)
        index += 1

    return {
        "session_id": session_id,
        "participant_id": participant.participant_id,
        "condition": condition,
        "phase": phase,
        "reference_text": reference_text,
        "submitted_text": "".join(submitted),
        "severity": severity,
        "anomaly": bool(anomaly),
        "synthetic": True,
        "events": events,
        "errors": errors,
        "labels": labels,
        "simulated_parameters": asdict(participant),
    }


def generate_keystroke_dataset(
    output_dir: Path,
    *,
    n_participants: int = 16,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Generate and write the labelled synthetic keystroke dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    participants = make_simulated_participants(n_participants=n_participants, seed=seed)
    rng = random.Random(seed)
    sessions: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    all_labels: list[dict[str, Any]] = []

    for p_index, participant in enumerate(participants):
        passage_base = p_index % len(TYPING_PASSAGES)
        # Baseline and normal sessions.
        for phase, offset in (("baseline", 0), ("normal", 1)):
            reference = TYPING_PASSAGES[(passage_base + offset) % len(TYPING_PASSAGES)]
            session_id = f"{participant.participant_id}-{phase.upper()}"
            result = simulate_session(
                participant,
                reference,
                session_id=session_id,
                condition=CONTROL_CONDITION,
                phase=phase,
                severity=0.0,
                rng=rng,
            )
            _collect_session(result, sessions, all_events, all_labels)

        # Post-interruption sessions for each condition.
        for c_index, condition in enumerate(CONDITIONS):
            reference = TYPING_PASSAGES[(passage_base + 2 + c_index) % len(TYPING_PASSAGES)]
            session_id = f"{participant.participant_id}-POST-{c_index + 1:02d}"
            duration = 0.0 if condition == CONTROL_CONDITION else rng.uniform(8.0, 55.0)
            result = simulate_session(
                participant,
                reference,
                session_id=session_id,
                condition=condition,
                phase="post",
                rng=rng,
            )
            result["interruption"] = {
                "interruption_category": condition,
                "interruption_duration_seconds": round(duration, 2),
                "interruption_task_complexity_1_5": (
                    1 if condition == CONTROL_CONDITION else rng.randint(2, 5)
                ),
                "interruption_cognitive_demand_1_5": (
                    1 if condition == CONTROL_CONDITION else rng.randint(2, 5)
                ),
                "interruption_expectedness": (
                    "Not applicable" if condition == CONTROL_CONDITION else rng.choice(["Expected", "Unexpected"])
                ),
            }
            _collect_session(result, sessions, all_events, all_labels)

        # Anomalous session (for anomaly detection pipeline validation).
        reference = TYPING_PASSAGES[passage_base]
        session_id = f"{participant.participant_id}-POST-ANOMALY"
        result = simulate_session(
            participant,
            reference,
            session_id=session_id,
            condition="Cognitively demanding question",
            phase="post",
            anomaly=True,
            rng=rng,
        )
        result["interruption"] = {
            "interruption_category": "Cognitively demanding question",
            "interruption_duration_seconds": 45.0,
            "interruption_task_complexity_1_5": 5,
            "interruption_cognitive_demand_1_5": 5,
            "interruption_expectedness": "Unexpected",
        }
        _collect_session(result, sessions, all_events, all_labels)

    # Write sessions (ground truth kept in a separate column-safe JSON file).
    session_rows: list[dict[str, Any]] = []
    for session in sessions:
        row = {key: value for key, value in session.items() if key not in ("events", "labels", "errors")}
        row["ground_truth_errors"] = json.dumps(session.get("errors", []))
        row["simulated_parameters"] = json.dumps(session.get("simulated_parameters", {}))
        session_rows.append(row)

    sessions_path = output_dir / "sessions.jsonl"
    with sessions_path.open("w", encoding="utf-8") as handle:
        for row in session_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    events_path = output_dir / "events.csv"
    event_fields = ["session_id", "participant_id", "key", "event_type", "timestamp_ms"]
    with events_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=event_fields)
        writer.writeheader()
        for event in all_events:
            writer.writerow({field: event.get(field) for field in event_fields})

    labels_path = output_dir / "labels.csv"
    label_fields = [
        "session_id",
        "participant_id",
        "event_index",
        "char",
        "label",
        "operation",
        "corrected",
        "position",
    ]
    with labels_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=label_fields)
        writer.writeheader()
        for row in all_labels:
            writer.writerow({field: row.get(field) for field in label_fields})

    metadata = {
        "dataset_name": "hcsd_keystroke_sim_v1",
        "synthetic": True,
        "source": "hcsd.simulation.generate_keystroke_dataset",
        "collection_method": "deterministic simulation (pipeline development and testing only)",
        "warning": "Synthetic data. Not human empirical evidence. Do not report as real participant results.",
        "participant_count": len(participants),
        "session_count": len(sessions),
        "event_count": len(all_events),
        "character_label_count": len(all_labels),
        "error_count": sum(len(s.get("errors", [])) for s in sessions),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "collection_date": None,
        "feature_definitions": "docs/FEATURE_DICTIONARY.md",
        "missing_values": "none injected; deleted characters are intentional simulated deletions",
        "preprocessing_history": ["generated by hcsd.simulation; no additional preprocessing"],
        "conditions": list(CONDITIONS),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def _collect_session(
    result: dict[str, Any],
    sessions: list[dict[str, Any]],
    all_events: list[dict[str, Any]],
    all_labels: list[dict[str, Any]],
) -> None:
    session = {key: value for key, value in result.items() if key not in ("events", "labels")}
    session["errors"] = result.get("errors", [])
    sessions.append(session)
    all_events.extend(result.get("events", []))
    all_labels.extend(result.get("labels", []))


def load_keystroke_dataset(directory: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Load sessions, events grouped by session, and labels from the synthetic files."""
    sessions: list[dict[str, Any]] = []
    sessions_path = directory / "sessions.jsonl"
    with sessions_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                if isinstance(row.get("ground_truth_errors"), str):
                    row["ground_truth_errors"] = json.loads(row["ground_truth_errors"])
                if isinstance(row.get("simulated_parameters"), str):
                    row["simulated_parameters"] = json.loads(row["simulated_parameters"])
                sessions.append(row)
    events_by_session: dict[str, list[dict[str, Any]]] = {}
    with (directory / "events.csv").open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["timestamp_ms"] = float(row["timestamp_ms"])
            events_by_session.setdefault(row["session_id"], []).append(row)
    labels: list[dict[str, Any]] = []
    with (directory / "labels.csv").open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["event_index"] = int(row["event_index"])
            row["position"] = int(row["position"])
            row["corrected"] = row["corrected"].lower() == "true"
            labels.append(row)
    return sessions, events_by_session, labels
