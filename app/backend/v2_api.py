"""Versioned research API (v2) for keystroke sessions, baselines and model inference."""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from hcsd.baseline import compute_baseline
from hcsd.config import CONDITIONS, MODEL_OUTPUT_DIR, PHASES, TASK_TYPES
from hcsd.datasets import real_keystroke_data_present
from hcsd.inference import (
    MODEL_KEYS,
    analyze_session,
    bundle_overview,
    load_v2_bundles,
    predict_degradation,
    predict_impact_context,
    predict_recovery_context,
)
from hcsd.models.registry import ModelLoadError, artifact_status

from .database import applied_migrations, db_session, get_db_path, init_db, utc_now

router = APIRouter(prefix="/api/v2", tags=["v2-research"])

_bundle_cache: dict[str, dict[str, Any]] | None = None


def get_bundles() -> dict[str, dict[str, Any]]:
    global _bundle_cache
    if _bundle_cache is None:
        try:
            _bundle_cache = load_v2_bundles(MODEL_OUTPUT_DIR)
        except ModelLoadError:
            raise
    return _bundle_cache


def reset_bundle_cache() -> None:
    global _bundle_cache
    _bundle_cache = None


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ParticipantCreate(BaseModel):
    display_name: str | None = Field(default=None, max_length=80)
    consent_research: bool = False
    consent_notifications: bool = False
    synthetic: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionCreate(BaseModel):
    participant_id: str
    condition: str | None = None
    phase: str | None = None
    task_type: str = "copy_typing"
    reference_text: str | None = Field(default=None, max_length=20_000)
    interruption: dict[str, Any] = Field(default_factory=dict)
    source: str = "web"
    synthetic: bool = False
    client_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("condition")
    @classmethod
    def validate_condition(cls, value: str | None) -> str | None:
        if value is not None and value not in CONDITIONS:
            raise ValueError(f"Unknown condition. Allowed: {list(CONDITIONS)}")
        return value

    @field_validator("phase")
    @classmethod
    def validate_phase(cls, value: str | None) -> str | None:
        if value is not None and value not in PHASES:
            raise ValueError(f"Unknown phase. Allowed: {list(PHASES)}")
        return value

    @field_validator("task_type")
    @classmethod
    def validate_task_type(cls, value: str) -> str:
        if value not in TASK_TYPES:
            raise ValueError(f"Unknown task_type. Allowed: {list(TASK_TYPES)}")
        return value


class EventIn(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    event_type: Literal["keydown", "keyup"]
    timestamp_ms: float = Field(ge=0)
    code: str = Field(default="", max_length=64)
    char: str | None = Field(default=None, max_length=8)
    is_modified: bool = False

    @field_validator("timestamp_ms")
    @classmethod
    def finite_timestamp(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("timestamp_ms must be finite")
        return value


class EventBatch(BaseModel):
    events: list[EventIn] = Field(min_length=1, max_length=20_000)


class SessionComplete(BaseModel):
    submitted_text: str | None = Field(default=None, max_length=20_000)


class PredictionRequest(BaseModel):
    participant_id: str | None = None
    features: dict[str, Any]


# ---------------------------------------------------------------------------
# Health / models
# ---------------------------------------------------------------------------


@router.get("/health")
def v2_health() -> dict[str, Any]:
    try:
        bundles = get_bundles()
        model_status = "loaded"
        model_keys = sorted(bundles)
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts unavailable: {exc}") from exc
    with db_session() as connection:
        migrations = applied_migrations(connection)
    return {
        "status": "ok",
        "api_version": "2.0.0",
        "artifact_status": artifact_status(),
        "models": model_status,
        "model_keys": model_keys,
        "db_path": str(get_db_path()),
        "schema_versions": [row["version"] for row in migrations],
        "real_keystroke_data_present": real_keystroke_data_present(),
        "warning": "Current model artifacts are validated on synthetic data only; real-data evaluation pending.",
    }


@router.get("/models")
def list_models() -> dict[str, Any]:
    bundles = get_bundles()
    return {
        "models": bundle_overview(bundles),
        "artifact_status": artifact_status(),
        "required_models": list(MODEL_KEYS),
        "note": "API fails explicitly if any artifact is missing, corrupt or version-mismatched.",
    }


@router.get("/models/{model_key}/metrics")
def model_metrics(model_key: str) -> dict[str, Any]:
    if model_key not in MODEL_KEYS:
        raise HTTPException(status_code=404, detail=f"Unknown model key. Allowed: {list(MODEL_KEYS)}")
    bundle = get_bundles()[model_key]
    return {
        "metadata": bundle["metadata"],
        "feature_schema": bundle["feature_schema"],
        "metrics": bundle.get("metrics", {}),
    }


# ---------------------------------------------------------------------------
# Participants
# ---------------------------------------------------------------------------


@router.post("/participants", status_code=201)
def create_participant(data: ParticipantCreate) -> dict[str, Any]:
    if not data.consent_research:
        raise HTTPException(
            status_code=400,
            detail="Explicit research consent is required before collecting keystroke data.",
        )
    participant_id = str(uuid.uuid4())
    now = utc_now()
    with db_session() as connection:
        connection.execute(
            "INSERT INTO participants(participant_id, display_name, created_at, consent_research, synthetic, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                participant_id,
                data.display_name.strip() if data.display_name else None,
                now,
                int(data.consent_research),
                int(data.synthetic),
                json.dumps(data.metadata),
            ),
        )
    return {
        "participant_id": participant_id,
        "display_name": data.display_name,
        "created_at": now,
        "consent_research": True,
        "synthetic": data.synthetic,
    }


def _participant_or_404(connection: Any, participant_id: str) -> Any:
    row = connection.execute(
        "SELECT * FROM participants WHERE participant_id=?", (participant_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Participant not found.")
    return row


@router.get("/participants/{participant_id}")
def get_participant(participant_id: str) -> dict[str, Any]:
    with db_session() as connection:
        row = _participant_or_404(connection, participant_id)
        baseline = connection.execute(
            "SELECT * FROM baseline_profiles WHERE participant_id=?", (participant_id,)
        ).fetchone()
        session_count = connection.execute(
            "SELECT COUNT(*) AS n FROM typing_sessions WHERE participant_id=?", (participant_id,)
        ).fetchone()["n"]
    return {
        "participant_id": row["participant_id"],
        "display_name": row["display_name"],
        "created_at": row["created_at"],
        "consent_research": bool(row["consent_research"]),
        "synthetic": bool(row["synthetic"]),
        "metadata": json.loads(row["metadata_json"]),
        "session_count": session_count,
        "baseline_available": baseline is not None,
    }


@router.delete("/participants/{participant_id}")
def delete_participant(participant_id: str) -> dict[str, Any]:
    with db_session() as connection:
        _participant_or_404(connection, participant_id)
        session_ids = [
            row["session_id"]
            for row in connection.execute(
                "SELECT session_id FROM typing_sessions WHERE participant_id=?", (participant_id,)
            ).fetchall()
        ]
        deleted = {"sessions": len(session_ids), "events": 0, "errors": 0}
        for session_id in session_ids:
            deleted["events"] += connection.execute(
                "DELETE FROM keystroke_events WHERE session_id=?", (session_id,)
            ).rowcount
            deleted["errors"] += connection.execute(
                "DELETE FROM error_records WHERE session_id=?", (session_id,)
            ).rowcount
            connection.execute("DELETE FROM session_features WHERE session_id=?", (session_id,))
        connection.execute(
            "DELETE FROM prediction_log WHERE participant_id=?", (participant_id,)
        )
        connection.execute(
            "DELETE FROM typing_sessions WHERE participant_id=?", (participant_id,)
        )
        connection.execute(
            "DELETE FROM baseline_profiles WHERE participant_id=?", (participant_id,)
        )
        connection.execute("DELETE FROM participants WHERE participant_id=?", (participant_id,))
    return {"status": "deleted", **deleted}


# ---------------------------------------------------------------------------
# Sessions / events / analysis
# ---------------------------------------------------------------------------


def _session_or_404(connection: Any, session_id: str) -> Any:
    row = connection.execute(
        "SELECT * FROM typing_sessions WHERE session_id=?", (session_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return row


@router.post("/sessions", status_code=201)
def create_session(data: SessionCreate) -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    now = utc_now()
    with db_session() as connection:
        _participant_or_404(connection, data.participant_id)
        connection.execute(
            "INSERT INTO typing_sessions(session_id, participant_id, created_at, condition, task_type, phase, "
            "reference_text, interruption_json, client_metadata_json, source, synthetic, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')",
            (
                session_id,
                data.participant_id,
                now,
                data.condition,
                data.task_type,
                data.phase,
                data.reference_text,
                json.dumps(data.interruption),
                json.dumps(data.client_metadata),
                data.source,
                int(data.synthetic),
            ),
        )
    return {"session_id": session_id, **data.model_dump(), "created_at": now, "status": "open"}


@router.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    with db_session() as connection:
        row = _session_or_404(connection, session_id)
        event_count = connection.execute(
            "SELECT COUNT(*) AS n FROM keystroke_events WHERE session_id=?", (session_id,)
        ).fetchone()["n"]
        features_row = connection.execute(
            "SELECT * FROM session_features WHERE session_id=?", (session_id,)
        ).fetchone()
    return {
        "session_id": row["session_id"],
        "participant_id": row["participant_id"],
        "created_at": row["created_at"],
        "completed_at": row["completed_at"],
        "condition": row["condition"],
        "task_type": row["task_type"],
        "phase": row["phase"],
        "reference_text": row["reference_text"],
        "submitted_text": row["submitted_text"],
        "interruption": json.loads(row["interruption_json"] or "{}"),
        "client_metadata": json.loads(row["client_metadata_json"] or "{}"),
        "source": row["source"],
        "synthetic": bool(row["synthetic"]),
        "status": row["status"],
        "event_count": event_count,
        "analysis_available": features_row is not None,
    }


@router.post("/sessions/{session_id}/events")
def append_events(session_id: str, batch: EventBatch) -> dict[str, Any]:
    with db_session() as connection:
        session = _session_or_404(connection, session_id)
        if session["status"] == "completed":
            raise HTTPException(
                status_code=409,
                detail="Session is already completed; create a new session to record more events.",
            )
        row = connection.execute(
            "SELECT COALESCE(MAX(event_index), -1) AS max_index FROM keystroke_events WHERE session_id=?",
            (session_id,),
        ).fetchone()
        start_index = int(row["max_index"]) + 1
        rows = []
        for offset, event in enumerate(batch.events):
            rows.append(
                (
                    session_id,
                    start_index + offset,
                    event.key,
                    event.event_type,
                    event.timestamp_ms,
                    event.code,
                    event.char,
                    int(event.is_modified),
                )
            )
        connection.executemany(
            "INSERT INTO keystroke_events(session_id, event_index, key, event_type, timestamp_ms, code, char, is_modified) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return {
        "session_id": session_id,
        "accepted": len(batch.events),
        "first_event_index": start_index,
        "last_event_index": start_index + len(batch.events) - 1,
    }


@router.get("/sessions/{session_id}/events")
def list_events(session_id: str, limit: int = Query(default=20_000, ge=1, le=20_000)) -> dict[str, Any]:
    with db_session() as connection:
        _session_or_404(connection, session_id)
        rows = connection.execute(
            "SELECT event_index, key, event_type, timestamp_ms, code, char, is_modified "
            "FROM keystroke_events WHERE session_id=? ORDER BY event_index LIMIT ?",
            (session_id, limit),
        ).fetchall()
        total = connection.execute(
            "SELECT COUNT(*) AS n FROM keystroke_events WHERE session_id=?", (session_id,)
        ).fetchone()["n"]
    return {
        "session_id": session_id,
        "total": total,
        "events": [
            {
                "event_index": row["event_index"],
                "key": row["key"],
                "event_type": row["event_type"],
                "timestamp_ms": row["timestamp_ms"],
                "code": row["code"],
                "char": row["char"],
                "is_modified": bool(row["is_modified"]),
            }
            for row in rows
        ],
    }


def _stored_baseline(connection: Any, participant_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT profile_json FROM baseline_profiles WHERE participant_id=?", (participant_id,)
    ).fetchone()
    return json.loads(row["profile_json"]) if row else None


def _refresh_baseline(connection: Any, participant_id: str) -> dict[str, Any] | None:
    rows = connection.execute(
        "SELECT sf.features_json FROM session_features sf "
        "JOIN typing_sessions ts ON ts.session_id = sf.session_id "
        "WHERE ts.participant_id=? AND ts.status='completed' AND ts.phase IN ('baseline', 'normal') "
        "ORDER BY ts.created_at",
        (participant_id,),
    ).fetchall()
    feature_rows = [json.loads(row["features_json"]) for row in rows]
    if not feature_rows:
        return None
    profile = compute_baseline(participant_id, feature_rows, created_at=utc_now()).to_dict()
    connection.execute(
        "INSERT INTO baseline_profiles(participant_id, sessions_used, profile_json, updated_at) "
        "VALUES (?, ?, ?, ?) "
        "ON CONFLICT(participant_id) DO UPDATE SET sessions_used=excluded.sessions_used, "
        "profile_json=excluded.profile_json, updated_at=excluded.updated_at",
        (participant_id, profile["sessions_used"], json.dumps(profile), utc_now()),
    )
    return profile


@router.post("/sessions/{session_id}/complete")
def complete_session(session_id: str, payload: SessionComplete) -> dict[str, Any]:
    bundles = get_bundles()
    with db_session() as connection:
        session = _session_or_404(connection, session_id)
        if session["status"] == "completed":
            raise HTTPException(status_code=409, detail="Session already completed.")
        event_rows = connection.execute(
            "SELECT key, event_type, timestamp_ms, code, char, is_modified "
            "FROM keystroke_events WHERE session_id=? ORDER BY event_index",
            (session_id,),
        ).fetchall()
        events = [dict(row) for row in event_rows]
        if not events:
            raise HTTPException(status_code=400, detail="Cannot complete a session with no events.")
        baseline = _stored_baseline(connection, session["participant_id"])
        submitted_text = (
            payload.submitted_text if payload.submitted_text is not None else session["submitted_text"]
        )
        analysis = analyze_session(
            events,
            reference_text=session["reference_text"],
            submitted_text=submitted_text,
            session_id=session_id,
            participant_id=session["participant_id"],
            condition=session["condition"],
            phase=session["phase"],
            task_type=session["task_type"],
            interruption=json.loads(session["interruption_json"] or "{}"),
            baseline=baseline,
            bundles=bundles,
        )
        now = utc_now()
        connection.execute(
            "UPDATE typing_sessions SET status='completed', completed_at=?, submitted_text=? WHERE session_id=?",
            (now, analysis["submitted_text_reconstructed"], session_id),
        )
        connection.execute("DELETE FROM error_records WHERE session_id=?", (session_id,))
        created_at = now
        for record in analysis["errors"]:
            connection.execute(
                "INSERT INTO error_records(session_id, error_id, position, category, operation, attributes_json, "
                "reference_text, typed_text, correction_status, detection_timestamp_ms, correction_timestamp_ms, "
                "correction_latency_ms, source, details_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    record["error_id"],
                    record["position"],
                    record["category"],
                    record["operation"],
                    json.dumps(record.get("attributes", [])),
                    record.get("reference_text"),
                    record.get("typed_text"),
                    record["correction_status"],
                    record.get("detection_timestamp_ms"),
                    record.get("correction_timestamp_ms"),
                    record.get("correction_latency_ms"),
                    record.get("source", "alignment"),
                    json.dumps({"attributes": record.get("attributes", [])}),
                    created_at,
                ),
            )
        connection.execute(
            "INSERT INTO session_features(session_id, features_json, baseline_json, anomaly_json, error_summary_json, computed_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET features_json=excluded.features_json, baseline_json=excluded.baseline_json, "
            "anomaly_json=excluded.anomaly_json, error_summary_json=excluded.error_summary_json, computed_at=excluded.computed_at",
            (
                session_id,
                json.dumps(analysis["features"]),
                json.dumps(analysis["baseline_deviations"]),
                json.dumps(analysis["anomaly"]),
                json.dumps(analysis["error_summary"]),
                now,
            ),
        )
        baseline_updated = False
        if session["phase"] in ("baseline", "normal"):
            updated = _refresh_baseline(connection, session["participant_id"])
            if updated is not None:
                baseline_updated = True
                baseline = updated
    return {
        "status": "completed",
        "session_id": session_id,
        "completed_at": now,
        "baseline_updated": baseline_updated,
        "baseline_available": baseline is not None,
        "analysis": analysis,
    }


@router.get("/sessions/{session_id}/analysis")
def get_session_analysis(session_id: str) -> dict[str, Any]:
    with db_session() as connection:
        _session_or_404(connection, session_id)
        row = connection.execute(
            "SELECT * FROM session_features WHERE session_id=?", (session_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=404, detail="Session has not been completed / analysed yet."
            )
        errors = connection.execute(
            "SELECT error_id, position, category, operation, attributes_json, reference_text, typed_text, "
            "correction_status, detection_timestamp_ms, correction_timestamp_ms, correction_latency_ms, source "
            "FROM error_records WHERE session_id=? ORDER BY position, id",
            (session_id,),
        ).fetchall()
    return {
        "session_id": session_id,
        "computed_at": row["computed_at"],
        "features": json.loads(row["features_json"]),
        "baseline_deviations": json.loads(row["baseline_json"]) if row["baseline_json"] else {},
        "anomaly": json.loads(row["anomaly_json"]) if row["anomaly_json"] else None,
        "error_summary": json.loads(row["error_summary_json"]) if row["error_summary_json"] else {},
        "errors": [
            {
                "error_id": error["error_id"],
                "position": error["position"],
                "category": error["category"],
                "operation": error["operation"],
                "attributes": json.loads(error["attributes_json"] or "[]"),
                "reference_text": error["reference_text"],
                "typed_text": error["typed_text"],
                "correction_status": error["correction_status"],
                "detection_timestamp_ms": error["detection_timestamp_ms"],
                "correction_timestamp_ms": error["correction_timestamp_ms"],
                "correction_latency_ms": error["correction_latency_ms"],
                "source": error["source"],
            }
            for error in errors
        ],
    }


# ---------------------------------------------------------------------------
# Baseline / analytics
# ---------------------------------------------------------------------------


@router.get("/participants/{participant_id}/baseline")
def get_baseline(participant_id: str) -> dict[str, Any]:
    with db_session() as connection:
        _participant_or_404(connection, participant_id)
        row = connection.execute(
            "SELECT * FROM baseline_profiles WHERE participant_id=?", (participant_id,)
        ).fetchone()
    if row is None:
        return {
            "participant_id": participant_id,
            "available": False,
            "reason": "Complete at least one baseline-phase session to compute a personal baseline.",
        }
    return {
        "participant_id": participant_id,
        "available": True,
        "sessions_used": row["sessions_used"],
        "updated_at": row["updated_at"],
        "profile": json.loads(row["profile_json"]),
    }


@router.post("/participants/{participant_id}/baseline/recompute")
def recompute_baseline(participant_id: str) -> dict[str, Any]:
    with db_session() as connection:
        _participant_or_404(connection, participant_id)
        profile = _refresh_baseline(connection, participant_id)
    if profile is None:
        raise HTTPException(status_code=400, detail="No completed baseline/normal sessions found.")
    return {"participant_id": participant_id, "available": True, "profile": profile}


@router.get("/participants/{participant_id}/analytics")
def participant_analytics(participant_id: str) -> dict[str, Any]:
    with db_session() as connection:
        _participant_or_404(connection, participant_id)
        rows = connection.execute(
            "SELECT ts.session_id, ts.condition, ts.phase, ts.task_type, ts.synthetic, ts.created_at, "
            "sf.features_json, sf.anomaly_json FROM typing_sessions ts "
            "JOIN session_features sf ON sf.session_id = ts.session_id "
            "WHERE ts.participant_id=? AND ts.status='completed' ORDER BY ts.created_at",
            (participant_id,),
        ).fetchall()
    sessions: list[dict[str, Any]] = []
    by_condition: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        features = json.loads(row["features_json"])
        anomaly = json.loads(row["anomaly_json"]) if row["anomaly_json"] else None
        sessions.append(
            {
                "session_id": row["session_id"],
                "condition": row["condition"],
                "phase": row["phase"],
                "task_type": row["task_type"],
                "synthetic": bool(row["synthetic"]),
                "created_at": row["created_at"],
                "net_wpm": features.get("net_wpm"),
                "gross_wpm": features.get("gross_wpm"),
                "char_accuracy": features.get("char_accuracy"),
                "error_rate": features.get("error_rate"),
                "error_count": features.get("error_count"),
                "iki_mean_ms": features.get("iki_mean_ms"),
                "pause_p90_ms": features.get("pause_p90_ms"),
                "anomaly_flagged": (
                    bool(anomaly.get("flagged_any")) if isinstance(anomaly, dict) else None
                ),
            }
        )
        condition = row["condition"] or "unspecified"
        bucket = by_condition.setdefault(
            condition,
            {
                "net_wpm": [],
                "error_rate": [],
                "error_count": [],
                "iki_mean_ms": [],
            },
        )
        for key in ("net_wpm", "error_rate", "error_count", "iki_mean_ms"):
            value = features.get(key)
            if value is not None:
                bucket[key].append(float(value))
    condition_summary = {
        condition: {
            "sessions": len(bucket["net_wpm"]) or len(bucket["error_count"]),
            **{
                f"mean_{key}": (sum(values) / len(values) if values else None)
                for key, values in bucket.items()
            },
        }
        for condition, bucket in by_condition.items()
    }
    return {
        "participant_id": participant_id,
        "completed_sessions": len(sessions),
        "sessions": sessions,
        "condition_summary": condition_summary,
        "warning": "Single-participant summaries are descriptive only; these are not group-level research findings.",
    }


# ---------------------------------------------------------------------------
# Trial-level model inference
# ---------------------------------------------------------------------------


def _log_prediction(
    participant_id: str | None,
    model_name: str,
    model_version: str,
    features: dict[str, Any],
    prediction: dict[str, Any],
) -> None:
    with db_session() as connection:
        connection.execute(
            "INSERT INTO prediction_log(participant_id, model_name, model_version, input_json, prediction_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                participant_id,
                model_name,
                model_version,
                json.dumps(features),
                json.dumps(prediction),
                utc_now(),
            ),
        )


@router.post("/predict/degradation")
def predict_degradation_endpoint(request: PredictionRequest) -> dict[str, Any]:
    bundle = get_bundles()["degradation"]
    try:
        result = predict_degradation(bundle, request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _log_prediction(
        request.participant_id, "degradation", bundle["metadata"]["model_version"], request.features, result
    )
    return result


@router.post("/predict/impact")
def predict_impact_endpoint(request: PredictionRequest) -> dict[str, Any]:
    bundle = get_bundles()["impact"]
    try:
        result = predict_impact_context(bundle, request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _log_prediction(
        request.participant_id, "impact", bundle["metadata"]["model_version"], request.features, result
    )
    return result


@router.post("/predict/recovery")
def predict_recovery_endpoint(request: PredictionRequest) -> dict[str, Any]:
    bundle = get_bundles()["recovery"]
    try:
        result = predict_recovery_context(bundle, request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _log_prediction(
        request.participant_id, "recovery", bundle["metadata"]["model_version"], request.features, result
    )
    return result
