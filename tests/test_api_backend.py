"""API and SQLite migration tests for the research backend."""

from __future__ import annotations

import os
import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_events


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_path = tmp_path_factory.mktemp("api_db") / "research.sqlite3"
    os.environ["HCSD_DB_PATH"] = str(db_path)
    from app.backend.main import app
    from app.backend.v2_api import reset_bundle_cache

    reset_bundle_cache()
    with TestClient(app) as test_client:
        yield test_client
    reset_bundle_cache()


@pytest.fixture(scope="module")
def sample_row():
    return pd.read_csv("data/synthetic/trial_dataset/HCSD_test_dataset.csv").iloc[0].to_dict()


def _create_participant(client, name="Test participant"):
    response = client.post(
        "/api/v2/participants",
        json={"display_name": name, "consent_research": True, "metadata": {"test": True}},
    )
    assert response.status_code == 201
    return response.json()


def _create_session(client, participant_id, *, phase="baseline", condition="No interruption", reference="the cat"):
    response = client.post(
        "/api/v2/sessions",
        json={
            "participant_id": participant_id,
            "phase": phase,
            "condition": condition,
            "task_type": "copy_typing",
            "reference_text": reference,
            "source": "pytest",
            "synthetic": False,
        },
    )
    assert response.status_code == 201
    return response.json()


def _complete_session(client, participant_id, *, phase, condition, reference, typed):
    session = _create_session(client, participant_id, phase=phase, condition=condition, reference=reference)
    session_id = session["session_id"]
    events = make_events(typed, interval_ms=200, hold_ms=50)
    batch = client.post(f"/api/v2/sessions/{session_id}/events", json={"events": events})
    assert batch.status_code == 200
    assert batch.json()["accepted"] == len(events)
    complete = client.post(f"/api/v2/sessions/{session_id}/complete", json={"submitted_text": typed})
    assert complete.status_code == 200
    return session_id, complete.json()


def test_health_and_model_discovery(client):
    health = client.get("/api/v2/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["models"] == "loaded"
    assert payload["artifact_status"]["model_version"] == "2.0.0"
    assert payload["schema_versions"] == [1, 2]
    assert payload["real_keystroke_data_present"] is False
    assert "synthetic" in payload["warning"].lower()
    assert sorted(payload["model_keys"]) == [
        "anomaly",
        "degradation",
        "error_classifier",
        "impact",
        "recovery",
    ]

    models = client.get("/api/v2/models").json()
    keys = {item["model_key"] for item in models["models"]}
    assert keys == {"anomaly", "degradation", "error_classifier", "impact", "recovery"}
    assert all(item["synthetic"] is True for item in models["models"])

    metrics = client.get("/api/v2/models/impact/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["metadata"]["model_name"] == "impact"
    assert client.get("/api/v2/models/not_a_model/metrics").status_code == 404


def test_participant_requires_explicit_consent(client):
    response = client.post("/api/v2/participants", json={"display_name": "No consent", "consent_research": False})
    assert response.status_code == 400
    assert "consent" in response.json()["detail"].lower()


def test_session_lifecycle_baseline_and_analysis(client):
    participant = _create_participant(client)
    participant_id = participant["participant_id"]
    assert participant["consent_research"] is True

    no_baseline = client.get(f"/api/v2/participants/{participant_id}/baseline").json()
    assert no_baseline["available"] is False

    session_id_1, completed_1 = _complete_session(
        client, participant_id, phase="baseline", condition="No interruption", reference="the cat", typed="the cat"
    )
    assert completed_1["analysis"]["features"]["char_accuracy"] == 1.0
    assert completed_1["baseline_updated"] is True

    session_id_2, _ = _complete_session(
        client, participant_id, phase="normal", condition="No interruption", reference="the cat", typed="the cat"
    )

    events_listing = client.get(f"/api/v2/sessions/{session_id_1}/events")
    assert events_listing.status_code == 200
    assert len(events_listing.json()["events"]) == 14

    analysis = client.get(f"/api/v2/sessions/{session_id_1}/analysis")
    assert analysis.status_code == 200
    assert analysis.json()["features"]["typed_chars"] == 7
    assert analysis.json()["error_summary"]["error_count"] == 0

    post_id, completed_post = _complete_session(
        client,
        participant_id,
        phase="post",
        condition="Phone call",
        reference="the cat",
        typed="the cta",
    )
    post_analysis = completed_post["analysis"]
    assert post_analysis["error_summary"]["error_count"] == 1
    assert post_analysis["anomaly"]["available"] is True
    assert post_analysis["error_classifier"]["available"] is True
    assert post_analysis["baseline_deviations"]["speed_change_percent"] is not None

    baseline = client.get(f"/api/v2/participants/{participant_id}/baseline").json()
    assert baseline["available"] is True
    assert baseline["sessions_used"] == 2
    assert baseline["profile"]["wpm"] > 0

    recomputed = client.post(f"/api/v2/participants/{participant_id}/baseline/recompute")
    assert recomputed.status_code == 200
    assert recomputed.json()["available"] is True

    analytics = client.get(f"/api/v2/participants/{participant_id}/analytics").json()
    assert analytics["completed_sessions"] == 3
    phases = [item["phase"] for item in analytics["sessions"]]
    assert phases.count("baseline") == 1
    assert phases.count("normal") == 1
    assert phases.count("post") == 1
    assert "Phone call" in analytics["condition_summary"]
    assert "No interruption" in analytics["condition_summary"]

    session = client.get(f"/api/v2/sessions/{post_id}").json()
    assert session["status"] == "completed"


def test_events_validation_and_immutability(client):
    participant = _create_participant(client, "Validation test")
    session = _create_session(client, participant["participant_id"])
    session_id = session["session_id"]

    missing = client.post(f"/api/v2/sessions/{session_id}/events", json={"events": []})
    assert missing.status_code == 422
    invalid = client.post(
        f"/api/v2/sessions/{session_id}/events",
        json={"events": [{"key": "a", "event_type": "keypress", "timestamp_ms": 10}]},
    )
    assert invalid.status_code == 422

    ok = client.post(
        f"/api/v2/sessions/{session_id}/events",
        json={"events": make_events("the cat", include_keyup=False)},
    )
    assert ok.status_code == 200

    complete_sid, _ = _complete_session(
        client,
        participant["participant_id"],
        phase="post",
        condition="Phone call",
        reference="the cat",
        typed="the cat",
    )
    late = client.post(
        f"/api/v2/sessions/{complete_sid}/events",
        json={"events": make_events("a", include_keyup=False)},
    )
    assert late.status_code == 409


def test_unknown_resources_and_bad_session_condition(client):
    assert client.get("/api/v2/participants/does-not-exist").status_code == 404
    assert client.get("/api/v2/sessions/does-not-exist").status_code == 404
    participant = _create_participant(client, "Condition test")
    bad = client.post(
        "/api/v2/sessions",
        json={"participant_id": participant["participant_id"], "condition": "Not a condition"},
    )
    assert bad.status_code == 422


def test_prediction_endpoints_require_features_and_validate(client, sample_row):
    for model_key in ("degradation", "impact", "recovery"):
        missing = client.post(f"/api/v2/predict/{model_key}", json={"features": {}})
        assert missing.status_code == 422

    degradation = client.post("/api/v2/predict/degradation", json={"features": sample_row})
    assert degradation.status_code == 200
    assert set(degradation.json()["predictions"]) == {"speed_change_percent", "error_rate_change"}
    assert degradation.json()["model_name"] == "degradation"
    assert degradation.json()["synthetic_training_data"] is True

    impact = client.post("/api/v2/predict/impact", json={"features": sample_row})
    assert impact.status_code == 200
    assert sum(impact.json()["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert impact.json()["model_name"] == "impact"
    assert impact.json()["synthetic_training_data"] is True

    recovery = client.post("/api/v2/predict/recovery", json={"features": sample_row})
    assert recovery.status_code == 200
    assert "predicted_median_recovery_windows" in recovery.json()
    assert recovery.json()["model_name"] == "recovery"
    assert recovery.json()["synthetic_training_data"] is True


def test_delete_participant_cascades_research_data(client):
    participant = _create_participant(client, "Delete test")
    participant_id = participant["participant_id"]
    session_ids = [
        _complete_session(
            client, participant_id, phase="baseline", condition="No interruption", reference="the cat", typed="the cat"
        )[0],
        _complete_session(
            client, participant_id, phase="post", condition="Phone call", reference="the cat", typed="the cta"
        )[0],
    ]
    deleted = client.delete(f"/api/v2/participants/{participant_id}")
    assert deleted.status_code == 200
    body = deleted.json()
    assert body["status"] == "deleted"
    assert body["sessions"] == 2
    assert body["events"] == 28
    assert client.get(f"/api/v2/participants/{participant_id}").status_code == 404

    connection = sqlite3.connect(os.environ["HCSD_DB_PATH"])
    try:
        assert connection.execute(
            "SELECT COUNT(*) FROM typing_sessions WHERE participant_id = ?", (participant_id,)
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM baseline_profiles WHERE participant_id = ?", (participant_id,)
        ).fetchone()[0] == 0
        for table in ("keystroke_events", "error_records", "session_features"):
            for session_id in session_ids:
                remaining = connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE session_id = ?", (session_id,)
                ).fetchone()[0]
                assert remaining == 0
    finally:
        connection.close()


def test_legacy_endpoints_remain_available(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert "/api/health" in paths
    assert "/api/events/predict" in paths
    assert "/api/v2/health" in paths


def test_database_migrations_are_idempotent():
    from app.backend.database import init_db

    first = init_db()
    second = init_db()
    assert first["applied"] == []
    assert second["applied"] == []
    assert first["current_versions"] == [1, 2]

    connection = sqlite3.connect(os.environ["HCSD_DB_PATH"])
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        connection.close()
    assert {"users", "baselines", "events"}.issubset(tables)
    assert {
        "participants",
        "typing_sessions",
        "keystroke_events",
        "error_records",
        "session_features",
        "baseline_profiles",
        "prediction_log",
        "schema_migrations",
    }.issubset(tables)
