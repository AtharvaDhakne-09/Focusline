"""Model artifact contract, inference validation and fail-loud tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from hcsd.errors import analyze_errors
from hcsd.features import extract_session_features
from hcsd.inference import (
    analyze_session,
    bundle_overview,
    load_v2_bundles,
    predict_degradation,
    predict_impact_context,
    predict_recovery_context,
)
from hcsd.models.registry import MODEL_VERSION, ModelLoadError, load_bundle
from hcsd.baseline import compute_baseline
from tests.conftest import make_events

ARTIFACT_ROOT = Path("model_outputs") / "v2"
SAMPLE_CSV = Path("data") / "synthetic" / "trial_dataset" / "HCSD_test_dataset.csv"


@pytest.fixture(scope="module")
def bundles():
    return load_v2_bundles(ARTIFACT_ROOT)


def test_all_v2_bundles_exist_and_are_versioned(bundles):
    assert sorted(bundles) == [
        "anomaly",
        "degradation",
        "error_classifier",
        "impact",
        "recovery",
    ]
    for key, bundle in bundles.items():
        meta = bundle["metadata"]
        assert meta["model_name"] == key
        assert meta["model_version"] == MODEL_VERSION
        assert meta["schema_version"] == 2
        assert meta["artifact_status"] == "valid"
        assert meta["dataset"]["synthetic"] is True
        assert meta.get("evaluation_status")
        assert "targets" in bundle["feature_schema"] or "features" in bundle["feature_schema"]


def test_bundle_overview_reports_synthetic_provenance(bundles):
    overview = bundle_overview(bundles)
    assert len(overview) == 5
    for item in overview:
        assert item["synthetic"] is True
        assert item["model_version"] == MODEL_VERSION
        assert item["evaluation_status"]


def test_missing_artifact_fails_loudly(tmp_path):
    with pytest.raises(ModelLoadError):
        load_v2_bundles(tmp_path)


def test_corrupt_or_mismatched_artifact_fails_loudly(tmp_path):
    source = ARTIFACT_ROOT / "impact"
    copied = tmp_path / "impact"
    shutil.copytree(source, copied)

    metadata_path = copied / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model_version"] = "0.1.0"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_bundle(copied, expected_model_name="impact")

    metadata["model_version"] = MODEL_VERSION
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    schema_path = copied / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["features"] = schema["features"][:-1]
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_bundle(copied, expected_model_name="impact")

    (copied / "model.joblib").unlink()
    with pytest.raises(ModelLoadError):
        load_bundle(copied)


def test_bundle_overview_never_silently_falls_back(bundles):
    broken = dict(bundles)
    broken["degradation"] = {"metadata": {}}
    overview = bundle_overview(broken)
    degradation_item = next(item for item in overview if item["model_key"] == "degradation")
    assert degradation_item["model_version"] is None
    assert degradation_item["model_name"] is None


def test_impact_recovery_degradation_predictions_from_bundle(bundles):
    row = pd.read_csv(SAMPLE_CSV).iloc[0].to_dict()
    impact = predict_impact_context(bundles["impact"], row)
    assert impact["predicted_label"] in impact["classes"]
    assert sum(impact["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert impact["model_version"] == MODEL_VERSION

    recovery = predict_recovery_context(bundles["recovery"], row)
    assert recovery["model_version"] == MODEL_VERSION
    survival = list(recovery["predicted_survival"].values())
    assert survival[0] >= survival[1] >= survival[2]
    assert recovery["predicted_median_recovery_windows"] >= 0

    degradation = predict_degradation(bundles["degradation"], row)
    assert set(degradation["predictions"]) == {"speed_change_percent", "error_rate_change"}
    assert degradation["model_version"] == MODEL_VERSION


def test_missing_required_features_raise_value_error(bundles):
    with pytest.raises(ValueError):
        predict_impact_context(bundles["impact"], {})
    with pytest.raises(ValueError):
        predict_recovery_context(bundles["recovery"], {})
    with pytest.raises(ValueError):
        predict_degradation(bundles["degradation"], {})


def test_analyze_session_with_baseline_and_errors(bundles):
    baseline_features = extract_session_features(
        make_events("the cat", interval_ms=200, hold_ms=50),
        reference_text="the cat",
        typed_text="the cat",
        session_id="B1",
        participant_id="P1",
    )
    baseline = compute_baseline("P1", [baseline_features])
    events = make_events("te", interval_ms=200, hold_ms=50)
    events.append({"key": "Backspace", "event_type": "keydown", "timestamp_ms": 450})
    events.extend(make_events("he cta", start_ms=500, interval_ms=200, hold_ms=50))
    result = analyze_session(
        events,
        reference_text="the cat",
        submitted_text="the cta",
        session_id="S1",
        participant_id="P1",
        baseline=baseline,
        bundles=bundles,
    )
    assert result["features"]["participant_id"] == "P1"
    assert result["error_summary"]["error_count"] >= 1
    assert result["anomaly"]["available"] is True
    assert "isolation_forest" in result["anomaly"]
    assert result["error_classifier"]["available"] is True
    assert result["baseline_deviations"]["speed_change_percent"] is not None


def test_analyze_session_without_baseline_marks_anomaly_unavailable(bundles):
    result = analyze_session(
        make_events("abc", interval_ms=200),
        reference_text="abc",
        submitted_text="abc",
        bundles=bundles,
    )
    assert result["anomaly"]["available"] is False
    assert "baseline" in result["anomaly"]["reason"].lower()


def test_error_analysis_pipeline_handles_events_and_submission():
    events = make_events("teh cat", interval_ms=200)
    analysis = analyze_errors("the cat", "teh cat", events)
    assert analysis.records
    assert analysis.records[0].category == "transposition"
