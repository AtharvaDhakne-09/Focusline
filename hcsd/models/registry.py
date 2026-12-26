"""Versioned model artifact registry with strict schema validation.

Artifacts are stored under ``model_outputs/v2/<name>/``:

- ``model.joblib`` — fitted models, metadata and feature schema
- ``metadata.json`` — version, timestamps, dataset provenance, synthetic flag
- ``feature_schema.json`` — feature names/types and target definitions
- ``metrics.json`` — evaluation results
- optional prediction/explanation CSV files

Loading fails loudly (``ModelLoadError``) if any required file is missing,
corrupt, or version-mismatched. The application never silently falls back to an
old model when a new artifact fails to load.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import sklearn

MODEL_VERSION = "2.0.0"
SCHEMA_VERSION = 2
REQUIRED_METADATA_KEYS = (
    "model_name",
    "model_version",
    "schema_version",
    "trained_at",
    "dataset",
    "feature_schema",
)


class ModelLoadError(RuntimeError):
    """Raised when a model artifact is missing, corrupted or incompatible."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_bundle(
    artifact_dir: Path,
    *,
    model_name: str,
    models: Mapping[str, Any],
    metadata: Mapping[str, Any],
    feature_schema: Mapping[str, Any],
    metrics: Mapping[str, Any],
    predictions: Any | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a versioned model bundle and return its metadata."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    full_metadata: dict[str, Any] = {
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "trained_at": utc_now(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "dataset": dict(metadata.get("dataset", {})),
        "feature_schema": str(artifact_dir / "feature_schema.json"),
        "metrics_file": str(artifact_dir / "metrics.json"),
        "artifact_status": "valid",
    }
    # Merge any additional metadata fields supplied by the trainer.
    for key, value in metadata.items():
        if key not in full_metadata:
            full_metadata[key] = value
    if extra:
        for key, value in extra.items():
            full_metadata[key] = value

    bundle = {
        "models": dict(models),
        "metadata": full_metadata,
        "feature_schema": dict(feature_schema),
        "schema_version": SCHEMA_VERSION,
    }

    joblib.dump(bundle, artifact_dir / "model.joblib")
    (artifact_dir / "metadata.json").write_text(
        json.dumps(full_metadata, indent=2, default=str), encoding="utf-8"
    )
    (artifact_dir / "feature_schema.json").write_text(
        json.dumps(dict(feature_schema), indent=2), encoding="utf-8"
    )
    (artifact_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    if predictions is not None:
        predictions.to_csv(artifact_dir / "predictions.csv", index=False)
    return full_metadata


def load_bundle(artifact_dir: Path, *, expected_model_name: str | None = None) -> dict[str, Any]:
    """Load and validate a versioned model bundle. Raises ModelLoadError."""
    artifact_dir = Path(artifact_dir)
    metadata_path = artifact_dir / "metadata.json"
    schema_path = artifact_dir / "feature_schema.json"
    model_path = artifact_dir / "model.joblib"
    metrics_path = artifact_dir / "metrics.json"

    for path in (metadata_path, schema_path, model_path, metrics_path):
        if not path.exists():
            raise ModelLoadError(f"Missing artifact file: {path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        feature_schema = json.loads(schema_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ModelLoadError(f"Could not read artifact metadata in {artifact_dir}: {exc}") from exc

    missing_keys = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing_keys:
        raise ModelLoadError(f"Artifact metadata missing keys: {missing_keys}")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ModelLoadError(
            f"Unsupported artifact schema version: {metadata.get('schema_version')} != {SCHEMA_VERSION}"
        )
    if expected_model_name and metadata.get("model_name") != expected_model_name:
        raise ModelLoadError(
            f"Artifact model_name mismatch: {metadata.get('model_name')} != {expected_model_name}"
        )
    if metadata.get("artifact_status") != "valid":
        raise ModelLoadError(f"Artifact is not marked valid: {metadata.get('artifact_status')}")

    try:
        bundle = joblib.load(model_path)
    except Exception as exc:  # noqa: BLE001 - joblib may raise many exception types
        raise ModelLoadError(f"Could not load model.joblib from {artifact_dir}: {exc}") from exc

    if not isinstance(bundle, dict) or "models" not in bundle:
        raise ModelLoadError("Corrupt model bundle: missing 'models'.")
    bundle_metadata = bundle.get("metadata", {})
    if bundle_metadata.get("model_version") != metadata.get("model_version"):
        raise ModelLoadError(
            "Model bundle version does not match metadata.json; retrain or rebuild the artifact."
        )
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ModelLoadError("Model bundle schema version mismatch.")
    if bundle.get("feature_schema") != feature_schema:
        raise ModelLoadError("Model bundle feature schema does not match feature_schema.json.")

    bundle["metadata"] = metadata
    bundle["metrics"] = metrics
    bundle["feature_schema"] = feature_schema
    return bundle


def artifact_status() -> dict[str, Any]:
    """Return version constants for API discovery."""
    return {
        "model_version": MODEL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "scikit_learn_version": sklearn.__version__,
    }
