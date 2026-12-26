"""SQLite storage with explicit schema migrations for the HCSD research API.

The legacy tables (``users``, ``baselines``, ``events``) are preserved exactly
for backward compatibility with the original interruption companion. Research
data lives in normalized v2 tables.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = BASE_DIR / "app" / "prediction_history.sqlite3"

MIGRATIONS: list[tuple[int, str, str]] = [
    (
        1,
        "legacy_companion_tables",
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            consent_notification_access INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS baselines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            wpm REAL NOT NULL,
            error_rate REAL NOT NULL,
            accuracy REAL NOT NULL,
            task_type TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            source TEXT NOT NULL,
            category TEXT NOT NULL,
            context TEXT NOT NULL,
            predicted_duration REAL NOT NULL,
            prediction_kind TEXT NOT NULL,
            sample_count INTEGER NOT NULL,
            actual_duration REAL,
            returned_to_task INTEGER,
            post_wpm REAL,
            post_error_rate REAL
        );
        """,
    ),
    (
        2,
        "v2_research_tables",
        """
        CREATE TABLE IF NOT EXISTS participants (
            participant_id TEXT PRIMARY KEY,
            display_name TEXT,
            created_at TEXT NOT NULL,
            consent_research INTEGER NOT NULL DEFAULT 0,
            synthetic INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS typing_sessions (
            session_id TEXT PRIMARY KEY,
            participant_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            condition TEXT,
            task_type TEXT NOT NULL DEFAULT 'copy_typing',
            phase TEXT,
            reference_text TEXT,
            submitted_text TEXT,
            interruption_json TEXT NOT NULL DEFAULT '{}',
            client_metadata_json TEXT NOT NULL DEFAULT '{}',
            source TEXT NOT NULL DEFAULT 'web',
            synthetic INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'open',
            FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
        );
        CREATE TABLE IF NOT EXISTS keystroke_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            event_index INTEGER NOT NULL,
            key TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('keydown', 'keyup')),
            timestamp_ms REAL NOT NULL,
            code TEXT NOT NULL DEFAULT '',
            char TEXT,
            is_modified INTEGER NOT NULL DEFAULT 0,
            UNIQUE (session_id, event_index),
            FOREIGN KEY (session_id) REFERENCES typing_sessions(session_id)
        );
        CREATE INDEX IF NOT EXISTS idx_keystroke_events_session
            ON keystroke_events(session_id, event_index);
        CREATE TABLE IF NOT EXISTS error_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            error_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            category TEXT NOT NULL,
            operation TEXT NOT NULL,
            attributes_json TEXT NOT NULL DEFAULT '[]',
            reference_text TEXT,
            typed_text TEXT,
            correction_status TEXT NOT NULL,
            detection_timestamp_ms REAL,
            correction_timestamp_ms REAL,
            correction_latency_ms REAL,
            source TEXT NOT NULL DEFAULT 'alignment',
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES typing_sessions(session_id)
        );
        CREATE INDEX IF NOT EXISTS idx_error_records_session ON error_records(session_id);
        CREATE TABLE IF NOT EXISTS session_features (
            session_id TEXT PRIMARY KEY,
            features_json TEXT NOT NULL,
            baseline_json TEXT,
            anomaly_json TEXT,
            error_summary_json TEXT,
            computed_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES typing_sessions(session_id)
        );
        CREATE TABLE IF NOT EXISTS baseline_profiles (
            participant_id TEXT PRIMARY KEY,
            sessions_used INTEGER NOT NULL,
            profile_json TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
        );
        CREATE TABLE IF NOT EXISTS prediction_log (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            participant_id TEXT,
            session_id TEXT,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL,
            input_json TEXT NOT NULL,
            prediction_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );
        """,
    ),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path(db_path: Path | str | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    override = os.environ.get("HCSD_DB_PATH")
    return Path(override) if override else DEFAULT_DB_PATH


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    connection = get_connection(db_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def migrated_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    init_db(db_path)
    return get_connection(db_path)


def applied_migrations(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    exists = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    ).fetchone()
    if not exists:
        return []
    rows = connection.execute(
        "SELECT version, name, applied_at FROM schema_migrations ORDER BY version"
    ).fetchall()
    return [dict(row) for row in rows]


def init_db(db_path: Path | str | None = None) -> dict[str, Any]:
    """Apply pending migrations in order and return migration status."""
    connection = get_connection(db_path)
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
        )
        connection.commit()
        already = {row["version"] for row in applied_migrations(connection)}
        applied: list[int] = []
        for version, name, sql in MIGRATIONS:
            if version in already:
                continue
            connection.executescript(sql)
            connection.execute(
                "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, utc_now()),
            )
            connection.commit()
            applied.append(version)
        return {
            "db_path": str(get_db_path(db_path)),
            "applied": applied,
            "current_versions": [row["version"] for row in applied_migrations(connection)],
        }
    finally:
        connection.close()
