"""sqlite schema definitions and connection helpers for scene scout (v4)."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .types import EMBEDDING_MODEL_VERSION, SCHEMA_VERSION

PAGE_SIZE = 16384
MMAP_SIZE = 268_435_456  # 256 mib

SCHEMA = """
CREATE TABLE IF NOT EXISTS db_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_roots (
    root_path TEXT PRIMARY KEY,
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preprocessing_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL,
    detector TEXT NOT NULL DEFAULT 'unknown',
    sampling_strategy TEXT NOT NULL DEFAULT 'unknown',
    sampling_config TEXT NOT NULL DEFAULT '{}',
    UNIQUE(model_id, detector, sampling_strategy, sampling_config)
);

CREATE TABLE IF NOT EXISTS processed_videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filepath TEXT UNIQUE NOT NULL,
    modified_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    scene_count INTEGER NOT NULL DEFAULT 0,
    config_id INTEGER REFERENCES preprocessing_configs(id),
    file_size INTEGER,
    content_fingerprint TEXT,
    duration_ms INTEGER,
    fps REAL,
    width INTEGER,
    height INTEGER
);

CREATE TABLE IF NOT EXISTS video_embeddings (
    video_id INTEGER PRIMARY KEY,
    scene_count INTEGER NOT NULL,
    vector_count INTEGER NOT NULL,
    dim INTEGER NOT NULL,
    dtype TEXT NOT NULL DEFAULT 'float16',
    embeddings BLOB NOT NULL,
    scene_map BLOB,
    FOREIGN KEY (video_id) REFERENCES processed_videos(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scenes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    scene_index INTEGER NOT NULL,
    start_time_ms INTEGER NOT NULL,
    end_time_ms INTEGER NOT NULL,
    FOREIGN KEY (video_id) REFERENCES processed_videos(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_scene_video_scene ON scenes(video_id, scene_index);

CREATE TABLE IF NOT EXISTS scene_thumbnails (
    scene_id INTEGER PRIMARY KEY,
    thumbnail BLOB NOT NULL,
    FOREIGN KEY (scene_id) REFERENCES scenes(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS index_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    is_directory BOOLEAN NOT NULL DEFAULT 0,
    recursive BOOLEAN NOT NULL DEFAULT 1,
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status TEXT NOT NULL DEFAULT 'pending',
    detector TEXT,
    position INTEGER NOT NULL DEFAULT 0,
    source_folder TEXT,
    error TEXT,
    force_reprocess BOOLEAN NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_index_queue_status_pos ON index_queue(status, position, id);
"""

_QUEUE_ADDITIVE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("status", "TEXT NOT NULL DEFAULT 'pending'"),
    ("detector", "TEXT"),
    ("position", "INTEGER NOT NULL DEFAULT 0"),
    ("source_folder", "TEXT"),
    ("error", "TEXT"),
    ("force_reprocess", "BOOLEAN NOT NULL DEFAULT 0"),
)


def ensure_queue_columns(conn: sqlite3.Connection) -> None:
    """idempotently add shared v4 persistent queue columns and index."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS index_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT UNIQUE NOT NULL,
            is_directory BOOLEAN NOT NULL DEFAULT 0,
            recursive BOOLEAN NOT NULL DEFAULT 1,
            added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT NOT NULL DEFAULT 'pending',
            detector TEXT,
            position INTEGER NOT NULL DEFAULT 0,
            source_folder TEXT,
            error TEXT,
            force_reprocess BOOLEAN NOT NULL DEFAULT 0
        )
        """
    )
    existing = _column_names(conn, "index_queue")
    for col_name, col_def in _QUEUE_ADDITIVE_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE index_queue ADD COLUMN {col_name} {col_def}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_index_queue_status_pos ON index_queue(status, position, id)"
    )

# amverge-only sidecar table ignored by standalone scene scout
MOTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS scene_motion (
    scene_id INTEGER PRIMARY KEY,
    motion_version INTEGER NOT NULL,
    start_raw TEXT,
    end_raw TEXT,
    FOREIGN KEY (scene_id) REFERENCES scenes(id) ON DELETE CASCADE
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_time_iso(path: Path) -> str:
    try:
        st = path.stat()
        ts = getattr(st, "st_birthtime", None) or st.st_ctime or st.st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        return _utc_now_iso()


def resolve_caller_identity() -> tuple[str, str]:
    """return (app_name, app_version) for metadata provenance."""
    from ...__version__ import __version__

    caller_app = os.environ.get("AMVERGE_CALLER_APP", "").strip()
    caller_ver = os.environ.get("AMVERGE_CALLER_VERSION", "").strip()
    if caller_app:
        return caller_app, caller_ver or "unknown"
    return "amverge-cli", __version__


@contextmanager
def connect(path: str | Path, timeout: float = 10.0) -> Iterator[sqlite3.Connection]:
    """open database with wal pragmas for indexing throughput."""
    conn = sqlite3.connect(str(path), timeout=timeout)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        yield conn
        conn.commit()
    finally:
        conn.close()


@contextmanager
def connect_ro(path: str | Path, timeout: float = 10.0) -> Iterator[sqlite3.Connection]:
    """open database for read-only queries with mmap enabled."""
    conn = sqlite3.connect(str(path), timeout=timeout)
    try:
        conn.execute(f"PRAGMA mmap_size={MMAP_SIZE}")
        yield conn
    finally:
        conn.close()


def _open_strict_ro(path: Path) -> sqlite3.Connection:
    """open read-only without creating wal/shm sidecars."""
    try:
        return sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.OperationalError:
        return sqlite3.connect(str(path), timeout=10.0)


def has_motion_table(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scene_motion'").fetchone()
        is not None
    )


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _seed_or_touch_metadata(
    conn: sqlite3.Connection,
    *,
    is_fresh: bool,
    fallback_created_at: Optional[str] = None,
) -> None:
    app_name, app_ver = resolve_caller_identity()
    now = _utc_now_iso()
    existing = dict(conn.execute("SELECT key, value FROM db_metadata").fetchall())

    if "database_id" not in existing:
        conn.execute(
            "INSERT OR REPLACE INTO db_metadata (key, value) VALUES ('database_id', ?)",
            (str(uuid.uuid4()),),
        )
    if "created_by_app" not in existing:
        conn.execute(
            "INSERT OR REPLACE INTO db_metadata (key, value) VALUES ('created_by_app', ?)",
            (app_name if is_fresh else "unknown",),
        )
    if "created_by_version" not in existing:
        conn.execute(
            "INSERT OR REPLACE INTO db_metadata (key, value) VALUES ('created_by_version', ?)",
            (app_ver if is_fresh else "unknown",),
        )
    if "created_at" not in existing:
        conn.execute(
            "INSERT OR REPLACE INTO db_metadata (key, value) VALUES ('created_at', ?)",
            (now if is_fresh else (fallback_created_at or now),),
        )

    for k, v in (
        ("schema_version", str(SCHEMA_VERSION)),
        ("updated_by_app", app_name),
        ("updated_by_version", app_ver),
        ("updated_at", now),
    ):
        conn.execute("INSERT OR REPLACE INTO db_metadata (key, value) VALUES (?, ?)", (k, v))
    if is_fresh:
        conn.execute("INSERT OR REPLACE INTO db_metadata (key, value) VALUES ('embeddings_normalized', '1')")


def _touch_updated_metadata(conn: sqlite3.Connection) -> None:
    app_name, app_ver = resolve_caller_identity()
    now = _utc_now_iso()
    for k, v in (
        ("schema_version", str(SCHEMA_VERSION)),
        ("updated_by_app", app_name),
        ("updated_by_version", app_ver),
        ("updated_at", now),
    ):
        conn.execute("INSERT OR REPLACE INTO db_metadata (key, value) VALUES (?, ?)", (k, v))


def get_or_create_config(
    conn: sqlite3.Connection,
    model_id: str = EMBEDDING_MODEL_VERSION,
    detector: str = "unknown",
    sampling_strategy: str = "unknown",
    sampling_config: Optional[dict[str, Any] | str] = None,
) -> int:
    model_id = (model_id or EMBEDDING_MODEL_VERSION).strip() or EMBEDDING_MODEL_VERSION
    detector = (detector or "unknown").strip() or "unknown"
    sampling_strategy = (sampling_strategy or "unknown").strip() or "unknown"
    if sampling_config is None:
        cfg_str = "{}"
    elif isinstance(sampling_config, str):
        cfg_str = sampling_config.strip() or "{}"
    else:
        cfg_str = json.dumps(sampling_config, sort_keys=True, separators=(",", ":"))

    conn.execute(
        """
        INSERT OR IGNORE INTO preprocessing_configs
            (model_id, detector, sampling_strategy, sampling_config)
        VALUES (?, ?, ?, ?)
        """,
        (model_id, detector, sampling_strategy, cfg_str),
    )
    row = conn.execute(
        """
        SELECT id FROM preprocessing_configs
        WHERE model_id = ? AND detector = ? AND sampling_strategy = ? AND sampling_config = ?
        """,
        (model_id, detector, sampling_strategy, cfg_str),
    ).fetchone()
    return int(row[0])
