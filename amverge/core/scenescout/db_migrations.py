"""schema inspection, backups, v1-v3 -> v4 migration, and compaction for scene scout."""

from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .cache import invalidate_embedding_cache
from .db_relink import record_media_root
from .db_schema import (
    MOTION_SCHEMA,
    PAGE_SIZE,
    _column_names,
    _file_time_iso,
    _open_strict_ro,
    _seed_or_touch_metadata,
    _table_names,
    ensure_queue_columns,
    get_or_create_config,
)
from .types import (
    EMBEDDING_MODEL_VERSION,
    SCHEMA_VERSION,
    DatabaseInfo,
    SchemaUpgradeRequiredError,
    UnsupportedSchemaError,
)


def is_legit_scene_scout_schema(conn: sqlite3.Connection, tables: set[str], uv: int) -> bool:
    """verify table and column signatures so unrelated sqlite databases are rejected."""
    v4_core = {
        "processed_videos",
        "scenes",
        "video_embeddings",
        "db_metadata",
        "preprocessing_configs",
    }
    if v4_core.issubset(tables):
        pv = _column_names(conn, "processed_videos")
        sc = _column_names(conn, "scenes")
        ve = _column_names(conn, "video_embeddings")
        if (
            "filepath" in pv
            and {"video_id", "scene_index", "start_time_ms", "end_time_ms"}.issubset(sc)
            and {"video_id", "embeddings"}.issubset(ve)
        ):
            return True

    if uv > SCHEMA_VERSION and "db_metadata" in tables and "processed_videos" in tables:
        if "filepath" in _column_names(conn, "processed_videos"):
            return True

    if "scene_embeddings" in tables:
        se = _column_names(conn, "scene_embeddings")
        if {"scene_index", "start_time_ms", "end_time_ms", "embedding"}.issubset(se) and (
            "video_id" in se or "filepath" in se
        ):
            return True

    if "processed_videos" in tables:
        pv = _column_names(conn, "processed_videos")
        if "filepath" in pv and bool(pv.intersection({"modified_at", "model_version", "scene_count"})):
            return True

    return False


def inspect_database_schema(path: str | Path) -> dict[str, Any]:
    """inspect schema version and metadata strictly read-only without modifying the file."""
    p = Path(path)
    if not p.is_file():
        return {
            "status": "missing",
            "schema_version": 0,
            "needs_self_heal": False,
            "meta": {},
            "roots": [],
            "video_count": 0,
            "scene_count": 0,
            "model_version": EMBEDDING_MODEL_VERSION,
        }

    meta: dict[str, str] = {}
    roots: list[str] = []
    videos = scenes = 0
    model_version = EMBEDDING_MODEL_VERSION
    uv = 0

    try:
        conn = _open_strict_ro(p)
    except sqlite3.DatabaseError:
        return {
            "status": "invalid",
            "schema_version": 0,
            "needs_self_heal": False,
            "meta": {},
            "roots": [],
            "video_count": 0,
            "scene_count": 0,
            "model_version": EMBEDDING_MODEL_VERSION,
        }

    try:
        tables = _table_names(conn)
        uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if not is_legit_scene_scout_schema(conn, tables, uv):
            return {
                "status": "invalid",
                "schema_version": 0,
                "needs_self_heal": False,
                "meta": {},
                "roots": [],
                "video_count": 0,
                "scene_count": 0,
                "model_version": EMBEDDING_MODEL_VERSION,
            }

        if "db_metadata" in tables:
            meta = dict(conn.execute("SELECT key, value FROM db_metadata").fetchall())
        if "media_roots" in tables:
            roots = [r[0] for r in conn.execute("SELECT root_path FROM media_roots ORDER BY root_path").fetchall()]

        if "processed_videos" in tables:
            pv_cols = _column_names(conn, "processed_videos")
            if "scene_count" in pv_cols:
                row = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(scene_count), 0) FROM processed_videos"
                ).fetchone()
                videos, scenes = int(row[0]), int(row[1])
            else:
                videos = int(conn.execute("SELECT COUNT(*) FROM processed_videos").fetchone()[0])
                if "scenes" in tables:
                    scenes = int(conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0])
                elif "scene_embeddings" in tables:
                    scenes = int(conn.execute("SELECT COUNT(*) FROM scene_embeddings").fetchone()[0])

            if "preprocessing_configs" in tables and "config_id" in pv_cols:
                mrow = conn.execute(
                    """
                    SELECT pc.model_id
                    FROM processed_videos pv
                    JOIN preprocessing_configs pc ON pc.id = pv.config_id
                    LIMIT 1
                    """
                ).fetchone()
                if mrow and mrow[0]:
                    model_version = str(mrow[0])
                else:
                    crow = conn.execute("SELECT model_id FROM preprocessing_configs LIMIT 1").fetchone()
                    if crow and crow[0]:
                        model_version = str(crow[0])
            elif "model_version" in pv_cols:
                mrow = conn.execute("SELECT model_version FROM processed_videos LIMIT 1").fetchone()
                if mrow and mrow[0]:
                    model_version = str(mrow[0])

        if uv > SCHEMA_VERSION:
            return {
                "status": "unsupported_newer",
                "schema_version": uv,
                "needs_self_heal": False,
                "meta": meta,
                "roots": roots,
                "video_count": videos,
                "scene_count": scenes,
                "model_version": model_version,
            }

        has_v4_core = {
            "processed_videos",
            "scenes",
            "video_embeddings",
            "db_metadata",
            "preprocessing_configs",
        }.issubset(tables)
        if has_v4_core:
            ve_cols = _column_names(conn, "video_embeddings")
            pv_cols = _column_names(conn, "processed_videos")
            has_null_status = (
                conn.execute(
                    "SELECT 1 FROM processed_videos WHERE status IS NULL OR TRIM(status) = '' LIMIT 1"
                ).fetchone()
                is not None
                if "status" in pv_cols
                else False
            )
            needs_norm_check = meta.get("embeddings_normalized") != "1"
            needs_structural_heal = (
                uv != SCHEMA_VERSION
                or "scene_embeddings" in tables
                or "image_embeddings" in tables
                or "scene_thumbnails" not in tables
                or "media_roots" not in tables
                or "vector_count" not in ve_cols
                or "scene_map" not in ve_cols
                or "status" not in pv_cols
            )
            needs_heal = needs_structural_heal or has_null_status or needs_norm_check
            return {
                "status": "ready",
                "schema_version": SCHEMA_VERSION,
                "needs_self_heal": needs_heal,
                "needs_structural_heal": needs_structural_heal,
                "meta": meta,
                "roots": roots,
                "video_count": videos,
                "scene_count": scenes,
                "model_version": model_version,
            }

        inferred_ver = uv
        if inferred_ver <= 0:
            if "scene_embeddings" in tables and "video_id" in _column_names(conn, "scene_embeddings"):
                inferred_ver = 3
            elif "index_queue" in tables:
                inferred_ver = 2
            else:
                inferred_ver = 1

        return {
            "status": "needs_upgrade",
            "schema_version": inferred_ver,
            "needs_self_heal": False,
            "meta": meta,
            "roots": roots,
            "video_count": videos,
            "scene_count": scenes,
            "model_version": model_version,
        }
    except sqlite3.DatabaseError:
        return {
            "status": "invalid",
            "schema_version": uv,
            "needs_self_heal": False,
            "meta": meta,
            "roots": roots,
            "video_count": videos,
            "scene_count": scenes,
            "model_version": model_version,
        }
    finally:
        conn.close()


def ensure_v4_ready(path: str | Path) -> bool:
    """verify path is a ready v4 db, self-healing if polluted by an old v3 app."""
    p = Path(path).resolve()
    info = inspect_database_schema(p)
    status = info["status"]
    if status == "missing":
        raise FileNotFoundError(f"Database file not found: {p}")
    if status == "invalid":
        raise ValueError(f"'{p.name}' is not a valid Scene Scout database (missing core tables).")
    if status == "unsupported_newer":
        meta = info["meta"]
        raise UnsupportedSchemaError(
            p,
            int(info["schema_version"]),
            updated_by_app=meta.get("updated_by_app") or meta.get("created_by_app"),
            updated_by_version=meta.get("updated_by_version") or meta.get("created_by_version"),
        )
    if status == "needs_upgrade":
        raise SchemaUpgradeRequiredError(p, int(info["schema_version"]))
    if info["needs_self_heal"]:
        try:
            return migrate_database(p)
        except sqlite3.OperationalError as exc:
            if "readonly" in str(exc).lower() and not info.get("needs_structural_heal", False):
                from ..infra.ipc import log as ipc_log

                ipc_log(f"[diag] scene scout {p.name} | database is read-only; deferring self-heal cleanup to memory")
                return True
            raise
    return True


def create_schema_backup(path: str | Path, schema_version: int = 3) -> Path:
    """create a consistent sqlite backup at <filename>.v<version>.bak."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Database file not found: {p}")

    db_size = p.stat().st_size
    try:
        free_bytes = shutil.disk_usage(p.parent).free
        if free_bytes < db_size + 4 * 1024 * 1024:
            raise OSError(f"Insufficient disk space in {p.parent} to back up {p.name}.")
    except FileNotFoundError:
        pass

    backup_path = p.with_name(f"{p.name}.v{schema_version}.bak")
    if backup_path.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = p.with_name(f"{p.name}.v{schema_version}.{ts}.bak")

    src = sqlite3.connect(str(p), timeout=30.0)
    dst = sqlite3.connect(str(backup_path), timeout=30.0)
    try:
        src.backup(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()
    return backup_path


def create_v3_backup(path: str | Path) -> Path:
    """wrapper for creating a .v3.bak sqlite backup."""
    return create_schema_backup(path, schema_version=3)


def upgrade_database(path: str | Path, *, backup: bool = True) -> tuple[DatabaseInfo, Optional[Path]]:
    """explicitly upgrade a pre-v4 database to schema v4."""
    from .db import database_info

    p = Path(path).resolve()
    info = inspect_database_schema(p)
    status = info["status"]
    if status == "missing":
        raise FileNotFoundError(f"Database file not found: {p}")
    if status == "invalid":
        raise ValueError(f"'{p.name}' is not a valid Scene Scout database (missing core tables).")
    if status == "unsupported_newer":
        meta = info["meta"]
        raise UnsupportedSchemaError(
            p,
            int(info["schema_version"]),
            updated_by_app=meta.get("updated_by_app") or meta.get("created_by_app"),
            updated_by_version=meta.get("updated_by_version") or meta.get("created_by_version"),
        )

    backup_path: Optional[Path] = None
    if status == "needs_upgrade":
        if backup:
            backup_path = create_schema_backup(p, int(info.get("schema_version") or 3))
        migrate_database(p)
    elif info["needs_self_heal"]:
        migrate_database(p)

    return database_info(p), backup_path


def _rebuild_scene_motion_fk(conn: sqlite3.Connection) -> None:
    """ensure scene_motion references scenes(id) instead of dropped scene_embeddings(id)."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='scene_motion'"
    ).fetchone()
    if row is None:
        conn.execute(MOTION_SCHEMA.strip())
        return
    sql_def = (row[0] or "").lower()
    if "scene_embeddings" not in sql_def:
        return
    conn.execute(
        """
        CREATE TABLE scene_motion_new (
            scene_id INTEGER PRIMARY KEY,
            motion_version INTEGER NOT NULL,
            start_raw TEXT,
            end_raw TEXT,
            FOREIGN KEY (scene_id) REFERENCES scenes(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO scene_motion_new (scene_id, motion_version, start_raw, end_raw)
        SELECT m.scene_id, m.motion_version, m.start_raw, m.end_raw
        FROM scene_motion m
        WHERE m.scene_id IN (SELECT id FROM scenes)
        """
    )
    conn.execute("DROP TABLE scene_motion")
    conn.execute("ALTER TABLE scene_motion_new RENAME TO scene_motion")


def _compact_database_v4(path: Path) -> None:
    """apply 16kb page_size, incremental auto_vacuum, and reclaim dropped table space."""
    try:
        db_size = path.stat().st_size
        free_bytes = shutil.disk_usage(path.parent).free
        if free_bytes < int(db_size * 1.15) + 4 * 1024 * 1024:
            return
    except OSError:
        return

    conn = sqlite3.connect(str(path), timeout=10.0, isolation_level=None)
    switched_to_delete = False
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        try:
            conn.execute("PRAGMA journal_mode = DELETE")
            switched_to_delete = True
            conn.execute(f"PRAGMA page_size = {PAGE_SIZE}")
        except sqlite3.OperationalError:
            # another process holds wal; keep wal and still vacuum dead pages
            pass
        conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        conn.execute("VACUUM")
        if switched_to_delete:
            conn.execute("PRAGMA journal_mode = WAL")
        else:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.OperationalError:
        if switched_to_delete:
            try:
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.OperationalError:
                pass
    finally:
        conn.close()


def _normalize_pre_v3_tables(conn: sqlite3.Connection, tables: set[str]) -> set[str]:
    """normalize pre-v3 scene_embeddings (keyed by filepath) to v3 video_id schema."""
    if "scene_embeddings" not in tables:
        return tables

    se_cols = _column_names(conn, "scene_embeddings")
    if "thumbnail" not in se_cols:
        try:
            conn.execute("ALTER TABLE scene_embeddings ADD COLUMN thumbnail BLOB")
        except sqlite3.OperationalError:
            pass
        se_cols = _column_names(conn, "scene_embeddings")

    if "video_id" in se_cols:
        return tables

    pv_cols = _column_names(conn, "processed_videos") if "processed_videos" in tables else set()
    has_mv = "model_version" in pv_cols
    conn.execute(
        f"""
        CREATE TABLE processed_videos_v3 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filepath TEXT UNIQUE NOT NULL,
            modified_at REAL NOT NULL,
            model_version TEXT DEFAULT '{EMBEDDING_MODEL_VERSION}',
            status TEXT DEFAULT 'completed'
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE scene_embeddings_v3 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            scene_index INTEGER NOT NULL,
            start_time_ms INTEGER NOT NULL,
            end_time_ms INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            thumbnail BLOB
        )
        """
    )
    if "processed_videos" in tables:
        if has_mv:
            conn.execute(
                """
                INSERT OR IGNORE INTO processed_videos_v3 (filepath, modified_at, model_version)
                SELECT filepath, modified_at, model_version FROM processed_videos
                """
            )
        else:
            conn.execute(
                """
                INSERT OR IGNORE INTO processed_videos_v3 (filepath, modified_at)
                SELECT filepath, modified_at FROM processed_videos
                """
            )
    conn.execute(
        """
        INSERT INTO scene_embeddings_v3
            (video_id, scene_index, start_time_ms, end_time_ms, embedding, thumbnail)
        SELECT pv.id, se.scene_index, se.start_time_ms, se.end_time_ms, se.embedding, se.thumbnail
        FROM scene_embeddings se
        JOIN processed_videos_v3 pv ON se.filepath = pv.filepath
        """
    )
    conn.execute("DROP TABLE scene_embeddings")
    if "processed_videos" in tables:
        conn.execute("DROP TABLE processed_videos")
    conn.execute("ALTER TABLE processed_videos_v3 RENAME TO processed_videos")
    conn.execute("ALTER TABLE scene_embeddings_v3 RENAME TO scene_embeddings")
    return _table_names(conn)


def _create_v4_tables(conn: sqlite3.Connection, tables: set[str]) -> None:
    """create missing v4 tables and columns inside an active transaction."""
    for ddl in (
        """
        CREATE TABLE IF NOT EXISTS db_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS media_roots (
            root_path TEXT PRIMARY KEY,
            added_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS preprocessing_configs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT NOT NULL,
            detector TEXT NOT NULL DEFAULT 'unknown',
            sampling_strategy TEXT NOT NULL DEFAULT 'unknown',
            sampling_config TEXT NOT NULL DEFAULT '{}',
            UNIQUE(model_id, detector, sampling_strategy, sampling_config)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS video_embeddings (
            video_id INTEGER PRIMARY KEY,
            scene_count INTEGER NOT NULL,
            vector_count INTEGER NOT NULL,
            dim INTEGER NOT NULL,
            dtype TEXT NOT NULL DEFAULT 'float16',
            embeddings BLOB NOT NULL,
            scene_map BLOB,
            FOREIGN KEY (video_id) REFERENCES processed_videos(id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS scenes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            scene_index INTEGER NOT NULL,
            start_time_ms INTEGER NOT NULL,
            end_time_ms INTEGER NOT NULL,
            FOREIGN KEY (video_id) REFERENCES processed_videos(id) ON DELETE CASCADE
        )
        """,
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_scene_video_scene ON scenes(video_id, scene_index)",
        """
        CREATE TABLE IF NOT EXISTS scene_thumbnails (
            scene_id INTEGER PRIMARY KEY,
            thumbnail BLOB NOT NULL,
            FOREIGN KEY (scene_id) REFERENCES scenes(id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS index_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT UNIQUE NOT NULL,
            is_directory BOOLEAN NOT NULL DEFAULT 0,
            recursive BOOLEAN NOT NULL DEFAULT 1,
            added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
    ):
        conn.execute(ddl)

    ve_cols = _column_names(conn, "video_embeddings")
    if "vector_count" not in ve_cols:
        conn.execute("ALTER TABLE video_embeddings ADD COLUMN vector_count INTEGER")
        conn.execute("UPDATE video_embeddings SET vector_count = scene_count WHERE vector_count IS NULL")
    if "scene_map" not in ve_cols:
        conn.execute("ALTER TABLE video_embeddings ADD COLUMN scene_map BLOB")

    if "processed_videos" not in tables:
        conn.execute(
            """
            CREATE TABLE processed_videos (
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
            )
            """
        )
        return

    pv_cols = _column_names(conn, "processed_videos")
    additive_cols = [
        ("status", "TEXT NOT NULL DEFAULT 'completed'"),
        ("scene_count", "INTEGER NOT NULL DEFAULT 0"),
        ("config_id", "INTEGER REFERENCES preprocessing_configs(id)"),
        ("file_size", "INTEGER"),
        ("content_fingerprint", "TEXT"),
        ("duration_ms", "INTEGER"),
        ("fps", "REAL"),
        ("width", "INTEGER"),
        ("height", "INTEGER"),
    ]
    for col_name, col_def in additive_cols:
        if col_name not in pv_cols:
            conn.execute(f"ALTER TABLE processed_videos ADD COLUMN {col_name} {col_def}")

    conn.execute("UPDATE processed_videos SET status = 'completed' WHERE status IS NULL OR TRIM(status) = ''")

    pv_cols = _column_names(conn, "processed_videos")
    if "model_version" in pv_cols:
        distinct_models = conn.execute(
            "SELECT DISTINCT COALESCE(NULLIF(TRIM(model_version), ''), ?) FROM processed_videos",
            (EMBEDDING_MODEL_VERSION,),
        ).fetchall()
        for (m_id,) in distinct_models:
            cfg_id = get_or_create_config(conn, m_id, "unknown", "unknown", "{}")
            conn.execute(
                """
                UPDATE processed_videos
                SET config_id = ?
                WHERE COALESCE(NULLIF(TRIM(model_version), ''), ?) = ?
                """,
                (cfg_id, EMBEDDING_MODEL_VERSION, m_id),
            )
        conn.execute("ALTER TABLE processed_videos DROP COLUMN model_version")


def _migrate_scene_embeddings_to_v4(conn: sqlite3.Connection) -> None:
    """move legacy scene_embeddings rows into scenes, video_embeddings, and scene_thumbnails."""
    se_cols = _column_names(conn, "scene_embeddings")
    thumb_expr = "thumbnail" if "thumbnail" in se_cols else "NULL"
    video_ids = [r[0] for r in conn.execute("SELECT id FROM processed_videos").fetchall()]
    for vid in video_ids:
        # preserve intact v4 scenes if an old v3 app created an empty scene_embeddings table
        if conn.execute("SELECT 1 FROM scenes WHERE video_id = ? LIMIT 1", (vid,)).fetchone() is not None:
            continue
        rows = conn.execute(
            f"""
            SELECT id, scene_index, start_time_ms, end_time_ms, embedding, {thumb_expr}
            FROM scene_embeddings
            WHERE video_id = ?
            ORDER BY scene_index ASC, id ASC
            """,
            (vid,),
        ).fetchall()
        seen_indices: set[int] = set()
        deduped = []
        for row in rows:
            if row[1] in seen_indices:
                continue
            seen_indices.add(row[1])
            deduped.append(row)

        dim = 0
        for row in deduped:
            blob = row[4]
            if blob and len(blob) >= 4 and len(blob) % 4 == 0:
                dim = len(blob) // 4
                break

        scene_inserts: list[tuple[int, int, int, int, int]] = []
        thumb_inserts: list[tuple[int, bytes]] = []
        emb_blobs: list[bytes] = []
        want_len = dim * 4

        for r_id, _old_idx, start_ms, end_ms, blob, thumb in deduped:
            if want_len <= 0 or blob is None or len(blob) != want_len:
                continue
            new_idx = len(scene_inserts)
            scene_inserts.append((r_id, vid, new_idx, int(start_ms), int(end_ms)))
            emb_blobs.append(bytes(blob))
            if thumb:
                thumb_inserts.append((r_id, bytes(thumb)))

        if scene_inserts:
            import numpy as np

            from .pooling import quantize_embeddings_fp16

            conn.executemany(
                "INSERT OR REPLACE INTO scenes (id, video_id, scene_index, start_time_ms, end_time_ms) VALUES (?, ?, ?, ?, ?)",
                scene_inserts,
            )
            f32_mat = np.frombuffer(b"".join(emb_blobs), dtype=np.float32).reshape(len(scene_inserts), dim)
            fp16_mat = quantize_embeddings_fp16(f32_mat)
            conn.execute(
                """
                INSERT OR REPLACE INTO video_embeddings
                    (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map)
                VALUES (?, ?, ?, ?, 'float16', ?, NULL)
                """,
                (vid, len(scene_inserts), len(scene_inserts), dim, fp16_mat.tobytes()),
            )
        if thumb_inserts:
            conn.executemany(
                "INSERT OR REPLACE INTO scene_thumbnails (scene_id, thumbnail) VALUES (?, ?)",
                thumb_inserts,
            )
        conn.execute(
            "UPDATE processed_videos SET scene_count = ? WHERE id = ?",
            (len(scene_inserts), vid),
        )

    conn.execute("DROP TABLE scene_embeddings")


def _normalize_video_embeddings_in_place(conn: sqlite3.Connection) -> int:
    """l2-normalize any non-unit or non-finite rows in video_embeddings on disk."""
    from .pooling import normalize_blob_if_needed

    rows = conn.execute(
        """
        SELECT video_id, COALESCE(vector_count, scene_count), dim, dtype, embeddings
        FROM video_embeddings
        """
    ).fetchall()
    updated = 0
    for video_id, vec_count, dim, dtype, blob in rows:
        if blob is None or not vec_count or not dim:
            continue
        dtype_str = str(dtype or "float16")
        expected_len = int(vec_count) * int(dim) * (2 if dtype_str == "float16" else 4)
        if len(blob) != expected_len:
            continue
        norm_blob = normalize_blob_if_needed(blob, int(vec_count), int(dim), dtype_str)
        if norm_blob is not blob:
            conn.execute(
                "UPDATE video_embeddings SET embeddings = ? WHERE video_id = ?",
                (bytes(norm_blob), int(video_id)),
            )
            updated += 1
    return updated


def migrate_database(path: str | Path) -> bool:
    from ..infra.ipc import log as ipc_log

    p = Path(path)
    if not p.is_file():
        return False

    ipc_log(f"scene scout {p.name} | checking database schema...")
    needs_compaction = False
    fallback_created = _file_time_iso(p)

    conn = sqlite3.connect(str(p), timeout=30.0, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if current_version > SCHEMA_VERSION:
            meta_now = (
                dict(conn.execute("SELECT key, value FROM db_metadata").fetchall())
                if "db_metadata" in _table_names(conn)
                else {}
            )
            raise UnsupportedSchemaError(
                p,
                current_version,
                updated_by_app=meta_now.get("updated_by_app") or meta_now.get("created_by_app"),
                updated_by_version=meta_now.get("updated_by_version") or meta_now.get("created_by_version"),
            )

        tables = _table_names(conn)
        if not is_legit_scene_scout_schema(conn, tables, current_version):
            raise ValueError(f"'{p.name}' is not a valid Scene Scout database (missing core tables).")

        ve_cols = _column_names(conn, "video_embeddings") if "video_embeddings" in tables else set()
        already_v4 = (
            current_version == SCHEMA_VERSION
            and {
                "processed_videos",
                "scenes",
                "video_embeddings",
                "scene_thumbnails",
                "db_metadata",
                "preprocessing_configs",
                "media_roots",
            }.issubset(tables)
            and {"vector_count", "scene_map"}.issubset(ve_cols)
            and "scene_embeddings" not in tables
            and "image_embeddings" not in tables
        )
        if already_v4:
            status_fixed = False
            norm_updated = 0
            conn.execute("BEGIN IMMEDIATE")
            try:
                if "status" in _column_names(conn, "processed_videos"):
                    cur = conn.execute(
                        "UPDATE processed_videos SET status = 'completed' WHERE status IS NULL OR TRIM(status) = ''"
                    )
                    status_fixed = cur.rowcount > 0
                meta_now = dict(conn.execute("SELECT key, value FROM db_metadata").fetchall())
                if meta_now.get("embeddings_normalized") != "1":
                    norm_updated = _normalize_video_embeddings_in_place(conn)
                    conn.execute(
                        "INSERT OR REPLACE INTO db_metadata (key, value) VALUES ('embeddings_normalized', '1')"
                    )
                ensure_queue_columns(conn)
                _rebuild_scene_motion_fk(conn)
                _seed_or_touch_metadata(conn, is_fresh=False, fallback_created_at=fallback_created)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            if status_fixed or norm_updated > 0:
                invalidate_embedding_cache(p)
            return True

        ipc_log(f"scene scout {p.name} | migrating schema v{current_version} -> v{SCHEMA_VERSION}...")
        needs_compaction = True

        # foreign_keys pragma must be toggled outside an active transaction
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        try:
            tables = _normalize_pre_v3_tables(conn, tables)
            _create_v4_tables(conn, tables)
            if "scene_embeddings" in tables:
                _migrate_scene_embeddings_to_v4(conn)

            conn.execute("DROP TABLE IF EXISTS image_embeddings")
            _rebuild_scene_motion_fk(conn)
            _normalize_video_embeddings_in_place(conn)

            # backfill media_roots from queued dirs and indexed video paths
            for (q_path,) in conn.execute("SELECT path FROM index_queue WHERE is_directory = 1").fetchall():
                record_media_root(conn, q_path, explicit_root=q_path)
            for (v_fp,) in conn.execute("SELECT filepath FROM processed_videos").fetchall():
                record_media_root(conn, v_fp)

            ensure_queue_columns(conn)
            _seed_or_touch_metadata(conn, is_fresh=False, fallback_created_at=fallback_created)
            conn.execute("INSERT OR REPLACE INTO db_metadata (key, value) VALUES ('embeddings_normalized', '1')")
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
            ipc_log(f"scene scout {p.name} | v4 schema migration completed successfully")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.OperationalError:
                pass
            raise
        finally:
            try:
                conn.execute("PRAGMA foreign_keys = ON")
            except sqlite3.OperationalError:
                pass
    finally:
        conn.close()

    if needs_compaction:
        _compact_database_v4(p)
    invalidate_embedding_cache(p)
    return True


def run_incremental_vacuum(path: str | Path) -> None:
    """reclaim freed pages under incremental auto_vacuum if enabled."""
    raw_conn = sqlite3.connect(str(path), timeout=10.0, isolation_level=None)
    try:
        if raw_conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2:
            raw_conn.execute("PRAGMA incremental_vacuum")
    except sqlite3.OperationalError:
        pass
    finally:
        raw_conn.close()
