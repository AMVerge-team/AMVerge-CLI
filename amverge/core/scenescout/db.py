"""sqlite storage for scene scout (schema v4).

only stdlib imports at module scope (numpy imported lazily for array packing)
so listing databases and reporting status work without torch installed.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Optional

from .cache import invalidate_embedding_cache
from .db_migrations import (
    _compact_database_v4,
    _rebuild_scene_motion_fk,
    create_schema_backup,
    create_v3_backup,
    ensure_v4_ready,
    inspect_database_schema,
    is_legit_scene_scout_schema,
    migrate_database,
    run_incremental_vacuum,
    upgrade_database,
)
from .db_relink import (
    _common_dir_prefix,
    _derive_relative_candidates,
    _is_usable_media_root,
    _norm_slash_path,
    _path_is_under_root,
    record_media_root,
    relink_database_paths,
)
from .db_schema import (
    MMAP_SIZE,
    MOTION_SCHEMA,
    PAGE_SIZE,
    SCHEMA,
    _column_names,
    _file_time_iso,
    _open_strict_ro,
    _seed_or_touch_metadata,
    _table_names,
    _touch_updated_metadata,
    _utc_now_iso,
    connect,
    connect_ro,
    get_or_create_config,
    has_motion_table,
    resolve_caller_identity,
)
from .paths import db_path, has_supported_db_suffix, list_db_paths, resolve_db_path
from .types import (
    EMBEDDING_MODEL_VERSION,
    SCHEMA_VERSION,
    DatabaseInfo,
    IndexedVideo,
    SchemaUpgradeRequiredError,
    UnsupportedSchemaError,
)


def create_database(name: str, root: str | Path | None = None) -> Path:
    path = db_path(name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0:
        ensure_v4_ready(path)
        return path

    conn = sqlite3.connect(str(path), timeout=10.0, isolation_level=None)
    try:
        conn.execute(f"PRAGMA page_size = {PAGE_SIZE}")
        conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        conn.executescript(MOTION_SCHEMA)
        conn.execute("BEGIN")
        _seed_or_touch_metadata(conn, is_fresh=True)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.execute("COMMIT")
    finally:
        conn.close()

    invalidate_embedding_cache(path)
    return path


def is_valid_database(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with connect_ro(p) as conn:
            tables = _table_names(conn)
            uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
            return is_legit_scene_scout_schema(conn, tables, uv)
    except Exception:
        return False


def open_database(path: str | Path) -> DatabaseInfo:
    from ..infra.ipc import log as ipc_log

    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Database file not found: {p}")
    ipc_log(f"scene scout {p.name} | opening database...")
    ensure_v4_ready(p)
    info = database_info(p)
    ipc_log(f"scene scout {p.name} | database ready ({info.video_count} videos, {info.scene_count} scenes)")
    return info


def database_info(path: str | Path) -> DatabaseInfo:
    p = Path(path)
    if not p.is_file():
        return DatabaseInfo(
            name=p.stem,
            path=str(p),
            video_count=0,
            scene_count=0,
            size_bytes=0,
            model_version=EMBEDDING_MODEL_VERSION,
            schema_version=SCHEMA_VERSION,
            schema_status="ready",
        )

    inspected = inspect_database_schema(p)
    meta = inspected["meta"]
    sv = int(inspected["schema_version"]) if inspected["schema_version"] else SCHEMA_VERSION
    if inspected["status"] == "ready" and meta.get("schema_version", "").isdigit():
        sv = int(meta["schema_version"])

    schema_status = (
        inspected["status"]
        if inspected["status"] in ("ready", "needs_upgrade", "unsupported_newer")
        else "ready"
    )

    return DatabaseInfo(
        name=p.stem,
        path=str(p),
        video_count=int(inspected["video_count"]),
        scene_count=int(inspected["scene_count"]),
        size_bytes=p.stat().st_size if p.is_file() else 0,
        model_version=str(inspected["model_version"]),
        created_at=meta.get("created_at"),
        database_id=meta.get("database_id"),
        schema_version=sv,
        schema_status=schema_status,
        created_by_app=meta.get("created_by_app"),
        created_by_version=meta.get("created_by_version"),
        updated_by_app=meta.get("updated_by_app"),
        updated_by_version=meta.get("updated_by_version"),
        updated_at=meta.get("updated_at"),
        media_roots=list(inspected["roots"]),
    )


def list_databases(root: str | Path | None = None) -> list[DatabaseInfo]:
    return [database_info(p) for p in list_db_paths(root)]


_SQLITE_HEADER = b"SQLite format 3\x00"


def _verify_database_file(path: Path) -> None:
    if not has_supported_db_suffix(path):
        raise ValueError(f"Refusing to delete non-database file: {path}")
    if path.stat().st_size > 0:
        with path.open("rb") as fh:
            header = fh.read(len(_SQLITE_HEADER))
        if header != _SQLITE_HEADER:
            raise ValueError(f"Refusing to delete file without SQLite header: {path}")


def delete_database(name: str | Path, root: str | Path | None = None) -> bool:
    """remove a database and any sqlite wal/shm sidecars beside it."""
    path = db_path(name, root)
    if not path.is_file():
        invalidate_embedding_cache(path)
        return False
    _verify_database_file(path)
    invalidate_embedding_cache(path)
    path.unlink()
    for sidecar in (path.with_suffix(path.suffix + "-wal"), path.with_suffix(path.suffix + "-shm")):
        if sidecar.is_file():
            sidecar.unlink()
    return True


def _parse_sampling_config(raw: Optional[str]) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def list_videos(path: str | Path) -> list[IndexedVideo]:
    with connect_ro(path) as conn:
        uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
        tables = _table_names(conn)
        if uv > SCHEMA_VERSION:
            meta = dict(conn.execute("SELECT key, value FROM db_metadata").fetchall()) if "db_metadata" in tables else {}
            raise UnsupportedSchemaError(
                path,
                uv,
                updated_by_app=meta.get("updated_by_app") or meta.get("created_by_app"),
                updated_by_version=meta.get("updated_by_version") or meta.get("created_by_version"),
            )
        if "processed_videos" not in tables:
            return []
        ranges_by_vid: dict[int, list[tuple[int, int]]] = {}
        if "scenes" in tables:
            for vid, s_ms, e_ms in conn.execute(
                "SELECT video_id, start_time_ms, end_time_ms FROM scenes ORDER BY video_id, scene_index"
            ).fetchall():
                ranges_by_vid.setdefault(int(vid), []).append((int(s_ms), int(e_ms)))
        pv_cols = _column_names(conn, "processed_videos")
        if "scene_count" in pv_cols and "preprocessing_configs" in tables:
            rows = conn.execute(
                """
                SELECT v.id, v.filepath, COALESCE(NULLIF(TRIM(v.status), ''), 'completed'), v.modified_at, v.scene_count,
                       pc.model_id, pc.detector, pc.sampling_strategy, pc.sampling_config,
                       v.file_size, v.content_fingerprint, v.duration_ms, v.fps, v.width, v.height
                FROM processed_videos v
                LEFT JOIN preprocessing_configs pc ON pc.id = v.config_id
                ORDER BY v.id DESC
                """
            ).fetchall()
            return [
                IndexedVideo(
                    id=r[0],
                    filepath=r[1],
                    status=r[2],
                    modified_at=r[3],
                    scene_count=r[4],
                    model_id=r[5],
                    detector=r[6],
                    sampling_strategy=r[7],
                    sampling_config=_parse_sampling_config(r[8]),
                    file_size=r[9],
                    content_fingerprint=r[10],
                    duration_ms=r[11],
                    fps=r[12],
                    width=r[13],
                    height=r[14],
                    scene_ranges=ranges_by_vid.get(int(r[0]), []),
                )
                for r in rows
            ]

        # legacy un-migrated v3 fallback
        scene_tbl = "scenes" if "scenes" in tables else "scene_embeddings"
        rows = conn.execute(
            f"""
            SELECT v.id, v.filepath, COALESCE(NULLIF(TRIM(v.status), ''), 'completed'), v.modified_at, COUNT(s.id)
            FROM processed_videos v
            LEFT JOIN {scene_tbl} s ON s.video_id = v.id
            GROUP BY v.id
            ORDER BY v.id DESC
            """
        ).fetchall()
        return [
            IndexedVideo(id=r[0], filepath=r[1], status=r[2], modified_at=r[3], scene_count=r[4])
            for r in rows
        ]


def find_video(path: str | Path, filepath: str) -> Optional[IndexedVideo]:
    for video in list_videos(path):
        if video.filepath == str(filepath):
            return video
    return None


def _clear_video_children(conn: sqlite3.Connection, video_id: int) -> None:
    conn.execute(
        "DELETE FROM scene_thumbnails WHERE scene_id IN (SELECT id FROM scenes WHERE video_id = ?)",
        (video_id,),
    )
    if has_motion_table(conn):
        conn.execute(
            "DELETE FROM scene_motion WHERE scene_id IN (SELECT id FROM scenes WHERE video_id = ?)",
            (video_id,),
        )
    conn.execute("DELETE FROM video_embeddings WHERE video_id = ?", (video_id,))
    conn.execute("DELETE FROM scenes WHERE video_id = ?", (video_id,))


def remove_video(
    path: str | Path,
    video_id: int | None = None,
    filepath: str | None = None,
) -> bool:
    p = Path(path)
    ensure_v4_ready(p)
    removed = False
    with connect(p) as conn:
        resolved_id = video_id
        resolved_path = filepath
        if resolved_id is None and resolved_path is not None:
            row = conn.execute(
                "SELECT id FROM processed_videos WHERE filepath = ?", (str(resolved_path),)
            ).fetchone()
            if not row:
                return False
            resolved_id = int(row[0])
        elif resolved_id is not None and resolved_path is None:
            row = conn.execute(
                "SELECT filepath FROM processed_videos WHERE id = ?", (resolved_id,)
            ).fetchone()
            if row:
                resolved_path = str(row[0])

        if resolved_id is None:
            return False

        _clear_video_children(conn, resolved_id)
        if resolved_path is not None:
            conn.execute("DELETE FROM index_queue WHERE path = ?", (str(resolved_path),))
        cur = conn.execute("DELETE FROM processed_videos WHERE id = ?", (resolved_id,))
        removed = cur.rowcount > 0
        if removed:
            _touch_updated_metadata(conn)

    if removed:
        run_incremental_vacuum(p)
        invalidate_embedding_cache(p)
    return removed


def upsert_video(
    path: str | Path,
    filepath: str,
    modified_at: float,
    status: str = "indexing",
    *,
    model_id: str = EMBEDDING_MODEL_VERSION,
    detector: str = "unknown",
    sampling_strategy: str = "unknown",
    sampling_config: Optional[dict[str, Any]] = None,
    file_size: Optional[int] = None,
    content_fingerprint: Optional[str] = None,
    duration_ms: Optional[int] = None,
    fps: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    explicit_root: Optional[str] = None,
) -> int:
    """insert or reset a video row and clear any prior scenes/embeddings."""
    p = Path(path)
    ensure_v4_ready(p)
    with connect(p) as conn:
        config_id = get_or_create_config(
            conn,
            model_id=model_id,
            detector=detector,
            sampling_strategy=sampling_strategy,
            sampling_config=sampling_config,
        )
        conn.execute(
            """
            INSERT INTO processed_videos (
                filepath, modified_at, status, scene_count, config_id,
                file_size, content_fingerprint, duration_ms, fps, width, height
            )
            VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(filepath) DO UPDATE SET
                modified_at = excluded.modified_at,
                status = excluded.status,
                scene_count = 0,
                config_id = excluded.config_id,
                file_size = COALESCE(excluded.file_size, processed_videos.file_size),
                content_fingerprint = COALESCE(excluded.content_fingerprint, processed_videos.content_fingerprint),
                duration_ms = COALESCE(excluded.duration_ms, processed_videos.duration_ms),
                fps = COALESCE(excluded.fps, processed_videos.fps),
                width = COALESCE(excluded.width, processed_videos.width),
                height = COALESCE(excluded.height, processed_videos.height)
            """,
            (
                str(filepath),
                modified_at,
                status,
                config_id,
                file_size,
                content_fingerprint,
                duration_ms,
                fps,
                width,
                height,
            ),
        )
        video_id = int(
            conn.execute("SELECT id FROM processed_videos WHERE filepath = ?", (str(filepath),)).fetchone()[0]
        )
        _clear_video_children(conn, video_id)
        record_media_root(conn, str(filepath), explicit_root=explicit_root)
        _touch_updated_metadata(conn)

    invalidate_embedding_cache(p)
    return video_id


def insert_video_scenes(
    path: str | Path,
    video_id: int,
    scene_ranges: list[tuple[int, int]],
    vectors,
    thumbnails: Optional[list[Optional[bytes]]] = None,
    *,
    scene_map=None,
    dtype: str = "float16",
) -> None:
    """write scenes, video_embeddings, and scene_thumbnails in one transaction."""
    import numpy as np

    from .pooling import l2_normalize_rows, pack_scene_map, quantize_embeddings_fp16

    mat = np.ascontiguousarray(vectors, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(len(scene_ranges), -1) if scene_ranges else mat.reshape(0, 0)

    count = len(scene_ranges)
    vec_count = int(mat.shape[0]) if mat.ndim == 2 else 0
    if scene_map is None:
        if vec_count != count:
            raise ValueError(f"Scene count ({count}) does not match embedding matrix rows ({vec_count})")
        smap_blob = None
    else:
        smap_arr = np.asarray(scene_map, dtype=np.uint32).reshape(-1)
        if len(smap_arr) != vec_count:
            raise ValueError(f"scene_map length ({len(smap_arr)}) does not match embedding matrix rows ({vec_count})")
        if count > 0 and vec_count > 0 and (int(smap_arr.min()) < 0 or int(smap_arr.max()) >= count):
            raise ValueError("scene_map contains out-of-range scene indices")
        smap_blob = pack_scene_map(smap_arr, count)

    dim = int(mat.shape[1]) if vec_count > 0 else 0
    eff_dtype = "float32" if str(dtype).strip().lower() == "float32" else "float16"
    if vec_count > 0 and dim > 0:
        store_mat = (
            np.ascontiguousarray(l2_normalize_rows(mat), dtype=np.float32)
            if eff_dtype == "float32"
            else quantize_embeddings_fp16(mat)
        )
    else:
        store_mat = mat

    p = Path(path)
    with connect(p) as conn:
        if count > 0:
            conn.executemany(
                "INSERT INTO scenes (video_id, scene_index, start_time_ms, end_time_ms) VALUES (?, ?, ?, ?)",
                [(video_id, idx, int(s_ms), int(e_ms)) for idx, (s_ms, e_ms) in enumerate(scene_ranges)],
            )
            if dim > 0:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO video_embeddings
                        (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (video_id, count, vec_count, dim, eff_dtype, store_mat.tobytes(), smap_blob),
                )
            if thumbnails:
                id_by_idx = dict(
                    conn.execute(
                        "SELECT scene_index, id FROM scenes WHERE video_id = ?", (video_id,)
                    ).fetchall()
                )
                thumb_rows = [
                    (id_by_idx[idx], thumb)
                    for idx, thumb in enumerate(thumbnails)
                    if thumb is not None and idx in id_by_idx
                ]
                if thumb_rows:
                    conn.executemany(
                        "INSERT OR REPLACE INTO scene_thumbnails (scene_id, thumbnail) VALUES (?, ?)",
                        thumb_rows,
                    )
        conn.execute("UPDATE processed_videos SET scene_count = ? WHERE id = ?", (count, video_id))
        _touch_updated_metadata(conn)

    invalidate_embedding_cache(p)


def get_video_indexing_profile(
    path: str | Path,
    video_filepath: str,
) -> Optional[tuple[int, list[tuple[int, int]], Optional[str], Optional[int]]]:
    """return (video_id, existing_ranges, preset, max_patches) for an indexed video."""
    target_norm = os.path.normcase(os.path.normpath(video_filepath))
    with connect_ro(path) as conn:
        rows = conn.execute(
            """
            SELECT v.id, v.filepath, pc.sampling_config
            FROM processed_videos v
            LEFT JOIN preprocessing_configs pc ON pc.id = v.config_id
            """
        ).fetchall()
        matched = next(
            (r for r in rows if os.path.normcase(os.path.normpath(r[1])) == target_norm),
            None,
        )
        if matched is None:
            return None
        vid = int(matched[0])
        cfg = _parse_sampling_config(matched[2]) or {}
        if not cfg:
            fallback = conn.execute(
                "SELECT sampling_config FROM preprocessing_configs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            cfg = _parse_sampling_config(fallback[0]) or {} if fallback else {}
        existing = [
            (int(s), int(e))
            for s, e in conn.execute(
                "SELECT start_time_ms, end_time_ms FROM scenes WHERE video_id = ? ORDER BY scene_index",
                (vid,),
            ).fetchall()
        ]
    preset = cfg.get("preset") if isinstance(cfg.get("preset"), str) else None
    max_patches = int(cfg["max_patches"]) if isinstance(cfg.get("max_patches"), (int, float)) else None
    return vid, existing, preset, max_patches


def append_video_scenes(
    path: str | Path,
    video_id: int,
    scene_ranges: list[tuple[int, int]],
    vectors,
    thumbnails: Optional[list[Optional[bytes]]] = None,
    *,
    scene_map=None,
    dtype: str = "float16",
    mark_complete: bool = True,
) -> int:
    """append new scenes and embeddings onto an already-indexed video."""
    import numpy as np

    from .pooling import l2_normalize_rows, pack_scene_map, quantize_embeddings_fp16

    if not scene_ranges:
        return 0

    mat = np.ascontiguousarray(vectors, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(len(scene_ranges), -1)
    new_count = len(scene_ranges)
    new_vec_count = int(mat.shape[0]) if mat.ndim == 2 else 0
    new_dim = int(mat.shape[1]) if new_vec_count > 0 else 0
    new_map = (
        np.arange(new_count, dtype=np.uint32)
        if scene_map is None
        else np.asarray(scene_map, dtype=np.uint32).reshape(-1)
    )

    p = Path(path)
    with connect(p) as conn:
        max_row = conn.execute(
            "SELECT COALESCE(MAX(scene_index), -1) FROM scenes WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        base_idx = int(max_row[0]) + 1 if max_row else 0

        conn.executemany(
            "INSERT INTO scenes (video_id, scene_index, start_time_ms, end_time_ms) VALUES (?, ?, ?, ?)",
            [(video_id, base_idx + idx, int(s_ms), int(e_ms)) for idx, (s_ms, e_ms) in enumerate(scene_ranges)],
        )

        if new_vec_count > 0 and new_dim > 0:
            emb_row = conn.execute(
                "SELECT scene_count, COALESCE(vector_count, scene_count), dim, dtype, embeddings, scene_map FROM video_embeddings WHERE video_id = ?",
                (video_id,),
            ).fetchone()
            if emb_row and emb_row[4]:
                old_scenes, old_vecs, old_dim, old_dtype_str, old_blob, old_map_blob = emb_row
                old_np_dtype = np.float32 if str(old_dtype_str).lower() == "float32" else np.float16
                old_mat = np.frombuffer(old_blob, dtype=old_np_dtype).reshape(int(old_vecs), int(old_dim)).astype(np.float32)
                old_map = (
                    np.arange(int(old_scenes), dtype=np.uint32)
                    if old_map_blob is None
                    else np.frombuffer(old_map_blob, dtype=np.uint32)
                )
                merged_mat = np.vstack([old_mat, mat])
                merged_map = np.concatenate([old_map, new_map + np.uint32(base_idx)])
                eff_dtype = "float32" if str(old_dtype_str).strip().lower() == "float32" else "float16"
                total_scenes = base_idx + new_count
                total_vecs = int(merged_mat.shape[0])
                use_dim = int(merged_mat.shape[1])
            else:
                merged_mat = mat
                merged_map = new_map + np.uint32(base_idx)
                eff_dtype = "float32" if str(dtype).strip().lower() == "float32" else "float16"
                total_scenes = base_idx + new_count
                total_vecs = new_vec_count
                use_dim = new_dim

            store_mat = (
                np.ascontiguousarray(l2_normalize_rows(merged_mat), dtype=np.float32)
                if eff_dtype == "float32"
                else quantize_embeddings_fp16(merged_mat)
            )
            smap_blob = pack_scene_map(merged_map, total_scenes)
            conn.execute(
                """
                INSERT OR REPLACE INTO video_embeddings
                    (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (video_id, total_scenes, total_vecs, use_dim, eff_dtype, store_mat.tobytes(), smap_blob),
            )

        if thumbnails:
            id_by_idx = dict(
                conn.execute(
                    "SELECT scene_index, id FROM scenes WHERE video_id = ? AND scene_index >= ?",
                    (video_id, base_idx),
                ).fetchall()
            )
            thumb_rows = [
                (id_by_idx[base_idx + idx], thumb)
                for idx, thumb in enumerate(thumbnails)
                if thumb is not None and (base_idx + idx) in id_by_idx
            ]
            if thumb_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO scene_thumbnails (scene_id, thumbnail) VALUES (?, ?)",
                    thumb_rows,
                )

        if mark_complete:
            conn.execute(
                "UPDATE processed_videos SET scene_count = (SELECT COUNT(*) FROM scenes WHERE video_id = ?), status = 'completed' WHERE id = ?",
                (video_id, video_id),
            )
        else:
            conn.execute(
                "UPDATE processed_videos SET scene_count = (SELECT COUNT(*) FROM scenes WHERE video_id = ?) WHERE id = ?",
                (video_id, video_id),
            )
        _touch_updated_metadata(conn)

    invalidate_embedding_cache(p)
    return new_count


def insert_scenes(
    path: str | Path,
    video_id: int,
    scenes: list[tuple[int, int, int, bytes, bytes | None]],
) -> None:
    """bulk scene writer taking (scene_index, start_ms, end_ms, embedding, thumbnail)."""
    if not scenes:
        with connect(path) as conn:
            conn.execute("UPDATE processed_videos SET scene_count = 0 WHERE id = ?", (video_id,))
        invalidate_embedding_cache(path)
        return

    ordered = sorted(scenes, key=lambda r: r[0])
    first_blob = ordered[0][3]
    if len(first_blob) % 4 != 0:
        raise ValueError(f"Embedding byte length ({len(first_blob)}) must be a multiple of 4 (float32).")
    expected_len = len(first_blob)
    for row in ordered:
        if len(row[3]) != expected_len:
            raise ValueError(f"Inconsistent embedding byte length ({len(row[3])} != {expected_len}).")
    dim = expected_len // 4
    count = len(ordered)

    norm_blob = b""
    if dim > 0:
        import numpy as np

        from .pooling import l2_normalize_rows

        raw_mat = np.frombuffer(b"".join(bytes(r[3]) for r in ordered), dtype=np.float32).reshape(count, dim)
        norm_blob = np.ascontiguousarray(l2_normalize_rows(raw_mat), dtype=np.float32).tobytes()

    p = Path(path)
    with connect(p) as conn:
        conn.executemany(
            "INSERT INTO scenes (video_id, scene_index, start_time_ms, end_time_ms) VALUES (?, ?, ?, ?)",
            [(video_id, idx, int(r[1]), int(r[2])) for idx, r in enumerate(ordered)],
        )
        if dim > 0:
            conn.execute(
                """
                INSERT OR REPLACE INTO video_embeddings
                    (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map)
                VALUES (?, ?, ?, ?, 'float32', ?, NULL)
                """,
                (video_id, count, count, dim, norm_blob),
            )
        id_by_idx = dict(
            conn.execute("SELECT scene_index, id FROM scenes WHERE video_id = ?", (video_id,)).fetchall()
        )
        thumb_rows = [
            (id_by_idx[idx], bytes(r[4]))
            for idx, r in enumerate(ordered)
            if r[4] is not None and idx in id_by_idx
        ]
        if thumb_rows:
            conn.executemany(
                "INSERT OR REPLACE INTO scene_thumbnails (scene_id, thumbnail) VALUES (?, ?)",
                thumb_rows,
            )
        conn.execute("UPDATE processed_videos SET scene_count = ? WHERE id = ?", (count, video_id))
        _touch_updated_metadata(conn)

    invalidate_embedding_cache(p)


def mark_video_complete(
    path: str | Path,
    video_id: int,
    *,
    queue_item_id: Optional[int] = None,
    video_filepath: Optional[str] = None,
) -> None:
    with connect(path) as conn:
        conn.execute("UPDATE processed_videos SET status = 'completed' WHERE id = ?", (video_id,))
        if "index_queue" in _table_names(conn):
            if queue_item_id is not None:
                conn.execute("DELETE FROM index_queue WHERE id = ?", (int(queue_item_id),))
            elif video_filepath:
                conn.execute("DELETE FROM index_queue WHERE path = ?", (str(video_filepath),))
        _touch_updated_metadata(conn)
    invalidate_embedding_cache(path)


def insert_scene_motion(
    path: str | Path,
    video_id: int,
    motion: dict[int, tuple[Optional[dict], Optional[dict]]],
    version: int,
) -> int:
    """store {scene_index: (start_raw, end_raw)} for one video."""
    p = Path(path)
    ensure_v4_ready(p)
    with connect(p) as conn:
        conn.executescript(MOTION_SCHEMA)
        ids = dict(
            conn.execute("SELECT scene_index, id FROM scenes WHERE video_id = ?", (video_id,)).fetchall()
        )
        rows = [
            (ids[index], version, json.dumps(start) if start else None, json.dumps(end) if end else None)
            for index, (start, end) in motion.items()
            if index in ids
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO scene_motion (scene_id, motion_version, start_raw, end_raw) VALUES (?, ?, ?, ?)",
            rows,
        )
        _touch_updated_metadata(conn)
        return len(rows)


def videos_missing_motion(path: str | Path, version: int) -> list[tuple[int, str, list[tuple[int, int, int]]]]:
    """return completed videos with scenes lacking current motion data."""
    p = Path(path)
    ensure_v4_ready(p)
    with connect(p) as conn:
        conn.executescript(MOTION_SCHEMA)
        rows = conn.execute(
            """
            SELECT v.id, v.filepath, s.scene_index, s.start_time_ms, s.end_time_ms,
                   (m.scene_id IS NOT NULL AND m.motion_version = ?) AS current
            FROM processed_videos v
            JOIN scenes s ON s.video_id = v.id
            LEFT JOIN scene_motion m ON m.scene_id = s.id
            WHERE COALESCE(NULLIF(TRIM(v.status), ''), 'completed') = 'completed'
            ORDER BY v.id, s.start_time_ms
            """,
            (version,),
        ).fetchall()

    by_video: dict[int, tuple[str, list[tuple[int, int, int]], bool]] = {}
    for video_id, filepath, index, start, end, current in rows:
        entry = by_video.setdefault(video_id, (filepath, [], False))
        entry[1].append((index, start, end))
        if not current:
            by_video[video_id] = (entry[0], entry[1], True)
    return [(vid, fp, scs) for vid, (fp, scs, stale) in by_video.items() if stale]


__all__ = [
    "MMAP_SIZE",
    "MOTION_SCHEMA",
    "PAGE_SIZE",
    "SCHEMA",
    "connect",
    "connect_ro",
    "create_database",
    "create_schema_backup",
    "create_v3_backup",
    "database_info",
    "delete_database",
    "ensure_v4_ready",
    "find_video",
    "get_or_create_config",
    "has_motion_table",
    "insert_scene_motion",
    "insert_scenes",
    "insert_video_scenes",
    "inspect_database_schema",
    "is_valid_database",
    "list_databases",
    "list_videos",
    "mark_video_complete",
    "migrate_database",
    "open_database",
    "record_media_root",
    "relink_database_paths",
    "remove_video",
    "resolve_caller_identity",
    "resolve_db_path",
    "run_incremental_vacuum",
    "upgrade_database",
    "upsert_video",
    "videos_missing_motion",
]
