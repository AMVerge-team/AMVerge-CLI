"""Comprehensive tests for Scene Scout database schema v4, migrations, cache,
WebP thumbnails, content fingerprints, media roots, and smart relinking."""

from __future__ import annotations

import io
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout import embedding as scout_embedding
from amverge.core.scenescout import indexing
from amverge.core.scenescout import motion
from amverge.core.scenescout.cache import EMBEDDING_CACHE, EmbeddingCache
from amverge.core.scenescout.fingerprint import (
    FINGERPRINT_ALGO,
    compute_content_fingerprint,
    verify_content_fingerprint,
)
from amverge.core.scenescout.search import search
from amverge.core.scenescout.types import (
    SCHEMA_VERSION,
    SchemaUpgradeRequiredError,
    SearchOptions,
    UnsupportedSchemaError,
)


def _unit_vec(seed: int, dim: int = 8) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_fresh_v4_database_pragmas_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AMVERGE_CALLER_APP", "amverge")
    monkeypatch.setenv("AMVERGE_CALLER_VERSION", "2.0.5")

    db_file = scoutdb.create_database("Anime_Season", root=tmp_path)
    info = scoutdb.database_info(db_file)

    assert info.schema_version == SCHEMA_VERSION
    assert info.created_by_app == "amverge"
    assert info.created_by_version == "2.0.5"
    assert info.updated_by_app == "amverge"
    assert info.updated_by_version == "2.0.5"
    assert info.created_at is not None
    assert info.database_id is not None and len(info.database_id) == 36

    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        assert conn.execute("PRAGMA page_size").fetchone()[0] == 16384
        assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2  # INCREMENTAL
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "image_embeddings" not in tables
        assert {"db_metadata", "media_roots", "preprocessing_configs", "processed_videos", "video_embeddings", "scenes", "scene_thumbnails", "index_queue", "scene_motion"}.issubset(tables)
        pv_cols = {r[1] for r in conn.execute("PRAGMA table_info(processed_videos)").fetchall()}
        assert "model_version" not in pv_cols
        assert {"scene_count", "config_id", "file_size", "content_fingerprint", "duration_ms", "fps", "width", "height"}.issubset(pv_cols)


def test_default_cli_caller_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AMVERGE_CALLER_APP", raising=False)
    monkeypatch.delenv("AMVERGE_CALLER_VERSION", raising=False)

    db_file = scoutdb.create_database("cli_made", root=tmp_path)
    info = scoutdb.database_info(db_file)
    assert info.created_by_app == "amverge-cli"
    assert info.created_by_version is not None


def test_forward_compat_guard_rejects_newer_schema(tmp_path: Path):
    db_file = tmp_path / "future_v9.scoutdb"
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("CREATE TABLE processed_videos (id INTEGER PRIMARY KEY, filepath TEXT UNIQUE, modified_at REAL)")
        conn.execute("PRAGMA user_version = 9")
        conn.commit()

    with pytest.raises(ValueError, match="v9"):
        scoutdb.migrate_database(db_file)

    # Must NEVER downgrade PRAGMA user_version
    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 9


def test_unrelated_sqlite_with_generic_scenes_table_is_rejected(tmp_path: Path):
    db_file = tmp_path / "unrelated.db"
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("CREATE TABLE scenes (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO scenes (name) VALUES ('Act 1')")
        conn.commit()

    assert scoutdb.inspect_database_schema(db_file)["status"] == "invalid"
    assert scoutdb.is_valid_database(db_file) is False

    with pytest.raises(ValueError, match="not a valid Scene Scout database"):
        scoutdb.upgrade_database(db_file, backup=False)

    # File must remain untouched
    with sqlite3.connect(str(db_file)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert tables == {"scenes"}
        assert conn.execute("SELECT name FROM scenes").fetchone()[0] == "Act 1"


def test_v3_to_v4_migration_preserves_scenes_thumbnails_and_scene_motion_fk(tmp_path: Path):
    db_file = tmp_path / "legacy_v3.scoutdb"
    q = _unit_vec(10)
    v2 = _unit_vec(11)
    jpg_buf = io.BytesIO()
    Image.new("RGB", (320, 180), (120, 80, 200)).save(jpg_buf, format="JPEG", quality=80)
    jpg_bytes = jpg_buf.getvalue()

    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            CREATE TABLE image_embeddings (filepath TEXT PRIMARY KEY, modified_at REAL, embedding BLOB, model_version TEXT, file_type TEXT);
            CREATE TABLE processed_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                modified_at REAL NOT NULL,
                model_version TEXT DEFAULT 'google/siglip2-so400m-patch16-naflex',
                status TEXT DEFAULT 'completed'
            );
            CREATE TABLE scene_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                scene_index INTEGER NOT NULL,
                start_time_ms INTEGER NOT NULL,
                end_time_ms INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                thumbnail BLOB,
                FOREIGN KEY (video_id) REFERENCES processed_videos(id) ON DELETE CASCADE
            );
            CREATE TABLE scene_motion (
                scene_id INTEGER PRIMARY KEY,
                motion_version INTEGER NOT NULL,
                start_raw TEXT,
                end_raw TEXT,
                FOREIGN KEY (scene_id) REFERENCES scene_embeddings(id) ON DELETE CASCADE
            );
            PRAGMA user_version = 3;
            """
        )
        conn.execute(
            "INSERT INTO image_embeddings VALUES (?, ?, ?, ?, ?)",
            ("D:/Anime/Frieren/poster.jpg", 1.0, b"\x00" * 32, "google/siglip2-so400m-patch16-naflex", "image"),
        )
        conn.execute(
            "INSERT INTO processed_videos (id, filepath, modified_at, model_version, status) VALUES (1, ?, 100.0, ?, 'completed')",
            ("D:/Anime/Frieren/Season 1/Ep01.mkv", "google/siglip2-so400m-patch16-naflex"),
        )
        conn.execute(
            "INSERT INTO scene_embeddings (id, video_id, scene_index, start_time_ms, end_time_ms, embedding, thumbnail) VALUES (10, 1, 0, 0, 2000, ?, ?)",
            (q.tobytes(), jpg_bytes),
        )
        conn.execute(
            "INSERT INTO scene_embeddings (id, video_id, scene_index, start_time_ms, end_time_ms, embedding, thumbnail) VALUES (11, 1, 1, 2000, 4000, ?, NULL)",
            (v2.tobytes(),),
        )
        conn.execute(
            "INSERT INTO scene_motion (scene_id, motion_version, start_raw, end_raw) VALUES (10, ?, ?, NULL)",
            (
                motion.MOTION_VERSION,
                '{"v":2,"pairs":6,"cam":[0.0,0.0,0.0],"camConf":0.9,"subjPairs":6,"subjSupport":40,"subj":[0.5,0.0],"subjRel":[0.5,0.0],"subjConsistency":0.95}',
            ),
        )
        conn.commit()

    info_ro = scoutdb.database_info(db_file)
    assert info_ro.schema_status == "needs_upgrade"
    assert info_ro.schema_version == 3
    assert info_ro.video_count == 1
    assert info_ro.scene_count == 2

    # Must NOT silently mutate v3 on open_database or search
    with pytest.raises(SchemaUpgradeRequiredError):
        scoutdb.open_database(db_file)
    with pytest.raises(SchemaUpgradeRequiredError):
        search(q, SearchOptions(databases=[str(db_file)], include_thumbnails=False))
    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3

    info, bak_path = scoutdb.upgrade_database(db_file, backup=True)
    assert bak_path is not None and bak_path.exists()
    assert bak_path.name == "legacy_v3.scoutdb.v3.bak"
    assert info.schema_status == "ready"
    assert info.schema_version == 4
    assert info.created_by_app == "unknown"
    assert info.video_count == 1
    assert info.scene_count == 2
    assert "D:/Anime/Frieren/Season 1" in info.media_roots

    # Backup itself remains a valid v3 database
    with sqlite3.connect(str(bak_path)) as bconn:
        assert bconn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert bconn.execute("SELECT COUNT(*) FROM scene_embeddings").fetchone()[0] == 2

    # Upgraded v4 database stores float16 vectors + vector_count + scene_map
    with sqlite3.connect(str(db_file)) as uconn:
        ve_row = uconn.execute(
            "SELECT scene_count, vector_count, dim, dtype, length(embeddings), scene_map FROM video_embeddings WHERE video_id = 1"
        ).fetchone()
        assert ve_row == (2, 2, 8, "float16", 2 * 8 * 2, None)

    hits = search(q, SearchOptions(databases=[str(db_file)], include_thumbnails=True))
    assert len(hits) == 2
    assert hits[0].scene_index == 0
    assert hits[0].thumbnail_b64 is not None
    assert hits[0].motion["start"]["subject"] == "right"

    # Deleting the video with foreign_keys=ON must NOT fail with "no such table: main.scene_embeddings"
    assert scoutdb.remove_video(db_file, video_id=1) is True
    assert scoutdb.database_info(db_file).scene_count == 0


def test_content_fingerprint_small_and_large_files(tmp_path: Path):
    small = tmp_path / "small.mp4"
    small.write_bytes(b"hello-scene-scout" * 100)
    sz_s, fp_s = compute_content_fingerprint(small)
    assert sz_s == small.stat().st_size
    assert fp_s.startswith(f"{FINGERPRINT_ALGO}:")
    assert verify_content_fingerprint(small, sz_s, fp_s)

    # > 3 MiB file exercises head + middle + tail sampling
    large = tmp_path / "large.mkv"
    blob = bytearray(4 * 1_048_576 + 12345)
    blob[:16] = b"HEAD_SIGNATURE!!"
    mid = (len(blob) - 1_048_576) // 2
    blob[mid : mid + 16] = b"MID__SIGNATURE!!"
    blob[-16:] = b"TAIL_SIGNATURE!!"
    large.write_bytes(blob)

    sz_l, fp_l = compute_content_fingerprint(large)
    assert verify_content_fingerprint(large, sz_l, fp_l)

    # Tamper 1 byte in tail -> fingerprint must reject
    blob[-1] ^= 0xFF
    large.write_bytes(blob)
    assert not verify_content_fingerprint(large, sz_l, fp_l)


def test_media_root_consolidation_and_smart_relink(tmp_path: Path):
    old_drive = tmp_path / "old_drive" / "Anime" / "Bocchi"
    (old_drive / "Season 1").mkdir(parents=True)
    (old_drive / "Season 2").mkdir(parents=True)

    ep1 = old_drive / "Season 1" / "01.mkv"
    ep2 = old_drive / "Season 2" / "01.mkv"  # identical basename in different subfolder!
    ep3 = old_drive / "Season 2" / "special_raw.mkv"
    ep1.write_bytes(b"EPISODE_ONE_DATA_" * 500)
    ep2.write_bytes(b"EPISODE_TWO_DATA_" * 600)
    ep3.write_bytes(b"EPISODE_THREE_UNIQUE_PAYLOAD_" * 700)

    db_file = scoutdb.create_database("bocchi", root=tmp_path)
    for ep in (ep1, ep2, ep3):
        f_sz, f_fp = compute_content_fingerprint(ep)
        vid = scoutdb.upsert_video(
            db_file,
            str(ep),
            ep.stat().st_mtime,
            status="completed",
            detector="transnetv2",
            sampling_strategy="first_or_midpoint_v1",
            sampling_config={"frames_per_scene": 1, "pooling": "none", "max_patches": 256},
            file_size=f_sz,
            content_fingerprint=f_fp,
            duration_ms=1440_000,
            fps=23.976,
            width=1920,
            height=1080,
        )
        scoutdb.insert_video_scenes(db_file, vid, [(0, 2000)], _unit_vec(vid).reshape(1, -1))

    info = scoutdb.database_info(db_file)
    # Consolidated Season 1 + Season 2 into common parent .../Anime/Bocchi
    assert len(info.media_roots) == 1
    assert info.media_roots[0].endswith("/Anime/Bocchi")

    # Simulate moving folder to a new drive AND renaming ep3!
    new_drive = tmp_path / "new_drive" / "Library" / "Bocchi"
    (new_drive / "Season 1").mkdir(parents=True)
    (new_drive / "Season 2").mkdir(parents=True)
    new_ep1 = new_drive / "Season 1" / "01.mkv"
    new_ep2 = new_drive / "Season 2" / "01.mkv"
    new_ep3 = new_drive / "Season 2" / "Bocchi_OVA_Renamed.mkv"
    ep1.rename(new_ep1)
    ep2.rename(new_ep2)
    ep3.rename(new_ep3)

    summary = scoutdb.relink_database_paths(db_file, [new_drive])
    assert summary["missing"] == 3
    assert summary["relinked"] == 3
    assert summary["unresolved"] == 0

    videos = {v.id: Path(v.filepath) for v in scoutdb.list_videos(db_file)}
    assert set(videos.values()) == {new_ep1.resolve(), new_ep2.resolve(), new_ep3.resolve()}


def test_exclude_video_paths_and_lru_cache_lifecycle(tmp_path: Path):
    EMBEDDING_CACHE.clear()
    assert EMBEDDING_CACHE.used_bytes == 0

    db_file = scoutdb.create_database("cache_test", root=tmp_path)
    q = _unit_vec(42)
    for idx, name in enumerate(("ep1.mkv", "ep2.mkv")):
        vid = scoutdb.upsert_video(db_file, f"D:/Show/{name}", 1.0, status="completed", duration_ms=10_000)
        vec = q if idx == 0 else (q * 0.8 + _unit_vec(99) * 0.2)
        vec = vec / np.linalg.norm(vec)
        scoutdb.insert_video_scenes(db_file, vid, [(0, 5000)], vec.reshape(1, -1))

    hits_all = search(q, SearchOptions(databases=[str(db_file)], include_thumbnails=False))
    assert len(hits_all) == 2
    assert EMBEDDING_CACHE.used_bytes > 0

    hits_excl = search(
        q,
        SearchOptions(
            databases=[str(db_file)],
            exclude_video_paths=["D:/Show/ep1.mkv"],
            include_thumbnails=False,
        ),
    )
    assert [h.video_path for h in hits_excl] == ["D:/Show/ep2.mkv"]

    # Standby / unload clears embedding cache back to 0 bytes
    scout_embedding.unload_model()
    assert EMBEDDING_CACHE.used_bytes == 0

    # Small cap cache evicts LRU entry
    tiny_cache = EmbeddingCache(max_bytes=64)
    p1 = scoutdb.create_database("c1", root=tmp_path)
    p2 = scoutdb.create_database("c2", root=tmp_path)
    for p in (p1, p2):
        v = scoutdb.upsert_video(p, "D:/Show/a.mkv", 1.0, status="completed")
        scoutdb.insert_video_scenes(p, v, [(0, 1000)], np.ones((1, 8), dtype=np.float32), dtype="float32")  # 32 bytes each
    from amverge.core.scenescout.search import _load_db_videos

    tiny_cache.get_or_load(p1, _load_db_videos)
    tiny_cache.get_or_load(p2, _load_db_videos)
    assert tiny_cache.used_bytes == 64
    p3 = scoutdb.create_database("c3", root=tmp_path)
    v3 = scoutdb.upsert_video(p3, "D:/Show/b.mkv", 1.0, status="completed")
    scoutdb.insert_video_scenes(p3, v3, [(0, 1000)], np.ones((1, 8), dtype=np.float32), dtype="float32")
    tiny_cache.get_or_load(p3, _load_db_videos)
    assert tiny_cache.used_bytes <= 64
    assert tiny_cache.entry_count == 2


def test_webp_thumbnail_encode_and_fast_width_detection():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:, :320] = [50, 120, 220]
    webp_blob = indexing.encode_thumbnail(frame)
    assert webp_blob[:4] == b"RIFF" and webp_blob[8:12] == b"WEBP"
    assert indexing._fast_image_width(webp_blob) == indexing.THUMBNAIL_WIDTH
    assert not indexing.thumbnail_needs_redo(webp_blob)

    small_webp = io.BytesIO()
    Image.new("RGB", (160, 90)).save(small_webp, format="WEBP", quality=75)
    assert indexing._fast_image_width(small_webp.getvalue()) == 160
    assert indexing.thumbnail_needs_redo(small_webp.getvalue())


def test_unsupported_newer_schema_reports_metadata_and_polluted_v4_self_heals(tmp_path: Path):
    # 1. Newer schema (v5) reports updated_by_app/version read-only without mutating user_version
    db_v5 = tmp_path / "future_v5.scoutdb"
    with sqlite3.connect(str(db_v5)) as conn:
        conn.executescript(
            """
            CREATE TABLE db_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE processed_videos (id INTEGER PRIMARY KEY, filepath TEXT UNIQUE NOT NULL, modified_at REAL NOT NULL, scene_count INTEGER DEFAULT 0);
            INSERT INTO db_metadata (key, value) VALUES ('schema_version', '5'), ('updated_by_app', 'amverge'), ('updated_by_version', '9.9.0');
            PRAGMA user_version = 5;
            """
        )
        conn.commit()

    info_v5 = scoutdb.database_info(db_v5)
    assert info_v5.schema_status == "unsupported_newer"
    assert info_v5.schema_version == 5
    assert info_v5.updated_by_app == "amverge"
    assert info_v5.updated_by_version == "9.9.0"

    with pytest.raises(UnsupportedSchemaError, match="amverge 9.9.0"):
        scoutdb.open_database(db_v5)
    with pytest.raises(UnsupportedSchemaError, match="v5"):
        scoutdb.upgrade_database(db_v5)

    # 2. Polluted v4 DB (if opened by a pre-v4 app that added empty v3 tables & reset user_version=3)
    db_polluted = scoutdb.create_database("polluted", root=tmp_path)
    q = _unit_vec(77)
    vid = scoutdb.upsert_video(db_polluted, "D:/Anime/Ep01.mkv", 1.0, status="completed")
    scoutdb.insert_video_scenes(db_polluted, vid, [(0, 2000)], q.reshape(1, -1))

    with sqlite3.connect(str(db_polluted)) as conn:
        conn.executescript(
            """
            CREATE TABLE scene_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                scene_index INTEGER NOT NULL,
                start_time_ms INTEGER NOT NULL,
                end_time_ms INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                thumbnail BLOB
            );
            CREATE TABLE image_embeddings (
                filepath TEXT PRIMARY KEY,
                modified_at REAL NOT NULL,
                embedding BLOB NOT NULL
            );
            PRAGMA user_version = 3;
            """
        )
        conn.commit()

    healed = scoutdb.open_database(db_polluted)
    assert healed.schema_status == "ready"
    assert healed.schema_version == 4
    assert healed.video_count == 1
    assert healed.scene_count == 1

    hits = search(q, SearchOptions(databases=[str(db_polluted)], include_thumbnails=False))
    assert len(hits) == 1
    with sqlite3.connect(str(db_polluted)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "scene_embeddings" not in tables
        assert "image_embeddings" not in tables


def test_compact_reclaims_freelist_even_when_external_wal_holder_is_open(tmp_path: Path):
    db_file = tmp_path / "wal_locked_v3.scoutdb"
    vec = _unit_vec(5, dim=64).tobytes() * 200
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE processed_videos (id INTEGER PRIMARY KEY AUTOINCREMENT, filepath TEXT UNIQUE NOT NULL, modified_at REAL NOT NULL, model_version TEXT, status TEXT DEFAULT 'completed');
            CREATE TABLE scene_embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT, video_id INTEGER NOT NULL, scene_index INTEGER NOT NULL, start_time_ms INTEGER NOT NULL, end_time_ms INTEGER NOT NULL, embedding BLOB NOT NULL, thumbnail BLOB);
            PRAGMA user_version = 3;
            """
        )
        conn.execute("INSERT INTO processed_videos (id, filepath, modified_at) VALUES (1, 'D:/Show/ep1.mkv', 1.0)")
        conn.executemany(
            "INSERT INTO scene_embeddings (video_id, scene_index, start_time_ms, end_time_ms, embedding, thumbnail) VALUES (1, ?, 0, 1000, ?, NULL)",
            [(i, vec) for i in range(40)],
        )
        conn.commit()

    # Simulate another app (e.g. old Scene Scout) holding an idle WAL connection open
    holder = sqlite3.connect(str(db_file))
    holder.execute("PRAGMA journal_mode = WAL")
    holder.execute("SELECT COUNT(*) FROM processed_videos").fetchone()
    try:
        scoutdb.upgrade_database(db_file, backup=False)
    finally:
        holder.close()

    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("PRAGMA freelist_count").fetchone()[0] == 0
        assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2


def test_wal_write_invalidates_embedding_cache_cross_process(tmp_path: Path):
    cache = EmbeddingCache(max_bytes=1024 * 1024)
    db_file = scoutdb.create_database("wal_cache", root=tmp_path)
    q = _unit_vec(88)
    v1 = scoutdb.upsert_video(db_file, "D:/Show/ep1.mkv", 1.0, status="completed")
    scoutdb.insert_video_scenes(db_file, v1, [(0, 1000)], q.reshape(1, -1))

    from amverge.core.scenescout.search import _load_db_videos

    first = cache.get_or_load(db_file, _load_db_videos)
    assert len(first) == 1

    # Hold a WAL read connection so the next write lands in -wal without checkpointing the main DB
    ro_holder = sqlite3.connect(str(db_file))
    ro_holder.execute("SELECT COUNT(*) FROM processed_videos").fetchone()
    try:
        v2 = scoutdb.upsert_video(db_file, "D:/Show/ep2.mkv", 2.0, status="completed")
        scoutdb.insert_video_scenes(db_file, v2, [(0, 1000)], q.reshape(1, -1))
        cache_no_local_inval = EmbeddingCache(max_bytes=1024 * 1024)
        # Seed a cache with the old entry's stat_sig before -wal changed, or directly test stat_sig mismatch:
        wal = db_file.with_name(f"{db_file.name}-wal")
        assert wal.exists() and wal.stat().st_size > 0
        second = cache.get_or_load(db_file, _load_db_videos)
        assert len(second) == 2
        del cache_no_local_inval
    finally:
        ro_holder.close()


def test_v1_to_v4_atomic_migration_and_fk_integrity(tmp_path: Path):
    db_file = tmp_path / "legacy_v1.scoutdb"
    q = _unit_vec(12)
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            CREATE TABLE processed_videos (
                filepath TEXT UNIQUE NOT NULL,
                modified_at REAL NOT NULL,
                model_version TEXT DEFAULT 'google/siglip2-so400m-patch16-naflex'
            );
            CREATE TABLE scene_embeddings (
                filepath TEXT NOT NULL,
                scene_index INTEGER NOT NULL,
                start_time_ms INTEGER NOT NULL,
                end_time_ms INTEGER NOT NULL,
                embedding BLOB NOT NULL
            );
            PRAGMA user_version = 1;
            """
        )
        conn.execute("INSERT INTO processed_videos VALUES ('D:/Anime/Old/ep1.mp4', 5.0, 'google/siglip2-so400m-patch16-naflex')")
        conn.execute("INSERT INTO scene_embeddings VALUES ('D:/Anime/Old/ep1.mp4', 0, 0, 2000, ?)", (q.tobytes(),))
        conn.commit()

    info, bak = scoutdb.upgrade_database(db_file, backup=True)
    assert info.schema_version == 4
    assert info.video_count == 1
    assert info.scene_count == 1
    assert bak is not None and bak.exists()
    assert bak.name == "legacy_v1.scoutdb.v1.bak"
    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_upgrade_database_without_backup_skips_bak_file(tmp_path: Path):
    db_file = tmp_path / "legacy_v3_nobak.scoutdb"
    q = _unit_vec(14)
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            CREATE TABLE processed_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                modified_at REAL NOT NULL
            );
            CREATE TABLE scene_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                scene_index INTEGER NOT NULL,
                start_time_ms INTEGER NOT NULL,
                end_time_ms INTEGER NOT NULL,
                embedding BLOB NOT NULL
            );
            PRAGMA user_version = 3;
            """
        )
        conn.execute("INSERT INTO processed_videos (filepath, modified_at) VALUES ('D:/Anime/ep1.mp4', 5.0)")
        conn.execute("INSERT INTO scene_embeddings (video_id, scene_index, start_time_ms, end_time_ms, embedding) VALUES (1, 0, 0, 1500, ?)", (q.tobytes(),))
        conn.commit()

    info, bak = scoutdb.upgrade_database(db_file, backup=False)
    assert info.schema_version == 4
    assert bak is None
    assert not list(tmp_path.glob("*.bak"))


def test_prerelease_v4_missing_multivec_columns_self_heals(tmp_path: Path):
    db_file = tmp_path / "prerelease_v4.scoutdb"
    q = _unit_vec(17)
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            CREATE TABLE db_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE media_roots (root_path TEXT PRIMARY KEY, added_at TEXT NOT NULL);
            CREATE TABLE preprocessing_configs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                detector TEXT NOT NULL DEFAULT 'unknown',
                sampling_strategy TEXT NOT NULL DEFAULT 'unknown',
                sampling_config TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE processed_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                modified_at REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'completed',
                scene_count INTEGER NOT NULL DEFAULT 0,
                config_id INTEGER
            );
            CREATE TABLE video_embeddings (
                video_id INTEGER PRIMARY KEY,
                scene_count INTEGER NOT NULL,
                dim INTEGER NOT NULL,
                dtype TEXT NOT NULL DEFAULT 'float32',
                embeddings BLOB NOT NULL
            );
            CREATE TABLE scenes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                scene_index INTEGER NOT NULL,
                start_time_ms INTEGER NOT NULL,
                end_time_ms INTEGER NOT NULL
            );
            CREATE TABLE scene_thumbnails (
                scene_id INTEGER PRIMARY KEY,
                thumbnail BLOB NOT NULL
            );
            PRAGMA user_version = 4;
            """
        )
        conn.execute("INSERT INTO processed_videos (id, filepath, modified_at, status, scene_count) VALUES (1, 'D:/ep.mkv', 1.0, 'completed', 1)")
        conn.execute("INSERT INTO scenes (id, video_id, scene_index, start_time_ms, end_time_ms) VALUES (1, 1, 0, 0, 1000)")
        conn.execute("INSERT INTO video_embeddings (video_id, scene_count, dim, dtype, embeddings) VALUES (1, 1, 8, 'float32', ?)", (q.tobytes(),))
        conn.commit()

    inspected = scoutdb.inspect_database_schema(db_file)
    assert inspected["status"] == "ready"
    assert inspected["needs_self_heal"] is True

    scoutdb.open_database(db_file)
    with sqlite3.connect(str(db_file)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(video_embeddings)").fetchall()}
        assert {"vector_count", "scene_map"}.issubset(cols)
        assert conn.execute("SELECT vector_count, scene_map FROM video_embeddings WHERE video_id = 1").fetchone() == (1, None)

    hits = search(q, SearchOptions(databases=[str(db_file)], include_thumbnails=False))
    assert len(hits) == 1
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)


def test_unnormalized_float32_and_float16_dbs_and_queries_in_search(tmp_path: Path):
    from amverge.core.scenescout.search import search_hybrid_vectors

    q = np.zeros(16, dtype=np.float32)
    q[0] = 1.0
    ortho = np.zeros(16, dtype=np.float32)
    ortho[1] = 1.0

    # moderate cosine (~0.2) scaled 10x in float32 (raw dot would be ~2.0)
    v_f32_unnorm = (0.2 * q + np.sqrt(1.0 - 0.04) * ortho) * 10.0
    # strong cosine (~0.9) unit-normalized in float16
    v_f16_norm = 0.9 * q + np.sqrt(1.0 - 0.81) * ortho

    db_f32 = scoutdb.create_database("unnorm_f32", root=tmp_path)
    db_f16 = scoutdb.create_database("norm_f16", root=tmp_path)

    with scoutdb.connect(db_f32) as conn:
        conn.execute(
            "INSERT INTO processed_videos (id, filepath, modified_at, status, scene_count) VALUES (1, 'D:/ShowA/ep01.mkv', 1.0, 'completed', 1)"
        )
        conn.execute(
            "INSERT INTO scenes (video_id, scene_index, start_time_ms, end_time_ms) VALUES (1, 0, 0, 1000)"
        )
        conn.execute(
            "INSERT INTO video_embeddings (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map) VALUES (1, 1, 1, 16, 'float32', ?, NULL)",
            (np.ascontiguousarray(v_f32_unnorm, dtype=np.float32).tobytes(),),
        )

    vid_f16 = scoutdb.upsert_video(db_f16, "D:/ShowB/ep01.mkv", 1.0, status="completed")
    scoutdb.insert_video_scenes(db_f16, vid_f16, [(0, 1000)], v_f16_norm.reshape(1, -1), [None], dtype="float16")

    EMBEDDING_CACHE.clear()
    opts = SearchOptions(databases=[str(db_f32), str(db_f16)], top_k=10, include_thumbnails=False)
    results = search(q, opts)
    assert len(results) == 2
    assert all(r.score <= 1.001 for r in results)
    assert results[0].video_path == "D:/ShowB/ep01.mkv"
    assert results[0].score == pytest.approx(0.9, abs=1e-2)
    assert results[1].video_path == "D:/ShowA/ep01.mkv"
    assert results[1].score == pytest.approx(0.2, abs=1e-2)

    # unnormalized float16 db + unnormalized query vectors
    db_f16_raw = scoutdb.create_database("unnorm_f16", root=tmp_path)
    with scoutdb.connect(db_f16_raw) as conn:
        conn.execute(
            "INSERT INTO processed_videos (id, filepath, modified_at, status, scene_count) VALUES (1, 'D:/ShowC/ep01.mkv', 1.0, 'completed', 1)"
        )
        conn.execute(
            "INSERT INTO scenes (video_id, scene_index, start_time_ms, end_time_ms) VALUES (1, 0, 0, 1000)"
        )
        conn.execute(
            "INSERT INTO video_embeddings (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map) VALUES (1, 1, 1, 16, 'float16', ?, NULL)",
            (np.ascontiguousarray(v_f32_unnorm, dtype=np.float16).tobytes(),),
        )

    EMBEDDING_CACHE.clear()
    res_f16_raw = search(
        q * 10.0,
        SearchOptions(databases=[str(db_f16_raw), str(db_f16)], top_k=10, include_thumbnails=False),
    )
    assert len(res_f16_raw) == 2
    assert all(r.score <= 1.001 for r in res_f16_raw)
    assert res_f16_raw[0].video_path == "D:/ShowB/ep01.mkv"

    # unnormalized query vectors in search_hybrid_vectors
    hybrid_res = search_hybrid_vectors(
        q * 10.0,
        q * 5.0,
        SearchOptions(databases=[str(db_f32), str(db_f16)], top_k=10, include_thumbnails=False),
    )
    assert len(hybrid_res) == 2
    assert all(0.0 <= r.score <= 1.0 for r in hybrid_res)
    assert hybrid_res[0].video_path == "D:/ShowB/ep01.mkv"


def test_write_paths_normalize_float32_and_legacy_v3_null_status_migration(tmp_path: Path):
    raw_vec = _unit_vec(7, dim=16) * 8.0

    # 1. insert_video_scenes(..., dtype='float32') normalizes on disk
    db_f32 = scoutdb.create_database("fin_f32", root=tmp_path)
    vid = scoutdb.upsert_video(db_f32, "D:/Fin/ep1.mkv", 1.0, status="completed")
    scoutdb.insert_video_scenes(db_f32, vid, [(0, 1000)], raw_vec.reshape(1, -1), [None], dtype="float32")
    with sqlite3.connect(str(db_f32)) as conn:
        dtype, blob = conn.execute("SELECT dtype, embeddings FROM video_embeddings WHERE video_id = ?", (vid,)).fetchone()
        assert dtype == "float32"
        assert float(np.linalg.norm(np.frombuffer(blob, dtype=np.float32))) == pytest.approx(1.0, abs=1e-5)

    # 2. append_video_scenes(..., dtype='float32') normalizes on disk
    raw_vec2 = _unit_vec(9, dim=16) * 6.0
    scoutdb.append_video_scenes(db_f32, vid, [(1000, 2000)], raw_vec2.reshape(1, -1), [None], dtype="float32")
    with sqlite3.connect(str(db_f32)) as conn:
        blob = conn.execute("SELECT embeddings FROM video_embeddings WHERE video_id = ?", (vid,)).fetchone()[0]
        mat = np.frombuffer(blob, dtype=np.float32).reshape(2, 16)
        assert float(np.linalg.norm(mat[0])) == pytest.approx(1.0, abs=1e-5)
        assert float(np.linalg.norm(mat[1])) == pytest.approx(1.0, abs=1e-5)

    # 3. insert_scenes normalizes float32 blobs on disk
    db_ins = scoutdb.create_database("ins_f32", root=tmp_path)
    vid_ins = scoutdb.upsert_video(db_ins, "D:/Ins/ep1.mkv", 1.0, status="completed")
    scoutdb.insert_scenes(db_ins, vid_ins, [(0, 0, 1000, raw_vec.astype(np.float32).tobytes(), None)])
    with sqlite3.connect(str(db_ins)) as conn:
        blob = conn.execute("SELECT embeddings FROM video_embeddings WHERE video_id = ?", (vid_ins,)).fetchone()[0]
        assert float(np.linalg.norm(np.frombuffer(blob, dtype=np.float32))) == pytest.approx(1.0, abs=1e-5)

    # 4. legacy v3 db with processed_videos.status is null migrates to 'completed' and is searchable
    db_null = tmp_path / "null_status_v3.scoutdb"
    q = _unit_vec(13, dim=16)
    with sqlite3.connect(str(db_null)) as conn:
        conn.executescript(
            """
            CREATE TABLE processed_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                modified_at REAL NOT NULL,
                model_version TEXT,
                status TEXT
            );
            CREATE TABLE scene_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                scene_index INTEGER NOT NULL,
                start_time_ms INTEGER NOT NULL,
                end_time_ms INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                thumbnail BLOB
            );
            PRAGMA user_version = 3;
            """
        )
        conn.execute(
            "INSERT INTO processed_videos (id, filepath, modified_at, model_version, status) VALUES (1, 'D:/NullStatus/ep1.mkv', 1.0, 'siglip', NULL)"
        )
        conn.execute(
            "INSERT INTO scene_embeddings (id, video_id, scene_index, start_time_ms, end_time_ms, embedding, thumbnail) VALUES (1, 1, 0, 0, 1000, ?, NULL)",
            (q.tobytes(),),
        )
        conn.commit()

    scoutdb.upgrade_database(db_null, backup=False)
    with sqlite3.connect(str(db_null)) as conn:
        assert conn.execute("SELECT status FROM processed_videos WHERE id = 1").fetchone()[0] == "completed"
        assert conn.execute("SELECT value FROM db_metadata WHERE key = 'embeddings_normalized'").fetchone()[0] == "1"

    EMBEDDING_CACHE.clear()
    hits = search(q, SearchOptions(databases=[str(db_null)], top_k=5, include_thumbnails=False))
    assert len(hits) == 1
    assert hits[0].video_path == "D:/NullStatus/ep1.mkv"


def test_existing_v4_self_heals_null_status_and_unnormalized_embeddings_once(tmp_path: Path):
    q = np.zeros(16, dtype=np.float32)
    q[0] = 1.0
    ortho = np.zeros(16, dtype=np.float32)
    ortho[1] = 1.0
    v_raw = (0.25 * q + np.sqrt(1.0 - 0.0625) * ortho) * 10.0

    db_file = tmp_path / "early_v4.scoutdb"
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            CREATE TABLE db_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE media_roots (root_path TEXT PRIMARY KEY, added_at TEXT NOT NULL);
            CREATE TABLE preprocessing_configs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                detector TEXT NOT NULL DEFAULT 'unknown',
                sampling_strategy TEXT NOT NULL DEFAULT 'unknown',
                sampling_config TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE processed_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                modified_at REAL NOT NULL,
                status TEXT,
                scene_count INTEGER NOT NULL DEFAULT 0,
                config_id INTEGER,
                file_size INTEGER,
                content_fingerprint TEXT,
                duration_ms INTEGER,
                fps REAL,
                width INTEGER,
                height INTEGER
            );
            CREATE TABLE video_embeddings (
                video_id INTEGER PRIMARY KEY,
                scene_count INTEGER NOT NULL,
                vector_count INTEGER NOT NULL,
                dim INTEGER NOT NULL,
                dtype TEXT NOT NULL DEFAULT 'float32',
                embeddings BLOB NOT NULL,
                scene_map BLOB
            );
            CREATE TABLE scenes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                scene_index INTEGER NOT NULL,
                start_time_ms INTEGER NOT NULL,
                end_time_ms INTEGER NOT NULL
            );
            CREATE TABLE scene_thumbnails (
                scene_id INTEGER PRIMARY KEY,
                thumbnail BLOB NOT NULL
            );
            PRAGMA user_version = 4;
            """
        )
        conn.execute("INSERT INTO processed_videos (id, filepath, modified_at, status, scene_count) VALUES (1, 'D:/Early/ep1.mkv', 1.0, NULL, 1)")
        conn.execute("INSERT INTO scenes (id, video_id, scene_index, start_time_ms, end_time_ms) VALUES (1, 1, 0, 0, 1000)")
        conn.execute(
            "INSERT INTO video_embeddings (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map) VALUES (1, 1, 1, 16, 'float32', ?, NULL)",
            (np.ascontiguousarray(v_raw, dtype=np.float32).tobytes(),),
        )
        conn.commit()

    inspected = scoutdb.inspect_database_schema(db_file)
    assert inspected["status"] == "ready"
    assert inspected["needs_self_heal"] is True

    scoutdb.open_database(db_file)
    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("SELECT status FROM processed_videos WHERE id = 1").fetchone()[0] == "completed"
        assert conn.execute("SELECT value FROM db_metadata WHERE key = 'embeddings_normalized'").fetchone()[0] == "1"
        blob = conn.execute("SELECT embeddings FROM video_embeddings WHERE video_id = 1").fetchone()[0]
        assert float(np.linalg.norm(np.frombuffer(blob, dtype=np.float32))) == pytest.approx(1.0, abs=1e-5)

    inspected_after = scoutdb.inspect_database_schema(db_file)
    assert inspected_after["needs_self_heal"] is False

    EMBEDDING_CACHE.clear()
    hits = search(q, SearchOptions(databases=[str(db_file)], top_k=5, include_thumbnails=False))
    assert len(hits) == 1
    assert hits[0].score == pytest.approx(0.25, abs=1e-4)


def test_cross_db_duplicate_video_scene_deduplicated_and_extract_unit_sanitizes_nan(tmp_path: Path):
    from amverge.core.scenescout.pooling import extract_unit_vector

    q = _unit_vec(21, dim=8)
    v_strong = (0.9 * q + 0.1 * _unit_vec(22, dim=8))
    v_strong = v_strong / np.linalg.norm(v_strong)
    v_weaker = (0.6 * q + 0.8 * _unit_vec(23, dim=8))
    v_weaker = v_weaker / np.linalg.norm(v_weaker)

    db1 = scoutdb.create_database("dup1", root=tmp_path)
    db2 = scoutdb.create_database("dup2", root=tmp_path)
    vid1 = scoutdb.upsert_video(db1, "D:/Shared/ep01.mkv", 1.0, status="completed")
    scoutdb.insert_video_scenes(db1, vid1, [(0, 1000)], v_weaker.reshape(1, -1))
    vid2 = scoutdb.upsert_video(db2, "D:/Shared/ep01.mkv", 1.0, status="completed")
    scoutdb.insert_video_scenes(db2, vid2, [(0, 1000)], v_strong.reshape(1, -1))

    EMBEDDING_CACHE.clear()
    hits_plain = search(q, SearchOptions(databases=[str(db1), str(db2)], top_k=5, include_thumbnails=False, hide_similar=False))
    assert len(hits_plain) == 1
    assert hits_plain[0].database == "dup2"

    hits_dedup = search(q, SearchOptions(databases=[str(db1), str(db2)], top_k=5, include_thumbnails=False, hide_similar=True))
    assert len(hits_dedup) == 1
    assert hits_dedup[0].database == "dup2"

    bad_blob = np.array([[np.nan, 3.0, 4.0, np.inf], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32).tobytes()
    u0 = extract_unit_vector(bad_blob, "float32", 2, 4, 0)
    u1 = extract_unit_vector(bad_blob, "float32", 2, 4, 1)
    assert np.all(np.isfinite(u0))
    assert float(np.linalg.norm(u0)) == pytest.approx(1.0, abs=1e-5)
    assert np.all(u1 == 0.0)
