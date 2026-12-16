"""Tests for shared v4 index_queue schema parity and atomic completion cleanup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout.db_schema import ensure_queue_columns


def test_fresh_db_has_additive_queue_columns(tmp_path: Path):
    db_file = scoutdb.create_database("queue_schema", root=tmp_path)
    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        cols = {r[1] for r in conn.execute("PRAGMA table_info(index_queue)").fetchall()}
        assert {"id", "path", "is_directory", "recursive", "added_at"}.issubset(cols)
        assert {"status", "detector", "position", "source_folder", "error", "force_reprocess"}.issubset(cols)


def test_ensure_queue_columns_upgrades_5col_v4_idempotently(tmp_path: Path):
    db_file = scoutdb.create_database("legacy_5col", root=tmp_path)
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            DROP TABLE index_queue;
            CREATE TABLE index_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                is_directory BOOLEAN NOT NULL DEFAULT 0,
                recursive BOOLEAN NOT NULL DEFAULT 1,
                added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute("INSERT INTO index_queue (path) VALUES ('D:/Videos/ep01.mp4')")
        ensure_queue_columns(conn)
        ensure_queue_columns(conn)
        conn.commit()
        cols = {r[1] for r in conn.execute("PRAGMA table_info(index_queue)").fetchall()}
        assert {"status", "detector", "position", "source_folder", "error", "force_reprocess"}.issubset(cols)
        row = conn.execute("SELECT path, status, position, force_reprocess FROM index_queue").fetchone()
        assert row == ("D:/Videos/ep01.mp4", "pending", 0, 0)


def test_mark_video_complete_deletes_queue_item_atomically(tmp_path: Path):
    db_file = scoutdb.create_database("atomic_done", root=tmp_path)
    v1 = str(tmp_path / "ep01.mp4")
    v2 = str(tmp_path / "ep02.mp4")
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            "INSERT INTO index_queue (path, status, detector, position) VALUES (?, 'processing', 'keyframe', 1)",
            (v1,),
        )
        conn.execute(
            "INSERT INTO index_queue (path, status, detector, position) VALUES (?, 'pending', 'transnetv2', 2)",
            (v2,),
        )
        qid = int(conn.execute("SELECT id FROM index_queue WHERE path = ?", (v1,)).fetchone()[0])
        conn.commit()

    vid = scoutdb.upsert_video(db_file, v1, 100.0, status="indexing", explicit_root=str(tmp_path))
    scoutdb.insert_video_scenes(db_file, vid, [(0, 1000)], np.ones((1, 8), dtype=np.float32), [None])
    scoutdb.mark_video_complete(db_file, vid, queue_item_id=qid, video_filepath=v1)

    with sqlite3.connect(str(db_file)) as conn:
        remaining = conn.execute("SELECT path, status FROM index_queue").fetchall()
        assert remaining == [(v2, "pending")]
        status = conn.execute("SELECT status FROM processed_videos WHERE id = ?", (vid,)).fetchone()[0]
        assert status == "completed"
