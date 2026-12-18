from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout import search as scoutsearch
from amverge.core.scenescout.types import SearchOptions


def test_incremental_indexing_chunks_are_searchable_before_completion(tmp_path: Path, monkeypatch):
    db_file = scoutdb.create_database("live_search", root=tmp_path)
    video_id = scoutdb.upsert_video(
        db_file,
        str(tmp_path / "ep01.mkv"),
        1234.0,
        status="indexing",
        duration_ms=20_000,
    )

    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    scoutdb.append_video_scenes(
        db_file,
        video_id,
        [(0, 2000), (2000, 4000)],
        np.vstack([other, q]),
        mark_complete=False,
    )

    # video stays marked indexing until the full episode completes
    with sqlite3.connect(str(db_file)) as conn:
        status_row = conn.execute("SELECT status, scene_count FROM processed_videos WHERE id = ?", (video_id,)).fetchone()
    assert status_row == ("indexing", 2)

    monkeypatch.setattr("amverge.core.scenescout.embedding.embed_text", lambda query, **kw: q)
    hits = scoutsearch.search_text(
        "sword",
        SearchOptions(databases=[str(db_file)], top_k=5, include_thumbnails=False),
    )
    assert len(hits) == 2
    assert hits[0].scene_index == 1

    # appending the next chunk updates embeddings without losing earlier scenes
    scoutdb.append_video_scenes(
        db_file,
        video_id,
        [(4000, 6000)],
        np.vstack([q]),
        mark_complete=False,
    )
    hits_after = scoutsearch.search_text(
        "sword",
        SearchOptions(databases=[str(db_file)], top_k=5, include_thumbnails=False),
    )
    assert len(hits_after) == 3
    assert {h.scene_index for h in hits_after} == {0, 1, 2}

    scoutdb.mark_video_complete(db_file, video_id)
    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("SELECT status FROM processed_videos WHERE id = ?", (video_id,)).fetchone()[0] == "completed"
