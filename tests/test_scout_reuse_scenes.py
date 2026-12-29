from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout import indexing


def _patch_indexing_io(monkeypatch, *, detected_ranges=None, detect_calls=None, sampled_scenes=None):
    monkeypatch.setattr("amverge.core.scenescout.embedding.ensure_runtime_imports", lambda: None)
    monkeypatch.setattr("amverge.core.scenescout.embedding.is_model_loaded", lambda: True)
    monkeypatch.setattr(indexing, "compute_content_fingerprint", lambda _p: (123, "fp-test"))
    monkeypatch.setattr(indexing, "probe_video_metadata", lambda _p: (10_000, 24.0, 1920, 1080))
    monkeypatch.setattr(indexing, "_packet_times", lambda _p: ([], [], 24.0))

    def fake_detect(video, *, method="keyframe_detection", **_kw):
        if detect_calls is not None:
            detect_calls.append(method)
        return list(detected_ranges or [(0, 4000), (4000, 9000)]), "keyframe"

    monkeypatch.setattr(indexing, "_detect_scenes_with_label", fake_detect)

    def fake_sample(_video, scenes, *, on_scene_ready=None, on_progress=None, **_kw):
        if sampled_scenes is not None:
            sampled_scenes.append(list(scenes))
        for idx, (s, e) in enumerate(scenes):
            if on_scene_ready is not None:
                on_scene_ready(idx, max(100, e - s), [s], [], None, None)
        if on_progress is not None:
            on_progress(len(scenes), len(scenes))

    monkeypatch.setattr(indexing, "sample_scene_frames_adaptive", fake_sample)

    class FakeEmbedder:
        def __init__(self, **_kw):
            self._count = 0

        def add_scene(self, *_args, **_kw):
            self._count += 1

        def finish(self, num_scenes, on_embed_progress=None, on_chunk=None):
            vecs = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (num_scenes, 1))
            scene_map = np.arange(num_scenes, dtype=np.int32)
            thumbs = [None] * num_scenes
            if on_embed_progress is not None:
                on_embed_progress(num_scenes, num_scenes)
            if on_chunk is not None:
                on_chunk(0, num_scenes, vecs, scene_map, thumbs)
            return vecs, scene_map, thumbs

        def abandon(self):
            pass

    monkeypatch.setattr(indexing, "_AdaptiveBackgroundEmbedder", FakeEmbedder)


def _seed_video(db_file: Path, video_file: Path, ranges: list[tuple[int, int]]) -> int:
    vid = scoutdb.upsert_video(
        db_file,
        str(video_file.resolve()),
        video_file.stat().st_mtime,
        status="indexing",
        duration_ms=10_000,
    )
    vecs = np.tile(np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), (len(ranges), 1))
    scoutdb.append_video_scenes(db_file, vid, ranges, vecs, mark_complete=True)
    return vid


def _read_db_ranges(db_file: Path, video_file: Path) -> list[tuple[int, int]]:
    with sqlite3.connect(str(db_file)) as conn:
        rows = conn.execute(
            """
            SELECT s.start_time_ms, s.end_time_ms
            FROM scenes s
            JOIN processed_videos v ON v.id = s.video_id
            WHERE v.filepath = ?
            ORDER BY s.scene_index
            """,
            (str(video_file.resolve()),),
        ).fetchall()
    return [(int(s), int(e)) for s, e in rows]


def test_reuse_scenes_prefers_existing_db_ranges_over_passed_scenes(tmp_path: Path, monkeypatch):
    db_file = scoutdb.create_database("reuse_db_pref", root=tmp_path)
    video_file = tmp_path / "ep01.mkv"
    video_file.write_bytes(b"video")
    db_ranges = [(0, 2500), (2500, 6000), (6000, 10_000)]
    lib_ranges = [(0, 5000), (5000, 10_000)]
    _seed_video(db_file, video_file, db_ranges)

    detect_calls: list[str] = []
    sampled_scenes: list[list[tuple[int, int]]] = []
    _patch_indexing_io(monkeypatch, detect_calls=detect_calls, sampled_scenes=sampled_scenes)

    out: list[tuple[int, int]] = []
    count = indexing.index_video(
        db_file,
        video_file,
        method="reuse_scenes",
        scenes=lib_ranges,
        out_scenes=out,
        generate_thumbnails=False,
    )

    assert count == 3
    assert detect_calls == []
    assert out == db_ranges
    assert sampled_scenes == [db_ranges]
    assert _read_db_ranges(db_file, video_file) == db_ranges


def test_reuse_scenes_uses_passed_library_scenes_for_new_video(tmp_path: Path, monkeypatch):
    db_file = scoutdb.create_database("reuse_lib", root=tmp_path)
    video_file = tmp_path / "ep02.mkv"
    video_file.write_bytes(b"video")
    lib_ranges = [(0, 3000), (3000, 8000)]

    detect_calls: list[str] = []
    sampled_scenes: list[list[tuple[int, int]]] = []
    _patch_indexing_io(monkeypatch, detect_calls=detect_calls, sampled_scenes=sampled_scenes)

    out: list[tuple[int, int]] = []
    count = indexing.index_video(
        db_file,
        video_file,
        method="reuse_scenes",
        scenes=lib_ranges,
        out_scenes=out,
        generate_thumbnails=False,
    )

    assert count == 2
    assert detect_calls == []
    assert out == lib_ranges
    assert sampled_scenes == [lib_ranges]
    assert _read_db_ranges(db_file, video_file) == lib_ranges


def test_reuse_scenes_falls_back_to_detection_when_no_cuts_exist(tmp_path: Path, monkeypatch):
    db_file = scoutdb.create_database("reuse_fallback", root=tmp_path)
    video_file = tmp_path / "ep03.mkv"
    video_file.write_bytes(b"video")
    detected = [(0, 4500), (4500, 9500)]

    detect_calls: list[str] = []
    sampled_scenes: list[list[tuple[int, int]]] = []
    _patch_indexing_io(
        monkeypatch,
        detected_ranges=detected,
        detect_calls=detect_calls,
        sampled_scenes=sampled_scenes,
    )
    monkeypatch.setenv("AMVERGE_SCOUT_FUSED", "0")

    out: list[tuple[int, int]] = []
    count = indexing.index_video(
        db_file,
        video_file,
        method="reuse_scenes",
        scenes=None,
        out_scenes=out,
        generate_thumbnails=False,
    )

    assert count == 2
    assert len(detect_calls) == 1
    assert detect_calls[0] in (indexing.DETECTOR_AI, indexing.DETECTOR_KEYFRAME)
    assert out == detected
    assert sampled_scenes == [detected]
    assert _read_db_ranges(db_file, video_file) == detected
