"""Regression: ``index_video`` must persist file metadata on both scene sources.

Commit ae9bbfb dropped the ``compute_content_fingerprint`` / ``probe_video_metadata``
assignments, so every real index run died with ``name 'file_size' is not defined``
right after embedding. It also renamed ``_detect_scenes_with_label`` to a mangled
name and unpacked its 2-tuple into 3 targets. The unit tests never reached
``index_video``, so nothing caught it. These tests drive the whole function with the
heavy parts (decode, GPU embedding, thumbnails) stubbed out and a real database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout import indexing
from amverge.core.scenescout.fingerprint import compute_content_fingerprint

SCENES = [(0, 1000), (1000, 2500), (2500, 4000)]
PROBE = (4000, 23.976, 1920, 1080)  # duration_ms, fps, width, height


class _FakeEmbedder:
    """Stands in for ``_AdaptiveBackgroundEmbedder``: no thread, no model, deterministic vectors."""

    def __init__(self, *, device=None, max_patches=256, batch_size=16, **_kwargs):
        self.added = 0
        self.abandoned = False

    def add_scene(self, *_args, **_kwargs):
        self.added += 1

    def abandon(self):
        self.abandoned = True

    def finish(self, n_scenes, on_progress, on_chunk=None):
        on_progress(n_scenes, n_scenes)
        vecs = np.zeros((n_scenes, 8), dtype=np.float32)
        vecs[np.arange(n_scenes), np.arange(n_scenes) % 8] = 1.0
        thumbs = [b"thumb"] * n_scenes
        if on_chunk is not None:
            on_chunk(0, n_scenes, vecs, np.arange(n_scenes, dtype=np.uint32), thumbs)
        return vecs, np.arange(n_scenes, dtype=np.uint32), thumbs


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "Hunter x Hunter (2011) - S01E061.mkv"
    path.write_bytes(b"NOT_REALLY_A_VIDEO_" * 1000)
    return path


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch):
    """Stub everything in index_video that needs ffmpeg, torch or a GPU."""
    monkeypatch.setattr(indexing, "_AdaptiveBackgroundEmbedder", _FakeEmbedder)
    monkeypatch.setattr(indexing, "_packet_times", lambda _v: ([0], [0], 24.0))
    monkeypatch.setattr(
        indexing,
        "sample_scene_frames_adaptive",
        lambda _v, scenes, **_kw: [],
    )
    monkeypatch.setattr(indexing, "encode_thumbnail", lambda _f: b"thumb")
    monkeypatch.setattr(indexing, "probe_video_metadata", lambda _v: PROBE)
    # index_video imports this lazily; pretend the model is already resident
    monkeypatch.setattr("amverge.core.scenescout.embedding.is_model_loaded", lambda: True)


def _video_row(db_file: Path) -> sqlite3.Row:
    con = sqlite3.connect(str(db_file))
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT v.file_size, v.content_fingerprint, v.duration_ms, v.fps, v.width, v.height, "
            "v.status, v.scene_count, c.detector "
            "FROM processed_videos v JOIN preprocessing_configs c ON c.id = v.config_id"
        ).fetchall()
    finally:
        con.close()
    assert len(rows) == 1
    return rows[0]


def _assert_metadata_persisted(db_file: Path, video: Path, *, detector: str) -> None:
    size, fingerprint = compute_content_fingerprint(video)
    row = _video_row(db_file)
    assert row["file_size"] == size == video.stat().st_size
    assert row["content_fingerprint"] == fingerprint
    assert (row["duration_ms"], row["fps"], row["width"], row["height"]) == PROBE
    assert row["detector"] == detector
    assert row["status"] == "completed"
    assert row["scene_count"] == len(SCENES)


def test_index_video_precut_scenes_persists_file_metadata(tmp_path, video, stubbed):
    """The path from the bug report: AMVerge hands over pre-cut scenes, detection is skipped."""
    db_file = scoutdb.create_database("hxh", root=tmp_path)

    with mock.patch.object(indexing, "_detect_scenes_with_label") as detect:
        written = indexing.index_video(db_file, video, scenes=list(SCENES), generate_thumbnails=True)

    detect.assert_not_called()
    assert written == len(SCENES)
    _assert_metadata_persisted(db_file, video, detector="precut")


def test_index_video_detector_path_persists_file_metadata(tmp_path, video, stubbed):
    """No pre-cut scenes: exercises the renamed detector helper and its 2-tuple unpack."""
    db_file = scoutdb.create_database("hxh", root=tmp_path)
    out_scenes: list[tuple[int, int]] = []

    with mock.patch.object(
        indexing, "_detect_scenes_with_label", return_value=(list(SCENES), "keyframe")
    ) as detect:
        written = indexing.index_video(
            db_file,
            video,
            method=indexing.DETECTOR_KEYFRAME,
            merge_short=True,
            scene_cache_dir=tmp_path / "cache",
            out_scenes=out_scenes,
        )

    detect.assert_called_once()
    kwargs = detect.call_args.kwargs
    assert kwargs["merge_short"] is True
    assert kwargs["scene_cache_dir"] == tmp_path / "cache"
    assert written == len(SCENES)
    assert out_scenes == SCENES
    _assert_metadata_persisted(db_file, video, detector="keyframe")


def test_public_detect_scenes_uses_label_helper(video):
    """``detect_scenes`` calls ``_detect_scenes_with_label``; a rename must not orphan it."""
    with mock.patch.object(
        indexing, "_detect_scenes_with_label", return_value=(list(SCENES), "keyframe")
    ):
        assert indexing.detect_scenes(video) == SCENES


def test_indexing_module_has_no_mangled_or_duplicate_helpers():
    """Guards the find-and-replace damage: one definition per helper, no doubled names."""
    src = Path(indexing.__file__).read_text(encoding="utf-8")
    assert "_with_label_with_label" not in src
    assert src.count("def detect_scenes(") == 1
    assert src.count("def _detect_scenes_with_label(") == 1
