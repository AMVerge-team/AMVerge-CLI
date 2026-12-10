"""Scene ranges handed to `scout add --scenes-json` for an episode the app already cut."""

import json

from amverge.core.scenescout.indexing import load_precut_scenes, precut_scenes


def test_ranges_are_kept_as_millisecond_pairs():
    assert precut_scenes([[0, 4922], [5005, 9301]]) == [(0, 4922), (5005, 9301)]


def test_ranges_are_sorted_by_start():
    assert precut_scenes([[5005, 9301], [0, 4922]]) == [(0, 4922), (5005, 9301)]


def test_empty_and_malformed_ranges_are_dropped():
    raw = [[100, 100], [300, 200], [-5, 10], ["a", 9], [7], None, [0, 50]]
    assert precut_scenes(raw) == [(0, 50)]


def test_nothing_usable_is_an_empty_list():
    assert precut_scenes(None) == []
    assert precut_scenes([]) == []


def test_loads_from_a_json_file(tmp_path):
    path = tmp_path / "scenes.json"
    path.write_text(json.dumps([[0, 1001], [1001, 2500]]), encoding="utf-8")
    assert load_precut_scenes(path) == [(0, 1001), (1001, 2500)]


def test_append_video_scenes_preserves_existing_and_exposes_ranges(tmp_path):
    import numpy as np
    from amverge.core.scenescout import db as scoutdb

    db_file = tmp_path / "test.scoutdb"
    scoutdb.create_database(db_file)
    video_path = str(tmp_path / "ep01.mp4")

    vid = scoutdb.upsert_video(
        db_file,
        video_path,
        1.0,
        status="indexing",
        model_id="test-model",
        detector="precut",
        sampling_strategy="adaptive_v1",
        sampling_config={"preset": "thorough", "max_patches": 128},
    )
    v1 = np.ones((2, 8), dtype=np.float32)
    scoutdb.insert_video_scenes(db_file, vid, [(0, 1000), (1000, 2500)], v1)

    profile = scoutdb.get_video_indexing_profile(db_file, video_path)
    assert profile is not None
    p_vid, existing, preset, max_patches = profile
    assert p_vid == vid
    assert existing == [(0, 1000), (1000, 2500)]
    assert preset == "thorough"
    assert max_patches == 128

    v2 = np.full((1, 8), 2.0, dtype=np.float32)
    added = scoutdb.append_video_scenes(db_file, vid, [(0, 2500)], v2)
    assert added == 1

    videos = scoutdb.list_videos(db_file)
    assert len(videos) == 1
    assert videos[0].scene_count == 3
    assert videos[0].scene_ranges == [(0, 1000), (1000, 2500), (0, 2500)]
