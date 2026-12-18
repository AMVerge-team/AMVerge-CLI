from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image

from amverge.commands.scenescout import daemon
from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout import embedding, search as scoutsearch
from amverge.core.scenescout.types import SearchOptions


def _make_vec(t_sim: float, i_sim: float, filler_idx: int, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = t_sim
    v[1] = i_sim
    rem = max(0.0, 1.0 - t_sim * t_sim - i_sim * i_sim)
    v[filler_idx] = float(np.sqrt(rem))
    return v


def _insert_scenes(db_path, video_name: str, bounds_vecs: list[tuple[int, int, list[np.ndarray]]]) -> None:
    vid = scoutdb.upsert_video(db_path, video_name, 1.0, status="indexing")
    scene_rows = []
    flat = []
    smap = []
    for s_idx, (start_ms, end_ms, vecs) in enumerate(bounds_vecs):
        scene_rows.append((s_idx, start_ms, end_ms, vecs[0].astype(np.float32).tobytes(), None))
        for v in vecs:
            flat.append(v.astype(np.float32))
            smap.append(s_idx)
    mat = np.vstack(flat).astype(np.float32)
    scoutdb.insert_scenes(db_path, vid, scene_rows)
    with scoutdb.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO video_embeddings
                (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map)
            VALUES (?, ?, ?, ?, 'float32', ?, ?)
            """,
            (vid, len(bounds_vecs), len(flat), mat.shape[1], mat.tobytes(), np.asarray(smap, dtype=np.uint32).tobytes()),
        )
    scoutdb.mark_video_complete(db_path, vid)


def test_hybrid_neutralizes_modality_gap_and_returns_metadata(tmp_path):
    db_path = scoutdb.create_database(str(tmp_path / "hybrid.scoutdb"))
    dim = 16
    q_text = np.zeros(dim, dtype=np.float32)
    q_text[0] = 1.0
    q_img = np.zeros(dim, dtype=np.float32)
    q_img[1] = 1.0

    # Scene 0 matches BOTH text (0.22) and image (0.72); Scene 1 matches image only (0.95)
    vecs = [
        (0, 1000, [_make_vec(0.22, 0.72, 2, dim)]),
        (1000, 2000, [_make_vec(0.02, 0.95, 3, dim)]),
        (2000, 3000, [_make_vec(0.03, 0.42, 4, dim)]),
        (3000, 4000, [_make_vec(0.02, 0.45, 5, dim)]),
    ]
    _insert_scenes(db_path, "ep.mkv", vecs)

    hits = scoutsearch.search_hybrid_vectors(
        q_text,
        q_img,
        SearchOptions(databases=[str(db_path)], top_k=4, include_thumbnails=False),
        text_weight=0.5,
    )
    assert len(hits) == 4
    assert hits[0].scene_index == 0
    assert hits[0].score_kind == "hybrid"
    assert hits[0].text_score == pytest.approx(0.22, abs=1e-5)
    assert hits[0].image_score == pytest.approx(0.72, abs=1e-5)
    assert all(0.0 < h.score < 1.0 for h in hits)

    payload = hits[0].to_json()
    assert payload["scoreKind"] == "hybrid"
    assert payload["textScore"] == pytest.approx(0.22, abs=1e-5)
    assert payload["imageScore"] == pytest.approx(0.72, abs=1e-5)


def test_hybrid_outlier_damping_and_text_weight_balance(tmp_path):
    db_path = scoutdb.create_database(str(tmp_path / "damping.scoutdb"))
    dim = 16
    q_text = np.zeros(dim, dtype=np.float32)
    q_text[0] = 1.0
    q_img = np.zeros(dim, dtype=np.float32)
    q_img[1] = 1.0

    # Baseline cluster (scenes 2..11) creates low std; Scene 1 has extreme image outlier
    # and weak text, while Scene 0 is strong on both modalities.
    scenes = [
        (0, 1000, [_make_vec(0.32, 0.78, 2, dim)]),
        (1000, 2000, [_make_vec(0.01, 0.98, 3, dim)]),
    ]
    for i in range(2, 12):
        scenes.append((i * 1000, (i + 1) * 1000, [_make_vec(0.02, 0.42, 4 + (i % 8), dim)]))
    _insert_scenes(db_path, "ep.mkv", scenes)

    opts = SearchOptions(databases=[str(db_path)], top_k=5, include_thumbnails=False)
    balanced = scoutsearch.search_hybrid_vectors(q_text, q_img, opts, text_weight=0.5)
    assert balanced[0].scene_index == 0

    text_only = scoutsearch.search_hybrid_vectors(q_text, q_img, opts, text_weight=1.0)
    assert text_only[0].scene_index == 0

    image_only = scoutsearch.search_hybrid_vectors(q_text, q_img, opts, text_weight=0.0)
    assert image_only[0].scene_index == 1


def test_hybrid_filter_aware_zscore_with_skip_edges(tmp_path):
    db_path = scoutdb.create_database(str(tmp_path / "edges.scoutdb"))
    dim = 16
    q_text = np.zeros(dim, dtype=np.float32)
    q_text[0] = 1.0
    q_img = np.zeros(dim, dtype=np.float32)
    q_img[1] = 1.0

    # Scene 0 is inside opening edge (0..60s) and has huge outlier scores; skipping edges must exclude it
    scenes = [
        (0, 60_000, [_make_vec(0.95, 0.95, 2, dim)]),
        (180_000, 240_000, [_make_vec(0.25, 0.75, 3, dim)]),
        (240_000, 300_000, [_make_vec(0.05, 0.40, 4, dim)]),
        (360_000, 420_000, [_make_vec(0.04, 0.42, 5, dim)]),
    ]
    _insert_scenes(db_path, "ep.mkv", scenes)

    hits = scoutsearch.search_hybrid_vectors(
        q_text,
        q_img,
        SearchOptions(databases=[str(db_path)], top_k=5, include_thumbnails=False, skip_edges_ms=120_000),
    )
    assert [h.scene_index for h in hits] == [1, 3, 2] or hits[0].scene_index == 1
    assert all(h.scene_index != 0 for h in hits)


def test_empty_text_uses_image_search_fully(tmp_path):
    db_path = scoutdb.create_database(str(tmp_path / "empty_text.scoutdb"))
    img_path = tmp_path / "ref.png"
    Image.new("RGB", (32, 32), (200, 30, 30)).save(img_path)

    v0 = _make_vec(0.0, 0.9, 2)
    v1 = _make_vec(0.9, 0.1, 3)
    _insert_scenes(db_path, "ep.mkv", [(0, 1000, [v0]), (1000, 2000, [v1])])

    img_vec = _make_vec(0.0, 1.0, 2)
    with mock.patch("amverge.core.scenescout.embedding.embed_image", return_value=img_vec) as mock_img, \
         mock.patch("amverge.core.scenescout.embedding.embed_text") as mock_txt:
        hits = scoutsearch.search_hybrid(
            "   ",
            str(img_path),
            SearchOptions(databases=[str(db_path)], top_k=2, include_thumbnails=False),
        )
    mock_img.assert_called_once()
    mock_txt.assert_not_called()
    assert hits[0].scene_index == 0
    assert hits[0].score_kind == "image"
    assert hits[0].text_score is None


def test_image_validation_exif_rgba_and_cache(tmp_path):
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported image format"):
        embedding._load_rgb_image(bad_file)

    # Transparent PNG cutout: invisible pixels hold bright green, alpha=0; center is red opaque.
    rgba = Image.new("RGBA", (20, 20), (0, 255, 0, 0))
    for x in range(8, 12):
        for y in range(8, 12):
            rgba.putpixel((x, y), (240, 20, 20, 255))
    png_path = tmp_path / "cutout.png"
    rgba.save(png_path)
    loaded_png = embedding._load_rgb_image(png_path)
    assert loaded_png.mode == "RGB"
    assert loaded_png.getpixel((0, 0)) == (18, 18, 20)
    assert loaded_png.getpixel((10, 10)) == (240, 20, 20)

    # EXIF Orientation=6 (90 deg CW / 270 CCW) on a 40x20 image -> becomes 20x40 upright
    exif_img = Image.new("RGB", (40, 20), (10, 20, 200))
    exif = exif_img.getexif()
    exif[274] = 6  # Orientation tag
    jpg_path = tmp_path / "rotated.jpg"
    exif_img.save(jpg_path, exif=exif)
    loaded_jpg = embedding._load_rgb_image(jpg_path)
    assert loaded_jpg.size == (20, 40)

    # Embedding cache hit + invalidation on file change
    with embedding._QUERY_IMAGE_CACHE_LOCK:
        embedding._QUERY_IMAGE_CACHE.clear()

    call_count = 0

    def _fake_encode(images, model, processor, device, max_num_patches=None):
        nonlocal call_count
        call_count += 1
        return torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    with mock.patch("amverge.core.scenescout.embedding._load", return_value=(object(), object(), "cpu")), \
         mock.patch("amverge.core.scenescout.embedding._encode_images", side_effect=_fake_encode):
        v1 = embedding.embed_image(str(png_path), max_patches=256)
        v2 = embedding.embed_image(str(png_path), max_patches=256)
        assert call_count == 1
        assert np.allclose(v1, v2)

        # Modify file size/mtime -> cache invalidates
        Image.new("RGBA", (24, 24), (20, 20, 240, 255)).save(png_path)
        _ = embedding.embed_image(str(png_path), max_patches=256)
        assert call_count == 2


def test_daemon_search_dispatch_modes(tmp_path):
    db_path = scoutdb.create_database(str(tmp_path / "daemon.scoutdb"))
    img_path = tmp_path / "ref.png"
    Image.new("RGB", (16, 16), (10, 10, 10)).save(img_path)

    with mock.patch("amverge.core.scenescout.embedding.is_model_loaded", return_value=True), \
         mock.patch("amverge.core.scenescout.embedding.resolve_device", return_value="cpu"), \
         mock.patch("amverge.core.scenescout.search.search_hybrid", return_value=[]) as m_hyb, \
         mock.patch("amverge.core.scenescout.search.search_image", return_value=[]) as m_img, \
         mock.patch("amverge.core.scenescout.search.search_text", return_value=[]) as m_txt:
        # 1. Both text and image -> hybrid
        r1 = daemon._search({"query": "rain", "image": str(img_path), "text_weight": 0.3, "databases": [str(db_path)]}, tmp_path, "cpu")
        assert r1["status"] == "ok"
        m_hyb.assert_called_once()
        assert m_hyb.call_args.kwargs["text_weight"] == pytest.approx(0.3)

        # 2. Empty text + image -> image-only
        r2 = daemon._search({"query": "   ", "image": str(img_path), "databases": [str(db_path)]}, tmp_path, "cpu")
        assert r2["status"] == "ok"
        m_img.assert_called_once()

        # 3. Text only -> text-only
        r3 = daemon._search({"query": "sunset", "databases": [str(db_path)]}, tmp_path, "cpu")
        assert r3["status"] == "ok"
        m_txt.assert_called_once()


def test_hybrid_keep_mask_does_not_leak_unmapped_scene(tmp_path):
    db_path = scoutdb.create_database(str(tmp_path / "keep_mask_unmapped.scoutdb"))
    dim = 16
    q_text = np.zeros(dim, dtype=np.float32)
    q_text[0] = 1.0
    q_img = np.zeros(dim, dtype=np.float32)
    q_img[1] = 1.0

    vid = scoutdb.upsert_video(db_path, "ep.mkv", 1.0, status="completed", duration_ms=1_000_000)
    # 3 scenes, but vector scene_map only maps scenes 0 and 2 (omitting scene 1 -> -inf)
    vecs = np.vstack([
        _make_vec(0.8, 0.5, 2, dim),
        _make_vec(0.3, 0.4, 3, dim),
    ]).astype(np.float32)
    with scoutdb.connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO scenes (video_id, scene_index, start_time_ms, end_time_ms) VALUES (?, ?, ?, ?)",
            [
                (vid, 0, 200_000, 250_000),
                (vid, 1, 300_000, 350_000),
                (vid, 2, 400_000, 450_000),
            ],
        )
        conn.execute(
            """
            INSERT INTO video_embeddings
                (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map)
            VALUES (?, 3, 2, ?, 'float32', ?, ?)
            """,
            (vid, dim, vecs.tobytes(), np.array([0, 2], dtype=np.uint32).tobytes()),
        )
        conn.execute("UPDATE processed_videos SET scene_count = 3, status = 'completed' WHERE id = ?", (vid,))

    hits = scoutsearch.search_hybrid_vectors(
        q_text,
        q_img,
        SearchOptions(databases=[str(db_path)], top_k=10, include_thumbnails=False, skip_edges_ms=60_000),
    )
    assert [h.scene_index for h in hits] == [0, 2]
    assert all(h.scene_index != 1 for h in hits)
