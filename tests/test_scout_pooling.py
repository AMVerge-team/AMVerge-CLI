"""Unit tests for Scene Scout adaptive multi-vector pooling, quality scoring, and MaxSim helpers."""

from __future__ import annotations

import numpy as np
import pytest

from amverge.core.scenescout import pooling


def _unit(seed: int, dim: int = 32) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_resolve_pooling_config_presets_and_overrides():
    default_cfg = pooling.resolve_pooling_config(None)
    assert default_cfg.preset == "balanced"
    assert default_cfg.similarity_threshold == pytest.approx(0.85)
    assert default_cfg.window_frames == 3
    assert default_cfg.dtype == "float16"

    fast_cfg = pooling.resolve_pooling_config("fast")
    assert fast_cfg.preset == "fast"
    assert fast_cfg.window_frames == 1
    assert fast_cfg.max_vectors_for(2000) == 1
    assert fast_cfg.max_vectors_for(5000) == 2
    assert fast_cfg.max_vectors_for(12000) == 3

    instant_cfg = pooling.resolve_pooling_config("instant")
    assert instant_cfg.preset == "instant"
    assert instant_cfg.window_frames == 3
    for dur in (500, 5000, 20000):
        assert instant_cfg.slot_count_for(dur) == 1
        assert instant_cfg.max_vectors_for(dur) == 1

    thorough_cfg = pooling.resolve_pooling_config(
        "THOROUGH",
        clustering_threshold=0.999,  # clamped to 0.99
        max_vectors_per_scene=20,  # clamped to 8
    )
    assert thorough_cfg.preset == "thorough"
    assert thorough_cfg.similarity_threshold == pytest.approx(0.99)
    assert thorough_cfg.max_vectors_for(500) == 8

    # Invalid preset falls back safely to balanced
    fallback = pooling.resolve_pooling_config("unknown_mode")
    assert fallback.preset == "balanced"


def test_plan_scene_slots_edge_trimming_and_non_overlapping_windows():
    cfg = pooling.resolve_pooling_config("balanced")

    # Sub-300ms flash: single midpoint slot
    flash = pooling.plan_scene_slots(1000, 1200, cfg)
    assert len(flash) == 1
    assert flash[0][1] == 1100
    assert flash[0][0] >= 1000 and flash[0][2] <= 1200

    # 3000ms scene -> 3 slots with trimmed edges and non-overlapping windows
    slots = pooling.plan_scene_slots(1000, 4000, cfg)
    assert len(slots) == 3
    assert slots[0][1] == 1150  # 1000 + 150ms margin
    assert slots[-1][1] == 3850  # 4000 - 150ms margin
    for (ws, c, we), (nws, _, _) in zip(slots, slots[1:]):
        assert ws <= c <= we
        assert we < nws
        assert (we - ws) <= 90  # half_win <= 45ms

    # Option A balanced slot schedule check
    assert [
        len(pooling.plan_scene_slots(0, dur, cfg))
        for dur in (500, 2000, 5000, 10000, 16000)
    ] == [1, 2, 3, 4, 6]

    # Fast mode uses zero-width exact center windows and Option A slot schedule
    fast_cfg = pooling.resolve_pooling_config("fast")
    assert [
        len(pooling.plan_scene_slots(0, dur, fast_cfg))
        for dur in (1500, 5000, 7000)
    ] == [1, 2, 3]
    fast_slots = pooling.plan_scene_slots(0, 5000, fast_cfg)
    assert len(fast_slots) == 2
    for ws, c, we in fast_slots:
        assert ws == c == we

    # Instant mode places 1 midpoint slot with a tight <=90ms luma-quality window
    instant_cfg = pooling.resolve_pooling_config("instant")
    for dur in (500, 5000, 20000):
        i_slots = pooling.plan_scene_slots(0, dur, instant_cfg)
        assert len(i_slots) == 1
        ws, c, we = i_slots[0]
        assert c == dur // 2
        assert (we - ws) <= 90


def test_score_frame_quality_ranks_sharp_above_blurred_and_blank():
    blank = np.full((180, 320, 3), 240, dtype=np.uint8)
    q_blank, is_blank = pooling.score_frame_quality(blank)
    assert is_blank is True
    assert q_blank == pytest.approx(0.0)

    # Sharp checkerboard-like texture vs box-blurred version
    rng = np.random.default_rng(7)
    sharp = rng.integers(20, 235, size=(180, 320, 3), dtype=np.uint8)
    blurred = (
        sharp[:-2, :-2].astype(np.float32)
        + sharp[1:-1, 1:-1].astype(np.float32)
        + sharp[2:, 2:].astype(np.float32)
    ) / 3.0
    blurred_u8 = np.clip(blurred, 0, 255).astype(np.uint8)

    q_sharp, b_sharp = pooling.score_frame_quality(sharp)
    q_blur, b_blur = pooling.score_frame_quality(blurred_u8)
    assert b_sharp is False
    assert b_blur is False
    assert q_sharp > q_blur > q_blank


def test_score_av_frame_quality_8bit_and_10bit_parity():
    import av

    blank_rgb = np.full((180, 320, 3), 240, dtype=np.uint8)
    rng = np.random.default_rng(7)
    sharp_rgb = rng.integers(20, 235, size=(180, 320, 3), dtype=np.uint8)
    blurred_f = (
        sharp_rgb[:-2, :-2].astype(np.float32)
        + sharp_rgb[1:-1, 1:-1].astype(np.float32)
        + sharp_rgb[2:, 2:].astype(np.float32)
    ) / 3.0
    blur_rgb = np.zeros_like(sharp_rgb)
    blur_rgb[1:-1, 1:-1] = np.clip(blurred_f, 0, 255).astype(np.uint8)

    blank_src = av.VideoFrame.from_ndarray(blank_rgb, format="rgb24")
    sharp_src = av.VideoFrame.from_ndarray(sharp_rgb, format="rgb24")
    blur_src = av.VideoFrame.from_ndarray(blur_rgb, format="rgb24")

    scores: dict[str, tuple[float, bool]] = {}
    for fmt in ("yuv420p", "yuv420p10le", "p010le"):
        qb, bb = pooling.score_av_frame_quality(blank_src.reformat(format=fmt))
        qs, bs = pooling.score_av_frame_quality(sharp_src.reformat(format=fmt))
        ql, bl = pooling.score_av_frame_quality(blur_src.reformat(format=fmt))
        assert bb is True
        assert qb == pytest.approx(0.0, abs=1e-4)
        assert bs is False
        assert bl is False
        assert qs > ql > qb
        scores[fmt] = (qs, ql)

    ref_s, ref_l = scores["yuv420p"]
    for fmt in ("yuv420p10le", "p010le"):
        qs, ql = scores[fmt]
        assert qs == pytest.approx(ref_s, rel=0.05)
        assert ql == pytest.approx(ref_l, rel=0.05)


def test_cluster_and_pool_scene_static_dynamic_aba_and_blank_fallback():
    cfg = pooling.resolve_pooling_config("balanced")
    base = _unit(1, dim=64)

    # 1. Static scene collapses to 1 pooled unit vector; thumbnail from dominant cluster
    static_frames = np.vstack([
        base + 0.02 * _unit(10, dim=64),
        base + 0.02 * _unit(11, dim=64),
        base + 0.02 * _unit(12, dim=64),
    ])
    pooled, thumb_idx = pooling.cluster_and_pool_scene(
        static_frames,
        [100, 500, 900],
        [50.0, 200.0, 80.0],
        [False, False, False],
        duration_ms=2000,
        cfg=cfg,
    )
    assert pooled.shape == (1, 64)
    assert np.linalg.norm(pooled[0]) == pytest.approx(1.0, abs=1e-5)
    assert thumb_idx == 1

    # 2. A -> B -> A motion merges both A beats into one cluster & preserves chronological order
    #    Use orthogonal basis vectors so cosine sim between A and B is ~0
    a = np.zeros(64, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(64, dtype=np.float32)
    b[1] = 1.0
    aba_frames = np.vstack([a, b, a * 0.99 + _unit(3, dim=64) * 0.05])
    pooled_aba, thumb_aba = pooling.cluster_and_pool_scene(
        aba_frames,
        [200, 1200, 2200],
        [90.0, 500.0, 120.0],
        [False, False, False],
        duration_ms=2500,
        cfg=cfg,
    )
    assert pooled_aba.shape == (2, 64)
    # Chronological order: cluster 0 (min ts 200) is A, cluster 1 (ts 1200) is B
    assert float(pooled_aba[0] @ a) > 0.95
    assert float(pooled_aba[1] @ b) > 0.95
    # Dominant cluster has 2 frames (A), sharpest in A is index 2 (quality 120 > 90)
    assert thumb_aba == 2

    # 3. Blank frame filtering + all-blank fallback
    mixed = np.vstack([b, a, a])
    pooled_mixed, thumb_mixed = pooling.cluster_and_pool_scene(
        mixed,
        [100, 500, 900],
        [10.0, 80.0, 95.0],
        [True, False, False],
        duration_ms=1500,
        cfg=cfg,
    )
    assert pooled_mixed.shape == (1, 64)
    assert float(pooled_mixed[0] @ a) > 0.99
    assert thumb_mixed == 2

    all_blank_pooled, all_blank_thumb = pooling.cluster_and_pool_scene(
        np.vstack([a, b]),
        [100, 500],
        [5.0, 12.0],
        [True, True],
        duration_ms=1000,
        cfg=cfg,
    )
    assert all_blank_pooled.shape == (1, 64)
    assert all_blank_thumb == 1


def test_quantize_fp16_and_maxsim_opening_helpers():
    raw = np.array(
        [
            [3.0, 4.0, 0.0, 0.0],
            [np.nan, 1.0, np.inf, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    q16 = pooling.quantize_embeddings_fp16(raw)
    assert q16.dtype == np.float16
    assert np.all(np.isfinite(q16))
    assert float(np.linalg.norm(q16[0].astype(np.float32))) == pytest.approx(1.0, abs=1e-3)
    assert float(np.linalg.norm(q16[1].astype(np.float32))) == pytest.approx(1.0, abs=1e-3)
    assert np.all(q16[2] == 0.0)

    # 1:1 identity packs to None
    assert pooling.pack_scene_map([0, 1, 2], 3) is None
    # Multi-vector packs to uint32
    smap = pooling.pack_scene_map([0, 0, 1, 2, 2, 2], 3)
    assert smap is not None
    assert len(smap) == 6 * 4

    raw_scores = np.array([0.2, 0.85, 0.4, 0.1, 0.92, 0.3], dtype=np.float32)
    max_scores = pooling.reduce_maxsim(raw_scores, 3, smap)
    assert max_scores.tolist() == pytest.approx([0.85, 0.4, 0.92])

    scene_ids, first_rows = pooling.select_opening_indices(3, smap)
    assert scene_ids.tolist() == [0, 1, 2]
    assert first_rows.tolist() == [0, 2, 3]


def test_multivec_maxsim_search_and_flow_opening_beat(tmp_path, monkeypatch):
    from amverge.core.scenescout import db as scoutdb
    from amverge.core.scenescout import search as scoutsearch
    from amverge.core.scenescout.types import SearchOptions

    db_file = scoutdb.create_database("multivec_flow", root=tmp_path)
    dim = 16
    v_open = np.zeros(dim, dtype=np.float32)
    v_open[0] = 1.0
    v_late = np.zeros(dim, dtype=np.float32)
    v_late[1] = 1.0
    v_other = np.zeros(dim, dtype=np.float32)
    v_other[2] = 1.0

    # Scene 0: opens on v_other, transitions to v_late (chronological: [v_other, v_late])
    # Scene 1: opens on v_late, transitions to v_other (chronological: [v_late, v_other])
    vid = scoutdb.upsert_video(db_file, "D:/Anime/ep1.mkv", 1.0, status="completed")
    vectors = np.vstack([v_other, v_late, v_late, v_other])
    scoutdb.insert_video_scenes(
        db_file,
        vid,
        [(0, 3000), (3000, 6000)],
        vectors,
        scene_map=[0, 0, 1, 1],
    )
    scoutdb.mark_video_complete(db_file, vid)

    # Normal MaxSim search for v_late scores 1.0 on BOTH scenes
    hits_maxsim = scoutsearch.search(v_late, SearchOptions(databases=[str(db_file)], include_thumbnails=False))
    assert len(hits_maxsim) == 2
    assert hits_maxsim[0].score == pytest.approx(1.0, abs=1e-3)
    assert hits_maxsim[1].score == pytest.approx(1.0, abs=1e-3)

    # Visual-only search_flow scores ONLY opening beat (cluster 0): Scene 1 wins (1.0 vs 0.0)
    monkeypatch.setattr(
        scoutsearch.scoutmotion,
        "measure_clip",
        lambda *_a, **_kw: {"start": {}, "end": {}, "lastFrame": np.zeros((16, 16, 3), dtype=np.uint8)},
    )
    monkeypatch.setattr(scoutsearch.scoutmotion, "scene_tags", lambda s, e: {"start": {}, "end": {}})
    monkeypatch.setattr(
        "amverge.core.scenescout.embedding.embed_frames",
        lambda *_a, **_kw: v_late.reshape(1, -1),
    )
    monkeypatch.setattr(
        "amverge.core.scenescout.embedding.embed_text",
        lambda *_a, **_kw: v_late,
    )

    flow_hits, _ = scoutsearch.search_flow(
        "clip.mp4",
        SearchOptions(databases=[str(db_file)], include_thumbnails=False),
    )
    assert len(flow_hits) == 2
    assert flow_hits[0].scene_index == 1
    assert flow_hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert flow_hits[1].scene_index == 0
    assert flow_hits[1].score == pytest.approx(0.0, abs=1e-3)

    # Text-guided search_flow uses full MaxSim across all clusters
    text_flow_hits, _ = scoutsearch.search_flow(
        "clip.mp4",
        SearchOptions(databases=[str(db_file)], include_thumbnails=False),
        text="find late beat",
    )
    assert text_flow_hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert text_flow_hits[1].score == pytest.approx(1.0, abs=1e-3)


def test_adaptive_sampling_and_index_video_multibeat_e2e(tmp_path, monkeypatch):
    import sqlite3
    import av
    from amverge.core.scenescout import db as scoutdb
    from amverge.core.scenescout import indexing
    from amverge.core.scenescout import sampling
    from amverge.core.scenescout import search as scoutsearch
    from amverge.core.scenescout.types import SearchOptions

    # Build a synthetic 24fps, 96-frame (4000ms) video with 2 scenes:
    # Scene 0 (0..2000ms, frames 0..47): red texture in first half, blue texture in second half
    # Scene 1 (2000..4000ms, frames 48..95): steady green texture throughout
    video_path = tmp_path / "multibeat.mp4"
    fps = 24
    width, height = 160, 90
    rng = np.random.default_rng(123)
    tex = rng.integers(0, 60, (height, width, 3), dtype=np.uint8)

    with av.open(str(video_path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "10", "x264-params": "keyint=24:min-keyint=24:scenecut=0"}
        for idx in range(96):
            frame = tex.copy()
            if idx < 24:
                frame[:, :, 0] += 180  # Red opening beat
            elif idx < 48:
                frame[:, :, 2] += 180  # Blue late beat
            else:
                frame[:, :, 1] += 180  # Green steady scene
            for pkt in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    # Mock embed_frames to map dominant RGB color channel to orthogonal 8-dim unit vector
    def fake_embed_frames(frames, **_kw):
        out = []
        for f in frames:
            means = f.mean(axis=(0, 1))
            dom = int(np.argmax(means))
            v = np.zeros(8, dtype=np.float32)
            v[dom] = 1.0
            out.append(v)
        return np.vstack(out)

    monkeypatch.setattr("amverge.core.scenescout.embedding.embed_frames", fake_embed_frames)
    monkeypatch.setattr("amverge.core.scenescout.embedding.is_model_loaded", lambda: True)

    db_file = scoutdb.create_database("e2e_multibeat", root=tmp_path)
    written = indexing.index_video(
        db_file,
        video_path,
        scenes=[(0, 2000), (2000, 4000)],
        indexing_quality="balanced",
        batch_size=4,
        generate_thumbnails=True,
    )
    assert written == 2

    with sqlite3.connect(str(db_file)) as conn:
        ve = conn.execute(
            "SELECT scene_count, vector_count, dim, dtype, scene_map FROM video_embeddings"
        ).fetchone()
        assert ve[0] == 2
        assert ve[1] == 3  # Scene 0 split into 2 vectors (Red + Blue); Scene 1 collapsed to 1 (Green)
        assert ve[2] == 8
        assert ve[3] == "float16"
        assert np.frombuffer(ve[4], dtype=np.uint32).tolist() == [0, 0, 1]

        strat, cfg_json = conn.execute(
            "SELECT sampling_strategy, sampling_config FROM preprocessing_configs LIMIT 1"
        ).fetchone()
        assert strat == pooling.SAMPLING_STRATEGY_ADAPTIVE_V1
        assert '"preset":"balanced"' in cfg_json

    # Querying for Blue (dim 2) MUST find Scene 0 (late beat that old single-frame missed!)
    q_blue = np.zeros(8, dtype=np.float32)
    q_blue[2] = 1.0
    hits = scoutsearch.search(q_blue, SearchOptions(databases=[str(db_file)], include_thumbnails=True))
    assert hits[0].scene_index == 0
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert hits[0].thumbnail_b64 is not None

    # Verify sample_scene_frames_adaptive handles fast preset (window_frames=1) too
    bundles = sampling.sample_scene_frames_adaptive(
        video_path,
        [(0, 2000), (2000, 4000)],
        pooling_config=pooling.resolve_pooling_config("fast"),
    )
    assert len(bundles) == 2
    assert len(bundles[0][3]) == 2  # fast: 2 slots for 2000ms scene

    # Verify instant preset indexes 1 midpoint vector per scene with 1:1 scene_map (NULL)
    instant_db = scoutdb.create_database("e2e_instant", root=tmp_path)
    written_instant = indexing.index_video(
        instant_db,
        video_path,
        scenes=[(0, 2000), (2000, 4000)],
        indexing_quality="instant",
        batch_size=4,
        generate_thumbnails=False,
    )
    assert written_instant == 2
    with sqlite3.connect(str(instant_db)) as conn:
        ve_i = conn.execute(
            "SELECT scene_count, vector_count, scene_map FROM video_embeddings"
        ).fetchone()
        assert ve_i[0] == 2
        assert ve_i[1] == 2
        assert ve_i[2] is None
        cfg_i = conn.execute(
            "SELECT sampling_config FROM preprocessing_configs LIMIT 1"
        ).fetchone()[0]
        assert '"preset":"instant"' in cfg_i


def test_adaptive_background_embedder_exact_batching_and_async_thumbnails(monkeypatch):
    from amverge.core.scenescout import indexing

    recorded_batches: list[int] = []

    def fake_embed_frames(frames, **_kw):
        recorded_batches.append(len(frames))
        out = []
        for f in frames:
            v = np.zeros(8, dtype=np.float32)
            v[int(f[0, 0, 0]) % 8] = 1.0
            out.append(v)
        return np.vstack(out)

    monkeypatch.setattr("amverge.core.scenescout.embedding.embed_frames", fake_embed_frames)

    cfg = pooling.resolve_pooling_config("balanced")
    emb = indexing._AdaptiveBackgroundEmbedder(
        device="cpu",
        max_patches=256,
        batch_size=4,
        pooling_config=cfg,
        generate_thumbnails=True,
    )

    counts = [3, 2, 3, 2, 1]
    for s_idx, cnt in enumerate(counts):
        frames = [np.full((36, 64, 3), 20 + s_idx * 10 + j, dtype=np.uint8) for j in range(cnt)]
        emb.add_scene(
            scene_idx=s_idx,
            duration_ms=2500,
            timestamps=[100 + j * 400 for j in range(cnt)],
            frames=frames,
            qualities=[100.0 + j for j in range(cnt)],
            is_blanks=[False] * cnt,
        )

    vecs, smap, thumbs = emb.finish(len(counts), lambda *_a: None)
    assert recorded_batches == [4, 4, 3]
    assert len(thumbs) == 5
    assert all(t is not None and t[:4] == b"RIFF" and t[8:12] == b"WEBP" for t in thumbs)
    assert vecs.shape[1] == 8
    assert sorted(set(smap.tolist())) == [0, 1, 2, 3, 4]


def test_naflex_target_size_and_batch_preprocess_fast_parity():
    import torch
    from PIL import Image
    from transformers.models.siglip2.image_processing_siglip2 import (
        Siglip2ImageProcessor,
        get_image_size_for_max_num_patches,
    )

    from amverge.core.scenescout.embedding import _batch_preprocess_fast

    for w, h in ((1920, 1080), (1280, 720), (1440, 1080), (1080, 1920), (640, 480)):
        for mp in (128, 256, 512):
            got_w, got_h = pooling.compute_naflex_target_size(w, h, max_patches=mp, patch_size=16)
            hf_h, hf_w = get_image_size_for_max_num_patches(h, w, 16, mp)
            assert (got_w, got_h) == (hf_w, hf_h)

            dw, dh = pooling.compute_decode_target_size(w, h, max_patches=mp, min_width=320)
            assert dw <= w and dh <= h
            assert dw % 2 == 0 and dh % 2 == 0

    class _DummyProcessor:
        image_processor = Siglip2ImageProcessor()

        def __call__(self, images, return_tensors="pt", max_num_patches=256):
            return self.image_processor(images=images, return_tensors=return_tensors, max_num_patches=max_num_patches)

    proc = _DummyProcessor()
    rng = np.random.default_rng(19)
    # Exact-size inputs (1080p -> 336x192) should match HF Siglip2ImageProcessor to float32 rounding
    frames_exact = [rng.integers(0, 256, (192, 336, 3), dtype=np.uint8) for _ in range(3)]
    ref = proc([Image.fromarray(f) for f in frames_exact], return_tensors="pt", max_num_patches=256)
    fast = _batch_preprocess_fast(frames_exact, proc, 256, "cpu", torch.float32)
    assert fast is not None
    assert torch.equal(ref["pixel_attention_mask"], fast["pixel_attention_mask"])
    assert torch.equal(ref["spatial_shapes"], fast["spatial_shapes"])
    assert float((ref["pixel_values"] - fast["pixel_values"]).abs().max().item()) < 1e-5

    # Mixed resolution list safely returns None (falls back to HuggingFace processor)
    assert _batch_preprocess_fast([frames_exact[0], frames_exact[1][:160]], proc, 256, "cpu", torch.float32) is None
