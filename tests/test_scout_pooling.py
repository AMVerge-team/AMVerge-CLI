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

    # Fast mode uses zero-width exact center windows
    fast_slots = pooling.plan_scene_slots(0, 5000, pooling.resolve_pooling_config("fast"))
    assert len(fast_slots) == 3
    for ws, c, we in fast_slots:
        assert ws == c == we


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
