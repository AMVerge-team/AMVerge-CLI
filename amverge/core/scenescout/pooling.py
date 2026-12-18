"""Pure-NumPy adaptive frame sampling, quality scoring, and multi-vector pooling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

SAMPLING_STRATEGY_ADAPTIVE_V1 = "adaptive_multivec_v1"
DEFAULT_PRESET = "balanced"
BLANK_DETAIL_THRESHOLD = 1.5

INDEXING_PRESETS: dict[str, dict[str, Any]] = {
    "instant": {
        "slot_schedule": (),
        "max_slots": 1,
        "max_vectors_schedule": (),
        "max_vectors_long": 1,
        "similarity_threshold": 0.80,
        "window_frames": 3,
    },
    "fast": {
        "slot_schedule": ((2000, 1), (6000, 2)),
        "max_slots": 3,
        "max_vectors_schedule": ((3000, 1), (8000, 2)),
        "max_vectors_long": 3,
        "similarity_threshold": 0.82,
        "window_frames": 1,
    },
    "balanced": {
        "slot_schedule": ((800, 1), (3000, 2), (7000, 3), (14000, 4)),
        "max_slots": 6,
        "max_vectors_schedule": ((3000, 2), (8000, 3)),
        "max_vectors_long": 4,
        "similarity_threshold": 0.85,
        "window_frames": 3,
    },
    "thorough": {
        "slot_schedule": ((500, 1), (1500, 2), (4000, 3), (8000, 5)),
        "max_slots": 8,
        "max_vectors_schedule": ((2000, 2), (6000, 3)),
        "max_vectors_long": 4,
        "similarity_threshold": 0.88,
        "window_frames": 3,
    },
}


@dataclass(frozen=True)
class PoolingConfig:
    """Resolved sampling & agglomerative multi-vector pooling parameters."""

    preset: str = DEFAULT_PRESET
    similarity_threshold: float = 0.85
    max_vectors_override: Optional[int] = None
    window_frames: int = 3
    dtype: str = "float16"

    def slot_count_for(self, duration_ms: int) -> int:
        spec = INDEXING_PRESETS.get(self.preset, INDEXING_PRESETS[DEFAULT_PRESET])
        dur = max(0, int(duration_ms))
        for limit_ms, count in spec["slot_schedule"]:
            if dur < limit_ms:
                return int(count)
        return int(spec["max_slots"])

    def max_vectors_for(self, duration_ms: int) -> int:
        if self.max_vectors_override is not None:
            return max(1, int(self.max_vectors_override))
        spec = INDEXING_PRESETS.get(self.preset, INDEXING_PRESETS[DEFAULT_PRESET])
        dur = max(0, int(duration_ms))
        for limit_ms, count in spec["max_vectors_schedule"]:
            if dur < limit_ms:
                return int(count)
        return int(spec["max_vectors_long"])

    def to_sampling_config(self, max_patches: int) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "preset": self.preset,
            "pooling": "agglomerative_salience_maxsim",
            "similarity_threshold": round(float(self.similarity_threshold), 4),
            "window_frames": int(self.window_frames),
            "max_patches": int(max_patches),
            "dtype": self.dtype,
        }
        if self.max_vectors_override is not None:
            cfg["max_vectors_per_scene"] = int(self.max_vectors_override)
        return cfg


def resolve_pooling_config(
    preset: Optional[str] = None,
    *,
    clustering_threshold: Optional[float] = None,
    max_vectors_per_scene: Optional[int] = None,
    dtype: str = "float16",
) -> PoolingConfig:
    """Normalize preset name and optional expert overrides into a ``PoolingConfig``."""
    norm_preset = (preset or "").strip().lower()
    if norm_preset not in INDEXING_PRESETS:
        norm_preset = DEFAULT_PRESET
    spec = INDEXING_PRESETS[norm_preset]

    threshold = float(spec["similarity_threshold"])
    if clustering_threshold is not None:
        threshold = min(0.99, max(0.50, float(clustering_threshold)))

    max_override: Optional[int] = None
    if max_vectors_per_scene is not None:
        max_override = min(8, max(1, int(max_vectors_per_scene)))

    eff_dtype = "float32" if str(dtype).strip().lower() == "float32" else "float16"
    return PoolingConfig(
        preset=norm_preset,
        similarity_threshold=threshold,
        max_vectors_override=max_override,
        window_frames=int(spec["window_frames"]),
        dtype=eff_dtype,
    )


def plan_scene_slots(
    start_ms: int,
    end_ms: int,
    cfg: PoolingConfig,
) -> list[tuple[int, int, int]]:
    """Plan ``(win_start_ms, center_ms, win_end_ms)`` sampling slots across a scene."""
    s_ms = int(start_ms)
    e_ms = max(s_ms + 1, int(end_ms))
    duration = e_ms - s_ms
    k = cfg.slot_count_for(duration)

    if k <= 1 or duration < 300:
        mid = s_ms + duration // 2
        hw = min(45, duration // 4) if (cfg.window_frames > 1 and duration >= 120) else 0
        return [(max(s_ms, mid - hw), mid, min(e_ms, mid + hw))]

    margin = min(150, int(duration * 0.10))
    trim_start = s_ms + margin
    trim_end = max(trim_start + 1, e_ms - margin)
    span = trim_end - trim_start
    centers = [int(round(trim_start + span * i / (k - 1))) for i in range(k)]

    slot_gap = span / max(1, k - 1)
    half_win = min(45, max(20, int(slot_gap // 4))) if cfg.window_frames > 1 else 0

    slots: list[tuple[int, int, int]] = []
    for c in centers:
        w_start = max(s_ms, c - half_win)
        w_end = min(e_ms, c + half_win)
        if w_end < w_start:
            w_start = w_end = c
        slots.append((w_start, c, w_end))
    return slots


def score_frame_quality(rgb_array: np.ndarray) -> tuple[float, bool]:
    """Return ``(sharpness_contrast_score, is_blank)`` using pure NumPy."""
    arr = np.asarray(rgb_array)
    if arr.ndim < 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return 0.0, True

    stride = max(1, arr.shape[1] // 320)
    sub = arr[::stride, ::stride]
    if sub.ndim == 3:
        gray = sub.mean(axis=2, dtype=np.float32)
    else:
        gray = sub.astype(np.float32, copy=False)

    h, w = gray.shape
    if h < 3 or w < 3:
        dx = float(np.abs(np.diff(gray, axis=1)).mean()) if w >= 2 else 0.0
        dy = float(np.abs(np.diff(gray, axis=0)).mean()) if h >= 2 else 0.0
        mean_grad = 0.5 * (dx + dy)
        return 0.0, bool(mean_grad < BLANK_DETAIL_THRESHOLD)

    dx = float(np.abs(np.diff(gray, axis=1)).mean())
    dy = float(np.abs(np.diff(gray, axis=0)).mean())
    mean_grad = 0.5 * (dx + dy)
    is_blank = bool(mean_grad < BLANK_DETAIL_THRESHOLD)

    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    lap_var = max(0.0, float(lap.var()))
    quality = float(gray.std()) * float(np.sqrt(lap_var))
    return quality, is_blank


_LUMA_8BIT_FORMATS = frozenset({
    "yuv420p",
    "yuvj420p",
    "yuv422p",
    "yuvj422p",
    "yuv444p",
    "yuvj444p",
    "yuv410p",
    "yuv411p",
    "yuv440p",
    "yuvj440p",
    "yuva420p",
    "yuva422p",
    "yuva444p",
    "nv12",
    "nv21",
    "gray",
    "gray8",
})

_LUMA_16BIT_SCALES: dict[str, float] = {
    # 10-bit right-aligned (0..1023)
    "yuv420p10le": 1.0 / 4.0,
    "yuv422p10le": 1.0 / 4.0,
    "yuv444p10le": 1.0 / 4.0,
    "yuva420p10le": 1.0 / 4.0,
    "yuva422p10le": 1.0 / 4.0,
    "yuva444p10le": 1.0 / 4.0,
    "gray10le": 1.0 / 4.0,
    # 12-bit right-aligned (0..4095)
    "yuv420p12le": 1.0 / 16.0,
    "yuv422p12le": 1.0 / 16.0,
    "yuv444p12le": 1.0 / 16.0,
    "gray12le": 1.0 / 16.0,
    # 16-bit & left-aligned 10-bit HW surfaces (p010le stores 10-bit in upper bits)
    "p010le": 1.0 / 256.0,
    "p016le": 1.0 / 256.0,
    "yuv420p16le": 1.0 / 256.0,
    "yuv422p16le": 1.0 / 256.0,
    "yuv444p16le": 1.0 / 256.0,
    "gray16le": 1.0 / 256.0,
}


def score_av_frame_quality(frame: Any) -> tuple[float, bool]:
    """Score a PyAV ``VideoFrame`` using its raw luma plane with zero RGB24 conversion."""
    if hasattr(frame, "planes") and hasattr(frame, "format"):
        fmt = getattr(frame.format, "name", "") or ""
        w = int(getattr(frame, "width", 0) or 0)
        h = int(getattr(frame, "height", 0) or 0)
        if w <= 0 or h <= 0:
            return 0.0, True

        planes = frame.planes
        if fmt in _LUMA_8BIT_FORMATS and len(planes) >= 1:
            plane = planes[0]
            stride_bytes = int(plane.line_size)
            buf = np.frombuffer(plane, dtype=np.uint8)
            if stride_bytes >= w and buf.size >= h * stride_bytes:
                y = buf[: h * stride_bytes].reshape(h, stride_bytes)[:, :w]
                return score_frame_quality(y)

        if fmt in _LUMA_16BIT_SCALES and len(planes) >= 1:
            plane = planes[0]
            stride_bytes = int(plane.line_size)
            row_u16 = stride_bytes // 2
            buf = np.frombuffer(plane, dtype=np.uint16)
            if stride_bytes % 2 == 0 and row_u16 >= w and buf.size >= h * row_u16:
                y = buf[: h * row_u16].reshape(h, row_u16)[:, :w]
                px_stride = max(1, w // 320)
                sub = y[::px_stride, ::px_stride].astype(np.float32) * np.float32(_LUMA_16BIT_SCALES[fmt])
                return score_frame_quality(sub)

        if hasattr(frame, "reformat"):
            if w > 320:
                gray_nd = frame.reformat(
                    width=320,
                    height=max(1, round(h * 320 / w)),
                    format="gray",
                    interpolation="FAST_BILINEAR",
                ).to_ndarray()
            else:
                gray_nd = frame.reformat(format="gray").to_ndarray()
            return score_frame_quality(gray_nd)

    return score_frame_quality(np.asarray(frame))


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize matrix rows in float32, replacing non-finite values and keeping zero rows zero."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1) if arr.size > 0 else arr.reshape(0, 0)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0).astype(np.float32, copy=False)


_l2_normalize_rows = l2_normalize_rows


def normalize_blob_if_needed(
    blob: bytes | memoryview,
    vector_count: int,
    dim: int,
    dtype: str,
) -> bytes | memoryview:
    """L2-normalize an embedding blob if any non-zero row is non-unit or non-finite."""
    if vector_count <= 0 or dim <= 0:
        return blob
    np_dtype = np.float16 if dtype == "float16" else np.float32
    arr = np.frombuffer(blob, dtype=np_dtype).reshape(vector_count, dim)
    f32 = arr if arr.dtype == np.float32 else arr.astype(np.float32)
    norms_sq = np.einsum("ij,ij->i", f32, f32)
    needs_norm = (not np.all(np.isfinite(f32))) or bool(
        np.any((norms_sq > 1e-12) & (np.abs(norms_sq - 1.0) > 0.02))
    )
    if not needs_norm:
        return blob
    normed = l2_normalize_rows(f32)
    return np.ascontiguousarray(normed, dtype=np_dtype).tobytes()


def cluster_and_pool_scene(
    embeddings: np.ndarray,
    timestamps_ms: list[int],
    qualities: list[float],
    is_blanks: list[bool],
    duration_ms: int,
    cfg: PoolingConfig,
) -> tuple[np.ndarray, int]:
    """Cluster a scene's frame embeddings and pool each cluster into chronological unit vectors.

    Returns ``(pooled_vectors_f32 [M, D], thumbnail_original_idx)``.
    """
    E_all = _l2_normalize_rows(embeddings)
    n = int(E_all.shape[0])
    if n == 0:
        raise ValueError("cluster_and_pool_scene requires at least 1 frame embedding")

    kept = [i for i in range(n) if not is_blanks[i]]
    if not kept:
        best_blank = max(range(n), key=lambda i: (float(qualities[i]), -abs(i - n // 2)))
        kept = [best_blank]

    E = E_all[kept]
    if len(kept) == 1:
        return E.astype(np.float32, copy=False), kept[0]

    def _pool_cluster(local_idxs: list[int]) -> np.ndarray:
        sub_E = E[local_idxs]
        if len(local_idxs) == 1:
            return sub_E[0]
        q = np.array([max(0.0, float(qualities[kept[j]])) for j in local_idxs], dtype=np.float32)
        med = float(np.median(q))
        if med > 1e-6:
            q_w = np.clip(q / med, 0.6, 1.4)
        else:
            q_w = np.ones_like(q)

        sim = np.clip(sub_E @ sub_E.T, 0.0, 1.0)
        density = sim.sum(axis=1)
        nov_w = 1.0 / np.maximum(density, 1e-6)
        w = q_w * nov_w
        vec = (w[:, None] * sub_E).sum(axis=0)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8 or not np.isfinite(norm):
            return sub_E[0]
        return (vec / norm).astype(np.float32, copy=False)

    clusters: list[list[int]] = [[j] for j in range(len(kept))]
    max_vecs = cfg.max_vectors_for(duration_ms)

    while len(clusters) > 1:
        centroids = np.vstack([_pool_cluster(c) for c in clusters])
        sim_mat = centroids @ centroids.T
        m = len(clusters)
        tri = np.triu(np.ones((m, m), dtype=bool), k=1)
        masked = np.where(tri, sim_mat, -np.inf)
        flat_idx = int(np.argmax(masked))
        a, b = divmod(flat_idx, m)
        best_sim = float(masked[a, b])
        if best_sim < cfg.similarity_threshold and len(clusters) <= max_vecs:
            break
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]

    clusters.sort(key=lambda c: min(timestamps_ms[kept[j]] for j in c))
    pooled = np.vstack([_pool_cluster(c) for c in clusters]).astype(np.float32, copy=False)

    dom_ci = max(
        range(len(clusters)),
        key=lambda ci: (len(clusters[ci]), max(float(qualities[kept[j]]) for j in clusters[ci]), -ci),
    )
    best_local = max(clusters[dom_ci], key=lambda j: float(qualities[kept[j]]))
    return pooled, kept[best_local]


def quantize_embeddings_fp16(matrix: np.ndarray) -> np.ndarray:
    """Safely L2-normalize finite rows in float32 and cast to contiguous float16."""
    arr = _l2_normalize_rows(matrix)
    return np.ascontiguousarray(arr, dtype=np.float16)


def pack_scene_map(scene_indices: list[int] | np.ndarray, scene_count: int) -> Optional[bytes]:
    """Serialize ``scene_index`` per vector row as ``uint32``, or ``None`` when 1:1 identity."""
    arr = np.ascontiguousarray(scene_indices, dtype=np.uint32)
    if len(arr) == scene_count and np.array_equal(arr, np.arange(scene_count, dtype=np.uint32)):
        return None
    return arr.tobytes()


def reduce_maxsim(
    raw_scores: np.ndarray,
    scene_count: int,
    scene_map_blob: Optional[bytes],
) -> np.ndarray:
    """Reduce per-vector cosine scores to per-scene MaxSim scores."""
    scores_f32 = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
    if scene_map_blob is None:
        return scores_f32[:scene_count]
    smap = np.frombuffer(scene_map_blob, dtype=np.uint32)
    out = np.full(scene_count, -np.inf, dtype=np.float32)
    np.maximum.at(out, smap, scores_f32)
    return out


def select_opening_indices(
    scene_count: int,
    scene_map_blob: Optional[bytes],
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return ``(scene_ids, first_row_indices)`` for each scene's chronological opening vector."""
    if scene_map_blob is None:
        return None
    smap = np.frombuffer(scene_map_blob, dtype=np.uint32)
    if len(smap) == 0 or scene_count <= 0:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int64)
    change = np.empty(len(smap), dtype=bool)
    change[0] = True
    change[1:] = smap[1:] != smap[:-1]
    first_rows = np.flatnonzero(change)
    return smap[first_rows], first_rows


def compute_naflex_target_size(
    width: int,
    height: int,
    max_patches: int = 256,
    patch_size: int = 16,
    eps: float = 1e-5,
) -> tuple[int, int]:
    """Return SigLIP2 NaFlex ``(target_width, target_height)`` divisible by ``patch_size``."""
    import math

    w = max(1, int(width))
    h = max(1, int(height))
    ps = max(1, int(patch_size))
    mp = max(1, int(max_patches))

    def _scaled(scale: float, size: int) -> int:
        return max(ps, int(math.ceil((size * scale) / ps) * ps))

    lo, hi = eps / 10.0, 100.0
    while (hi - lo) >= eps:
        mid = (lo + hi) * 0.5
        th = _scaled(mid, h)
        tw = _scaled(mid, w)
        if (th // ps) * (tw // ps) <= mp:
            lo = mid
        else:
            hi = mid

    return _scaled(lo, w), _scaled(lo, h)


def compute_decode_target_size(
    width: int,
    height: int,
    max_patches: int = 256,
    *,
    min_width: int = 320,
    patch_size: int = 16,
) -> tuple[int, int]:
    """Return compact even ``(width, height)`` covering SigLIP2 patches and optional thumbnail floor."""
    src_w = max(2, int(width))
    src_h = max(2, int(height))
    tw, th = compute_naflex_target_size(src_w, src_h, max_patches=max_patches, patch_size=patch_size)
    if min_width > 0 and tw < min_width and src_w > tw:
        tw = min(src_w, int(min_width))
        tw = max(2, (tw + 1) & ~1) if tw < src_w else src_w
        th = max(2, min(src_h, int(round(src_h * tw / src_w))))
        if th < src_h:
            th = max(2, (th + 1) & ~1)
    else:
        tw = min(src_w, max(2, tw & ~1))
        th = min(src_h, max(2, th & ~1))
    return int(tw), int(th)


def winning_row_for_scene(
    raw_scores: np.ndarray,
    scene_index: int,
    smap: Optional[np.ndarray],
) -> int:
    """Return the matrix row index that achieved MaxSim for ``scene_index``."""
    if smap is None:
        return int(scene_index)
    if len(smap) == 0 or len(raw_scores) == 0:
        return 0
    lo = int(np.searchsorted(smap, scene_index, side="left"))
    if lo < len(smap) and int(smap[lo]) == scene_index:
        hi = int(np.searchsorted(smap, scene_index, side="right"))
        return lo + int(np.argmax(raw_scores[lo:hi]))
    rows = np.flatnonzero(smap == scene_index)
    if rows.size == 0:
        return 0
    return int(rows[int(np.argmax(raw_scores[rows]))])


def extract_unit_vector(
    blob: bytes,
    dtype: str,
    vector_count: int,
    dim: int,
    row_idx: int,
) -> np.ndarray:
    """Extract row ``row_idx`` from a packed embedding buffer as a unit-norm float32 1D vector."""
    np_dtype = np.float16 if dtype == "float16" else np.float32
    mat = np.frombuffer(blob, dtype=np_dtype).reshape(vector_count, dim)
    vec = np.asarray(mat[row_idx], dtype=np.float32)
    vec = np.where(np.isfinite(vec), vec, 0.0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        if abs(norm - 1.0) > 1e-4:
            vec = vec / norm
    else:
        vec = np.zeros_like(vec, dtype=np.float32)
    return np.ascontiguousarray(vec, dtype=np.float32)


FrameFingerprint = tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]
THUMB_FP_SIZE: tuple[int, int] = (32, 18)


def decode_thumbnail_fingerprint(blob: Optional[bytes]) -> Optional[FrameFingerprint]:
    """Decode compressed thumbnail bytes into a normalized 32x18 RGB, luma-centered, and gradient fingerprint."""
    if not blob:
        return None
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(blob)) as img:
            resized = img.convert("RGB").resize(THUMB_FP_SIZE, Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) * np.float32(1.0 / 255.0)
    except Exception:
        return None

    rgb = np.ascontiguousarray(arr, dtype=np.float32)
    centered = (arr - np.float32(arr.mean())).reshape(-1)
    norm = float(np.linalg.norm(centered))
    centered_unit = (centered / np.float32(norm)).astype(np.float32, copy=False) if norm > 1e-4 else None

    gx = np.diff(arr, axis=1).reshape(-1)
    gy = np.diff(arr, axis=0).reshape(-1)
    grad = np.concatenate((gx, gy))
    gnorm = float(np.linalg.norm(grad))
    grad_unit = (grad / np.float32(gnorm)).astype(np.float32, copy=False) if gnorm > 1e-4 else None
    return rgb, centered_unit, grad_unit


def frame_fingerprint_similarity(fp_a: FrameFingerprint, fp_b: FrameFingerprint) -> float:
    """Blend pixel L1, 90th-percentile local pixel agreement, Pearson NCC, and edge-gradient cosine."""
    rgb_a, unit_a, grad_a = fp_a
    rgb_b, unit_b, grad_b = fp_b
    pix_diff = np.mean(np.abs(rgb_a - rgb_b), axis=-1).reshape(-1)
    l1_sim = 1.0 - float(np.mean(pix_diff))
    k = int(0.90 * (pix_diff.size - 1))
    p90_sim = 1.0 - float(np.partition(pix_diff, k)[k])
    ncc = max(0.0, float(np.dot(unit_a, unit_b))) if (unit_a is not None and unit_b is not None) else l1_sim
    grad_cos = max(0.0, float(np.dot(grad_a, grad_b))) if (grad_a is not None and grad_b is not None) else l1_sim
    return 0.25 * l1_sim + 0.25 * p90_sim + 0.25 * ncc + 0.25 * grad_cos


def frame_similarity_cutoff(similar_threshold: float) -> float:
    """Derive the Stage 2 visual frame cutoff from ``similar_threshold``."""
    return max(0.50, float(np.clip(similar_threshold, 0.50, 0.99)) - 0.05)


__all__ = [
    "BLANK_DETAIL_THRESHOLD",
    "DEFAULT_PRESET",
    "FrameFingerprint",
    "INDEXING_PRESETS",
    "PoolingConfig",
    "SAMPLING_STRATEGY_ADAPTIVE_V1",
    "THUMB_FP_SIZE",
    "cluster_and_pool_scene",
    "compute_decode_target_size",
    "compute_naflex_target_size",
    "decode_thumbnail_fingerprint",
    "extract_unit_vector",
    "frame_fingerprint_similarity",
    "frame_similarity_cutoff",
    "l2_normalize_rows",
    "normalize_blob_if_needed",
    "pack_scene_map",
    "plan_scene_slots",
    "quantize_embeddings_fp16",
    "reduce_maxsim",
    "resolve_pooling_config",
    "score_av_frame_quality",
    "score_frame_quality",
    "select_opening_indices",
    "winning_row_for_scene",
]
