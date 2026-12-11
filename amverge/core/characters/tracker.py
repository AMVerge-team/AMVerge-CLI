from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .detector import box_iou


@dataclass(frozen=True)
class TrackerParams:
    """Within-scene head tracker parameters (AutoScene `TrackerParams::anime`)."""

    stride: int = 6
    max_gap: int = 10
    min_iou: float = 0.20
    reach: float = 1.2
    reach_gap: int = 2
    max_size_ratio: float = 1.6
    min_cos_reach: float = 0.42
    min_cos_near: float = 0.28
    min_cos_far: float = 0.62
    min_quality_far: float = 0.50
    min_track_quality: float = 0.05

    @classmethod
    def anime(cls) -> "TrackerParams":
        return cls()

    @classmethod
    def fast(cls) -> "TrackerParams":
        """Sparse sampling preset for fast mode (3-5 frames per scene)."""
        return cls(
            stride=1,
            max_gap=4,
            min_iou=0.15,
            reach=1.2,
            reach_gap=2,
            max_size_ratio=1.8,
            min_cos_reach=0.42,
            min_cos_near=0.28,
            min_cos_far=0.58,
            min_quality_far=0.30,
            min_track_quality=0.05,
        )


@dataclass
class Observation:
    """A single detected and embedded head in one frame."""

    frame: int
    bbox: tuple[float, float, float, float]  # normalized [0, 1] x1, y1, x2, y2
    score: float
    norm: float
    quality: float
    embedding: np.ndarray  # unit-length float32
    thumb_rgb: Optional[np.ndarray] = field(default=None, repr=False)
    has_face: bool = False
    is_implied: bool = False

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    def clarity_key(self) -> tuple[float, float, int]:
        face_bonus = 0.35 if self.has_face else 0.0
        return (self.quality + face_bonus, self.height, self.frame)


@dataclass
class Track:
    """A tracked character head within a single scene."""

    start_frame: int
    end_frame: int
    seen_frames: list[int]
    dets: list[Observation]
    embedding: np.ndarray
    quality: float
    face_scale: float
    best_obs: Observation
    is_implied: bool = False


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _center(b: Sequence[float]) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _shifted(b: Sequence[float], dx: float, dy: float) -> tuple[float, float, float, float]:
    return (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)


def _readable(o: Observation) -> bool:
    if not math.isfinite(o.quality):
        return False
    if not all(math.isfinite(v) for v in o.bbox):
        return False
    return bool(np.all(np.isfinite(o.embedding)))


class _OpenTrack:
    def __init__(self, obs: Observation) -> None:
        self.obs: list[Observation] = []
        self.sum: np.ndarray = np.zeros_like(obs.embedding, dtype=np.float32)
        self.mean: np.ndarray = np.zeros_like(obs.embedding, dtype=np.float32)
        self.last_frame: int = 0
        self.last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.velocity: Optional[tuple[float, float]] = None
        self.best_quality: float = 0.0
        self.push(obs)

    def push(self, obs: Observation) -> None:
        w = max(obs.quality, 0.02)
        self.sum = self.sum + w * obs.embedding
        n = max(float(np.linalg.norm(self.sum)), 1e-6)
        self.mean = (self.sum / n).astype(np.float32)
        if self.obs:
            frames = max(1, obs.frame - self.last_frame)
            x0, y0 = _center(self.last_bbox)
            x1, y1 = _center(obs.bbox)
            self.velocity = ((x1 - x0) / frames, (y1 - y0) / frames)
        self.last_frame = obs.frame
        self.last_bbox = obs.bbox
        self.best_quality = max(self.best_quality, obs.quality)
        self.obs.append(obs)

    def predicted(self, frame: int) -> tuple[float, float, float, float]:
        frames = float(max(0, frame - self.last_frame))
        if self.velocity is None:
            return self.last_bbox
        vx, vy = self.velocity
        return _shifted(self.last_bbox, vx * frames, vy * frames)

    def within_reach(self, bbox: Sequence[float], frame: int, params: TrackerParams) -> bool:
        gap = max(0, frame - self.last_frame) // max(1, params.stride)
        max_gap = params.reach_gap if self.velocity is not None else 1
        if gap == 0 or gap > max_gap:
            return False
        w = self.last_bbox[2] - self.last_bbox[0]
        h = self.last_bbox[3] - self.last_bbox[1]
        ratio = (bbox[3] - bbox[1]) / max(h, 1e-6)
        if not (1.0 / params.max_size_ratio <= ratio <= params.max_size_ratio):
            return False
        px, py = _center(self.predicted(frame))
        x, y = _center(bbox)
        reach = params.reach * float(gap)
        return abs(x - px) <= reach * w and abs(y - py) <= reach * h

    def finish(self, shot_end: int, stride: int) -> Track:
        qs = sorted((o.quality for o in self.obs), reverse=True)
        top_qs = qs[: min(len(qs), 3)]
        quality = float(sum(top_qs) / len(top_qs))

        # Pool only the top-K (K=5) highest-quality observations (preferring frontal
        # faces when available) so blurry or profile frames don't dilute the track.
        face_obs = [o for o in self.obs if o.has_face]
        pool_candidates = face_obs if face_obs else self.obs
        top_obs = sorted(pool_candidates, key=lambda o: o.quality, reverse=True)[:5]

        # Quality^2 weighted embedding so the clearest views dominate.
        emb_sum = np.zeros_like(self.sum, dtype=np.float32)
        total_w = 0.0
        for o in top_obs:
            w = o.quality * o.quality
            total_w += w
            emb_sum = emb_sum + w * o.embedding
        if total_w < 1e-4:
            emb_sum = self.sum.copy()
        n = max(float(np.linalg.norm(emb_sum)), 1e-6)
        embedding = (emb_sum / n).astype(np.float32)

        best = max(self.obs, key=lambda o: o.clarity_key())
        heights = sorted((o.height for o in self.obs), reverse=True)
        top_hs = heights[: min(len(heights), 3)]
        face_scale = float(sum(top_hs) / len(top_hs))

        start = self.obs[0].frame
        end = min(self.last_frame + max(1, stride), max(shot_end, self.last_frame + 1))
        seen = sorted({o.frame for o in self.obs})
        return Track(
            start_frame=start,
            end_frame=end,
            seen_frames=seen,
            dets=list(self.obs),
            embedding=embedding,
            quality=quality,
            face_scale=face_scale,
            best_obs=best,
            is_implied=all(o.is_implied for o in self.obs),
        )


def track_scene(
    shot_start: int,
    shot_end: int,
    samples: Sequence[tuple[int, Sequence[Observation]]],
    params: TrackerParams = TrackerParams.anime(),
) -> list[Track]:
    """Link observations within a single scene into tracks.

    Exact port of AutoScene's `track_shot`:
    - `near`: gap <= max_gap, overlap >= min_iou, cos >= min_cos_near
    - `moving`: cos >= min_cos_reach and within_reach(bbox, frame)
    - `far`: cos >= min_cos_far, obs quality >= min_quality_far, track best_quality >= min_quality_far
    """
    dim: Optional[int] = None
    for _, obs_list in samples:
        for o in obs_list:
            if _readable(o):
                dim = int(o.embedding.shape[0])
                break
        if dim is not None:
            break

    open_tracks: list[_OpenTrack] = []
    for frame, raw_obs in samples:
        obs = [o for o in raw_obs if _readable(o) and int(o.embedding.shape[0]) == dim]
        pairs: list[tuple[float, int, int]] = []
        for oi, o in enumerate(obs):
            for ti, t in enumerate(open_tracks):
                gap = max(0, frame - t.last_frame) // max(1, params.stride)
                cos = _cosine(o.embedding, t.mean)
                overlap = max(box_iou(o.bbox, t.predicted(frame)), box_iou(o.bbox, t.last_bbox))
                near = gap <= params.max_gap and overlap >= params.min_iou and cos >= params.min_cos_near
                moving = cos >= params.min_cos_reach and t.within_reach(o.bbox, frame, params)
                far = (
                    cos >= params.min_cos_far
                    and o.quality >= params.min_quality_far
                    and t.best_quality >= params.min_quality_far
                )
                if near or moving or far:
                    if gap > params.max_gap:
                        place = 0.0
                    else:
                        place = max(overlap, 0.2 if moving else 0.0)
                    pairs.append((cos + place, oi, ti))

        pairs.sort(key=lambda x: x[0], reverse=True)
        target: list[Optional[int]] = [None] * len(obs)
        taken = [False] * len(open_tracks)
        for _, oi, ti in pairs:
            if target[oi] is None and not taken[ti]:
                target[oi] = ti
                taken[ti] = True

        for o, ti in zip(obs, target):
            if ti is not None:
                open_tracks[ti].push(o)
            else:
                open_tracks.append(_OpenTrack(o))

    tracks = [
        t.finish(shot_end, params.stride)
        for t in open_tracks
        if t.best_quality >= params.min_track_quality
    ]
    tracks.sort(key=lambda t: (t.start_frame, t.end_frame))
    return tracks
