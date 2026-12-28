from __future__ import annotations

import math
import os
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

from .cluster import ClusterParams, TrackInput, cluster_tracks
from .detector import AnimeDetector, DetectorParams, face_overlaps_head
from .embedder import (
    CROP_SCALE,
    CROP_SIZE,
    NORM_FLOOR,
    NORM_FULL,
    CcipEmbedder,
    DinoReIdEmbedder,
    compute_clarity,
    crop_head,
    crop_portrait,
)
from .registry import ensure_models, get_model_path, is_model_downloaded
from .store import CharacterStore, make_scene_key
from .tracker import Observation, Track, TrackerParams, track_scene

DECODE_MAX_W = 1280
DECODE_MAX_H = 720
THUMB_SIZE = 224
LIVE_THUMB_SIZE = 128
LIVE_PREVIEW_MIN_QUALITY = 0.35
LIVE_PREVIEW_IMMEDIATE_COUNT = 6
LIVE_PREVIEW_INTERVAL_SEC = 0.25
THUMB_CONTEXT = 2.0
FULL_STRIDE = 6


@dataclass(frozen=True)
class ComputeBudget:
    device: str
    vram_gb: Optional[float]
    ram_gb: float
    decode_chunk_scenes: int
    yolo_batch_size: int
    embed_batch_size: int


def _detect_system_ram_gb() -> float:
    if os.name == "nt":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / (1024.0 ** 3)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return float(pages * page_size) / (1024.0 ** 3)
    except Exception:
        pass
    return 8.0


def _detect_vram_gb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            return float(max(free_bytes, total_bytes * 0.5)) / (1024.0 ** 3)
    except Exception:
        pass
    return None


def detect_compute_budget(providers: Optional[Sequence[str]] = None) -> ComputeBudget:
    ram_gb = _detect_system_ram_gb()
    vram_gb = _detect_vram_gb()
    active_providers = list(providers) if providers is not None else []
    uses_cuda = "CUDAExecutionProvider" in active_providers
    uses_rocm = "ROCMExecutionProvider" in active_providers
    uses_dml = "DmlExecutionProvider" in active_providers
    uses_coreml = "CoreMLExecutionProvider" in active_providers

    if uses_cuda or uses_rocm:
        dev_label = "rocm" if uses_rocm and not uses_cuda else "cuda"
        if vram_gb is None:
            # onnx-only gpu install without torch: use conservative gpu batching instead of cpu=1
            return ComputeBudget(dev_label, None, ram_gb, decode_chunk_scenes=16, yolo_batch_size=8, embed_batch_size=16)
        if vram_gb >= 8.0:
            return ComputeBudget(dev_label, vram_gb, ram_gb, decode_chunk_scenes=32, yolo_batch_size=16, embed_batch_size=32)
        if vram_gb >= 4.0:
            return ComputeBudget(dev_label, vram_gb, ram_gb, decode_chunk_scenes=20, yolo_batch_size=8, embed_batch_size=16)
        return ComputeBudget(dev_label, vram_gb, ram_gb, decode_chunk_scenes=12, yolo_batch_size=4, embed_batch_size=8)

    if uses_dml:
        if ram_gb >= 24.0:
            return ComputeBudget("directml", vram_gb, ram_gb, decode_chunk_scenes=24, yolo_batch_size=8, embed_batch_size=16)
        return ComputeBudget("directml", vram_gb, ram_gb, decode_chunk_scenes=16, yolo_batch_size=4, embed_batch_size=12)

    if uses_coreml:
        if ram_gb >= 24.0:
            return ComputeBudget("coreml", vram_gb, ram_gb, decode_chunk_scenes=24, yolo_batch_size=8, embed_batch_size=16)
        return ComputeBudget("coreml", vram_gb, ram_gb, decode_chunk_scenes=16, yolo_batch_size=4, embed_batch_size=12)

    if ram_gb >= 24.0:
        return ComputeBudget("cpu", vram_gb, ram_gb, decode_chunk_scenes=8, yolo_batch_size=1, embed_batch_size=8)
    if ram_gb >= 12.0:
        return ComputeBudget("cpu", vram_gb, ram_gb, decode_chunk_scenes=6, yolo_batch_size=1, embed_batch_size=8)
    return ComputeBudget("cpu", vram_gb, ram_gb, decode_chunk_scenes=4, yolo_batch_size=1, embed_batch_size=4)


def sample_scene_timestamps(
    start_sec: float,
    end_sec: float,
    mode: str = "fast",
    fps: float = 24.0,
) -> list[float]:
    """Compute timestamps (seconds) to sample inside `[start_sec, end_sec]`.

    - `fast`: 3 frames (20%, 50%, 80%) for short scenes (<= 3s), 5 frames
      (15%, 32%, 50%, 68%, 85%) for longer scenes (> 3s).
    - `full`: every `stride=6` frames across `[start_sec, end_sec]`.
    """
    duration = max(0.0, float(end_sec) - float(start_sec))
    if duration <= 1e-4:
        return [float(start_sec)]

    if mode == "full":
        eff_fps = fps if fps and fps > 0.0 else 24.0
        step = FULL_STRIDE / eff_fps
        count = max(1, int(math.floor(duration / step)))
        ts = [start_sec + i * step for i in range(count)]
        if not ts:
            ts = [start_sec + duration * 0.5]
        return [min(end_sec, max(start_sec, t)) for t in ts]

    # fast mode: 3 frames for short scenes (<=3s), 5 frames for longer scenes (>3s)
    fracs = [0.15, 0.32, 0.50, 0.68, 0.85] if duration > 3.0 else [0.20, 0.50, 0.80]
    return [start_sec + duration * f for f in fracs]


def _fit_decode_size(w: int, h: int, max_w: int = DECODE_MAX_W, max_h: int = DECODE_MAX_H) -> tuple[int, int]:
    if w <= max_w and h <= max_h:
        return w, h
    scale = min(max_w / float(w), max_h / float(h))
    nw = max(4, (int(round(w * scale)) // 4) * 4)
    nh = max(4, (int(round(h * scale)) // 4) * 4)
    return nw, nh


def _resize_frame_if_needed(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    nw, nh = _fit_decode_size(w, h)
    if (nw, nh) == (w, h):
        return rgb
    return np.asarray(
        Image.fromarray(rgb, mode="RGB").resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


_NVDEC_CODECS = frozenset({"h264", "hevc", "av1", "vp9", "vp8", "mpeg2video", "mpeg4"})


def _close_pyav_container(container: Any, stream: Any = None) -> None:
    """Drain frame-threaded PyAV decoders before closing to prevent PyAV 17.1+ deadlocks."""
    if stream is not None:
        try:
            for _ in stream.codec_context.decode(None):
                pass
        except Exception:
            pass
    if container is not None:
        try:
            container.close()
        except Exception:
            pass


def _stream_start_offset_sec(stream: Any, time_base: float) -> float:
    start_pts = getattr(stream, "start_time", None)
    if start_pts is not None and start_pts > 0 and time_base > 0.0:
        return float(start_pts * time_base)
    return 0.0


def _normalize_nelux_frames(arr: np.ndarray) -> np.ndarray:
    """Normalize Nelux frame arrays (including 10-bit full-range uint16) to uint8 RGB."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        # nelux returns >8-bit frames as full-range uint16 (0..65535); high byte matches 8-bit rgb
        return (arr >> 8).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        clean = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        if clean.size > 0 and float(np.max(clean)) <= 1.0:
            clean = clean * 255.0
        return np.clip(clean, 0.0, 255.0).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _probe_nvdec_compatible(video_path: str) -> bool:
    """Return True if the video codec and bit depth are supported by NVDEC."""
    try:
        import av

        container = av.open(video_path)
        try:
            if not container.streams.video:
                return False
            ctx = container.streams.video[0].codec_context
            codec_name = (ctx.name or "").lower()
            if codec_name not in _NVDEC_CODECS:
                return False
            pix_fmt = (ctx.pix_fmt or "").lower()
            bits = getattr(ctx, "bits_per_raw_sample", 0) or 0
            high_bit_depth = any(tag in pix_fmt for tag in ("10", "12", "16", "p010", "p016")) or int(bits) > 8
            if codec_name == "h264" and high_bit_depth:
                return False
            return True
        finally:
            container.close()
    except Exception:
        return False


def _release_nelux_reader(reader: Any) -> None:
    if reader is None:
        return
    close_fn = getattr(reader, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _read_frames_pyav(video_path: str, timestamps: Sequence[float]) -> tuple[list[tuple[int, np.ndarray]], float]:
    import av

    frames: list[tuple[int, np.ndarray]] = []
    fps = 24.0
    container = av.open(video_path)
    stream = None
    try:
        if not container.streams.video:
            return [], fps
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = max(1, min(4, (os.cpu_count() or 4) // 2))
        if stream.average_rate:
            fps = float(stream.average_rate)
        time_base = float(stream.time_base) if stream.time_base else (1.0 / fps)
        start_offset = _stream_start_offset_sec(stream, time_base)

        for idx, ts in enumerate(timestamps):
            target_sec = ts + start_offset
            target_pts = max(0, int(target_sec / time_base)) if time_base > 0 else 0
            try:
                container.seek(target_pts, stream=stream, any_frame=False, backward=True)
            except Exception:
                pass
            chosen: Optional[np.ndarray] = None
            frame_idx = int(round(ts * fps))
            for frame in container.decode(stream):
                f_ts = (float(frame.pts * time_base) - start_offset) if frame.pts is not None else ts
                if f_ts >= ts - (0.5 / max(fps, 1.0)) or chosen is None:
                    nw, nh = _fit_decode_size(frame.width, frame.height)
                    chosen = frame.reformat(width=nw, height=nh, format="rgb24").to_ndarray()
                    frame_idx = int(round(f_ts * fps))
                if f_ts >= ts:
                    break
            if chosen is not None:
                frames.append((frame_idx if frame_idx >= 0 else idx, chosen))
    finally:
        _close_pyav_container(container, stream)
    return frames, fps


def _read_frames_cv2(video_path: str, timestamps: Sequence[float]) -> tuple[list[tuple[int, np.ndarray]], float]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 24.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if fps <= 0.0:
            fps = 24.0
        frames: list[tuple[int, np.ndarray]] = []
        for idx, ts in enumerate(timestamps):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ts * 1000.0))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame_idx = int(round(ts * fps))
            frames.append((frame_idx if frame_idx >= 0 else idx, _resize_frame_if_needed(rgb)))
        return frames, fps
    finally:
        cap.release()


class SequentialVideoReader:
    """Keeps one PyAV container open per episode and decodes forward for nearby timestamps.

    Avoids re-opening the file and flushing/seeking from keyframes on every scene.
    """

    SEEK_GAP_SEC = 4.0

    def __init__(self, video_path: str) -> None:
        self.video_path = video_path
        self._container: Any = None
        self._stream: Any = None
        self._decoder: Any = None
        self._nelux: Any = None
        self._nelux_total: int = 0
        self.fps: float = 24.0
        self._time_base: float = 1.0 / 24.0
        self._start_offset: float = 0.0
        self._last_ts: float = -1.0

    @property
    def is_open(self) -> bool:
        return self._nelux is not None or (self._container is not None and self._stream is not None)

    def _open_pyav(self) -> None:
        import av

        self._container = av.open(self.video_path)
        if self._container.streams.video:
            self._stream = self._container.streams.video[0]
            self._stream.thread_type = "AUTO"
            self._stream.thread_count = max(1, min(4, (os.cpu_count() or 4) // 2))
            if self._stream.average_rate:
                self.fps = float(self._stream.average_rate)
            self._time_base = (
                float(self._stream.time_base) if self._stream.time_base else (1.0 / self.fps)
            )
            self._start_offset = _stream_start_offset_sec(self._stream, self._time_base)
            self._decoder = self._container.decode(self._stream)

    def _try_open_nelux(self) -> bool:
        probe_reader: Any = None
        try:
            from ..infra.hardware import detect_hardware_profile

            if not detect_hardware_profile().is_nvidia:
                return False
            if not _probe_nvdec_compatible(self.video_path):
                return False
            from ..detection.nelux_runtime import _get_nelux_video_reader

            VideoReader = _get_nelux_video_reader()
            probe_reader = VideoReader(self.video_path, decode_accelerator="nvdec")
            w = int(getattr(probe_reader, "width", 0) or 0)
            h = int(getattr(probe_reader, "height", 0) or 0)
            fps = float(getattr(probe_reader, "fps", 0.0) or 24.0)
            total = int(getattr(probe_reader, "total_frames", 0) or len(probe_reader) or 0)
            if w <= 0 or h <= 0 or total <= 0:
                _release_nelux_reader(probe_reader)
                return False
            nw, nh = _fit_decode_size(w, h)
            if (nw, nh) != (w, h):
                _release_nelux_reader(probe_reader)
                probe_reader = None
                try:
                    self._nelux = VideoReader(
                        self.video_path,
                        seek_mode="approximate",
                        decode_accelerator="nvdec",
                        resize=(nw, nh),
                    )
                except TypeError:
                    self._nelux = VideoReader(
                        self.video_path,
                        decode_accelerator="nvdec",
                        resize=(nw, nh),
                    )
            else:
                self._nelux = probe_reader
                probe_reader = None
            self.fps = fps if fps > 0.0 else 24.0
            self._nelux_total = total
            return True
        except Exception:
            _release_nelux_reader(probe_reader)
            _release_nelux_reader(self._nelux)
            self._nelux = None
            return False

    def __enter__(self) -> "SequentialVideoReader":
        if self.video_path and os.path.isfile(self.video_path):
            if not self._try_open_nelux():
                try:
                    self._open_pyav()
                except Exception:
                    self.close()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        _release_nelux_reader(self._nelux)
        self._nelux = None
        if self._container is not None:
            _close_pyav_container(self._container, self._stream)
        self._container = None
        self._stream = None
        self._decoder = None

    def read(self, timestamps: Sequence[float]) -> tuple[list[tuple[int, np.ndarray]], float]:
        if self._nelux is not None:
            try:
                indices = [
                    min(self._nelux_total - 1, max(0, int(round(ts * self.fps))))
                    for ts in timestamps
                ]
                if not indices:
                    return [], self.fps
                batch = self._nelux.get_batch(indices)
                arr = batch.detach().cpu().numpy() if hasattr(batch, "detach") else np.asarray(batch)
                if arr.ndim == 3:
                    arr = arr[None, ...]
                if arr.ndim == 4 and arr.shape[1] == 3 and arr.shape[-1] != 3:
                    arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
                arr = _normalize_nelux_frames(arr)
                frames = [
                    (idx, _resize_frame_if_needed(arr[i]))
                    for i, idx in enumerate(indices)
                    if i < len(arr)
                ]
                return frames, self.fps
            except Exception:
                _release_nelux_reader(self._nelux)
                self._nelux = None
                try:
                    self._open_pyav()
                except Exception:
                    return read_video_frames(self.video_path, timestamps)

        if self._container is None or self._stream is None:
            return read_video_frames(self.video_path, timestamps)

        frames: list[tuple[int, np.ndarray]] = []
        half_frame = 0.5 / max(self.fps, 1.0)
        for idx, ts in enumerate(timestamps):
            need_seek = (
                self._decoder is None
                or self._last_ts < 0.0
                or ts < self._last_ts - half_frame
                or (ts - self._last_ts) > self.SEEK_GAP_SEC
            )
            if need_seek:
                target_sec = ts + self._start_offset
                target_pts = max(0, int(target_sec / self._time_base)) if self._time_base > 0 else 0
                try:
                    self._container.seek(target_pts, stream=self._stream, any_frame=False, backward=True)
                    self._decoder = self._container.decode(self._stream)
                except Exception:
                    return read_video_frames(self.video_path, timestamps)

            chosen: Optional[np.ndarray] = None
            frame_idx = int(round(ts * self.fps))
            hit_target = False
            assert self._decoder is not None
            for frame in self._decoder:
                f_ts = (
                    float(frame.pts * self._time_base) - self._start_offset
                    if frame.pts is not None
                    else ts
                )
                self._last_ts = f_ts
                if f_ts >= ts - half_frame or chosen is None:
                    nw, nh = _fit_decode_size(frame.width, frame.height)
                    chosen = frame.reformat(width=nw, height=nh, format="rgb24").to_ndarray()
                    frame_idx = int(round(f_ts * self.fps))
                if f_ts >= ts - half_frame:
                    hit_target = True
                    break
            if not hit_target:
                # decoder reached eof; clear exhausted generator so later timestamps re-seek
                self._decoder = None
            if chosen is not None:
                frames.append((frame_idx if frame_idx >= 0 else idx, chosen))
        return frames, self.fps


def read_video_frames(video_path: str, timestamps: Sequence[float]) -> tuple[list[tuple[int, np.ndarray]], float]:
    """Decode RGB frames at `timestamps` using PyAV with OpenCV fallback."""
    if not video_path or not os.path.isfile(video_path):
        return [], 24.0
    try:
        return _read_frames_pyav(video_path, timestamps)
    except Exception:
        return _read_frames_cv2(video_path, timestamps)


def probe_video_fps(video_path: str) -> float:
    if not video_path or not os.path.isfile(video_path):
        return 24.0
    try:
        import av

        with av.open(video_path) as container:
            if container.streams.video and container.streams.video[0].average_rate:
                return float(container.streams.video[0].average_rate)
    except Exception:
        pass
    try:
        import cv2

        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            cap.release()
            if fps > 0.0:
                return fps
    except Exception:
        pass
    return 24.0


def save_character_thumbnail(
    rgb_crop: np.ndarray,
    dest_path: str | Path,
    size: int = THUMB_SIZE,
    quality: int = 85,
) -> str:
    """Save a head crop RGB array as a square WebP thumbnail atomically."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb_crop, mode="RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    tmp_path = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        img.save(str(tmp_path), format="WEBP", quality=quality)
        os.replace(str(tmp_path), str(dest))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return str(dest)


def _unlink_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def _snapshot_prior_db(
    db_file: Path,
) -> tuple[Optional[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read prior embedder, renamed characters, and pin anchors without modifying db_file."""
    if not db_file.is_file() or db_file.stat().st_size == 0:
        return None, [], []
    try:
        with CharacterStore(db_file) as prev:
            prior_embedder = (prev.get_metadata("embedder_name", "ccip") or "ccip").strip().lower()
            prior_renamed = prev.snapshot_renamed_identities()
            prior_pins = prev.snapshot_pin_anchors()
            return prior_embedder, prior_renamed, prior_pins
    except Exception:
        return None, [], []


def _match_renamed_clusters(
    clusters: Sequence[Any],
    prior_renamed: Sequence[dict[str, Any]],
    min_cos: float = 0.72,
) -> dict[int, dict[str, Any]]:
    """Match newly clustered characters 1-to-1 against prior user-renamed identities."""
    matched: dict[int, dict[str, Any]] = {}
    used_prior: set[int] = set()

    # 1. Exact pin_key match first
    by_id = {str(p["id"]): idx for idx, p in enumerate(prior_renamed)}
    for ci, cl in enumerate(clusters):
        if cl.pin_key and cl.pin_key in by_id:
            pi = by_id[cl.pin_key]
            matched[ci] = prior_renamed[pi]
            used_prior.add(pi)

    # 2. Greedy 1-to-1 cosine similarity match on centroids / prototypes
    pairs: list[tuple[float, int, int]] = []
    for ci, cl in enumerate(clusters):
        if ci in matched or cl.centroid is None or cl.centroid.size == 0:
            continue
        for pi, old in enumerate(prior_renamed):
            if pi in used_prior:
                continue
            vecs: list[np.ndarray] = [
                v for v in (old.get("prototypes") or [])
                if v is not None and v.shape == cl.centroid.shape
            ]
            centroid = old.get("centroid")
            if centroid is not None and centroid.shape == cl.centroid.shape:
                vecs.append(centroid)
            if not vecs:
                continue
            sim = max(float(np.dot(cl.centroid, v)) for v in vecs)
            if sim >= min_cos:
                pairs.append((sim, ci, pi))

    pairs.sort(key=lambda item: item[0], reverse=True)
    for _sim, ci, pi in pairs:
        if ci in matched or pi in used_prior:
            continue
        matched[ci] = prior_renamed[pi]
        used_prior.add(pi)
    return matched


def scan_episodes(
    input_data: dict[str, Any],
    db_path: str | Path,
    thumbs_dir: str | Path,
    *,
    mode: str = "fast",
    embedder_name: str = "ccip",
    detector: Optional[AnimeDetector] = None,
    embedder: Optional[Any] = None,
    frame_reader: Optional[Callable[[str, Sequence[float]], tuple[list[tuple[int, np.ndarray]], float]]] = None,
    stage_cb: Optional[Callable[[str, str], None]] = None,
    progress_cb: Optional[Callable[[int, int, int, str], None]] = None,
    preview_cb: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Run end-to-end anime character recognition across episodes and scenes."""
    if mode not in ("fast", "full"):
        raise ValueError(f"Unsupported scan mode: {mode!r} (expected 'fast' or 'full')")
    if embedder_name not in ("ccip", "dinov2"):
        raise ValueError(f"Unsupported embedder: {embedder_name!r} (expected 'ccip' or 'dinov2')")

    def emit_stage(stage: str, msg: str) -> None:
        if stage_cb:
            stage_cb(stage, msg)

    def emit_progress(cur: int, total: int, pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(cur, total, pct, msg)

    thumbs_path = Path(thumbs_dir)
    os.makedirs(str(thumbs_path), exist_ok=True)

    episodes = input_data.get("episodes") or []
    total_scenes = sum(len(ep.get("scenes") or []) for ep in episodes)

    # 1. Ensure models are downloaded and loaded.
    if detector is None or embedder is None:
        emit_stage("models", "Checking / downloading character models...")
        needed_keys: list[str] = ["anime-head-v2m", "anime-face-v14s"]
        if mode == "full":
            needed_keys.append("anime-person-v1m")
        if embedder is None and embedder_name == "ccip":
            needed_keys.append("anime-ccip-b36")
        model_paths = ensure_models(
            keys=needed_keys,
            progress_cb=(
                (lambda pct, msg: emit_progress(0, total_scenes, min(5, int(round(pct * 0.05))), msg))
                if progress_cb
                else None
            ),
        )
        face_model_path = model_paths.get("anime-face-v14s") or (
            get_model_path("anime-face-v14s") if is_model_downloaded("anime-face-v14s") else None
        )
        emit_stage("init", f"Loading head detector & {embedder_name.upper()} embedder...")
        if detector is None:
            detector = AnimeDetector.from_paths(
                model_paths["anime-head-v2m"],
                model_paths.get("anime-person-v1m") if mode == "full" else None,
                params=DetectorParams(),
                face_model_path=face_model_path,
            )
        if embedder is None:
            if embedder_name == "dinov2":
                embedder = DinoReIdEmbedder()
            else:
                embedder = CcipEmbedder(model_paths["anime-ccip-b36"])

    reader = frame_reader or read_video_frames

    active_providers: list[str] = []
    head_det = getattr(detector, "head_detector", None)
    sess = getattr(head_det, "session", None)
    if sess is not None and hasattr(sess, "get_providers"):
        try:
            active_providers = list(sess.get_providers())
        except Exception:
            active_providers = []
    budget = detect_compute_budget(active_providers)
    if hasattr(embedder, "batch_size") and getattr(embedder, "batch_size", 8) == 8:
        embedder.batch_size = budget.embed_batch_size

    emit_stage("detect", f"Scanning {total_scenes} scenes ({mode} mode)...")

    tracker_params = TrackerParams.anime() if mode == "full" else TrackerParams.fast()
    cluster_params = ClusterParams(
        core_dets=2 if mode == "full" else 1,
        min_tracks=2 if total_scenes >= 4 else 1,
    )

    db_file = Path(db_path)
    if str(db_path) != ":memory:":
        db_file.parent.mkdir(parents=True, exist_ok=True)
    prior_embedder, prior_renamed, prior_pins = (
        _snapshot_prior_db(db_file) if str(db_path) != ":memory:" else (None, [], [])
    )
    reuse_prior = prior_embedder == embedder_name
    pins_by_scene: dict[str, list[dict[str, Any]]] = {}
    if reuse_prior:
        for anchor in prior_pins:
            pins_by_scene.setdefault(anchor["sceneKey"], []).append(anchor)

    stage_db_path: Optional[Path] = (
        db_file.parent / f".{db_file.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.db"
        if str(db_path) != ":memory:"
        else None
    )
    target_store_path: str | Path = stage_db_path if stage_db_path is not None else db_path
    stage_journal_mode = "DELETE" if stage_db_path is not None else "WAL"
    staged_thumbs: list[tuple[Path, Path]] = []

    try:
        with CharacterStore(target_store_path, journal_mode=stage_journal_mode) as store, ExitStack() as stack:
            store.set_metadata("embedder_name", embedder_name)
            store.set_metadata("scan_mode", mode)

            track_inputs: list[TrackInput] = []
            track_thumbs: dict[int, Optional[np.ndarray]] = {}
            processed_scenes = 0
            faces_found = 0
            tracks_found = 0
            preview_seq = 0
            last_preview_time = 0.0

            for ep in episodes:
                ep_id = str(ep["episodeId"])
                ep_name = str(ep.get("episodeName") or ep_id)
                source_path = str(ep.get("sourcePath") or "")
                store.upsert_episode(ep_id, ep_name, source_path)

                ep_fps = probe_video_fps(source_path) if mode == "full" and source_path else 24.0
                use_seq_reader = frame_reader is None and bool(source_path and os.path.isfile(source_path))
                seq_reader = stack.enter_context(SequentialVideoReader(source_path)) if use_seq_reader else None
                if seq_reader is not None and not seq_reader.is_open:
                    seq_reader = None
                if seq_reader is not None and mode == "full":
                    ep_fps = seq_reader.fps

                ep_scenes = list(ep.get("scenes") or [])
                max_chunk = max(1, budget.decode_chunk_scenes)
                scene_chunks: list[list[dict[str, Any]]] = []
                cursor = 0
                for ramp in (2, 4, 8):
                    if cursor >= len(ep_scenes):
                        break
                    step = min(ramp, max_chunk)
                    scene_chunks.append(ep_scenes[cursor : cursor + step])
                    cursor += step
                while cursor < len(ep_scenes):
                    scene_chunks.append(ep_scenes[cursor : cursor + max_chunk])
                    cursor += max_chunk

                def _decode_frames_only(
                    chunk_scenes: Sequence[dict[str, Any]],
                ) -> list[tuple[dict[str, Any], bool, list[tuple[int, np.ndarray]], float]]:
                    out: list[tuple[dict[str, Any], bool, list[tuple[int, np.ndarray]], float]] = []
                    for sc in chunk_scenes:
                        start_sec = float(sc["startSec"])
                        end_sec = float(sc["endSec"])
                        clip_path = sc.get("clipPath")
                        if seq_reader is not None and seq_reader.is_open:
                            use_clip = False
                            timestamps = sample_scene_timestamps(start_sec, end_sec, mode=mode, fps=ep_fps)
                            decoded, fps = seq_reader.read(timestamps)
                        else:
                            use_clip = bool(clip_path and os.path.isfile(str(clip_path)))
                            video_file = str(clip_path) if use_clip else source_path
                            sample_start = 0.0 if use_clip else start_sec
                            sample_end = max(0.0, end_sec - start_sec) if use_clip else end_sec
                            timestamps = sample_scene_timestamps(sample_start, sample_end, mode=mode, fps=ep_fps)
                            decoded, fps = reader(video_file, timestamps)
                        out.append((sc, use_clip, decoded, fps))
                    return out

                with ThreadPoolExecutor(max_workers=1) as decode_pool:
                    next_future: Optional[Future[list[tuple[dict[str, Any], bool, list[tuple[int, np.ndarray]], float]]]] = (
                        decode_pool.submit(_decode_frames_only, scene_chunks[0]) if scene_chunks else None
                    )
                    for chunk_idx, chunk_scenes in enumerate(scene_chunks):
                        assert next_future is not None
                        raw_decoded_chunk = next_future.result()
                        if chunk_idx + 1 < len(scene_chunks):
                            next_future = decode_pool.submit(_decode_frames_only, scene_chunks[chunk_idx + 1])
                        else:
                            next_future = None

                        chunk_entries: list[tuple[dict[str, Any], int, bool, list[tuple[int, np.ndarray]], float]] = []
                        for sc, use_clip, decoded, fps in raw_decoded_chunk:
                            scene_key = store.upsert_scene(
                                episode_id=ep_id,
                                clip_id=str(sc["clipId"]),
                                start_sec=float(sc["startSec"]),
                                end_sec=float(sc["endSec"]),
                                clip_path=sc.get("clipPath"),
                                thumb_path=sc.get("thumbPath"),
                            )
                            chunk_entries.append((sc, scene_key, use_clip, decoded, fps))

                        flat_rgbs: list[np.ndarray] = []
                        frame_refs: list[tuple[int, int]] = []
                        for entry_idx, (_, _, _, decoded, _) in enumerate(chunk_entries):
                            for sample_idx, (_, rgb) in enumerate(decoded):
                                flat_rgbs.append(rgb)
                                frame_refs.append((entry_idx, sample_idx))

                        if hasattr(detector, "detect_batch"):
                            flat_dets = detector.detect_batch(flat_rgbs, batch_size=budget.yolo_batch_size)
                        else:
                            flat_dets = [detector.detect(rgb) for rgb in flat_rgbs]

                        det_frame_indices = [idx for idx, dets in enumerate(flat_dets) if dets]
                        face_dets_by_frame: dict[int, list[Any]] = {}
                        if det_frame_indices:
                            det_rgbs = [flat_rgbs[idx] for idx in det_frame_indices]
                            face_det = getattr(detector, "face_detector", None)
                            if face_det is not None and hasattr(face_det, "detect_batch"):
                                det_params = getattr(detector, "params", DetectorParams())
                                batch_faces = face_det.detect_batch(
                                    det_rgbs,
                                    conf=det_params.det_threshold,
                                    nms_iou=det_params.nms_iou,
                                    batch_size=budget.yolo_batch_size,
                                )
                                face_dets_by_frame = dict(zip(det_frame_indices, batch_faces))
                            elif hasattr(detector, "detect_faces"):
                                face_dets_by_frame = {
                                    idx: detector.detect_faces(flat_rgbs[idx]) for idx in det_frame_indices
                                }

                        all_crops: list[np.ndarray] = []
                        crop_meta: list[tuple[int, int, Any, int, int, np.ndarray, bool]] = []
                        for frame_idx, ((entry_idx, sample_idx), rgb, dets) in enumerate(
                            zip(frame_refs, flat_rgbs, flat_dets)
                        ):
                            if not dets:
                                continue
                            fh, fw = rgb.shape[:2]
                            frame_faces = face_dets_by_frame.get(frame_idx, ())
                            for d in dets:
                                crop = crop_head(rgb, d.bbox, scale=CROP_SCALE, out_size=CROP_SIZE)
                                has_face = any(face_overlaps_head(f.bbox, d.bbox, 0.3) for f in frame_faces)
                                all_crops.append(crop)
                                crop_meta.append((entry_idx, sample_idx, d, fw, fh, crop, has_face))

                        all_embs = embedder.embed_crops(all_crops) if all_crops else []
                        obs_by_scene_sample: dict[tuple[int, int], list[Observation]] = {}
                        emb_norm_floor = float(getattr(embedder, "norm_floor", NORM_FLOOR))
                        emb_norm_full = float(getattr(embedder, "norm_full", NORM_FULL))
                        emb_use_norm = bool(getattr(embedder, "use_norm_for_clarity", True))

                        for (entry_idx, sample_idx, d, fw, fh, crop, has_face), (vec, raw_norm) in zip(
                            crop_meta, all_embs
                        ):
                            if raw_norm <= 0.0:
                                continue
                            sc, _, use_clip, decoded, fps = chunk_entries[entry_idx]
                            local_frame, rgb = decoded[sample_idx]
                            start_sec = float(sc["startSec"])
                            base_frame = int(round(start_sec * fps))
                            tracker_frame = (
                                sample_idx
                                if mode == "fast"
                                else ((base_frame + local_frame) if use_clip else local_frame)
                            )
                            norm_bbox = (
                                d.bbox[0] / float(fw),
                                d.bbox[1] / float(fh),
                                d.bbox[2] / float(fw),
                                d.bbox[3] / float(fh),
                            )
                            rel_h = max(0.0, norm_bbox[3] - norm_bbox[1])
                            q = compute_clarity(
                                raw_norm,
                                rel_h,
                                norm_floor=emb_norm_floor,
                                norm_full=emb_norm_full,
                                crop=crop,
                                det_score=d.score,
                                has_face=has_face,
                                use_norm=emb_use_norm,
                            )
                            thumb_crop = crop_portrait(rgb, d.bbox, context=THUMB_CONTEXT, out_size=THUMB_SIZE)
                            obs = Observation(
                                frame=tracker_frame,
                                bbox=norm_bbox,
                                score=d.score,
                                norm=raw_norm,
                                quality=q,
                                embedding=vec,
                                thumb_rgb=thumb_crop,
                                has_face=has_face,
                                is_implied=bool(getattr(d, "is_implied", False)),
                            )
                            obs_by_scene_sample.setdefault((entry_idx, sample_idx), []).append(obs)

                        for entry_idx, (sc, scene_key, use_clip, decoded, fps) in enumerate(chunk_entries):
                            start_sec = float(sc["startSec"])
                            end_sec = float(sc["endSec"])
                            base_frame = int(round(start_sec * fps))
                            shot_start = base_frame
                            shot_end = max(base_frame + 1, int(round(end_sec * fps)))
                            samples_for_tracker: list[tuple[int, list[Observation]]] = []
                            best_scene_obs: Optional[Observation] = None
                            sample_to_real_frame: dict[int, int] = {}

                            for sample_idx, (local_frame, _) in enumerate(decoded):
                                real_frame = (base_frame + local_frame) if use_clip else local_frame
                                # keep real frame strictly within this scene span to prevent cross-scene collisions
                                clamped_frame = min(shot_end - 1, max(shot_start, int(real_frame)))
                                sample_to_real_frame[sample_idx] = clamped_frame
                                obs_list = obs_by_scene_sample.get((entry_idx, sample_idx))
                                if not obs_list:
                                    continue
                                tracker_frame = sample_idx if mode == "fast" else real_frame
                                for obs in obs_list:
                                    faces_found += 1
                                    if (
                                        obs.quality >= LIVE_PREVIEW_MIN_QUALITY
                                        and obs.thumb_rgb is not None
                                        and (best_scene_obs is None or obs.quality > best_scene_obs.quality)
                                    ):
                                        best_scene_obs = obs
                                samples_for_tracker.append((tracker_frame, obs_list))

                            samples_for_tracker.sort(key=lambda item: item[0])
                            if mode == "fast":
                                scene_tracks: list[Track] = track_scene(
                                    0, max(1, len(decoded)), samples_for_tracker, params=tracker_params
                                )
                            else:
                                scene_tracks = track_scene(
                                    shot_start, shot_end, samples_for_tracker, params=tracker_params
                                )

                            scene_anchors = pins_by_scene.get(scene_key) or ()
                            for tr in scene_tracks:
                                if mode == "fast":
                                    real_seen = sorted({
                                        sample_to_real_frame.get(sf, shot_start)
                                        for sf in tr.seen_frames
                                    })
                                    tr_start = real_seen[0] if real_seen else shot_start
                                    tr_end = min(shot_end, max(tr_start + 1, (real_seen[-1] + 1) if real_seen else shot_end))
                                else:
                                    real_seen = list(tr.seen_frames)
                                    tr_start = tr.start_frame
                                    tr_end = tr.end_frame

                                matched_pin: Optional[str] = None
                                if scene_anchors:
                                    best_pin_sim = 0.82
                                    for anchor in scene_anchors:
                                        a_emb = anchor["embedding"]
                                        if a_emb.shape == tr.embedding.shape:
                                            sim = float(np.dot(tr.embedding, a_emb))
                                            if sim >= best_pin_sim:
                                                best_pin_sim = sim
                                                matched_pin = anchor["characterId"]

                                tid = store.insert_track(
                                    scene_key=scene_key,
                                    episode_id=ep_id,
                                    start_frame=tr_start,
                                    end_frame=tr_end,
                                    seen_frames=real_seen,
                                    dets=len(tr.dets),
                                    quality=tr.quality,
                                    face_scale=tr.face_scale,
                                    embedding=tr.embedding,
                                )
                                track_inputs.append(
                                    TrackInput(
                                        track_id=tid,
                                        episode_id=ep_id,
                                        scene_key=scene_key,
                                        start_frame=tr_start,
                                        end_frame=tr_end,
                                        seen_frames=real_seen,
                                        embedding=tr.embedding,
                                        quality=tr.quality,
                                        dets=len(tr.dets),
                                        pin=matched_pin,
                                        has_face=any(o.has_face for o in tr.dets),
                                        is_implied=bool(getattr(tr, "is_implied", False)),
                                    )
                                )
                                track_thumbs[tid] = tr.best_obs.thumb_rgb
                                tracks_found += 1

                            processed_scenes += 1

                            if preview_cb is not None and best_scene_obs is not None and best_scene_obs.thumb_rgb is not None:
                                now = time.monotonic()
                                if (
                                    preview_seq < LIVE_PREVIEW_IMMEDIATE_COUNT
                                    or (now - last_preview_time) >= LIVE_PREVIEW_INTERVAL_SEC
                                ):
                                    live_path = thumbs_path / f"_live_{preview_seq:04d}.webp"
                                    save_character_thumbnail(
                                        best_scene_obs.thumb_rgb,
                                        live_path,
                                        size=LIVE_THUMB_SIZE,
                                        quality=80,
                                    )
                                    preview_seq += 1
                                    last_preview_time = now
                                    preview_cb(
                                        {
                                            "thumbPath": str(live_path),
                                            "episodeName": ep_name,
                                            "sceneIndex": processed_scenes,
                                            "totalScenes": total_scenes,
                                            "facesFound": faces_found,
                                            "tracksFound": tracks_found,
                                            "quality": round(float(best_scene_obs.quality), 3),
                                        }
                                    )

                            pct = 5 + int(round((processed_scenes / max(1, total_scenes)) * 80))
                            emit_progress(
                                processed_scenes,
                                total_scenes,
                                pct,
                                f"{ep_name} · Scene {processed_scenes}/{total_scenes} ({faces_found} heads · {tracks_found} tracks)",
                            )

            store.conn.commit()

            emit_stage("cluster", f"Clustering {len(track_inputs)} tracks into characters...")
            emit_progress(total_scenes, total_scenes, 90, "Clustering character identities...")

            result = cluster_tracks(track_inputs, params=cluster_params)
            renamed_matches = (
                _match_renamed_clusters(result.clusters, prior_renamed)
                if reuse_prior and prior_renamed
                else {}
            )

            reserved_cids: set[str] = set()
            for idx, cl in enumerate(result.clusters, start=1):
                prior_match = renamed_matches.get(idx - 1)
                preferred = cl.pin_key or (prior_match["id"] if prior_match else None)
                if preferred:
                    reserved_cids.add(str(preferred))

            char_ids: list[str] = []
            used_cids: set[str] = set()
            next_auto = 1
            for idx, cl in enumerate(result.clusters, start=1):
                prior_match = renamed_matches.get(idx - 1)
                preferred = cl.pin_key or (prior_match["id"] if prior_match else None)
                if preferred and str(preferred) not in used_cids:
                    cid = str(preferred)
                else:
                    n = next_auto
                    while f"char_{n:03d}" in used_cids or f"char_{n:03d}" in reserved_cids:
                        n += 1
                    cid = f"char_{n:03d}"
                    next_auto = n + 1
                used_cids.add(cid)
                char_ids.append(cid)

                centroid = np.mean([track_inputs[mi].embedding for mi in cl.member_indices], axis=0)
                c_norm = float(np.linalg.norm(centroid))
                if c_norm > 1e-6:
                    centroid = centroid / c_norm

                def _base_rank(mi: int) -> float:
                    ti = track_inputs[mi]
                    sim = float(np.dot(ti.embedding, centroid)) if c_norm > 1e-6 else 0.0
                    return 0.55 * ti.quality + 0.45 * max(0.0, sim)

                top_candidates = sorted(cl.member_indices, key=_base_rank, reverse=True)[:8]
                has_face_detector = hasattr(detector, "detect_faces")

                def _portrait_rank(mi: int) -> float:
                    ti = track_inputs[mi]
                    score = _base_rank(mi)
                    if ti.has_face:
                        score += 0.35
                    elif has_face_detector:
                        thumb = track_thumbs.get(ti.track_id)
                        if thumb is not None and detector.detect_faces(thumb):
                            score += 0.35
                    return score

                best_member_i = max(top_candidates, key=_portrait_rank)
                best_tid = track_inputs[best_member_i].track_id
                thumb_rgb = track_thumbs.get(best_tid)
                saved_thumb: Optional[str] = None
                if thumb_rgb is not None:
                    final_thumb = thumbs_path / f"{cid}.webp"
                    staged_thumb = thumbs_path / f".{cid}.{os.getpid()}.{uuid.uuid4().hex[:8]}.stage.webp"
                    save_character_thumbnail(thumb_rgb, staged_thumb)
                    staged_thumbs.append((staged_thumb, final_thumb))
                    saved_thumb = str(final_thumb)
                char_name = str(prior_match["name"]) if prior_match else f"Character {idx}"
                store.upsert_character(
                    char_id=cid,
                    name=char_name,
                    thumbnail_path=saved_thumb,
                    centroid=cl.centroid,
                    is_renamed=bool(prior_match),
                )

            for ti, assign in zip(track_inputs, result.assignments):
                if assign.cluster_idx is not None and assign.kind in ("auto", "pinned"):
                    cid = char_ids[assign.cluster_idx]
                    store.set_track_assignment(
                        track_id=ti.track_id,
                        character_id=cid,
                        assignment=assign.kind,
                        similarity=assign.similarity,
                    )
                    if ti.pin is not None:
                        store.pin_track(ti.track_id, cid)

            store.conn.commit()
            store.rebuild_scene_characters()
            clusters = store.build_character_clusters()

        if stage_db_path is not None:
            os.replace(str(stage_db_path), str(db_file))
            # remove any stale wal/shm from the replaced database
            for suffix in ("-wal", "-shm"):
                stale = Path(f"{db_file}{suffix}")
                if stale.exists():
                    try:
                        stale.unlink()
                    except OSError:
                        pass
        for staged_thumb, final_thumb in staged_thumbs:
            os.replace(str(staged_thumb), str(final_thumb))
    finally:
        if stage_db_path is not None and stage_db_path.exists():
            _unlink_sqlite_files(stage_db_path)
        for staged_thumb, _final_thumb in staged_thumbs:
            if staged_thumb.exists():
                try:
                    staged_thumb.unlink()
                except OSError:
                    pass
        for live_file in thumbs_path.glob("_live_*.webp"):
            try:
                live_file.unlink()
            except OSError:
                pass

    emit_stage("done", f"Detected {len(clusters)} characters across {total_scenes} scenes")
    emit_progress(total_scenes, total_scenes, 100, f"Found {len(clusters)} characters")

    return {
        "dbPath": str(db_path),
        "characters": clusters,
        "totalTracks": len(track_inputs),
        "totalScenes": total_scenes,
    }
