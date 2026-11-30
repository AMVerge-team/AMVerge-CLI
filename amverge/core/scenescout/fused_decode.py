"""Single-pass fused TransNetV2 scene detection and adaptive frame sampling."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .pooling import (
    PoolingConfig,
    compute_decode_target_size,
    plan_scene_slots,
    score_frame_quality,
)

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
NVDEC_CODECS = frozenset({"h264", "hevc", "av1", "vp9"})
MIN_SHORT_SCENE_SEC = 0.25


class _StreamingSceneTracker:
    """Online state machine matching ``TransNetV2.predictions_to_scenes`` boundary-for-boundary."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self._i = 0
        self._t = -1
        self._t_prev = 0
        self._start = 0
        self._emitted_any = False

    def push_probs(self, probs: np.ndarray) -> list[tuple[int, int]]:
        """Consume newly finalized per-frame cut probabilities and return newly closed ``(start_f, end_f)``."""
        preds = (np.asarray(probs) > self.threshold).astype(np.uint8)
        closed: list[tuple[int, int]] = []
        for t_val in preds:
            t = int(t_val)
            i = self._i
            if self._t_prev == 1 and t == 0:
                self._start = i
            if self._t_prev == 0 and t == 1 and i != 0:
                closed.append((self._start, i))
                self._emitted_any = True
            self._t_prev = t
            self._t = t
            self._i = i + 1
        return closed

    def finish(self) -> list[tuple[int, int]]:
        """Flush final trailing scene at EOF, including all-1 fallback."""
        if self._i == 0:
            return []
        closed: list[tuple[int, int]] = []
        if self._t == 0:
            closed.append((self._start, self._i - 1))
            self._emitted_any = True
        elif not self._emitted_any:
            closed.append((0, self._i - 1))
            self._emitted_any = True
        return closed


class _SceneRingBuffer:
    """Bounded rolling frame buffer with bin compaction and adaptive sharpness slot selection."""

    def __init__(
        self,
        fps: float,
        *,
        max_frames: int = 360,
        compact_bin_ms: int = 200,
        frame_pts: Optional[np.ndarray] = None,
    ) -> None:
        self.fps = float(fps) if fps and fps > 0 else 24.0
        self.max_frames = max(64, int(max_frames))
        self.compact_bin_ms = max(40, int(compact_bin_ms))
        self.frame_pad_ms = max(25, int(round(1000.0 / self.fps)) + 4)
        self._frame_pts = frame_pts if (frame_pts is not None and len(frame_pts) > 0) else None
        self._frames: dict[int, np.ndarray] = {}
        self._quality_cache: dict[int, tuple[float, bool]] = {}

    def _score(self, frame_idx: int) -> tuple[float, bool]:
        cached = self._quality_cache.get(frame_idx)
        if cached is not None:
            return cached
        res = score_frame_quality(self._frames[frame_idx])
        self._quality_cache[frame_idx] = res
        return res

    def append_chunk(self, start_idx: int, frames_u8: np.ndarray) -> None:
        for offset in range(len(frames_u8)):
            self._frames[start_idx + offset] = frames_u8[offset]
        if len(self._frames) > self.max_frames:
            self._compact()

    def _compact(self) -> None:
        if len(self._frames) <= self.max_frames:
            return
        keys = sorted(self._frames)
        tail_keep = max(32, self.max_frames // 2)
        old_keys = keys[:-tail_keep]
        if not old_keys:
            return

        bin_frames = max(2, int(round(self.fps * self.compact_bin_ms / 1000.0)))
        buckets: dict[int, list[int]] = {}
        for k in old_keys:
            buckets.setdefault(k // bin_frames, []).append(k)

        surviving: list[int] = []
        for group in buckets.values():
            if len(group) == 1:
                surviving.append(group[0])
                continue
            best_k = max(
                group,
                key=lambda fk: (0 if self._score(fk)[1] else 1, self._score(fk)[0]),
            )
            surviving.append(best_k)
            for fk in group:
                if fk != best_k:
                    self._frames.pop(fk, None)
                    self._quality_cache.pop(fk, None)

        # Hard cap kept history on multi-minute uncut scenes so memory never grows unbounded
        max_old = self.max_frames - tail_keep
        if len(surviving) > max_old and max_old > 0:
            step = max(2, (len(surviving) + max_old - 1) // max_old)
            for start in range(0, len(surviving), step):
                sub = surviving[start : start + step]
                if len(sub) <= 1:
                    continue
                best_k = max(
                    sub,
                    key=lambda fk: (0 if self._score(fk)[1] else 1, self._score(fk)[0]),
                )
                for fk in sub:
                    if fk != best_k:
                        self._frames.pop(fk, None)
                        self._quality_cache.pop(fk, None)

    def evict_before(self, min_keep_frame: int) -> None:
        stale = [fk for fk in self._frames if fk < min_keep_frame]
        for fk in stale:
            self._frames.pop(fk, None)
            self._quality_cache.pop(fk, None)

    def frame_ms(self, frame_idx: int) -> int:
        if self._frame_pts is not None and 0 <= frame_idx < len(self._frame_pts):
            return int(round(float(self._frame_pts[frame_idx]) * 1000.0))
        return int(round((frame_idx / self.fps) * 1000.0))

    def sample_scene(
        self,
        start_frame: int,
        end_frame: int,
        start_ms: int,
        end_ms: int,
        cfg: PoolingConfig,
    ) -> Optional[tuple[list[int], list[np.ndarray], list[float], list[bool]]]:
        avail = sorted(fk for fk in self._frames if start_frame <= fk <= end_frame)
        if not avail:
            avail = sorted(self._frames)
        if not avail:
            return None

        planned = plan_scene_slots(start_ms, end_ms, cfg)
        timestamps: list[int] = []
        frames: list[np.ndarray] = []
        qualities: list[float] = []
        is_blanks: list[bool] = []

        for w_start, center, w_end in planned:
            if cfg.window_frames <= 1:
                m_start = max(0, center - self.frame_pad_ms)
                m_end = center + self.frame_pad_ms
            else:
                m_start = max(0, w_start)
                m_end = max(w_end, m_start + self.frame_pad_ms)

            best_fk = None
            best_rank = None
            best_score = (0.0, True)
            best_ms = center

            for fk in avail:
                t_ms = self.frame_ms(fk)
                if t_ms < m_start:
                    continue
                if t_ms > m_end:
                    break
                q, blank = self._score(fk)
                if cfg.window_frames <= 1:
                    rank = (1 if blank else 0, abs(t_ms - center), -q)
                else:
                    rank = (1 if blank else 0, -q, abs(t_ms - center))
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_fk = fk
                    best_score = (q, blank)
                    best_ms = t_ms

            if best_fk is None:
                center_f = (center / 1000.0) * self.fps
                best_fk = min(avail, key=lambda fk: abs(fk - center_f))
                best_score = self._score(best_fk)
                best_ms = self.frame_ms(best_fk)

            timestamps.append(best_ms)
            frames.append(self._frames[best_fk])
            qualities.append(float(best_score[0]))
            is_blanks.append(bool(best_score[1]))

        return timestamps, frames, qualities, is_blanks


def _downsample_chunk_for_transnet(frames_u8: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Downsample ``(K, H, W, 3)`` uint8 chunk cleanly to ``(K, 27, 48, 3)`` uint8 on CPU."""
    if frames_u8.ndim != 4 or len(frames_u8) == 0:
        return np.empty((0, 27, 48, 3), dtype=np.uint8)
    h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
    if h == 27 and w == 48:
        return np.ascontiguousarray(frames_u8)
    y0 = np.clip(((np.arange(27) + 0.25) * h / 27.0).astype(np.intp), 0, h - 1)
    y1 = np.clip(((np.arange(27) + 0.75) * h / 27.0).astype(np.intp), 0, h - 1)
    x0 = np.clip(((np.arange(48) + 0.25) * w / 48.0).astype(np.intp), 0, w - 1)
    x1 = np.clip(((np.arange(48) + 0.75) * w / 48.0).astype(np.intp), 0, w - 1)
    acc = (
        frames_u8[:, y0[:, None], x0[None, :]].astype(np.uint16)
        + frames_u8[:, y0[:, None], x1[None, :]]
        + frames_u8[:, y1[:, None], x0[None, :]]
        + frames_u8[:, y1[:, None], x1[None, :]]
        + 2
    ) >> 2
    return np.ascontiguousarray(acc.astype(np.uint8))


def _scaled_ffmpeg_candidates(
    video_path: str | Path,
    codec: Optional[str],
    device: str,
    target_w: int,
    target_h: int,
    *,
    high_bit_depth: bool = False,
    ffmpeg_exe: Optional[str] = None,
) -> list[tuple[str, list[str]]]:
    from ..infra.binaries import get_ffmpeg

    ffmpeg = ffmpeg_exe or get_ffmpeg()
    src = str(video_path)
    out_tail = ["-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    cpu_cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-flags2",
        "fast",
        "-i",
        src,
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"scale={target_w}:{target_h}:flags=fast_bilinear",
        *out_tail,
    ]
    if os.environ.get("AMVERGE_SCOUT_HWACCEL", "").strip() == "0":
        return [("cpu", cpu_cmd)]

    candidates: list[tuple[str, list[str]]] = []
    skip_h264_10bit = codec == "h264" and high_bit_depth
    if (
        str(device).startswith("cuda")
        and codec in NVDEC_CODECS
        and not skip_h264_10bit
        and sys.platform in ("win32", "linux")
    ):
        candidates.append((
            f"cuvid:{codec}",
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-c:v",
                f"{codec}_cuvid",
                "-resize",
                f"{target_w}x{target_h}",
                "-i",
                src,
                "-an",
                "-sn",
                "-dn",
                *out_tail,
            ],
        ))
    elif sys.platform == "darwin":
        candidates.append((
            "videotoolbox",
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hwaccel",
                "videotoolbox",
                "-i",
                src,
                "-an",
                "-sn",
                "-dn",
                "-vf",
                f"scale={target_w}:{target_h}:flags=fast_bilinear",
                *out_tail,
            ],
        ))
    elif sys.platform.startswith("linux") and not str(device).startswith("cuda"):
        candidates.append((
            "vaapi",
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hwaccel",
                "vaapi",
                "-hwaccel_output_format",
                "vaapi",
                "-i",
                src,
                "-an",
                "-sn",
                "-dn",
                "-vf",
                f"scale_vaapi=w={target_w}:h={target_h},hwdownload",
                *out_tail,
            ],
        ))

    candidates.append(("cpu", cpu_cmd))
    return candidates


def _open_scaled_ffmpeg_stream(
    video_path: str | Path,
    codec: Optional[str],
    device: str,
    target_w: int,
    target_h: int,
    chunk_bytes: int,
    frame_bytes: int,
    *,
    high_bit_depth: bool = False,
    ffmpeg_exe: Optional[str] = None,
):
    candidates = _scaled_ffmpeg_candidates(
        video_path,
        codec,
        device,
        target_w,
        target_h,
        high_bit_depth=high_bit_depth,
        ffmpeg_exe=ffmpeg_exe,
    )
    for idx, (label, cmd) in enumerate(candidates):
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=chunk_bytes * 2,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.stdout is None:
            proc.kill()
            proc.wait()
            continue
        first_chunk = b""
        while len(first_chunk) < frame_bytes:
            part = proc.stdout.read(chunk_bytes - len(first_chunk))
            if not part:
                break
            first_chunk += part
        if len(first_chunk) >= frame_bytes or idx == len(candidates) - 1:
            return label, proc, first_chunk
        proc.stdout.close()
        proc.terminate()
        proc.wait()
    raise RuntimeError("Failed to start fused FFmpeg decode stream")


def _cosine_sim_flat(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return -1.0
    af = a.reshape(-1).astype(np.float32, copy=False)
    bf = b.reshape(-1).astype(np.float32, copy=False)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else -1.0


def stream_detect_and_sample(
    video: str | Path,
    *,
    pooling_config: PoolingConfig,
    max_patches: int = 256,
    generate_thumbnails: bool = True,
    merge_short: bool = False,
    threshold: float = 0.5,
    device: Optional[str] = None,
    transnet_model=None,
    fps: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    codec: Optional[str] = None,
    high_bit_depth: bool = False,
    scene_cache_dir: Optional[str | Path] = None,
    on_detect_progress: Optional[Callable[[int, int], None]] = None,
    on_scene_ready: Optional[Callable[[int, int, list[int], list[np.ndarray], list[float], list[bool]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    chunk_frames: int = 128,
    stall_timeout_sec: float = 60.0,
) -> Optional[tuple[list[tuple[int, int]], np.ndarray, np.ndarray]]:
    """Detect TransNetV2 scenes and adaptively sample scene frames in a single decoded video pass.

    Returns ``(emitted_scenes_ms, raw_scenes_secs, raw_scenes_frames)`` or ``None`` if unusable
    (e.g., unknown dimensions or TransNetV2 unavailable / canceled).
    """
    from ..detection.ai_scene_detection import (
        DEFAULT_THRESHOLD,
        TRANSNET_AVAILABLE,
        _WindowedScorer,
        get_transnet_model,
    )
    from ..infra.ipc import build_video_cache_prefix, log
    from ..video.probe_utils import (
        probe_video_codec,
        probe_video_dimensions,
        probe_video_duration,
        probe_video_fps,
        probe_video_frame_pts,
        probe_video_total_frames,
    )
    from ..video.scene_utils import transnet_scenes_to_seconds_with_pts
    from .thumbnails import THUMBNAIL_WIDTH

    if not TRANSNET_AVAILABLE and transnet_model is None:
        return None

    import torch

    if not width or not height:
        try:
            width, height = probe_video_dimensions(video)
        except Exception:
            return None
    if not width or not height:
        return None

    eff_fps = float(fps) if fps and fps > 0 else float(probe_video_fps(video) or 24.0)
    if eff_fps <= 0:
        eff_fps = 24.0
    video_codec = codec if codec is not None else probe_video_codec(video)
    frame_pts = probe_video_frame_pts(video)
    video_dur: Optional[float] = None
    try:
        video_dur = probe_video_duration(video)
        est_total_frames = max(1, probe_video_total_frames(video, eff_fps, video_dur))
    except Exception:
        est_total_frames = 1
    if len(frame_pts) > 0:
        est_total_frames = len(frame_pts)

    eff_device = device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu"
    )
    model = transnet_model if transnet_model is not None else get_transnet_model(eff_device)

    target_w, target_h = compute_decode_target_size(
        int(width),
        int(height),
        max_patches=max_patches,
        min_width=THUMBNAIL_WIDTH if generate_thumbnails else 0,
    )
    frame_bytes = target_w * target_h * 3
    chunk_bytes = max(1, int(chunk_frames)) * frame_bytes

    hw_label, proc, first_chunk = _open_scaled_ffmpeg_stream(
        video,
        video_codec,
        eff_device,
        target_w,
        target_h,
        chunk_bytes,
        frame_bytes,
        high_bit_depth=high_bit_depth,
    )
    log(
        f"[diag] fused TransNetV2+sample FFmpeg stream ({hw_label}, device={eff_device}, "
        f"size={target_w}x{target_h})"
    )

    chunk_queue: queue.Queue = queue.Queue(maxsize=4)
    stop_reader = threading.Event()

    def _put_chunk(val) -> bool:
        while not stop_reader.is_set():
            try:
                chunk_queue.put(val, timeout=0.25)
                return True
            except queue.Full:
                continue
        return False

    def _reader() -> None:
        leftover = b""
        try:
            pending = first_chunk
            while not stop_reader.is_set():
                if not pending:
                    pending = proc.stdout.read(chunk_bytes)
                    if not pending:
                        break
                buf = leftover + pending
                pending = b""
                usable = (len(buf) // frame_bytes) * frame_bytes
                leftover = buf[usable:]
                if usable == 0:
                    continue
                arr = np.frombuffer(buf[:usable], dtype=np.uint8).reshape(
                    -1, target_h, target_w, 3
                ).copy()
                if not _put_chunk(arr):
                    break
        except BaseException as exc:  # noqa: BLE001
            _put_chunk(exc)
        finally:
            _put_chunk(None)

    reader_thread = threading.Thread(target=_reader, name="scout-fused-reader", daemon=True)
    reader_thread.start()

    scorer = _WindowedScorer(model, eff_device)
    tracker = _StreamingSceneTracker(threshold=float(threshold or DEFAULT_THRESHOLD))
    ring_max = max(520, int(scorer._window_batch) * int(scorer._stride) + 160)
    ring = _SceneRingBuffer(eff_fps, max_frames=ring_max, frame_pts=frame_pts)

    raw_scenes_frames_list: list[tuple[int, int]] = []
    emitted_scenes_ms: list[tuple[int, int]] = []
    pending_merge: list[dict] = []
    emit_idx = 0
    total_decoded = 0
    cancelled = False

    def _make_scene_rec(sf: int, ef: int, tiny_frames: Optional[np.ndarray], tiny_base: int) -> dict:
        pair = transnet_scenes_to_seconds_with_pts(
            np.array([[sf, ef]], dtype=np.int64),
            eff_fps,
            frame_pts=frame_pts,
            duration_sec=video_dur,
        )[0]
        s_sec = float(pair[0])
        e_sec = float(pair[1])
        mid_f = (sf + ef) // 2
        mid_thumb = None
        if merge_short and tiny_frames is not None and tiny_base <= mid_f < tiny_base + len(tiny_frames):
            mid_thumb = tiny_frames[mid_f - tiny_base]
        elif merge_short:
            raw_f = ring._frames.get(mid_f)
            if raw_f is not None:
                step_h = max(1, target_h // 27)
                step_w = max(1, target_w // 48)
                mid_thumb = raw_f[::step_h, ::step_w][:27, :48]
        return {
            "start_frame": int(sf),
            "end_frame": int(ef),
            "start_sec": float(s_sec),
            "end_sec": float(e_sec),
            "mid_thumb": mid_thumb,
        }

    def _emit_final_scene(rec: dict) -> None:
        nonlocal emit_idx
        sf, ef = rec["start_frame"], rec["end_frame"]
        s_ms = int(round(rec["start_sec"] * 1000.0))
        e_ms = max(s_ms + 1, int(round(rec["end_sec"] * 1000.0)))
        dur_ms = max(1, e_ms - s_ms)

        sampled = ring.sample_scene(sf, ef, s_ms, e_ms, pooling_config)
        if sampled is not None and on_scene_ready is not None:
            ts_list, fr_list, q_list, b_list = sampled
            on_scene_ready(emit_idx, dur_ms, ts_list, fr_list, q_list, b_list)
        emitted_scenes_ms.append((s_ms, e_ms))
        emit_idx += 1
        ring.evict_before(ef)

    def _push_closed_scene(sf: int, ef: int, tiny_frames: Optional[np.ndarray], tiny_base: int) -> None:
        raw_scenes_frames_list.append((int(sf), int(ef)))
        rec = _make_scene_rec(sf, ef, tiny_frames, tiny_base)
        if not merge_short:
            _emit_final_scene(rec)
            return

        if len(pending_merge) == 0:
            pending_merge.append(rec)
            return

        # pending_merge holds [prev]; inspect if pending_merge[0] itself is short (at index 0)
        prev = pending_merge[0]
        if (prev["end_sec"] - prev["start_sec"]) < MIN_SHORT_SCENE_SEC and len(pending_merge) == 1:
            rec["start_frame"] = prev["start_frame"]
            rec["start_sec"] = prev["start_sec"]
            pending_merge[0] = rec
            return

        if len(pending_merge) == 1:
            if (rec["end_sec"] - rec["start_sec"]) < MIN_SHORT_SCENE_SEC:
                pending_merge.append(rec)
            else:
                _emit_final_scene(pending_merge.pop(0))
                pending_merge.append(rec)
            return

        # len(pending_merge) == 2 and pending_merge[1] is short: resolve against prev and new next
        short_rec = pending_merge.pop(1)
        prev = pending_merge[0]
        to_prev = _cosine_sim_flat(short_rec["mid_thumb"], prev["mid_thumb"])
        to_next = _cosine_sim_flat(short_rec["mid_thumb"], rec["mid_thumb"])
        if to_prev >= to_next:
            prev["end_frame"] = short_rec["end_frame"]
            prev["end_sec"] = short_rec["end_sec"]
        else:
            rec["start_frame"] = short_rec["start_frame"]
            rec["start_sec"] = short_rec["start_sec"]

        if (rec["end_sec"] - rec["start_sec"]) < MIN_SHORT_SCENE_SEC:
            pending_merge.append(rec)
        else:
            _emit_final_scene(pending_merge.pop(0))
            pending_merge.append(rec)

    tiny_history: list[tuple[int, np.ndarray]] = []
    tiny_lookup_warn_limit = 32

    last_chunk_at = time.monotonic()
    eff_stall = float(stall_timeout_sec) if stall_timeout_sec and stall_timeout_sec > 0 else 60.0

    try:
        while True:
            if cancel_check and cancel_check():
                cancelled = True
                stop_reader.set()
                proc.terminate()
                break
            try:
                item = chunk_queue.get(timeout=0.5)
            except queue.Empty:
                if not reader_thread.is_alive() and chunk_queue.empty():
                    break
                if (time.monotonic() - last_chunk_at) >= eff_stall:
                    raise TimeoutError(
                        f"Fused FFmpeg stream ({hw_label}) stalled for {eff_stall:.1f}s with no frames"
                    )
                continue
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            last_chunk_at = time.monotonic()

            chunk_start_idx = total_decoded
            ring.append_chunk(chunk_start_idx, item)
            tiny = _downsample_chunk_for_transnet(item, eff_device)
            if merge_short:
                tiny_history.append((chunk_start_idx, tiny))
                if len(tiny_history) > tiny_lookup_warn_limit:
                    tiny_history.pop(0)
            total_decoded += len(item)

            probs = scorer.push_batch_and_drain(tiny)
            if len(probs) > 0:
                closed = tracker.push_probs(probs)
                for sf, ef in closed:
                    t_arr, t_base = (tiny_history[-1][1], tiny_history[-1][0]) if tiny_history else (None, 0)
                    for hb, ha in reversed(tiny_history):
                        mid = (sf + ef) // 2
                        if hb <= mid < hb + len(ha):
                            t_base, t_arr = hb, ha
                            break
                    _push_closed_scene(sf, ef, t_arr, t_base)

            if on_detect_progress:
                on_detect_progress(total_decoded, max(total_decoded, est_total_frames))
    finally:
        stop_reader.set()
        while True:
            try:
                chunk_queue.get_nowait()
            except queue.Empty:
                break
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        if proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        reader_thread.join(timeout=3.0)
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=3.0)
            except Exception:
                pass

    if cancelled or total_decoded == 0:
        return None

    tail_probs = scorer.finish_delta()
    if len(tail_probs) > 0:
        for sf, ef in tracker.push_probs(tail_probs):
            _push_closed_scene(sf, ef, None, 0)
    for sf, ef in tracker.finish():
        _push_closed_scene(sf, ef, None, 0)

    if merge_short and pending_merge:
        if len(pending_merge) == 2 and (pending_merge[1]["end_sec"] - pending_merge[1]["start_sec"]) < MIN_SHORT_SCENE_SEC:
            short_last = pending_merge.pop(1)
            pending_merge[0]["end_frame"] = short_last["end_frame"]
            pending_merge[0]["end_sec"] = short_last["end_sec"]
        for rec in pending_merge:
            _emit_final_scene(rec)
        pending_merge.clear()

    if not raw_scenes_frames_list or not emitted_scenes_ms:
        return None

    if len(frame_pts) > 0 and abs(total_decoded - len(frame_pts)) > 2:
        log(
            f"[diag] fused decode frame count mismatch ({total_decoded} decoded vs "
            f"{len(frame_pts)} packet PTS) for {Path(video).name}; falling back to CFR timestamps"
        )
    raw_scenes_frames = np.asarray(raw_scenes_frames_list, dtype=np.int32)
    raw_scenes_secs = transnet_scenes_to_seconds_with_pts(
        raw_scenes_frames,
        eff_fps,
        frame_pts=frame_pts,
        duration_sec=video_dur,
        total_frames=total_decoded,
    )

    if scene_cache_dir is not None and len(raw_scenes_secs) > 0:
        cache_dir = Path(scene_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        prefix = build_video_cache_prefix(Path(video))
        for suffix, arr in (("secs", raw_scenes_secs), ("frames", raw_scenes_frames)):
            target = cache_dir / f"{prefix}_transnet_{suffix}.npy"
            tmp = cache_dir / f"{prefix}_transnet_{suffix}.tmp.npy"
            with open(tmp, "wb") as f:
                np.save(f, arr)
            tmp.replace(target)

    return emitted_scenes_ms, raw_scenes_secs, raw_scenes_frames
