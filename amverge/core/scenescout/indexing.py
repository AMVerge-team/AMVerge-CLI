"""index videos into scene scout: detect scenes, sample frames, embed, write to sqlite."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Callable, Optional

from . import db as scoutdb
from .fingerprint import compute_content_fingerprint
from .sampling import (
    BLANK_CHECK_WIDTH,
    BLANK_DETAIL_THRESHOLD,
    KEYFRAME_SNAP_FRAMES,
    SAMPLING_STRATEGY_V1,
    _frame_ms,
    _packet_times,
    _sample_size,
    _scene_targets,
    is_blank_frame,
    sample_frames,
    sample_scene_frames,
)
from .thumbnails import (
    THUMBNAIL_QUALITY,
    THUMBNAIL_WIDTH,
    _fast_image_width,
    encode_thumbnail,
    generate_missing_thumbnails,
    thumbnail_needs_redo,
)
from .types import EMBEDDING_MODEL_VERSION

ProgressCallback = Callable[[str, int, int], None]

# app settings values passed straight through
DETECTOR_AI = "transnetv2_gpu"
DETECTOR_KEYFRAME = "keyframe_detection"


def _detect_scenes_with_label(
    video: str | Path,
    *,
    method: str = DETECTOR_KEYFRAME,
    accurate: bool = False,
    merge_short: bool = False,
    scene_cache_dir: str | Path | None = None,
    fps: float | None = None,
) -> tuple[list[tuple[int, int]], str]:
    """return (scenes_ms, canonical_detector_name) ('transnetv2' or 'keyframe')."""
    use_ai = accurate or method in (DETECTOR_AI, "transnetv2")
    if use_ai:
        from ..detection.ai_scene_detection import TRANSNET_AVAILABLE, decode_and_detect_scenes

        if TRANSNET_AVAILABLE:
            if merge_short or scene_cache_dir is not None:
                import numpy as np
                from ..detection.short_scenes import merge_short_scenes
                from ..infra.ipc import build_video_cache_prefix
                from ..video.probe_utils import probe_video_fps
                from ..video.scene_utils import scenes_to_objects

                scenes_secs, scenes_frames, decoded_frames = decode_and_detect_scenes(
                    video, return_frames=True
                )
                eff_fps = fps or probe_video_fps(video) or 24.0
                if scene_cache_dir is not None and len(scenes_secs) > 0:
                    cache_dir = Path(scene_cache_dir)
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    prefix = build_video_cache_prefix(Path(video))
                    for suffix, arr in (("secs", scenes_secs), ("frames", scenes_frames)):
                        target = cache_dir / f"{prefix}_transnet_{suffix}.npy"
                        tmp = cache_dir / f"{prefix}_transnet_{suffix}.tmp.npy"
                        with open(tmp, "wb") as f:
                            np.save(f, arr)
                        tmp.replace(target)
                if merge_short and len(scenes_secs) > 0:
                    scene_objs = scenes_to_objects(scenes_secs=scenes_secs, scenes_frames=scenes_frames)
                    merged = merge_short_scenes(
                        scene_objs, str(video), decoded_frames=decoded_frames, fps=eff_fps
                    )
                    del decoded_frames
                    scenes = [
                        (
                            int(round(float(s["start_sec"]) * 1000)),
                            max(int(round(float(s["start_sec"]) * 1000)) + 1, int(round(float(s["end_sec"]) * 1000))),
                        )
                        for s in merged
                    ]
                    if scenes:
                        return scenes, "transnetv2"
                else:
                    del decoded_frames
            else:
                scenes_secs, _ = decode_and_detect_scenes(video)
            scenes = [(int(s * 1000), int(e * 1000)) for s, e in scenes_secs]
            if scenes:
                return scenes, "transnetv2"

    from ..detection.keyframe import detect_scenes_by_keyframe

    keyframe_scenes = detect_scenes_by_keyframe(video)
    return [(int(s * 1000), int(e * 1000)) for s, e in keyframe_scenes], "keyframe"


def detect_scenes(
    video: str | Path,
    *,
    method: str = DETECTOR_KEYFRAME,
    accurate: bool = False,
) -> list[tuple[int, int]]:
    """return scene boundaries as (start_ms, end_ms) pairs."""
    scenes, _ = _detect_scenes_with_label(video, method=method, accurate=accurate)
    return scenes


def probe_video_metadata(video: str | Path) -> tuple[Optional[int], Optional[float], Optional[int], Optional[int]]:
    """return (duration_ms, fps, width, height) from container headers without decoding."""
    import av

    try:
        with av.open(str(video), options={"err_detect": "ignore_err"}) as container:
            if not container.streams.video:
                return None, None, None, None
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate and stream.average_rate > 0 else None
            width = int(stream.codec_context.width or stream.width or 0) or None
            height = int(stream.codec_context.height or stream.height or 0) or None
            duration_ms: Optional[int] = None
            if stream.duration is not None and stream.time_base is not None:
                duration_ms = int(float(stream.duration * stream.time_base) * 1000)
            elif container.duration is not None:
                duration_ms = int((container.duration / av.time_base) * 1000)
            return duration_ms, round(fps, 4) if fps else None, width, height
    except Exception:
        return None, None, None, None


def precut_scenes(raw) -> list[tuple[int, int]]:
    """normalize caller-supplied scene ranges as sorted (start_ms, end_ms)."""
    scenes: list[tuple[int, int]] = []
    for item in raw or []:
        try:
            start_ms, end_ms = int(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if start_ms >= 0 and end_ms > start_ms:
            scenes.append((start_ms, end_ms))
    return sorted(scenes)


def load_precut_scenes(path: str | Path) -> list[tuple[int, int]]:
    """load precut scenes from a json file."""
    import json

    return precut_scenes(json.loads(Path(path).read_text(encoding="utf-8")))


def index_video(
    database: str | Path,
    video: str | Path,
    *,
    device: Optional[str] = None,
    max_patches: int = 256,
    batch_size: int = 16,
    accurate: bool = False,
    method: str = DETECTOR_KEYFRAME,
    generate_thumbnails: bool = True,
    scenes: Optional[list[tuple[int, int]]] = None,
    on_progress: Optional[ProgressCallback] = None,
    merge_short: bool = False,
    scene_cache_dir: Optional[str | Path] = None,
    out_scenes: Optional[list[tuple[int, int]]] = None,
) -> int:
    """index one video into a database and return scenes written."""
    from ..infra.ipc import log
    from .embedding import is_model_loaded

    video_path = Path(video).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"No such video: {video_path}")

    def report(stage: str, done: int, total: int) -> None:
        if on_progress:
            on_progress(stage, done, total)

    if scenes:
        effective_detector = "precut"
        log(f"[diag] scene scout {video_path.name} | using {len(scenes)} pre-cut scenes, detection skipped")
    else:
        report("detecting", 0, 1)
        log(f"[diag] scene scout {video_path.name} | detecting scenes using {method}...")
        scenes, effective_detector = _detect_scenes_with_label(
            video_path,
            method=method,
            accurate=accurate,
            merge_short=merge_short,
            scene_cache_dir=scene_cache_dir,
        )
        if not scenes:
            log(f"[diag] scene scout {video_path.name} | no scenes detected")
            return 0
        log(f"[diag] scene scout {video_path.name} | detected {len(scenes)} scenes ({effective_detector})")

    if out_scenes is not None:
        out_scenes.extend(scenes)

    file_size, content_fp = compute_content_fingerprint(video_path)
    duration_ms, fps, width, height = probe_video_metadata(video_path)

    keyframes, times, rate = _packet_times(video_path)
    # embed batches as frames are sampled so gpu overlaps with decode
    embedder = _BackgroundEmbedder(device=device, max_patches=max_patches, batch_size=batch_size)
    report("sampling", 0, len(scenes))
    try:
        frames = sample_scene_frames(
            video_path,
            scenes,
            on_progress=lambda done, total: report("sampling", done, total),
            max_patches=max_patches,
            on_frame=embedder.add,
            packet_info=(keyframes, times, rate),
        )
    except BaseException:
        embedder.abandon()
        raise
    log(f"[diag] scene scout {video_path.name} | sampled {len(frames)} frames")

    # announce model loading only after decode so it doesn't overwrite sampling progress
    unsub_load = None
    if not is_model_loaded():
        from .embedding import subscribe_load_progress

        report("loading_model", 0, 100)
        log(f"[diag] scene scout {video_path.name} | loading SigLIP 2 model weights...")
        unsub_load = subscribe_load_progress(lambda done, total: report("loading_model", done, total))

    last_log_pct = -1

    def on_embed_progress(done: int, total: int) -> None:
        nonlocal last_log_pct
        report("embedding", done, total)
        if total > 0:
            pct = done * 100 // total
            if pct != last_log_pct and (pct % 20 == 0 or done == total):
                last_log_pct = pct
                log(f"[diag] scene scout {video_path.name} | embedding {done}/{total} ({pct}%)")

    try:
        vectors = embedder.finish(len(frames), on_embed_progress)
    finally:
        if unsub_load is not None:
            unsub_load()

    sampling_cfg = {
        "frames_per_scene": 1,
        "pooling": "none",
        "max_patches": int(max_patches),
    }
    video_id = scoutdb.upsert_video(
        database,
        str(video_path),
        video_path.stat().st_mtime,
        status="indexing",
        model_id=EMBEDDING_MODEL_VERSION,
        detector=effective_detector,
        sampling_strategy=SAMPLING_STRATEGY_V1,
        sampling_config=sampling_cfg,
        file_size=file_size,
        content_fingerprint=content_fp,
        duration_ms=duration_ms,
        fps=fps,
        width=width,
        height=height,
    )

    thumbnails = [encode_thumbnail(f) for f in frames] if generate_thumbnails else None
    scoutdb.insert_video_scenes(database, video_id, scenes, vectors, thumbnails)
    scoutdb.mark_video_complete(database, video_id)
    report("done", len(scenes), len(scenes))
    log(f"[diag] scene scout {video_path.name} | indexed {len(scenes)} scenes successfully")

    return len(scenes)


_END = object()


class _BackgroundEmbedder:
    """embed sampled frames in batches on a worker thread while decode runs."""

    def __init__(self, *, device: Optional[str], max_patches: int, batch_size: int):
        self._queue: queue.Queue = queue.Queue(maxsize=max(16, batch_size * 3))
        self._rows: list = []
        self._order: list[int] = []
        self._done = 0
        self._error: Optional[BaseException] = None
        self._abandoned = False
        self._thread = threading.Thread(target=self._run, args=(device, max_patches, batch_size), daemon=True)
        self._thread.start()

    def add(self, index: int, frame) -> None:
        self._queue.put((index, frame))

    def _run(self, device: Optional[str], max_patches: int, batch_size: int) -> None:
        from .embedding import embed_frames

        batch: list = []
        try:
            while True:
                item = self._queue.get()
                if self._abandoned:
                    return
                if item is not _END:
                    self._order.append(item[0])
                    batch.append(item[1])
                if batch and (item is _END or len(batch) >= batch_size):
                    self._rows.append(embed_frames(batch, device=device, max_patches=max_patches, batch_size=batch_size))
                    self._done += len(batch)
                    batch = []
                if item is _END:
                    return
        except BaseException as exc:  # noqa: BLE001
            self._error = exc

    def finish(self, total: int, on_progress: Callable[[int, int], None]):
        """wait for remaining batches and return ordered (n, d) vectors."""
        import numpy as np

        self._queue.put(_END)
        reported = 0
        while self._thread.is_alive():
            self._thread.join(timeout=0.2)
            if self._done != reported:
                reported = self._done
                on_progress(reported, total)
        if self._error is not None:
            raise self._error
        if reported != self._done:
            on_progress(self._done, total)
        if not self._rows:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack(self._rows)[np.argsort(self._order)]

    def abandon(self) -> None:
        """stop worker after a failed decode without embedding remaining frames."""
        self._abandoned = True
        self._queue.put(_END)


def backfill_motion(
    database: str | Path,
    on_progress: Optional[ProgressCallback] = None,
) -> int:
    """measure motion for every indexed video lacking it."""
    from ..infra.ipc import log
    from .motion import MOTION_VERSION, collect_scene_motion

    pending = scoutdb.videos_missing_motion(database, MOTION_VERSION)
    total_scenes = sum(len(scenes) for _, _, scenes in pending)
    done_scenes = written = 0
    if on_progress:
        on_progress("motion", 0, total_scenes)

    for video_id, filepath, scenes in pending:
        if not Path(filepath).is_file():
            log(f"[diag] scene scout motion | source missing, skipped: {Path(filepath).name}")
            done_scenes += len(scenes)
            continue
        ranges = [(start, end) for _, start, end in scenes]
        measured = collect_scene_motion(
            filepath,
            ranges,
            on_progress=(lambda d, _t, base=done_scenes: on_progress("motion", base + d, total_scenes))
            if on_progress
            else None,
        )
        by_scene_index = {scenes[i][0]: value for i, value in measured.items()}
        written += scoutdb.insert_scene_motion(database, video_id, by_scene_index, MOTION_VERSION)
        done_scenes += len(scenes)
        log(f"[diag] scene scout motion | {Path(filepath).name}: {len(by_scene_index)} scenes")

    if on_progress:
        on_progress("done", total_scenes, total_scenes)
    return written


def model_version() -> str:
    return EMBEDDING_MODEL_VERSION


__all__ = [
    "BLANK_CHECK_WIDTH",
    "BLANK_DETAIL_THRESHOLD",
    "DETECTOR_AI",
    "DETECTOR_KEYFRAME",
    "KEYFRAME_SNAP_FRAMES",
    "ProgressCallback",
    "SAMPLING_STRATEGY_V1",
    "THUMBNAIL_QUALITY",
    "THUMBNAIL_WIDTH",
    "backfill_motion",
    "detect_scenes",
    "encode_thumbnail",
    "generate_missing_thumbnails",
    "index_video",
    "is_blank_frame",
    "load_precut_scenes",
    "model_version",
    "precut_scenes",
    "probe_video_metadata",
    "sample_frames",
    "sample_scene_frames",
    "thumbnail_needs_redo",
]
