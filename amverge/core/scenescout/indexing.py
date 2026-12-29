"""index videos into scene scout: detect scenes, sample frames, embed, write to sqlite."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import queue
import threading
from pathlib import Path
from typing import Callable, Optional

from . import db as scoutdb
from .fingerprint import compute_content_fingerprint
from .pooling import (
    DEFAULT_PRESET,
    PoolingConfig,
    SAMPLING_STRATEGY_ADAPTIVE_V1,
    cluster_and_pool_scene,
    resolve_pooling_config,
)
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
    sample_scene_frames_adaptive,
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
DETECTOR_REUSE = "reuse_scenes"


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
            scenes = [
                (
                    int(round(float(s) * 1000)),
                    max(int(round(float(s) * 1000)) + 1, int(round(float(e) * 1000))),
                )
                for s, e in scenes_secs
            ]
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


def _probe_stream_details(video: str | Path) -> tuple[Optional[str], bool, bool]:
    """Read ``(codec, high_bit_depth, has_rotation)`` from container stream headers."""
    import av

    try:
        with av.open(str(video), options={"err_detect": "ignore_err"}) as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                return None, False, False
            ctx = stream.codec_context
            codec = ctx.name or None
            pix_fmt = (ctx.pix_fmt or "").lower()
            bits = getattr(ctx, "bits_per_raw_sample", 0) or 0
            high_bit_depth = any(t in pix_fmt for t in ("10", "12", "16", "p010", "p016")) or int(bits) > 8
            rot = (stream.metadata or {}).get("rotate")
            has_rot = bool(rot and float(rot) % 360 != 0)
            return codec, high_bit_depth, has_rot
    except Exception:
        return None, False, False


def _resolve_batch_size(device: Optional[str], batch_size: Optional[int]) -> int:
    if batch_size is not None:
        return max(1, int(batch_size))
    try:
        from ..infra.hardware import detect_hardware_profile

        return detect_hardware_profile(device).default_embed_batch_size
    except Exception:
        return 4


def index_video(
    database: str | Path,
    video: str | Path,
    *,
    device: Optional[str] = None,
    max_patches: int = 256,
    batch_size: Optional[int] = None,
    accurate: bool = False,
    method: str = DETECTOR_KEYFRAME,
    generate_thumbnails: bool = True,
    scenes: Optional[list[tuple[int, int]]] = None,
    on_progress: Optional[ProgressCallback] = None,
    merge_short: bool = False,
    scene_cache_dir: Optional[str | Path] = None,
    out_scenes: Optional[list[tuple[int, int]]] = None,
    indexing_quality: str = DEFAULT_PRESET,
    pooling_config: Optional[PoolingConfig] = None,
    queue_item_id: Optional[int] = None,
    source_folder: Optional[str] = None,
    append: bool = False,
) -> int:
    """index one video into a database and return scenes written."""
    from ..infra.hardware import set_background_priority
    from ..infra.ipc import log
    from .embedding import ensure_runtime_imports, is_model_loaded

    set_background_priority()
    eff_batch_size = _resolve_batch_size(device, batch_size)

    video_path = Path(video).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"No such video: {video_path}")

    existing_video_id: Optional[int] = None
    if append and scenes:
        profile = scoutdb.get_video_indexing_profile(database, str(video_path))
        if profile is not None:
            existing_video_id, existing_ranges, db_preset, db_max_patches = profile
            if db_preset:
                indexing_quality = db_preset
            if db_max_patches:
                max_patches = db_max_patches
            scenes = [
                (s_ms, e_ms)
                for s_ms, e_ms in scenes
                if not any(abs(s_ms - es) <= 80 and abs(e_ms - ee) <= 80 for es, ee in existing_ranges)
            ]
            if not scenes:
                if on_progress:
                    on_progress("done", 0, 0)
                return 0

    reuse_requested = (method or "").strip().lower() in (
        DETECTOR_REUSE,
        "reuse_cuts",
        "reuse",
        "existing_cuts",
    )
    if reuse_requested:
        profile = scoutdb.get_video_indexing_profile(database, str(video_path))
        db_ranges = profile[1] if profile is not None else []
        if db_ranges:
            scenes = db_ranges
            log(f"[diag] scene scout {video_path.name} | reuse_scenes: loaded {len(scenes)} existing DB cuts")
        elif scenes:
            log(f"[diag] scene scout {video_path.name} | reuse_scenes: using {len(scenes)} passed cuts")
        else:
            try:
                from ..detection.ai_scene_detection import TRANSNET_AVAILABLE

                method = DETECTOR_AI if TRANSNET_AVAILABLE else DETECTOR_KEYFRAME
            except Exception:
                method = DETECTOR_KEYFRAME
            log(
                f"[diag] scene scout {video_path.name} | reuse_scenes: no existing cuts found, "
                f"falling back to {method}"
            )

    pooling_cfg = pooling_config or resolve_pooling_config(indexing_quality)

    def report(stage: str, done: int, total: int) -> None:
        if on_progress:
            on_progress(stage, done, total)

    # wait for or resolve lazy torch/transformers/scipy dll imports before pyav decoding runs
    ensure_runtime_imports()

    file_size, content_fp = compute_content_fingerprint(video_path)
    duration_ms, fps, width, height = probe_video_metadata(video_path)

    fused_embedder: Optional[_AdaptiveBackgroundEmbedder] = None
    fused_scenes: Optional[list[tuple[int, int]]] = None
    want_ai = not scenes and (accurate or method in (DETECTOR_AI, "transnetv2"))

    if want_ai and os.environ.get("AMVERGE_SCOUT_FUSED", "1").strip() != "0" and width and height and fps:
        from ..detection.ai_scene_detection import TRANSNET_AVAILABLE
        from .fused_decode import stream_detect_and_sample

        if TRANSNET_AVAILABLE:
            codec, high_bit_depth, has_rot = _probe_stream_details(video_path)
            if not has_rot:
                report("detecting", 0, 100)
                log(f"[diag] scene scout {video_path.name} | fused TransNetV2+sampling start ({pooling_cfg.preset})")
                fused_embedder = _AdaptiveBackgroundEmbedder(
                    device=device,
                    max_patches=max_patches,
                    batch_size=eff_batch_size,
                    pooling_config=pooling_cfg,
                    generate_thumbnails=generate_thumbnails,
                )
                last_detect_pct = -1

                def _on_detect_prog(done_f: int, total_f: int) -> None:
                    nonlocal last_detect_pct
                    pct = int(min(50, round(50 * done_f / max(1, total_f))))
                    if pct != last_detect_pct:
                        last_detect_pct = pct
                        report("detecting", pct, 100)

                try:
                    fused_res = stream_detect_and_sample(
                        video_path,
                        pooling_config=pooling_cfg,
                        max_patches=max_patches,
                        generate_thumbnails=generate_thumbnails,
                        merge_short=merge_short,
                        device=device,
                        fps=fps,
                        width=width,
                        height=height,
                        codec=codec,
                        high_bit_depth=high_bit_depth,
                        scene_cache_dir=scene_cache_dir,
                        on_detect_progress=_on_detect_prog,
                        on_scene_ready=lambda s_idx, dur, ts, fr, q, b: fused_embedder.add_scene(
                            s_idx, dur, ts, fr, q, b
                        ),
                    )
                except BaseException as exc:
                    fused_embedder.abandon()
                    fused_embedder = None
                    if not isinstance(exc, Exception):
                        raise
                    log(f"[diag] fused decode fallback to 2-pass ({type(exc).__name__}: {exc})")
                    fused_res = None

                if fused_res is not None and fused_embedder is not None:
                    fused_scenes, _, _ = fused_res
                    scenes = fused_scenes
                    effective_detector = "transnetv2"
                    log(
                        f"[diag] scene scout {video_path.name} | fused detected & sampled "
                        f"{len(scenes)} scenes ({pooling_cfg.preset})"
                    )
                elif fused_embedder is not None:
                    fused_embedder.abandon()
                    fused_embedder = None

    if fused_embedder is not None and scenes:
        embedder = fused_embedder
        if out_scenes is not None:
            out_scenes.extend(scenes)
    else:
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
                fps=fps,
            )
            if not scenes:
                log(f"[diag] scene scout {video_path.name} | no scenes detected")
                return 0
            log(f"[diag] scene scout {video_path.name} | detected {len(scenes)} scenes ({effective_detector})")

        if out_scenes is not None:
            out_scenes.extend(scenes)

        keyframes, times, rate = _packet_times(video_path)
        # embed & cluster scenes on a worker thread as decode streams scene bundles
        embedder = _AdaptiveBackgroundEmbedder(
            device=device,
            max_patches=max_patches,
            batch_size=eff_batch_size,
            pooling_config=pooling_cfg,
            generate_thumbnails=generate_thumbnails,
        )
        report("sampling", 0, len(scenes))
        try:
            sample_scene_frames_adaptive(
                video_path,
                scenes,
                pooling_config=pooling_cfg,
                on_progress=lambda done, total: report("sampling", done, total),
                max_patches=max_patches,
                on_scene_ready=embedder.add_scene,
                packet_info=(keyframes, times, rate),
            )
        except BaseException:
            embedder.abandon()
            raise
        log(f"[diag] scene scout {video_path.name} | sampled {len(scenes)} scenes ({pooling_cfg.preset})")

    # announce model loading only after decode so it doesn't overwrite sampling progress
    unsub_load = None
    if not is_model_loaded():
        from .embedding import subscribe_load_progress

        report("loading_model", 0, 100)
        log(f"[diag] scene scout {video_path.name} | loading SigLIP 2 model weights...")
        unsub_load = subscribe_load_progress(lambda stage, done, total: report(stage, done, total))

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
        if existing_video_id is not None:
            vectors, scene_map, thumbnails = embedder.finish(len(scenes), on_embed_progress)
            added = scoutdb.append_video_scenes(
                database,
                existing_video_id,
                scenes,
                vectors,
                thumbnails if generate_thumbnails else None,
                scene_map=scene_map,
                dtype=pooling_cfg.dtype,
            )
            report("done", added, added)
            log(
                f"[diag] scene scout {video_path.name} | appended {added} scenes "
                f"({len(vectors)} vectors, preset={pooling_cfg.preset}) successfully"
            )
            return added

        sampling_cfg = pooling_cfg.to_sampling_config(max_patches)
        video_id = scoutdb.upsert_video(
            database,
            str(video_path),
            video_path.stat().st_mtime,
            status="indexing",
            model_id=EMBEDDING_MODEL_VERSION,
            detector=effective_detector,
            sampling_strategy=SAMPLING_STRATEGY_ADAPTIVE_V1,
            sampling_config=sampling_cfg,
            file_size=file_size,
            content_fingerprint=content_fp,
            duration_ms=duration_ms,
            fps=fps,
            width=width,
            height=height,
            explicit_root=source_folder,
        )
        total_vectors = 0

        def on_chunk(start_idx: int, count: int, chunk_vecs, chunk_map, chunk_thumbs) -> None:
            nonlocal total_vectors
            total_vectors += int(chunk_vecs.shape[0]) if getattr(chunk_vecs, "ndim", 0) == 2 else 0
            scoutdb.append_video_scenes(
                database,
                video_id,
                scenes[start_idx : start_idx + count],
                chunk_vecs,
                chunk_thumbs if generate_thumbnails else None,
                scene_map=chunk_map,
                dtype=pooling_cfg.dtype,
                mark_complete=False,
            )

        embedder.finish(len(scenes), on_embed_progress, on_chunk=on_chunk)
        scoutdb.mark_video_complete(
            database,
            video_id,
            queue_item_id=queue_item_id,
            video_filepath=str(video_path),
        )
        report("done", len(scenes), len(scenes))
        log(
            f"[diag] scene scout {video_path.name} | indexed {len(scenes)} scenes "
            f"({total_vectors} vectors, preset={pooling_cfg.preset}) successfully"
        )
        return len(scenes)
    finally:
        if unsub_load is not None:
            unsub_load()


_END = object()


def _put_worker_item(
    q: queue.Queue,
    item,
    *,
    get_error: Callable[[], Optional[BaseException]],
    is_abandoned: Callable[[], bool],
    thread: Optional[threading.Thread] = None,
) -> bool:
    """Enqueue an item with bounded waits, aborting immediately if the worker errored or died."""
    while True:
        err = get_error()
        if err is not None:
            raise err
        if is_abandoned():
            return False
        if thread is not None and not thread.is_alive():
            err = get_error()
            if err is not None:
                raise err
            return False
        try:
            q.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue


def _drain_and_end_worker(q: queue.Queue) -> None:
    while not q.empty():
        try:
            q.get_nowait()
        except queue.Empty:
            break
    try:
        q.put_nowait(_END)
    except queue.Full:
        pass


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
        _put_worker_item(
            self._queue,
            (index, frame),
            get_error=lambda: self._error,
            is_abandoned=lambda: self._abandoned,
            thread=self._thread,
        )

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

        _put_worker_item(
            self._queue,
            _END,
            get_error=lambda: self._error,
            is_abandoned=lambda: self._abandoned,
            thread=self._thread,
        )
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
        _drain_and_end_worker(self._queue)


class _AdaptiveBackgroundEmbedder:
    """Batch sampled multi-frame scene bundles onto GPU, cluster-pool, and encode thumbnails."""

    def __init__(
        self,
        *,
        device: Optional[str],
        max_patches: int,
        batch_size: int,
        pooling_config: PoolingConfig,
        generate_thumbnails: bool = True,
    ):
        self._queue: queue.Queue = queue.Queue(maxsize=max(16, batch_size * 2))
        self._pooling_cfg = pooling_config
        self._generate_thumbnails = generate_thumbnails
        self._thumb_pool = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="scout-thumb")
            if generate_thumbnails
            else None
        )
        self._scene_outputs: dict[int, tuple] = {}
        self._output_lock = threading.Lock()
        self._next_flush_idx = 0
        self._done = 0
        self._error: Optional[BaseException] = None
        self._abandoned = False
        self._thread = threading.Thread(target=self._run, args=(device, max_patches, batch_size), daemon=True)
        self._thread.start()

    def add_scene(
        self,
        scene_idx: int,
        duration_ms: int,
        timestamps: list[int],
        frames: list,
        qualities: list[float],
        is_blanks: list[bool],
    ) -> None:
        _put_worker_item(
            self._queue,
            (scene_idx, duration_ms, timestamps, frames, qualities, is_blanks),
            get_error=lambda: self._error,
            is_abandoned=lambda: self._abandoned,
            thread=self._thread,
        )

    def _run(self, device: Optional[str], max_patches: int, batch_size: int) -> None:
        import numpy as np

        from .embedding import embed_frames

        eff_batch = max(1, int(batch_size))
        pending_frames: list = []
        pending_meta: list[tuple[int, int]] = []
        in_flight: dict[int, dict] = {}

        def _dispatch_chunk(chunk_frames: list, chunk_meta: list[tuple[int, int]]) -> None:
            if not chunk_frames:
                return
            vecs = embed_frames(chunk_frames, device=device, max_patches=max_patches, batch_size=eff_batch)
            for row_idx, (s_idx, local_idx) in enumerate(chunk_meta):
                state = in_flight[s_idx]
                state["vecs"][local_idx] = vecs[row_idx]
                state["remaining"] -= 1
                if state["remaining"] == 0:
                    in_flight.pop(s_idx)
                    pooled, thumb_local = cluster_and_pool_scene(
                        np.vstack(state["vecs"]),
                        state["timestamps"],
                        state["qualities"],
                        state["is_blanks"],
                        state["duration_ms"],
                        self._pooling_cfg,
                    )
                    thumb_fut = (
                        self._thumb_pool.submit(encode_thumbnail, state["frames"][thumb_local])
                        if self._thumb_pool is not None
                        else None
                    )
                    with self._output_lock:
                        self._scene_outputs[s_idx] = (pooled, thumb_fut)
                    self._done += 1

        try:
            while True:
                item = self._queue.get()
                if self._abandoned:
                    return
                if item is not _END:
                    s_idx, duration_ms, timestamps, frames, qualities, is_blanks = item
                    n_frames = len(frames)
                    if n_frames > 0:
                        in_flight[s_idx] = {
                            "duration_ms": duration_ms,
                            "timestamps": timestamps,
                            "frames": frames,
                            "qualities": qualities,
                            "is_blanks": is_blanks,
                            "vecs": [None] * n_frames,
                            "remaining": n_frames,
                        }
                        pending_frames.extend(frames)
                        pending_meta.extend((s_idx, local_idx) for local_idx in range(n_frames))
                while len(pending_frames) >= eff_batch:
                    chunk_frames = pending_frames[:eff_batch]
                    chunk_meta = pending_meta[:eff_batch]
                    del pending_frames[:eff_batch]
                    del pending_meta[:eff_batch]
                    _dispatch_chunk(chunk_frames, chunk_meta)
                if item is _END:
                    if pending_frames:
                        _dispatch_chunk(pending_frames, pending_meta)
                        pending_frames.clear()
                        pending_meta.clear()
                    return
        except BaseException as exc:  # noqa: BLE001
            self._error = exc

    @staticmethod
    def _assemble_chunk(items: list[tuple[int, object, object]]):
        import numpy as np

        ordered_vecs = []
        ordered_map: list[int] = []
        ordered_thumbs: list[Optional[bytes]] = []
        for local_idx, (_, pooled, thumb_fut) in enumerate(items):
            ordered_vecs.append(pooled)
            ordered_map.extend([local_idx] * int(pooled.shape[0]))
            ordered_thumbs.append(thumb_fut.result() if thumb_fut is not None else None)
        return (
            np.vstack(ordered_vecs),
            np.asarray(ordered_map, dtype=np.uint32),
            ordered_thumbs,
        )

    def _pop_ready_chunk(self, min_scenes: int = 24, force: bool = False):
        with self._output_lock:
            idx = self._next_flush_idx
            ready: list[tuple[int, object, object]] = []
            while idx in self._scene_outputs:
                pooled, thumb_fut = self._scene_outputs[idx]
                ready.append((idx, pooled, thumb_fut))
                idx += 1
            if not ready or (not force and len(ready) < min_scenes):
                return None
            for s_idx, _, _ in ready:
                self._scene_outputs.pop(s_idx)
            start_idx = self._next_flush_idx
            self._next_flush_idx = idx

        vecs, scene_map, thumbs = self._assemble_chunk(ready)
        return start_idx, len(ready), vecs, scene_map, thumbs

    def finish(
        self,
        total_scenes: int,
        on_progress: Callable[[int, int], None],
        on_chunk: Optional[Callable[[int, int, object, object, list[Optional[bytes]]], None]] = None,
    ):
        import numpy as np

        ok = False
        try:
            _put_worker_item(
                self._queue,
                _END,
                get_error=lambda: self._error,
                is_abandoned=lambda: self._abandoned,
                thread=self._thread,
            )
            reported = 0
            while self._thread.is_alive():
                self._thread.join(timeout=0.2)
                if self._done != reported:
                    reported = self._done
                    on_progress(reported, total_scenes)
                if on_chunk is not None:
                    while (chunk := self._pop_ready_chunk(min_scenes=24, force=False)) is not None:
                        on_chunk(*chunk)
            if self._error is not None:
                raise self._error
            if reported != self._done:
                on_progress(self._done, total_scenes)

            if on_chunk is not None:
                while (chunk := self._pop_ready_chunk(min_scenes=1, force=True)) is not None:
                    on_chunk(*chunk)
                ok = True
                return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.uint32), []

            with self._output_lock:
                if not self._scene_outputs:
                    ok = True
                    return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.uint32), []
                items = [
                    (s_idx, self._scene_outputs[s_idx][0], self._scene_outputs[s_idx][1])
                    for s_idx in sorted(self._scene_outputs)
                ]

            result = self._assemble_chunk(items)
            ok = True
            return result
        finally:
            if self._thumb_pool is not None:
                self._thumb_pool.shutdown(wait=ok, cancel_futures=not ok)

    def abandon(self) -> None:
        self._abandoned = True
        _drain_and_end_worker(self._queue)
        if self._thumb_pool is not None:
            self._thumb_pool.shutdown(wait=False, cancel_futures=True)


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
