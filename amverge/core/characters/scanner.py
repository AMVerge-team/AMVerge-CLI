from __future__ import annotations

import math
import os
import time
from contextlib import ExitStack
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


def _read_frames_pyav(video_path: str, timestamps: Sequence[float]) -> tuple[list[tuple[int, np.ndarray]], float]:
    import av

    frames: list[tuple[int, np.ndarray]] = []
    fps = 24.0
    with av.open(video_path) as container:
        if not container.streams.video:
            return [], fps
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = max(1, min(4, (os.cpu_count() or 4) // 2))
        if stream.average_rate:
            fps = float(stream.average_rate)
        time_base = float(stream.time_base) if stream.time_base else (1.0 / fps)

        for idx, ts in enumerate(timestamps):
            target_pts = max(0, int(ts / time_base)) if time_base > 0 else 0
            try:
                container.seek(target_pts, stream=stream, any_frame=False, backward=True)
            except Exception:
                pass
            chosen: Optional[np.ndarray] = None
            frame_idx = int(round(ts * fps))
            for frame in container.decode(stream):
                f_ts = float(frame.pts * time_base) if frame.pts is not None else ts
                if f_ts >= ts - (0.5 / max(fps, 1.0)) or chosen is None:
                    chosen = frame.to_ndarray(format="rgb24")
                    frame_idx = int(round(f_ts * fps))
                if f_ts >= ts:
                    break
            if chosen is not None:
                frames.append((frame_idx if frame_idx >= 0 else idx, _resize_frame_if_needed(chosen)))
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
        self.fps: float = 24.0
        self._time_base: float = 1.0 / 24.0
        self._last_ts: float = -1.0

    def __enter__(self) -> "SequentialVideoReader":
        if self.video_path and os.path.isfile(self.video_path):
            try:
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
                    self._decoder = self._container.decode(self._stream)
            except Exception:
                self.close()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
        self._container = None
        self._stream = None
        self._decoder = None

    def read(self, timestamps: Sequence[float]) -> tuple[list[tuple[int, np.ndarray]], float]:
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
                target_pts = max(0, int(ts / self._time_base)) if self._time_base > 0 else 0
                try:
                    self._container.seek(target_pts, stream=self._stream, any_frame=False, backward=True)
                    self._decoder = self._container.decode(self._stream)
                except Exception:
                    return read_video_frames(self.video_path, timestamps)

            chosen: Optional[np.ndarray] = None
            frame_idx = int(round(ts * self.fps))
            assert self._decoder is not None
            for frame in self._decoder:
                f_ts = float(frame.pts * self._time_base) if frame.pts is not None else ts
                self._last_ts = f_ts
                if f_ts >= ts - half_frame or chosen is None:
                    chosen = frame.to_ndarray(format="rgb24")
                    frame_idx = int(round(f_ts * self.fps))
                if f_ts >= ts - half_frame:
                    break
            if chosen is not None:
                frames.append((frame_idx if frame_idx >= 0 else idx, _resize_frame_if_needed(chosen)))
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
    """Save a head crop RGB array as a square WebP thumbnail."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb_crop, mode="RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    img.save(str(dest), format="WEBP", quality=quality)
    return str(dest)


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

    emit_stage("detect", f"Scanning {total_scenes} scenes ({mode} mode)...")

    tracker_params = TrackerParams.anime() if mode == "full" else TrackerParams.fast()
    cluster_params = ClusterParams(
        core_dets=2 if mode == "full" else 1,
        min_tracks=2 if total_scenes >= 4 else 1,
    )

    with CharacterStore(db_path) as store, ExitStack() as stack:
        store.clear_scan_data()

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
            if seq_reader is not None and mode == "full":
                ep_fps = seq_reader.fps
            for sc in ep.get("scenes") or []:
                clip_id = str(sc["clipId"])
                start_sec = float(sc["startSec"])
                end_sec = float(sc["endSec"])
                clip_path = sc.get("clipPath")
                thumb_path = sc.get("thumbPath")

                scene_key = store.upsert_scene(
                    episode_id=ep_id,
                    clip_id=clip_id,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    clip_path=clip_path,
                    thumb_path=thumb_path,
                )

                if seq_reader is not None:
                    use_clip = False
                    timestamps = sample_scene_timestamps(start_sec, end_sec, mode=mode, fps=ep_fps)
                    decoded, fps = seq_reader.read(timestamps)
                else:
                    # Prefer cut clip if it exists on disk; otherwise seek inside sourcePath.
                    use_clip = bool(clip_path and os.path.isfile(str(clip_path)))
                    video_file = str(clip_path) if use_clip else source_path
                    sample_start = 0.0 if use_clip else start_sec
                    sample_end = max(0.0, end_sec - start_sec) if use_clip else end_sec
                    timestamps = sample_scene_timestamps(sample_start, sample_end, mode=mode, fps=ep_fps)
                    decoded, fps = reader(video_file, timestamps)
                base_frame = int(round(start_sec * fps))

                samples_for_tracker: list[tuple[int, list[Observation]]] = []
                best_scene_obs: Optional[Observation] = None
                for sample_idx, (local_frame, rgb) in enumerate(decoded):
                    h, w = rgb.shape[:2]
                    dets = detector.detect(rgb)
                    if not dets:
                        continue
                    face_dets = detector.detect_faces(rgb) if hasattr(detector, "detect_faces") else []
                    crops = [crop_head(rgb, d.bbox, scale=CROP_SCALE, out_size=CROP_SIZE) for d in dets]
                    embs = embedder.embed_crops(crops)
                    abs_frame = (base_frame + local_frame) if use_clip else local_frame
                    if mode == "fast":
                        # Keep monotonic sample frame indices aligned with episode timeline.
                        abs_frame = base_frame + sample_idx

                    emb_norm_floor = float(getattr(embedder, "norm_floor", NORM_FLOOR))
                    emb_norm_full = float(getattr(embedder, "norm_full", NORM_FULL))
                    emb_use_norm = bool(getattr(embedder, "use_norm_for_clarity", True))

                    obs_list: list[Observation] = []
                    for d, crop, (vec, raw_norm) in zip(dets, crops, embs):
                        if raw_norm <= 0.0:
                            continue
                        norm_bbox = (
                            d.bbox[0] / float(w),
                            d.bbox[1] / float(h),
                            d.bbox[2] / float(w),
                            d.bbox[3] / float(h),
                        )
                        rel_h = max(0.0, norm_bbox[3] - norm_bbox[1])
                        has_face = any(face_overlaps_head(f.bbox, d.bbox, 0.3) for f in face_dets)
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
                            frame=abs_frame,
                            bbox=norm_bbox,
                            score=d.score,
                            norm=raw_norm,
                            quality=q,
                            embedding=vec,
                            thumb_rgb=thumb_crop,
                            has_face=has_face,
                            is_implied=bool(getattr(d, "is_implied", False)),
                        )
                        obs_list.append(obs)
                        faces_found += 1
                        if (
                            obs.quality >= LIVE_PREVIEW_MIN_QUALITY
                            and obs.thumb_rgb is not None
                            and (best_scene_obs is None or obs.quality > best_scene_obs.quality)
                        ):
                            best_scene_obs = obs
                    if obs_list:
                        samples_for_tracker.append((abs_frame, obs_list))

                samples_for_tracker.sort(key=lambda item: item[0])
                shot_start = base_frame
                shot_end = max(base_frame + 1, int(round(end_sec * fps)))
                scene_tracks: list[Track] = track_scene(
                    shot_start, shot_end, samples_for_tracker, params=tracker_params
                )

                for tr in scene_tracks:
                    tid = store.insert_track(
                        scene_key=scene_key,
                        episode_id=ep_id,
                        start_frame=tr.start_frame,
                        end_frame=tr.end_frame,
                        seen_frames=tr.seen_frames,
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
                            start_frame=tr.start_frame,
                            end_frame=tr.end_frame,
                            seen_frames=tr.seen_frames,
                            embedding=tr.embedding,
                            quality=tr.quality,
                            dets=len(tr.dets),
                            has_face=bool(tr.best_obs.has_face),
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

        char_ids: list[str] = []
        for idx, cl in enumerate(result.clusters, start=1):
            cid = cl.pin_key or f"char_{idx:03d}"
            char_ids.append(cid)
            # Pick clearest + most typical portrait (quality + cosine similarity to cluster centroid)
            # so a stray back-of-head outlier does not beat a clear front-facing shot.
            centroid = np.mean([track_inputs[mi].embedding for mi in cl.member_indices], axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-6:
                centroid = centroid / c_norm

            def _portrait_rank(mi: int) -> float:
                ti = track_inputs[mi]
                sim = float(np.dot(ti.embedding, centroid)) if c_norm > 1e-6 else 0.0
                face_bonus = 0.35 if ti.has_face else 0.0
                return 0.55 * ti.quality + 0.45 * max(0.0, sim) + face_bonus

            best_member_i = max(cl.member_indices, key=_portrait_rank)
            best_tid = track_inputs[best_member_i].track_id
            thumb_rgb = track_thumbs.get(best_tid)
            saved_thumb: Optional[str] = None
            if thumb_rgb is not None:
                saved_thumb = save_character_thumbnail(thumb_rgb, os.path.join(str(thumbs_dir), f"{cid}.webp"))
            store.upsert_character(
                char_id=cid,
                name=f"Character {idx}",
                thumbnail_path=saved_thumb,
                centroid=cl.centroid,
                is_renamed=False,
            )

        for ti, assign in zip(track_inputs, result.assignments):
            if assign.cluster_idx is not None and assign.kind in ("auto", "pinned"):
                store.set_track_assignment(
                    track_id=ti.track_id,
                    character_id=char_ids[assign.cluster_idx],
                    assignment=assign.kind,
                    similarity=assign.similarity,
                )

        store.conn.commit()
        store.rebuild_scene_characters()
        clusters = store.build_character_clusters()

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
