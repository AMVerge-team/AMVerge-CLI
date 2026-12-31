from __future__ import annotations

import gc
import json
import uuid
from pathlib import Path

import typer

from ...core.infra.errors import error_payload, log_exception
from ...core.infra.ipc import emit_progress, emit_event, log, check_if_path_exists, build_video_cache_prefix


def backend(
    video_path: str = typer.Argument(..., help="Input video file"),
    output_dir: str = typer.Argument(..., help="Output directory for scene data"),
    scene_detection_method: str = typer.Argument("transnetv2_gpu", hidden=True),
    import_method: str = typer.Argument("video_files", hidden=True),
) -> None:
    """
    Called by Rust exactly like the original backend:
        amverge backend <video_path> <output_dir> <scene_detection_method> <import_method>

    ``scene_detection_method`` selects the device for TransNetV2 inference:
    a ``*_cpu`` value forces CPU, anything else (e.g. ``transnetv2_gpu``) uses
    CUDA when available and falls back to CPU otherwise.

    Emits IPC events to stderr and final JSON to stdout.
    """
    from ...core.detection.keyframe import detect_scenes_by_keyframe
    from ...core.video.probe_utils import (
        probe_video_dimensions,
        probe_video_duration,
        probe_video_fps,
        probe_video_frame_pts,
    )
    from ...core.video.scene_utils import (
        scenes_to_objects,
        transnet_scenes_to_seconds,
        transnet_scenes_to_seconds_with_pts,
    )
    from ...core.detection.short_scenes import merge_short_scenes
    from ...core.cutting.smart_cut import exact_copy_supported, run_two_phase_cuts, split_exact_copy_scenes
    from ...core.cutting.segmenter import run_ffmpeg_segment_streaming

    input_video = Path(video_path)
    out_dir = Path(output_dir)

    import numpy as np

    method = (scene_detection_method or "transnetv2_gpu").lower()
    use_keyframe = method.startswith("keyframe")

    input_video = Path(video_path)
    out_dir = Path(output_dir)

    cache_prefix = build_video_cache_prefix(input_video) if input_video.exists() else ""
    scenes_secs_path = out_dir / f"{cache_prefix}_{'keyframe' if use_keyframe else 'transnet'}_secs.npy"
    scenes_frames_path = out_dir / f"{cache_prefix}_{'keyframe' if use_keyframe else 'transnet'}_frames.npy"
    early_cache_hit = bool(cache_prefix and scenes_secs_path.exists() and scenes_frames_path.exists())

    if use_keyframe or early_cache_hit:
        device = "cpu"
        use_cuda = False
        detector_tag = "keyframe" if use_keyframe else "transnet"
        detector_name = "detect_scenes_by_keyframe" if use_keyframe else "run_model_one_pass"
        log(
            "[diag] scene backend via AMVerge CLI | "
            + ("method=keyframe_detection" if use_keyframe else "cache_hit=True (skipping torch import)")
        )
    else:
        from ...core.detection.ai_scene_detection import (
            decode_and_detect_scenes,
            decode_video_frames_nelux,
            run_model_one_pass,
        )
        try:
            import torch
        except ImportError:
            print(f"Install with: pip install amverge[ml]")
            raise SystemExit(1)

        from ...core.infra.hardware import detect_hardware_profile

        pref = "cpu" if method.endswith("_cpu") else None
        prof = detect_hardware_profile(pref)
        device = prof.torch_device
        use_cuda = prof.backend != "cpu"
        detector_tag = "transnet"
        detector_name = "run_model_one_pass"

        from ...core.detection.nelux_runtime import nelux_available
        # nelux exists for nvdec; only enable on genuine NVIDIA GPUs
        use_nelux = prof.is_nvidia and nelux_available()
        _gpu_name = prof.device_name if prof.backend != "cpu" else "none"
        log(
            f"[diag] scene backend via AMVerge CLI | torch={torch.__version__} "
            f"backend={prof.backend} cuda_available={torch.cuda.is_available()} "
            f"xpu_available={bool(getattr(torch, 'xpu', None) and torch.xpu.is_available())} "
            f"mps_available={bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())} "
            f"device={device} gpu={_gpu_name} nelux_available={use_nelux}"
        )

    def _error_exit(error: Exception) -> None:
        log_exception(
            "commands/sidecar/backend.py:backend",
            error,
            context={"method": detector_name, "device": device},
            include_traceback=True,
            level="FATAL",
        )
        print(
            json.dumps({
                "schema_version": "1.0",
                "run_id": str(uuid.uuid4()),
                "video": None,
                "cache": None,
                "scenes": [],
                "scenes_secs": [],
                "scenes_frames": [],
                "detector": {"method": detector_name, "device": device},
                "warnings": [],
                "error": error_payload("commands/sidecar/backend.py:backend", error),
            }),
            flush=True,
        )
        raise typer.Exit(1)

    try:
        emit_progress(0, "Loading video...")
        check_if_path_exists(str(input_video))
        out_dir.mkdir(parents=True, exist_ok=True)

        cache_hit = False
        decoded_frames = None

        emit_progress(5, "Preparing scene detection cache...")

        scenes_secs: np.ndarray
        scenes_frames: np.ndarray

        if scenes_secs_path.exists() and scenes_frames_path.exists():
            cache_hit = True
            scenes_secs = np.load(scenes_secs_path)
            scenes_frames = np.load(scenes_frames_path)
            emit_progress(20, "Loaded cached scene detection results.")
        else:
            import time as _time
            if use_keyframe:
                emit_progress(20, "Detecting scenes from keyframes...")
                _t_kf = _time.perf_counter()
                secs_pairs = detect_scenes_by_keyframe(
                    str(input_video),
                    progress_cb=lambda p, m: emit_progress(20 + int(p * 0.6), m),
                )
                scenes_secs = np.array(secs_pairs, dtype=float)
                scenes_frames = np.rint(
                    scenes_secs * (probe_video_fps(str(input_video)) or 24.0)
                ).astype(int)
                log(
                    f"[diag] keyframe detection done: {len(scenes_secs)} scenes in "
                    f"{_time.perf_counter() - _t_kf:.2f}s"
                )
            else:
                emit_progress(20, "Detecting scenes (TransNetV2)...")
                _t_detect = _time.perf_counter()
                used_nelux = False
                if use_nelux:
                    try:
                        decoded_frames = decode_video_frames_nelux(input_video)
                        emit_progress(55, "Running TransNetV2 scene detection...")
                        scenes_secs, scenes_frames = run_model_one_pass(decoded_frames, input_video, device=device)
                        used_nelux = True
                    except Exception as exc:
                        # per-file, not per-machine: nvdec cannot do 10-bit H.264 at all
                        log(f"NVDEC decode unavailable for this file ({exc}), using FFmpeg")
                        emit_progress(20, "Decoding frames for TransNetV2 (FFmpeg)...")
                if not used_nelux:
                    scenes_secs, scenes_frames, decoded_frames = decode_and_detect_scenes(
                        input_video, device=device, return_frames=True
                    )
                log(
                    f"[diag] TransNetV2 detect done: {len(scenes_secs)} scenes in "
                    f"{_time.perf_counter() - _t_detect:.2f}s (device={device})"
                )

            np.save(scenes_secs_path, scenes_secs)
            np.save(scenes_frames_path, scenes_frames)
            emit_progress(80, "Saved scene detection cache.")

        input_video_duration = probe_video_duration(input_video)
        input_video_fps = probe_video_fps(input_video)
        if cache_hit and not use_keyframe and len(scenes_frames) > 0:
            frame_pts = probe_video_frame_pts(input_video)
            last_frame = int(scenes_frames[-1, 1])
            if len(frame_pts) > 0 and abs((last_frame + 1) - len(frame_pts)) <= 2:
                scenes_secs = transnet_scenes_to_seconds_with_pts(
                    scenes_frames,
                    input_video_fps,
                    frame_pts=frame_pts,
                    duration_sec=input_video_duration,
                )
            elif len(frame_pts) == 0:
                scenes_secs = transnet_scenes_to_seconds(scenes_frames, input_video_fps)
            # else: legacy CFR VFR cache whose frame count != native packet count -> keep cached scenes_secs safely
        input_video_width, input_video_height = probe_video_dimensions(input_video)
        scenes = scenes_to_objects(scenes_secs=scenes_secs, scenes_frames=scenes_frames)
        # a few-frame scene stream-copies to a whole gop, so it plays far too fast
        before_merge = len(scenes)
        scenes = merge_short_scenes(
            scenes, str(input_video), decoded_frames=decoded_frames, fps=input_video_fps
        )
        if decoded_frames is not None:
            del decoded_frames
            gc.collect()
        if len(scenes) != before_merge:
            log(f"Merged {before_merge - len(scenes)} ultra-short scene(s) into neighbours")

        if import_method == "video_files":
            source_str = str(input_video)
            source_name = input_video.name

            scenes_out_dir = out_dir / "scenes"

            def _poster_path(scene_index: int) -> Path:
                return scenes_out_dir / f"scene_{scene_index:04d}.jpg"

            initial_clips = [
                {
                    "scene_index": s["scene_index"],
                    "start_sec": s["start_sec"],
                    "end_sec": s["end_sec"],
                    "path": source_str,
                    "thumbnail": str(_poster_path(s["scene_index"])),
                    "thumbnail_ready": False,
                    "original_file": source_name,
                    "original_path": source_str,
                    "clip_path": None,
                    "clip_mode": None,
                }
                for s in scenes
            ]
            emit_event(f"INITIAL_CLIPS_READY|{json.dumps(initial_clips)}")

            if use_keyframe:
                keyframes = sorted({float(s["start_sec"]) for s in scenes})
                phase1_scenes, phase2_scenes = scenes, []
                log(f"Video preview cut mode: copy ({len(scenes)} scenes)")
            else:
                # ai cuts that already sit exactly on keyframes copy with no bleed; the rest re-encode
                keyframes, phase1_scenes, phase2_scenes = [], [], scenes
                if exact_copy_supported(input_video):
                    from ...core.keyframes.keyframe_align import scan_keyframes
                    from ...core.video.probe_utils import probe_video_rate

                    emit_progress(82, "Checking scenes against keyframes...")
                    keyframes, open_gop = scan_keyframes(str(input_video))
                    phase1_scenes, phase2_scenes = split_exact_copy_scenes(
                        scenes,
                        keyframes,
                        open_gop,
                        probe_video_rate(input_video),
                        input_video_duration,
                    )
                log(
                    f"Video preview cut mode: {len(phase1_scenes)} copy, "
                    f"{len(phase2_scenes)} reencode (ai exact-keyframe copies)"
                )

            use_segmenter = (
                use_keyframe
                and len(scenes) > 1
                and all(s["scene_index"] == i for i, s in enumerate(scenes))
            )

            def _run_segmenter(on_clip_ready) -> None:
                scenes_out_dir.mkdir(parents=True, exist_ok=True)
                emitted: set[int] = set()

                def _on_segment(idx: int, path: str) -> None:
                    if idx in emitted:
                        return
                    emitted.add(idx)
                    on_clip_ready({
                        "scene_index": idx,
                        "clip_path": path,
                        "clip_mode": "copy",
                    })

                def _on_seg_progress(frac: float) -> None:
                    emit_progress(
                        82 + int(frac * 17),
                        f"Cutting scenes... {int(frac * 100)}%",
                    )

                emit_progress(82, f"Cutting {len(scenes)} scenes...")
                run_ffmpeg_segment_streaming(
                    str(input_video),
                    str(scenes_out_dir / "scene_%04d.mp4"),
                    [s["end_sec"] for s in scenes[:-1]],
                    total_duration=input_video_duration,
                    on_segment=_on_segment,
                    on_progress=_on_seg_progress,
                )
                for s in scenes:
                    idx = s["scene_index"]
                    if idx in emitted:
                        continue
                    clip = scenes_out_dir / f"scene_{idx:04d}.mp4"
                    on_clip_ready({
                        "scene_index": idx,
                        "clip_path": str(clip) if clip.exists() else None,
                        "clip_mode": "copy" if clip.exists() else "failed",
                    })

            cut_by_idx = run_two_phase_cuts(
                input_file=input_video,
                scenes_out_dir=scenes_out_dir,
                phase1_scenes=phase1_scenes,
                phase2_scenes=phase2_scenes,
                keyframes=keyframes,
                use_cuda=use_cuda,
                poster_path_fn=_poster_path,
                emit_ipc_events=True,
                phase1_runner=_run_segmenter if use_segmenter else None,
                on_phase1_complete=lambda: (
                    emit_progress(100, "Keyframe clips ready"),
                    emit_event("PHASE1_COMPLETE"),
                ),
            )

            for scene in scenes:
                scene_index = scene["scene_index"]
                cut = cut_by_idx.get(scene_index, {})
                scene["clip_path"] = cut.get("clip_path")
                scene["clip_mode"] = cut.get("clip_mode", "failed")
                poster = _poster_path(scene_index)
                scene["thumbnail"] = str(poster)
                scene["thumbnail_ready"] = poster.exists()

        emit_progress(97, "Finalizing scene manifest...")

        result = {
            "schema_version": "1.0",
            "run_id": str(uuid.uuid4()),
            "video": {
                "video_file_path": str(input_video),
                "duration_sec": input_video_duration,
                "width": input_video_width,
                "height": input_video_height,
                "fps": input_video_fps,
            },
            "cache": {
                "cache_hit": cache_hit,
                "secs_path": str(scenes_secs_path),
                "frames_path": str(scenes_frames_path),
            },
            "scenes": scenes,
            "scenes_secs": scenes_secs.tolist(),
            "scenes_frames": scenes_frames.tolist(),
            "detector": {
                "method": detector_name,
                "device": device,
            },
            "warnings": [],
            "error": None,
        }
        print(json.dumps(result), flush=True)

    except Exception as error:
        _error_exit(error)
