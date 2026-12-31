"""export orchestration: per-clip copy/re-encode with fallbacks, merge, parallel."""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

from ..infra.binaries import get_ffmpeg, get_ffprobe
from ..video.probe_utils import probe_video_duration, probe_video_rate
from . import params
from .probe import (
    CREATE_NO_WINDOW,
    CopyContainerError,
    ExportAborted,
    ExportError,
    _all_same_video_codec,
    _cached_seek_origin,
    _cached_video_rate,
    _codec_probe_spec,
    _copy_concat_safe,
    _copy_streams,
    _ffmpeg_video_copy_error,
    _probe_stream,
    check_copy_container,
    detect_gpu_encoders,
    probe_audio_codec,
    probe_audio_languages,
    probe_audio_stream_count,
    probe_duration_ms,
    probe_frame_geometry,
    probe_gpu_backend,
    probe_is_10bit,
    probe_vaapi_device,
    probe_video_codec,
    probe_video_frame_rate,
    resolve_audio_track,
    resolve_gpu_backend,
    resolve_gpu_vendor,
    resolve_use_gpu,
)

ProgressCb = Callable[[int, str], None]  # (percent 0-100, message)
EventCb = Callable[[str], None]  # raw event line, e.g. "CLIP_READY|3|<path>|copy"


@dataclass
class ExportSettings:
    codec: str = "copy"  # "copy" | h264_* | h265_* | av1_main | prores_*
    audio: str = "copy"
    container: str = "mp4"
    hardware: str = "auto"  # auto | gpu | cpu
    merge: bool = False
    workers: int = 1
    audio_track: Optional[int] = None  # 0-based audio index to hoist first
    audio_language: Optional[str] = None  # language tag to hoist per input
    audio_single: bool = False  # keep only selected track for mixed-layout merges
    exact_copy: bool = False  # re-encode ranges a stream copy cannot cut cleanly
    exact_name: bool = False  # keep exact file_stem without _0000 for single-clip exports
    keyframe_cache_dir: Optional[str] = None
    gpu_backend: str = "auto"  # auto | nvidia | amd | intel | videotoolbox | vaapi


@dataclass
class ExportJob:
    """one scene to export (source range or pre-cut clip file)."""

    scene_index: int
    input: str
    seek_ms: Optional[int] = None
    dur_ms: Optional[int] = None
    codec: Optional[str] = None
    gpu: bool = False
    gpu_backend: Optional[str] = None


def job_frames(job: ExportJob) -> Optional[tuple[int, int]]:
    """return exact (first_frame, end_frame) on the input frame grid, or none."""
    if job.seek_ms is None or not job.dur_ms:
        return None
    start = job.seek_ms / 1000.0
    return params.frame_grid_range(start, start + job.dur_ms / 1000.0, _cached_video_rate(job.input))


def _run_ffmpeg(
    ffmpeg: str,
    args: list[str],
    total_ms: Optional[int],
    on_frac: Optional[Callable[[float], None]],
    abort: threading.Event,
    active: set,
) -> None:
    if abort.is_set():
        raise ExportAborted()

    full = [ffmpeg, "-progress", "pipe:1", "-nostats", "-hide_banner", *args]
    proc = subprocess.Popen(
        full,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    active.add(proc)
    stderr_tail: list[str] = []

    def _drain_err() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_tail.append(line)
            if len(stderr_tail) > 60:
                del stderr_tail[0]

    err_thread = threading.Thread(target=_drain_err, daemon=True)
    err_thread.start()

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if abort.is_set():
                proc.kill()
                break
            line = line.strip()
            # ffmpeg -progress emits out_time_us in microseconds
            if total_ms and on_frac and line.startswith("out_time_us="):
                try:
                    cur_ms = int(line[len("out_time_us=") :]) / 1000.0
                    on_frac(max(0.0, min(1.0, cur_ms / total_ms)))
                except ValueError:
                    pass
            elif line == "progress=end":
                break
    finally:
        proc.wait()
        active.discard(proc)
        err_thread.join(timeout=1)

    if abort.is_set():
        raise ExportAborted()
    if proc.returncode != 0:
        raise ExportError("".join(stderr_tail).strip() or f"ffmpeg exited {proc.returncode}")


def _is_gpu_session_error(text: str) -> bool:
    t = text.lower()
    if "parsed_format" in t and "impossible to convert between the formats" in t:
        return True
    if not any(
        k in t
        for k in (
            "nvenc",
            "openencodesessionex",
            "cuda",
            "amf",
            "qsv",
            "videotoolbox",
            "vtcompression",
            "vaapi",
            "hwupload",
            "parsed_hwupload",
        )
    ):
        return False
    return any(
        k in t
        for k in (
            "openencodesessionex failed",
            "no capable devices",
            "cannot load",
            "cannot create",
            "could not open",
            "no usable",
            "error while opening encoder",
            "error initializing",
            "failed to initialise",
            "failed to initialize",
            "failed to create",
            "failed to configure output pad",
            "failed to configure input pad",
            "impossible to convert between the formats",
            "error reinitializing filters",
            "unsupported pixel format",
            "incompatible pixel format",
            "does not support",
            "not supported",
            "device",
            "not found",
            "function not implemented",
            "invalid argument",
        )
    )


def _export_one(
    job: ExportJob,
    out_path: str,
    settings: ExportSettings,
    ffmpeg: str,
    use_gpu: bool,
    source_video_codec: Optional[str],
    source_is_10bit: bool,
    source_frame_rate: Optional[str],
    total_ms: Optional[int],
    on_frac: Optional[Callable[[float], None]],
    abort: threading.Event,
    active: set,
    audio_count: Optional[int] = None,
    audio_languages: Optional[list[str]] = None,
    video_filter: Optional[str] = None,
    gpu_backend: Optional[str] = None,
) -> str:
    """export one scene to out_path and return 'copy' or 'reencode'."""
    ext = Path(out_path).suffix.lstrip(".").lower()
    track = settings.audio_track
    if audio_languages:
        resolved = resolve_audio_track(audio_languages, settings.audio_language)
        if resolved is not None:
            track = resolved
            audio_count = len(audio_languages)

    frames = job_frames(job)
    grid_rate = str(_cached_video_rate(job.input)) if frames else None
    seek_origin = _cached_seek_origin(job.input) if job.seek_ms else Fraction(0)
    codec = job.codec or settings.codec
    vaapi_enc = params.gpu_encoder_name(codec, "vaapi") if (use_gpu and gpu_backend == "vaapi") else None
    profile, is_10bit = _codec_probe_spec(codec)
    vaapi_device = (
        probe_vaapi_device(ffmpeg, vaapi_enc, profile=profile, is_10bit=is_10bit)
        if vaapi_enc
        else None
    )

    def copy_args() -> list[str]:
        bsf = params.stream_copy_bsf(source_video_codec, ext)
        return params.build_copy_args(
            job.input,
            out_path,
            settings.audio,
            job.seek_ms,
            job.dur_ms,
            bsf,
            track,
            audio_count,
            settings.audio_single,
            params.copy_video_args(source_video_codec, ext, source_frame_rate),
            seek_origin,
        )

    def reencode_args(codec: str, gpu: bool) -> list[str]:
        return params.build_reencode_args(
            job.input,
            out_path,
            codec,
            settings.audio,
            gpu,
            job.seek_ms,
            job.dur_ms,
            track,
            audio_count,
            settings.audio_single,
            source_frame_rate,
            frames,
            grid_rate,
            seek_origin,
            video_filter,
            gpu_backend=gpu_backend if gpu else None,
            vaapi_device=vaapi_device if gpu else None,
        )

    if codec == "copy":
        _run_ffmpeg(ffmpeg, copy_args(), total_ms, on_frac, abort, active)
        return "copy"
    return _reencode_with_fallback(
        job, out_path, codec, settings, ffmpeg, use_gpu, total_ms, on_frac, abort, active, reencode_args
    )


def _reencode_with_fallback(
    job,
    out_path,
    codec,
    settings,
    ffmpeg,
    use_gpu,
    total_ms,
    on_frac,
    abort,
    active,
    reencode_args,
) -> str:
    try:
        _run_ffmpeg(ffmpeg, reencode_args(codec, use_gpu), total_ms, on_frac, abort, active)
        return "reencode"
    except ExportAborted:
        raise
    except ExportError as e:
        if use_gpu and _is_gpu_session_error(str(e)):
            _run_ffmpeg(ffmpeg, reencode_args(codec, False), total_ms, on_frac, abort, active)
            return "reencode"
        raise


def _contiguous_range_groups(jobs: list[ExportJob], eps: float = 0.05) -> list[list[ExportJob]]:
    """group consecutive back-to-back ranges from the same source."""
    groups: list[list[ExportJob]] = []
    for job in jobs:
        if (
            job.seek_ms is not None
            and groups
            and groups[-1][-1].seek_ms is not None
            and groups[-1][-1].input == job.input
        ):
            prev = groups[-1][-1]
            prev_end = (prev.seek_ms + (prev.dur_ms or 0)) / 1000.0
            cur_start = job.seek_ms / 1000.0
            if abs(cur_start - prev_end) <= eps:
                groups[-1].append(job)
                continue
        groups.append([job])
    return groups


def _collapse_contiguous_ranges(jobs: list[ExportJob]) -> list[ExportJob]:
    """collapse consecutive back-to-back ranges from the same source into one range."""
    out: list[ExportJob] = []
    for group in _contiguous_range_groups(jobs):
        first, last = group[0], group[-1]
        if len(group) == 1 or first.seek_ms is None:
            out.append(first)
        else:
            end_ms = (last.seek_ms or 0) + (last.dur_ms or 0)
            out.append(
                ExportJob(
                    scene_index=first.scene_index,
                    input=first.input,
                    seek_ms=first.seek_ms,
                    dur_ms=end_ms - first.seek_ms,
                )
            )
    return out


KEYFRAME_SCAN_WORKERS = 4


def _exact_copy_jobs(
    jobs: list[ExportJob],
    settings: ExportSettings,
    ffmpeg: str,
    ffprobe: str,
    kf_cache: dict[str, list[float]],
    on_source_done: Optional[Callable[[int, int], None]] = None,
    abort: Optional[threading.Event] = None,
) -> list[ExportJob]:
    """mark ranges that stream copy cannot cut cleanly to re-encode instead."""
    from ..cutting.smart_cut import split_exact_copy_scenes
    from ..keyframes.keyframe_align import cached_scan_keyframes

    by_source: dict[str, list[ExportJob]] = {}
    for job in jobs:
        if job.seek_ms is not None:
            by_source.setdefault(job.input, []).append(job)
    if not by_source:
        return jobs

    def check(source: str) -> tuple[list[float], dict[int, ExportJob]]:
        if abort is not None and abort.is_set():
            raise ExportAborted("Export aborted")
        scenes = [
            {"start_sec": job.seek_ms / 1000.0, "end_sec": (job.seek_ms + (job.dur_ms or 0)) / 1000.0, "job": job}
            for job in sorted(by_source[source], key=lambda j: j.seek_ms)
        ]
        points = [0.0, *(x for s in scenes for x in (s["start_sec"], s["end_sec"]))]
        keyframes, open_gop = cached_scan_keyframes(source, settings.keyframe_cache_dir, points=points)
        codec = params.exact_copy_codec(
            probe_video_codec(ffprobe, source),
            probe_is_10bit(ffprobe, source),
            settings.container,
        )
        if codec is None:
            return keyframes, {}
        _, inexact = split_exact_copy_scenes(
            scenes, keyframes, open_gop, _cached_video_rate(source), probe_video_duration(source)
        )
        if not inexact:
            return keyframes, {}
        backend = probe_gpu_backend(ffmpeg, replace(settings, codec=codec))
        return keyframes, {
            id(s["job"]): replace(s["job"], codec=codec, gpu=backend is not None, gpu_backend=backend)
            for s in inexact
        }

    reencode: dict[int, ExportJob] = {}
    total = len(by_source)
    with ThreadPoolExecutor(max_workers=min(KEYFRAME_SCAN_WORKERS, total)) as pool:
        futures = {pool.submit(check, source): source for source in by_source}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                keyframes, marked = future.result()
                kf_cache[futures[future]] = keyframes
                reencode.update(marked)
                if on_source_done:
                    on_source_done(done, total)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return [reencode.get(id(job), job) for job in jobs]


def _smartcut_ranges(
    jobs: list[ExportJob],
    tmp_dir: Path,
    dedupe: bool,
    frame_timed: bool = False,
    kf_cache: Optional[dict[str, list[float]]] = None,
    keyframe_cache_dir: Optional[str] = None,
) -> list[ExportJob]:
    """cut range jobs via keyframe-snapped stream copy into temp files."""
    from ..cutting.smart_cut import copy_container_suffix, copy_range
    from ..keyframes.keyframe_align import cached_scan_keyframes

    kf_cache = kf_cache if kf_cache is not None else {}
    suffix_cache: dict = {}
    rate_cache: dict = {}
    out: list[ExportJob] = []
    groups = _contiguous_range_groups(jobs) if dedupe else [[job] for job in jobs]
    for group in groups:
        job = group[0]
        if job.seek_ms is None or job.codec:
            out.append(job)
            continue
        src = job.input
        if src not in kf_cache:
            kf_cache[src] = cached_scan_keyframes(src, keyframe_cache_dir)[0]
        if src not in suffix_cache:
            suffix_cache[src] = copy_container_suffix(Path(src))
            rate_cache[src] = probe_video_rate(src)
        last = group[-1]
        start = job.seek_ms / 1000.0
        end = (last.seek_ms + (last.dur_ms or 0)) / 1000.0
        out_path = tmp_dir / f"range_{job.scene_index}{suffix_cache[src]}"
        copy_range(Path(src), start, end, out_path, kf_cache[src], rate=rate_cache[src], frame_timed=frame_timed)
        out.append(ExportJob(scene_index=job.scene_index, input=str(out_path)))
    return out


def export_scenes(
    jobs: list[ExportJob],
    out_dir: str,
    file_stem: str,
    settings: ExportSettings,
    *,
    on_progress: Optional[ProgressCb] = None,
    on_event: Optional[EventCb] = None,
    abort: Optional[threading.Event] = None,
    ffmpeg: Optional[str] = None,
    ffprobe: Optional[str] = None,
) -> list[str]:
    """export jobs into out_dir and return produced file paths."""
    ffmpeg = ffmpeg or get_ffmpeg()
    ffprobe = ffprobe or get_ffprobe()
    abort = abort or threading.Event()
    active: set = set()
    check_copy_container(jobs, settings, ffmpeg=ffmpeg, ffprobe=ffprobe)
    os.makedirs(out_dir, exist_ok=True)

    def progress(pct: int, msg: str) -> None:
        if on_progress:
            on_progress(max(0, min(100, pct)), msg)

    def event(line: str) -> None:
        if on_event:
            on_event(line)

    gpu_backend = probe_gpu_backend(ffmpeg, settings)
    use_gpu = gpu_backend is not None

    geometry = {}
    canvas = None
    if settings.merge:
        geometry = {src: probe_frame_geometry(ffprobe, src) for src in dict.fromkeys(j.input for j in jobs)}
        canvas = params.merge_canvas(list(geometry.values()))

    if settings.merge and settings.codec == "copy":
        jobs = _collapse_contiguous_ranges(jobs)

    kf_cache: dict[str, list[float]] = {}
    if settings.codec == "copy" and settings.exact_copy:
        progress(2, "Checking scenes against keyframes...")
        jobs = _exact_copy_jobs(
            jobs,
            settings,
            ffmpeg,
            ffprobe,
            kf_cache,
            on_source_done=lambda done, total: progress(
                2 + (3 * done) // total, f"Checking keyframes {done}/{total} episodes..."
            ),
            abort=abort,
        )
        reenc_count = sum(1 for j in jobs if j.codec)
        copy_count = len(jobs) - reenc_count
        progress(6, f"Keyframes checked: {copy_count} stream copy, {reenc_count} re-encode")

    smartcut_tmp = None
    can_smartcut = (
        settings.codec == "copy"
        and canvas is None
        and any(j.seek_ms is not None and not j.codec for j in jobs)
        and not (settings.merge and any(j.codec for j in jobs))
    )
    if can_smartcut:
        smartcut_tmp = tempfile.TemporaryDirectory()
        progress(5, "Cutting source ranges...")
        jobs = _smartcut_ranges(
            jobs,
            Path(smartcut_tmp.name),
            dedupe=settings.merge,
            frame_timed=settings.container == "avi",
            kf_cache=kf_cache,
            keyframe_cache_dir=settings.keyframe_cache_dir,
        )

    source_video_codec = probe_video_codec(ffprobe, jobs[0].input) if jobs else None
    source_is_10bit = probe_is_10bit(ffprobe, jobs[0].input) if jobs else False
    source_frame_rate = probe_video_frame_rate(ffprobe, jobs[0].input) if jobs else None
    audio_count = probe_audio_stream_count(ffprobe, jobs[0].input) if settings.audio_track and jobs else None

    try:
        if settings.merge:
            out = _merge(
                jobs,
                out_dir,
                file_stem,
                settings,
                ffmpeg,
                ffprobe,
                use_gpu,
                source_video_codec,
                source_is_10bit,
                source_frame_rate,
                progress,
                event,
                abort,
                active,
                audio_count,
                canvas,
                geometry,
            )
            progress(100, "Export complete")
            return [out]

        return _individual(
            jobs,
            out_dir,
            file_stem,
            settings,
            ffmpeg,
            ffprobe,
            use_gpu,
            source_video_codec,
            source_is_10bit,
            source_frame_rate,
            progress,
            event,
            abort,
            active,
            audio_count,
            gpu_backend,
        )
    finally:
        if smartcut_tmp is not None:
            smartcut_tmp.cleanup()


def _out_name(
    out_dir: str,
    file_stem: str,
    scene_index: int,
    container: str,
    *,
    exact_name: bool = False,
) -> str:
    if "####" in file_stem:
        stem = file_stem.replace("####", f"{scene_index:04d}")
    elif exact_name:
        stem = file_stem
    else:
        stem = f"{file_stem}_{scene_index:04d}"
    return str(Path(out_dir) / f"{stem}.{container}")


def _individual(
    jobs,
    out_dir,
    file_stem,
    settings,
    ffmpeg,
    ffprobe,
    use_gpu,
    source_video_codec,
    source_is_10bit,
    source_frame_rate,
    progress,
    event,
    abort,
    active,
    audio_count=None,
    gpu_backend=None,
) -> list[str]:
    total = len(jobs)
    workers = max(1, min(settings.workers, total))
    done = 0
    done_lock = threading.Lock()
    outputs: dict[int, str] = {}

    def run_job(job: ExportJob) -> None:
        nonlocal done
        if abort.is_set():
            raise ExportAborted()
        out_path = _out_name(
            out_dir,
            file_stem,
            job.scene_index,
            settings.container,
            exact_name=settings.exact_name and total == 1,
        )
        total_ms = job.dur_ms or probe_duration_ms(ffprobe, job.input)
        langs = probe_audio_languages(ffprobe, job.input) if settings.audio_language else None
        job_gpu = job.gpu if job.codec else use_gpu
        job_backend = job.gpu_backend if job.codec else gpu_backend
        job_rate = probe_video_frame_rate(ffprobe, job.input) if job.codec else source_frame_rate
        effective_codec = job.codec or settings.codec
        mode_label = "stream copy" if effective_codec == "copy" else ("GPU re-encode" if job_gpu else "CPU re-encode")
        with done_lock:
            cur_idx = done + 1
            base_pct = max(8, int((done / total) * 90))
            progress(base_pct, f"Exporting clip {cur_idx}/{total} ({mode_label})...")

        def on_clip_frac(frac: float) -> None:
            if workers <= 1:
                pct = max(8, min(98, int(((done + frac) / total) * 90) + 8))
                progress(pct, f"Exporting clip {done + 1}/{total} ({mode_label} {int(frac * 100)}%)...")

        mode = _export_one(
            job,
            out_path,
            settings,
            ffmpeg,
            job_gpu,
            source_video_codec,
            source_is_10bit,
            job_rate,
            total_ms,
            on_clip_frac if workers <= 1 else None,
            abort,
            active,
            audio_count,
            langs,
            gpu_backend=job_backend,
        )
        with done_lock:
            done += 1
            outputs[job.scene_index] = out_path
            progress(max(10, int(done / total * 100)), f"Exported {done}/{total} clips ({mode})")
            event(f"CLIP_READY|{job.scene_index}|{out_path}|{mode}")

    if workers <= 1:
        for job in jobs:
            run_job(job)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_job, job) for job in jobs]
            for fut in as_completed(futures):
                fut.result()

    return [outputs[idx] for idx in sorted(outputs)]


def _merge(
    jobs,
    out_dir,
    file_stem,
    settings,
    ffmpeg,
    ffprobe,
    use_gpu,
    source_video_codec,
    source_is_10bit,
    source_frame_rate,
    progress,
    event,
    abort,
    active,
    audio_count=None,
    canvas=None,
    geometry=None,
) -> str:
    ext = settings.container
    merged_stem = file_stem.replace("_####", "").replace("####", "").strip("_") or "merged"
    out_path = str(Path(out_dir) / f"{merged_stem}.{ext}")

    has_ranges = any(j.seek_ms is not None for j in jobs)
    force_reencode = settings.codec != "copy"

    if canvas:
        progress(20, f"Clips differ in size; fitting them to {canvas[0]}x{canvas[1]} with black bars")

    if settings.codec == "copy" and not has_ranges and not canvas:
        inputs = [j.input for j in jobs]
        progress(20, f"Loading {len(inputs)} clips...")
        copy_safe = _all_same_video_codec(ffprobe, inputs) and all(_copy_concat_safe(ffprobe, inp) for inp in inputs)
        if copy_safe:
            progress(30, "Merging (stream copy)...")
            merge_langs = probe_audio_languages(ffprobe, inputs[0])
            merge_track = resolve_audio_track(merge_langs, settings.audio_language)
            _concat_copy(
                inputs,
                out_path,
                ext,
                source_video_codec,
                settings.audio,
                ffmpeg,
                abort,
                active,
                merge_track if merge_track is not None else settings.audio_track,
                len(merge_langs) if merge_langs else audio_count,
                source_frame_rate,
            )
            event(f"CLIP_READY|0|{out_path}|copy")
            return out_path
        raise ExportError(
            "Cannot stream-copy this merge because the inputs do not share a compatible video stream "
            "or do not begin on a keyframe; export the clips individually or choose a re-encode codec"
        )

    seg_copy = settings.codec == "copy" and not force_reencode and not has_ranges and not canvas
    exact_codec = params.exact_copy_codec(source_video_codec, source_is_10bit, ext) if source_video_codec else None
    fallback_codec = exact_codec or ("h264_high10" if source_is_10bit else "h264_high")
    seg_codec = "copy" if seg_copy else (settings.codec if settings.codec != "copy" else fallback_codec)
    # re-encode audio when segments are re-encoded so timestamps rebase cleanly with video
    seg_audio = "aac" if (not seg_copy and settings.audio == "copy") else settings.audio

    # concat requires uniform stream layouts across segments
    lang_by_input = {src: probe_audio_languages(ffprobe, src) for src in dict.fromkeys(j.input for j in jobs)}
    seg_languages = [lang_by_input[job.input] for job in jobs]
    uniform_audio = len({tuple(langs) for langs in seg_languages}) == 1
    seg_audio_count = len(seg_languages[0]) if uniform_audio and seg_languages else audio_count
    if not uniform_audio:
        progress(10, "Clips carry different audio tracks; keeping the selected language only")

    seg_settings = ExportSettings(
        codec=seg_codec,
        audio=seg_audio,
        container=ext,
        hardware=settings.hardware,
        gpu_backend=settings.gpu_backend,
        merge=False,
        audio_track=settings.audio_track,
        audio_language=settings.audio_language,
        audio_single=not uniform_audio,
    )
    seg_backend = None if seg_copy else probe_gpu_backend(ffmpeg, seg_settings)
    seg_use_gpu = seg_backend is not None
    verb = "Remuxing" if seg_copy else ("Encoding (GPU)" if seg_use_gpu else "Encoding (CPU)")
    with tempfile.TemporaryDirectory() as tmp:
        segments: list[str] = []
        total = len(jobs)

        for i, job in enumerate(jobs):
            if abort.is_set():
                raise ExportAborted()

            seg = str(Path(tmp) / f"seg_{i:04d}.{ext}")
            total_ms = job.dur_ms or probe_duration_ms(ffprobe, job.input)
            seg_base = 10 + int((i / total) * 78)
            seg_span = max(1, int((1 / total) * 78))
            progress(seg_base, f"{verb} segment {i + 1}/{total}...")

            def on_seg_frac(frac: float, idx: int = i, base: int = seg_base, span: int = seg_span) -> None:
                progress(min(88, base + int(frac * span)), f"{verb} segment {idx + 1}/{total} ({int(frac * 100)}%)...")

            _export_one(
                job,
                seg,
                seg_settings,
                ffmpeg,
                seg_use_gpu,
                source_video_codec,
                source_is_10bit,
                source_frame_rate,
                total_ms,
                on_seg_frac,
                abort,
                active,
                seg_audio_count,
                seg_languages[i] if seg_languages else None,
                params.fit_filter(geometry[job.input], canvas) if canvas else None,
                gpu_backend=seg_backend,
            )
            segments.append(seg)
            progress(10 + int((i + 1) / total * 78), f"{verb} {i + 1}/{total} segments")

        progress(90, f"Concatenating {total} segments...")
        _concat_copy(
            segments,
            out_path,
            ext,
            source_video_codec if seg_copy else None,
            "copy",
            ffmpeg,
            abort,
            active,
            frame_rate=source_frame_rate,
        )

    event(f"CLIP_READY|0|{out_path}|{'copy' if seg_copy else 'reencode'}")
    return out_path


def _concat_copy(
    inputs: list[str],
    out_path: str,
    ext: str,
    source_video_codec: Optional[str],
    audio: str,
    ffmpeg: str,
    abort: threading.Event,
    active: set,
    audio_track: Optional[int] = None,
    audio_count: Optional[int] = None,
    frame_rate: Optional[str] = None,
) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        listfile = f.name
        for inp in inputs:
            safe = inp.replace("'", "'\\''")
            f.write(f"file '{safe}'\n")
    try:
        args = ["-y", "-f", "concat", "-safe", "0", "-i", listfile, "-map", "0:v:0"]
        args += params.audio_map_args(audio, audio_track, audio_count)
        args += ["-c:v", "copy"]
        if audio == "none":
            args += ["-an"]
        elif audio == "copy":
            args += ["-c:a", "copy"]
        else:
            args += params.audio_args(audio)
        args += params.disposition_args(audio, audio_track, audio_count)
        bsf = params.stream_copy_bsf(source_video_codec, ext)
        if bsf:
            args += ["-bsf:v", bsf]
        args += params.copy_video_args(source_video_codec, ext, frame_rate)
        if ext in ("mp4", "mov"):
            args += ["-movflags", "+faststart"]
        args += ["-max_muxing_queue_size", "1024", out_path]
        _run_ffmpeg(ffmpeg, args, None, None, abort, active)
    finally:
        try:
            os.unlink(listfile)
        except OSError:
            pass
