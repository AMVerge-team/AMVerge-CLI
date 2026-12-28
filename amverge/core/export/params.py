"""FFmpeg argument + compatibility helpers for export."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path

_CODEC_ALIASES = {
    "h264": "h264_high",
    "h265": "h265_main",
    "hevc": "h265_main",
    "av1": "av1_main",
}


def normalize_codec(codec: str) -> str:
    return _CODEC_ALIASES.get(codec, codec)


GPU_BACKENDS: tuple[str, ...] = ("nvidia", "videotoolbox", "amd", "intel", "vaapi")

# per-backend hardware video encode parameters: backend -> codec -> (encoder, extra ffmpeg args)
GPU_VIDEO_PARAMS: dict[str, dict[str, tuple[str, list[str]]]] = {
    "nvidia": {
        "h264_main": ("h264_nvenc", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-rc", "vbr", "-cq", "19", "-b:v", "0"]),
        "h264_high": ("h264_nvenc", ["-profile:v", "high", "-pix_fmt", "yuv420p", "-rc", "vbr", "-cq", "19", "-b:v", "0"]),
        "h265_main": ("hevc_nvenc", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-rc", "vbr", "-cq", "19", "-b:v", "0"]),
        "h265_main10": ("hevc_nvenc", ["-profile:v", "main10", "-pix_fmt", "p010le", "-rc", "vbr", "-cq", "20", "-b:v", "0"]),
        "av1_main": ("av1_nvenc", ["-pix_fmt", "yuv420p", "-rc", "vbr", "-cq", "28", "-b:v", "0"]),
    },
    "videotoolbox": {
        "h264_main": ("h264_videotoolbox", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-q:v", "65"]),
        "h264_high": ("h264_videotoolbox", ["-profile:v", "high", "-pix_fmt", "yuv420p", "-q:v", "65"]),
        "h265_main": ("hevc_videotoolbox", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-q:v", "65"]),
        "h265_main10": ("hevc_videotoolbox", ["-profile:v", "main10", "-pix_fmt", "p010le", "-q:v", "65"]),
        "prores_422_lt": ("prores_videotoolbox", ["-profile:v", "1"]),
        "prores_422": ("prores_videotoolbox", ["-profile:v", "2"]),
        "prores_422_hq": ("prores_videotoolbox", ["-profile:v", "3"]),
        "prores_4444": ("prores_videotoolbox", ["-profile:v", "4"]),
        "prores_4444_xq": ("prores_videotoolbox", ["-profile:v", "5"]),
    },
    "amd": {
        "h264_main": ("h264_amf", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-rc", "cqp", "-qp_i", "19", "-qp_p", "19"]),
        "h264_high": ("h264_amf", ["-profile:v", "high", "-pix_fmt", "yuv420p", "-rc", "cqp", "-qp_i", "19", "-qp_p", "19"]),
        "h265_main": ("hevc_amf", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-rc", "cqp", "-qp_i", "19", "-qp_p", "19"]),
        "h265_main10": ("hevc_amf", ["-profile:v", "main10", "-pix_fmt", "p010le", "-rc", "cqp", "-qp_i", "20", "-qp_p", "20"]),
        "av1_main": ("av1_amf", ["-pix_fmt", "yuv420p", "-rc", "cqp", "-qp_i", "120", "-qp_p", "120"]),
    },
    "intel": {
        "h264_main": ("h264_qsv", ["-profile:v", "main", "-pix_fmt", "nv12", "-global_quality", "19"]),
        "h264_high": ("h264_qsv", ["-profile:v", "high", "-pix_fmt", "nv12", "-global_quality", "19"]),
        "h265_main": ("hevc_qsv", ["-profile:v", "main", "-pix_fmt", "nv12", "-global_quality", "19"]),
        "h265_main10": ("hevc_qsv", ["-profile:v", "main10", "-pix_fmt", "p010le", "-global_quality", "20"]),
        "av1_main": ("av1_qsv", ["-pix_fmt", "nv12", "-global_quality", "28"]),
    },
    "vaapi": {
        "h264_main": ("h264_vaapi", ["-profile:v", "main", "-qp", "19"]),
        "h264_high": ("h264_vaapi", ["-profile:v", "high", "-qp", "19"]),
        "h265_main": ("hevc_vaapi", ["-profile:v", "main", "-qp", "19"]),
        "h265_main10": ("hevc_vaapi", ["-profile:v", "main10", "-qp", "20"]),
        "av1_main": ("av1_vaapi", ["-rc_mode", "CQP", "-global_quality", "120"]),
    },
}

ALL_GPU_ENCODERS: frozenset[str] = frozenset(
    enc for table in GPU_VIDEO_PARAMS.values() for enc, _ in table.values()
)

# per-codec video encode parameters. ``cpu`` is always present; ``gpu`` keeps
# the nvidia nvenc entry for backward compatibility (else none -> cpu fallback).
VIDEO_PARAMS: dict[str, dict[str, tuple[str, list[str]] | None]] = {
    "h264_main": {
        "cpu": ("libx264", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18"]),
        "gpu": GPU_VIDEO_PARAMS["nvidia"]["h264_main"],
    },
    "h264_high": {
        "cpu": ("libx264", ["-profile:v", "high", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18"]),
        "gpu": GPU_VIDEO_PARAMS["nvidia"]["h264_high"],
    },
    "h264_high10": {
        "cpu": ("libx264", ["-profile:v", "high10", "-pix_fmt", "yuv420p10le", "-preset", "slow", "-crf", "19"]),
        "gpu": None,
    },
    "h264_high422": {
        "cpu": ("libx264", ["-profile:v", "high422", "-pix_fmt", "yuv422p", "-preset", "slow", "-crf", "18"]),
        "gpu": None,
    },
    "h265_main": {
        "cpu": ("libx265", ["-profile:v", "main", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20"]),
        "gpu": GPU_VIDEO_PARAMS["nvidia"]["h265_main"],
    },
    "h265_main10": {
        "cpu": ("libx265", ["-profile:v", "main10", "-pix_fmt", "yuv420p10le", "-preset", "slow", "-crf", "21"]),
        "gpu": GPU_VIDEO_PARAMS["nvidia"]["h265_main10"],
    },
    "h265_main12": {
        "cpu": ("libx265", ["-profile:v", "main12", "-pix_fmt", "yuv420p12le", "-preset", "slow", "-crf", "22"]),
        "gpu": None,
    },
    "h265_main422_10": {
        "cpu": ("libx265", ["-profile:v", "main422-10", "-pix_fmt", "yuv422p10le", "-preset", "slow", "-crf", "21"]),
        "gpu": None,
    },
    "av1_main": {
        "cpu": ("libsvtav1", ["-preset", "6", "-crf", "32"]),
        "gpu": GPU_VIDEO_PARAMS["nvidia"]["av1_main"],
    },
    "prores_422_lt": {"cpu": ("prores_ks", ["-profile:v", "1", "-pix_fmt", "yuv422p10le"]), "gpu": None},
    "prores_422": {"cpu": ("prores_ks", ["-profile:v", "2", "-pix_fmt", "yuv422p10le"]), "gpu": None},
    "prores_422_hq": {"cpu": ("prores_ks", ["-profile:v", "3", "-pix_fmt", "yuv422p10le"]), "gpu": None},
    "prores_4444": {"cpu": ("prores_ks", ["-profile:v", "4", "-pix_fmt", "yuva444p10le"]), "gpu": None},
    "prores_4444_xq": {"cpu": ("prores_ks", ["-profile:v", "5", "-pix_fmt", "yuva444p10le"]), "gpu": None},
}
_DEFAULT_VIDEO = VIDEO_PARAMS["h264_high"]

AUDIO_ARGS: dict[str, list[str]] = {
    "copy": ["-c:a", "copy"],
    "pcm16": ["-c:a", "pcm_s16le", "-ar", "48000"],
    "pcm24": ["-c:a", "pcm_s24le", "-ar", "48000"],
    "flac": ["-c:a", "flac", "-compression_level", "5"],
    "alac": ["-c:a", "alac"],
    "opus": ["-c:a", "libopus", "-b:a", "160k", "-vbr", "on", "-application", "audio"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
    "none": ["-an"],
    "aac_320": ["-c:a", "aac", "-b:a", "320k", "-ar", "48000"],
    "aac": ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"],
}


_BACKEND_ALIASES: dict[str, str] = {
    "amf": "amd",
    "qsv": "intel",
}


def _normalize_gpu_backend(backend: str | None) -> str:
    key = (backend or "nvidia").strip().lower()
    return _BACKEND_ALIASES.get(key, key)


# backward-compatible per-codec non-nvidia vendor map (amd amf on windows, intel qsv)
GPU_VENDOR_PARAMS: dict[str, dict[str, tuple[str, list[str]]]] = {
    codec: {
        "amf": GPU_VIDEO_PARAMS["amd"][codec],
        "qsv": GPU_VIDEO_PARAMS["intel"][codec],
    }
    for codec in ("h264_main", "h264_high", "h265_main", "h265_main10", "av1_main")
}


def gpu_encoder_for(codec: str, vendor: str) -> tuple[str, list[str]] | None:
    return GPU_VIDEO_PARAMS.get(_normalize_gpu_backend(vendor), {}).get(normalize_codec(codec))


def gpu_encoder_name(codec: str, backend: str) -> str | None:
    entry = gpu_encoder_for(codec, backend)
    return entry[0] if entry else None


def gpu_available_for(codec: str, backend: str = "nvidia") -> bool:
    return gpu_encoder_for(codec, backend) is not None


def video_encode_args(
    codec: str,
    use_gpu: bool,
    gpu_vendor: str | None = None,
    *,
    gpu_backend: str | None = None,
) -> list[str]:
    norm = normalize_codec(codec)
    if use_gpu:
        backend = gpu_backend if gpu_backend is not None else (gpu_vendor or "nvidia")
        entry = gpu_encoder_for(norm, backend)
        if entry is not None:
            encoder, extra = entry
            return ["-c:v", encoder, *extra]
    encoder, extra = VIDEO_PARAMS.get(norm, _DEFAULT_VIDEO)["cpu"]  # type: ignore[misc]
    return ["-c:v", encoder, *extra]


def audio_args(mode: str) -> list[str]:
    return list(AUDIO_ARGS.get(mode, AUDIO_ARGS["aac"]))


# compatibility

def codec_family(codec: str) -> str:
    c = normalize_codec(codec)
    if c.startswith("h264_"):
        return "h264"
    if c.startswith("h265_"):
        return "h265"
    if c == "av1_main":
        return "av1"
    if c.startswith("prores_"):
        return "prores"
    return "h264"


def codec_container_compatible(codec: str, container: str) -> bool:
    fam = codec_family(codec)
    return {
        "mp4": fam in ("h264", "h265", "av1"),
        "mov": fam in ("h264", "h265", "av1", "prores"),
        "mkv": True,
        "mxf": fam == "prores",
        "avi": False,
    }.get(container, True)


def exact_copy_codec(source_codec: str | None, is_10bit: bool, container: str) -> str | None:
    """The codec that re-encodes a scene a stream copy cannot cut exactly, so a
    batch keeps the source's look: its codec and bit depth where an encoder
    exists, else H.264. None when ``container`` cannot hold it (AVI is copy only)."""
    source = (source_codec or "").strip().lower()
    if source in ("hevc", "h265"):
        codec = "h265_main10" if is_10bit else "h265_main"
    elif source == "av1":
        codec = "av1_main"
    elif source == "prores":
        codec = "prores_422_hq"
    else:
        codec = "h264_high10" if is_10bit else "h264_high"
    return codec if codec_container_compatible(codec, container) else None


def recommended_container(codec: str) -> str:
    return "mov" if codec_family(codec) == "prores" else "mp4"


def audio_copy_safe(audio_codec: str | None, container: str) -> bool:
    codec = (audio_codec or "").strip().lower()
    if not codec:
        return True
    if container in ("mp4", "m4v", "m4a"):
        return codec in ("aac", "ac3", "eac3", "mp3", "alac", "opus")
    if container == "mov":
        return codec in (
            "aac", "ac3", "eac3", "mp3", "alac",
            "pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_s24be", "pcm_s32le", "pcm_f32le", "qdm2",
        )
    if container == "avi":
        return codec in ("aac", "mp3", "mp2", "ac3", "flac", "pcm_s16le", "pcm_s24le", "pcm_u8")
    if container in ("mkv", "webm"):
        return True
    return True


def audio_mode_container_compatible(audio: str, container: str) -> bool:
    """Whether an audio re-encode mode (``--audio``) can be written to
    ``container``. AVI has no ALAC or Opus mapping."""
    if container == "avi":
        return audio not in ("alac", "opus")
    return True


def fallback_audio_mode(container: str) -> str:
    if container == "avi":
        return "pcm16"
    if container in ("mp4", "mov", "m4v", "m4a"):
        return "aac"
    if container in ("mkv", "webm"):
        return "copy"
    return "aac"


def container_codec_tag_args(codec: str, ext: str) -> list[str]:
    c = normalize_codec(codec)
    e = ext.lower()
    if e in ("mp4", "mov") and c.startswith("h265_"):
        return ["-tag:v", "hvc1"]
    if e == "mov" and c == "av1_main":
        return ["-tag:v", "av01"]
    return []


def muxer_name(container: str) -> str:
    return {"mkv": "matroska"}.get(container, container)


def copy_video_args(source_video_codec: str | None, target_container: str,
                    frame_rate: str | None = None) -> list[str]:
    """Extra args for a video stream copy into AVI.

    - FourCC for H.264/HEVC: ffmpeg would carry over MP4's ``avc1``/``hvc1``,
      which AVI players don't recognize.
    - ``-r`` at the source rate: copied from an MP4/MOV (a fine time base
      such as 1/12288), the AVI muxer otherwise declares 600 fps and pads
      with empty frames, which editors read as a 600 fps file.
    """
    if target_container != "avi":
        return []
    args = ["-r", frame_rate] if frame_rate else []
    codec = (source_video_codec or "").strip().lower()
    if codec in ("h264", "avc", "avc1"):
        args += ["-tag:v", "H264"]
    elif codec in ("hevc", "h265", "hvc1", "hev1"):
        args += ["-tag:v", "HEVC"]
    return args


def stream_copy_bsf(source_video_codec: str | None, target_container: str) -> str | None:
    """Annex-B bitstream filter needed when stream-copying MP4-style H.264/HEVC
    into MKV/WebM/TS (else Windows Media Foundation decodes green/blue snow)."""
    if target_container in ("mp4", "mov", "m4v", "m4a", "3gp", "3g2"):
        return None
    codec = (source_video_codec or "").strip().lower()
    if codec in ("h264", "avc", "avc1"):
        return "h264_mp4toannexb"
    if codec in ("hevc", "h265", "hvc1", "hev1"):
        return "hevc_mp4toannexb"
    return None


# mixed-size merges

def _round_even(value: Fraction) -> int:
    """Nearest even integer: yuv420 encoders reject odd dimensions."""
    return max(2, round(value / 2) * 2)


def merge_canvas(geometries: list[tuple[int, int, Fraction] | None]) -> tuple[int, int] | None:
    """The frame a merge of mixed ``(width, height, sar)`` clips has to fit in:
    the largest display width by the largest height. None when every clip
    already matches, or when a clip's size is unknown and nothing can be fitted."""
    if None in geometries or len(set(geometries)) <= 1:
        return None
    width = max(ceil(w * sar / 2) * 2 for w, _, sar in geometries)
    height = max(ceil(Fraction(h, 2)) * 2 for _, h, _ in geometries)
    return width, height


def fit_filter(geometry: tuple[int, int, Fraction], canvas: tuple[int, int]) -> str:
    """Video filters that fit a clip inside ``canvas`` without distorting it:
    scaled until it touches the frame, the rest filled with centered black bars."""
    width, height, sar = geometry
    canvas_w, canvas_h = canvas
    display_w = width * sar
    fit = min(canvas_w / display_w, Fraction(canvas_h, height))
    fit_w = min(canvas_w, _round_even(display_w * fit))
    fit_h = min(canvas_h, _round_even(height * fit))
    chain = [] if (fit_w, fit_h) == (width, height) else [f"scale={fit_w}:{fit_h}"]
    chain.append("setsar=1")
    if (fit_w, fit_h) != canvas:
        chain.append(f"pad={canvas_w}:{canvas_h}:(ow-iw)/2:(oh-ih)/2")
    return ",".join(chain)


# frame-accurate ranges

GRID_TOLERANCE_SEC = 0.001


def frame_grid_range(start_sec: float, end_sec: float, rate: Fraction | None) -> tuple[int, int] | None:
    """``[start_sec, end_sec)`` as ``(first_frame, end_frame)`` on the
    source's constant frame grid, or None when either boundary is more than
    ``GRID_TOLERANCE_SEC`` off it (VFR source, or times not taken from
    frames). Recovers the intended frame from millisecond-rounded times:
    the rounding error is at most 0.5 ms, far below half a frame."""
    if not rate or rate <= 0:
        return None
    first = round(Fraction(start_sec) * rate)
    end = round(Fraction(end_sec) * rate)
    if end <= first:
        return None
    for frame, sec in ((first, start_sec), (end, end_sec)):
        if abs(float(frame / rate) - sec) > GRID_TOLERANCE_SEC:
            return None
    return first, end


@dataclass(frozen=True)
class FrameCut:
    """ffmpeg pieces that select exactly frames ``[first, end)``.

    ``input_args`` go before ``-i`` and ``output_args`` after it.
    ``audio_filters(chain)`` wraps a re-encoded audio filter chain.

    - Start: the input seek lands a quarter frame before ``first``, so
      rounding in the seek time can never cross a frame boundary. Not half a
      frame: a stream whose time base is one frame (AVI stores ``1/24``)
      rounds a seek to the nearest tick, and exactly half a frame early
      rounds down onto the frame before. ``origin`` shifts it onto ffmpeg's
      seek timeline (see
      :func:`~amverge.core.video.probe_utils.probe_seek_origin`).
    - Video length: a frame count (``-frames:v``). ``-t`` is not reliable
      for this: its cutoff sits exactly on a frame edge, and depending on
      frame rate and seek it keeps one frame too many or drops the last one.
      The caller must also pin the output to ``-fps_mode cfr`` at the source
      rate: under ffmpeg's default frame-rate mode, a ``setpts`` filter makes
      ``-frames:v n`` write ``n - 1`` frames on some sources.
    - Audio: seeking early starts it a quarter frame early, so the chain
      first trims that off, then ends it with an exact ``atrim=duration``.
    - ``-t`` stays only as a cap, half a frame past the end, for audio that
      is stream-copied and so cannot be filtered.
    """
    input_args: list[str]
    output_args: list[str]
    audio_head: str | None
    audio_tail: str

    def audio_filters(self, chain: str) -> str:
        return ",".join(f for f in (self.audio_head, chain, self.audio_tail) if f)


def frame_cut_args(first: int, end: int, rate: Fraction, origin: Fraction = Fraction(0)) -> FrameCut:
    half = Fraction(1, 2) / rate
    lead = Fraction(1, 4) / rate
    duration = (end - first) / rate
    input_args: list[str] = []
    audio_head = None
    if first > 0:
        input_args = ["-ss", _sec_str(first / rate - lead + origin)]
        audio_head = f"atrim=start={_sec_str(lead)}"
    return FrameCut(
        input_args=input_args,
        output_args=["-t", _sec_str(duration + half), "-frames:v", str(end - first)],
        audio_head=audio_head,
        audio_tail=f"atrim=duration={_sec_str(duration)}",
    )


def _sec_str(value: Fraction | float) -> str:
    return f"{float(value):.9f}".rstrip("0").rstrip(".") or "0"


# arg builders

def _time_str(ms: int) -> str:
    value = f"{ms / 1000.0:.6f}"
    return value.rstrip("0").rstrip(".") or "0"


def _hoisted(audio: str, audio_track: int | None, audio_count: int | None) -> bool:
    """Whether the preview-language track should be moved to first."""
    return (
        audio != "none"
        and audio_track is not None and audio_track > 0
        and audio_count is not None and audio_count > 1
        and audio_track < audio_count
    )


def audio_map_args(audio: str, audio_track: int | None, audio_count: int | None,
                   single: bool = False) -> list[str]:
    """``-map`` args for audio. ``audio_track`` is the user's selected preview
    language as a 0-based audio index; when > 0 with multiple tracks, hoist it to
    first so editors (After Effects) default to it. Otherwise map all in order.
    ``single`` keeps only that one track, for merges whose clips disagree on
    layout - concat needs every segment to carry identical streams."""
    if audio == "none":
        return []
    if single:
        return ["-map", f"0:a:{audio_track or 0}?"]
    if not _hoisted(audio, audio_track, audio_count):
        return ["-map", "0:a?"]
    maps = ["-map", f"0:a:{audio_track}"]
    for i in range(audio_count):  # type: ignore[arg-type]
        if i != audio_track:
            maps += ["-map", f"0:a:{i}"]
    return maps


def disposition_args(audio: str, audio_track: int | None, audio_count: int | None,
                     single: bool = False) -> list[str]:
    """When hoisting, mark the first (hoisted) audio output as the default track
    and clear default on the rest, so editors pick the preview language."""
    if single:
        return []
    if not _hoisted(audio, audio_track, audio_count):
        return []
    args = ["-disposition:a:0", "default"]
    for i in range(1, audio_count):  # type: ignore[arg-type]
        args += [f"-disposition:a:{i}", "0"]
    return args


def build_copy_args(
    inp: str, out: str, audio: str,
    seek_ms: int | None = None, dur_ms: int | None = None, bsf: str | None = None,
    audio_track: int | None = None, audio_count: int | None = None,
    audio_single: bool = False, video_tag: list[str] | None = None,
    seek_origin: Fraction = Fraction(0),
) -> list[str]:
    """Stream-copy the whole input (pre-cut clip) or a [seek, seek+dur] range
    (cut from a source episode). Input-side ``-ss`` = fast keyframe seek."""
    ext = Path(out).suffix.lstrip(".").lower()
    args = ["-y"]
    if seek_ms and seek_ms > 0:
        # input-side -ss with -c:v copy snaps to the keyframe <= target
        # include seek_origin (non-zero container start_time) plus a 10ms epsilon
        # (< 1 frame even at 60fps) so millisecond rounding never undershoots the
        # target keyframe and snaps back to the previous scene
        args += ["-ss", _sec_str(Fraction(seek_ms + 10, 1000) + seek_origin)]
    args += ["-i", inp, "-map", "0:v:0"]
    args += audio_map_args(audio, audio_track, audio_count, audio_single)
    if dur_ms and dur_ms > 0:
        args += ["-t", _time_str(dur_ms)]
    args += ["-c:v", "copy"]
    if audio == "none":
        args += ["-an"]
    elif audio == "copy":
        args += ["-c:a", "copy"]
    else:
        args += audio_args(audio)
    args += disposition_args(audio, audio_track, audio_count, audio_single)
    if bsf:
        args += ["-bsf:v", bsf]
    args += video_tag or []
    if ext in ("mp4", "mov"):
        args += ["-movflags", "+faststart"]
    args.append(out)
    return args


def build_reencode_args(
    inp: str, out: str, codec: str, audio: str, use_gpu: bool,
    seek_ms: int | None = None, dur_ms: int | None = None,
    audio_track: int | None = None, audio_count: int | None = None,
    audio_single: bool = False,
    frame_rate: str | None = None,
    frames: tuple[int, int] | None = None,
    grid_rate: str | None = None,
    seek_origin: Fraction = Fraction(0),
    video_filter: str | None = None,
    gpu_vendor: str | None = None,
    *,
    gpu_backend: str | None = None,
    vaapi_device: str | None = None,
) -> list[str]:
    """Re-encode the whole input (pre-cut clip) or a [seek, seek+dur] range.

    ``frames`` (see :func:`frame_grid_range`) replaces the millisecond range
    with an exact frame selection built by :func:`frame_cut_args`, on the
    input's own frame grid ``grid_rate`` (default ``frame_rate``).
    ``seek_origin`` is the input's
    :func:`~amverge.core.video.probe_utils.probe_seek_origin`.
    ``video_filter`` is appended to the video chain (see :func:`fit_filter`)."""
    ext = Path(out).suffix.lstrip(".").lower()
    norm_codec = normalize_codec(codec)
    active_backend = (
        _normalize_gpu_backend(gpu_backend if gpu_backend is not None else gpu_vendor)
        if use_gpu
        else None
    )
    using_vaapi = use_gpu and active_backend == "vaapi" and gpu_encoder_for(norm_codec, "vaapi") is not None
    args = ["-y"]
    if using_vaapi:
        args += ["-vaapi_device", vaapi_device or "/dev/dri/renderD128"]
    cut = None
    grid = grid_rate or frame_rate
    if frames and grid:
        cut = frame_cut_args(*frames, Fraction(grid), seek_origin)
        args += cut.input_args
    elif seek_ms and seek_ms > 0:
        args += ["-ss", _sec_str(Fraction(seek_ms, 1000) + seek_origin)]
    args += ["-i", inp, "-map", "0:v:0"]
    args += audio_map_args(audio, audio_track, audio_count, audio_single)
    if cut:
        args += cut.output_args
    elif dur_ms and dur_ms > 0:
        args += ["-t", _time_str(dur_ms)]
    vf_parts = ["setpts=PTS-STARTPTS"]
    if video_filter:
        vf_parts.append(video_filter)
    if using_vaapi:
        vaapi_fmt = "p010" if norm_codec == "h265_main10" else "nv12"
        vf_parts.append(f"format={vaapi_fmt},hwupload")
    args += ["-vf", ",".join(vf_parts)]
    if audio not in ("none", "copy"):
        # aresample pins the first sample to 0 and fills or trims to keep audio
        # against video. without it a segment whose audio starts a fraction late
        # keeps that offset, and concatenating segments accumulates the drift
        chain = "asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0"
        args += ["-af", cut.audio_filters(chain) if cut else chain]
    if frame_rate:
        args += ["-r:v:0", frame_rate]
    args += video_encode_args(codec, use_gpu, gpu_backend=active_backend)
    args += audio_args(audio)
    if audio == "copy":
        # a copied stream otherwise keeps every packet back to the keyframe the seek landed on
        args += ["-copypriorss", "0"]
    args += disposition_args(audio, audio_track, audio_count, audio_single)
    args += ["-fps_mode:v:0", "cfr"]
    if ext in ("mp4", "mov"):
        args += ["-movflags", "+faststart"]
    args += container_codec_tag_args(codec, ext)
    args += ["-max_muxing_queue_size", "1024", out]
    return args
