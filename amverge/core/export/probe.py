"""ffprobe and gpu capability probing helpers for export."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..infra.binaries import get_ffmpeg, get_ffprobe
from ..video.probe_utils import probe_seek_origin, probe_video_rate
from . import params

if TYPE_CHECKING:
    from .engine import ExportJob, ExportSettings

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class ExportError(RuntimeError):
    pass


class ExportAborted(RuntimeError):
    pass


class CopyContainerError(ValueError):
    def __init__(self, details: dict[str, str]):
        self.details = details
        stream = details["stream_type"]
        label = f"the {stream}" if stream in ("video", "audio") else stream
        alternatives = details.get("alternatives")
        hint = f"use {alternatives}" if alternatives else "choose a compatible container or re-encode that stream"
        super().__init__(
            f"Cannot stream-copy {label} stream {details['stream_index']} ({details['codec']}) of "
            f"{details['input']} into {details['container']}; {hint}"
        )


_LISTED_ENCODERS_CACHE: dict[str, set[str]] = {}
_ENCODER_PROBE_CACHE: dict[tuple[str, str, Optional[str], Optional[str], bool], bool] = {}
_VAAPI_DEVICE_CACHE: dict[tuple[str, str, Optional[str], bool], Optional[str]] = {}
_PROBE_LOCK = threading.Lock()
_RATE_CACHE: dict[str, Optional[Fraction]] = {}
_ORIGIN_CACHE: dict[str, Fraction] = {}


def clear_gpu_probe_cache() -> None:
    """clear cached ffmpeg encoder listings and hardware probe results."""
    _LISTED_ENCODERS_CACHE.clear()
    _ENCODER_PROBE_CACHE.clear()
    _VAAPI_DEVICE_CACHE.clear()


def find_vaapi_devices() -> list[str]:
    """return candidate linux drm render nodes for vaapi in probe order."""
    override = os.environ.get("AMVERGE_VAAPI_DEVICE", "").strip()
    if override:
        return [override]
    dri = Path("/dev/dri")
    if not dri.is_dir():
        return []
    return [str(p) for p in sorted(dri.glob("renderD*"))]


def find_vaapi_device() -> Optional[str]:
    """return the first candidate linux drm render node for vaapi, or none."""
    devices = find_vaapi_devices()
    return devices[0] if devices else None


def _list_ffmpeg_encoders(ffmpeg: str) -> set[str]:
    cached = _LISTED_ENCODERS_CACHE.get(ffmpeg)
    if cached is not None:
        return set(cached)
    try:
        r = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception:
        return set()
    found: set[str] = set()
    for line in (r.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("V") and parts[1] in params.ALL_GPU_ENCODERS:
            found.add(parts[1])
    _LISTED_ENCODERS_CACHE[ffmpeg] = found
    return set(found)


def _codec_probe_spec(codec: Optional[str]) -> tuple[Optional[str], bool]:
    """Return ``(profile, is_10bit)`` probe requirements for a normalized export codec."""
    norm = params.normalize_codec(codec) if codec else ""
    if norm == "h265_main10":
        return ("main10", True)
    return (None, False)


def _run_encoder_probe(
    ffmpeg: str,
    encoder: str,
    vaapi_device: Optional[str] = None,
    *,
    profile: Optional[str] = None,
    is_10bit: bool = False,
) -> bool:
    key = (ffmpeg, encoder, vaapi_device, profile, is_10bit)
    if key in _ENCODER_PROBE_CACHE:
        return _ENCODER_PROBE_CACHE[key]

    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error"]
    if vaapi_device:
        cmd += ["-vaapi_device", vaapi_device]
    cmd += ["-f", "lavfi", "-i", "color=black:s=256x256:r=1", "-frames:v", "1"]
    if vaapi_device:
        vaapi_fmt = "p010" if is_10bit else "nv12"
        cmd += ["-vf", f"format={vaapi_fmt},hwupload"]
    elif is_10bit:
        cmd += ["-pix_fmt", "p010le"]
    elif encoder.endswith("_qsv"):
        cmd += ["-pix_fmt", "nv12"]
    cmd += ["-c:v", encoder]
    if profile:
        cmd += ["-profile:v", profile]
    cmd += ["-f", "null", "-"]

    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
        ok = r.returncode == 0
    except Exception:
        ok = False
    _ENCODER_PROBE_CACHE[key] = ok
    return ok


def probe_vaapi_device(
    ffmpeg: str,
    encoder: str,
    vaapi_device: Optional[str] = None,
    *,
    profile: Optional[str] = None,
    is_10bit: bool = False,
) -> Optional[str]:
    """return the first working vaapi drm render node for encoder, cached per (ffmpeg, encoder, profile, is_10bit)."""
    if vaapi_device:
        return (
            vaapi_device
            if _run_encoder_probe(ffmpeg, encoder, vaapi_device, profile=profile, is_10bit=is_10bit)
            else None
        )
    cache_key = (ffmpeg, encoder, profile, is_10bit)
    if cache_key in _VAAPI_DEVICE_CACHE:
        return _VAAPI_DEVICE_CACHE[cache_key]
    for dev in find_vaapi_devices():
        if _run_encoder_probe(ffmpeg, encoder, dev, profile=profile, is_10bit=is_10bit):
            _VAAPI_DEVICE_CACHE[cache_key] = dev
            return dev
    _VAAPI_DEVICE_CACHE[cache_key] = None
    return None


def probe_hw_encoder(
    ffmpeg: str,
    encoder: str,
    vaapi_device: Optional[str] = None,
    *,
    profile: Optional[str] = None,
    is_10bit: bool = False,
) -> bool:
    """run a cached 1-frame null encode to verify hardware encoder availability."""
    if encoder.endswith("_vaapi"):
        return probe_vaapi_device(ffmpeg, encoder, vaapi_device, profile=profile, is_10bit=is_10bit) is not None
    return _run_encoder_probe(ffmpeg, encoder, None, profile=profile, is_10bit=is_10bit)


def detect_gpu_encoders(ffmpeg: str, *, backends: Optional[tuple[str, ...]] = None) -> set[str]:
    """return hardware video encoders that are both compiled in and pass a null encode."""
    with _PROBE_LOCK:
        listed = _list_ffmpeg_encoders(ffmpeg)
        if not listed:
            return set()
        if backends is not None:
            allowed = {enc for b in backends for enc, _ in params.GPU_VIDEO_PARAMS.get(b, {}).values()}
            candidates = sorted(listed & allowed)
        else:
            candidates = sorted(listed)
        if not candidates:
            return set()
        if len(candidates) == 1:
            return {candidates[0]} if probe_hw_encoder(ffmpeg, candidates[0]) else set()
        with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
            results = list(pool.map(lambda enc: (enc, probe_hw_encoder(ffmpeg, enc)), candidates))
        return {enc for enc, ok in results if ok}


_CUDA_CACHED: Optional[bool] = None
_ROCM_CACHED: Optional[bool] = None
_AMD_ADAPTER_CACHED: Optional[bool] = None


def _cached_video_rate(path: str) -> Optional[Fraction]:
    if path not in _RATE_CACHE:
        _RATE_CACHE[path] = probe_video_rate(path)
    return _RATE_CACHE[path]


def _cached_seek_origin(path: str) -> Fraction:
    if path not in _ORIGIN_CACHE:
        _ORIGIN_CACHE[path] = probe_seek_origin(path)
    return _ORIGIN_CACHE[path]


def _rocm_available() -> bool:
    global _ROCM_CACHED
    if _ROCM_CACHED is not None:
        return _ROCM_CACHED
    try:
        import torch

        hip = bool(getattr(getattr(torch, "version", None), "hip", None)) or (
            "+rocm" in str(getattr(torch, "__version__", "")).lower()
        )
        _ROCM_CACHED = bool(hip and torch.cuda.is_available())
    except Exception:
        _ROCM_CACHED = False
    return _ROCM_CACHED


def _windows_amd_adapter_present() -> bool:
    global _AMD_ADAPTER_CACHED
    if _AMD_ADAPTER_CACHED is not None:
        return _AMD_ADAPTER_CACHED
    if sys.platform != "win32":
        _AMD_ADAPTER_CACHED = False
        return False
    try:
        import winreg

        class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as adapter:
                        dev_id, _ = winreg.QueryValueEx(adapter, "MatchingDeviceId")
                        if "VEN_1002" in str(dev_id).upper():
                            _AMD_ADAPTER_CACHED = True
                            return True
                except OSError:
                    continue
    except Exception:
        pass
    _AMD_ADAPTER_CACHED = False
    return False


def _cuda_available() -> bool:
    global _CUDA_CACHED
    if _CUDA_CACHED is not None:
        return _CUDA_CACHED
    try:
        r = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        if r.returncode == 0 and "GPU " in (r.stdout or ""):
            _CUDA_CACHED = True
            return True
    except Exception:
        pass
    try:
        import torch

        is_rocm = bool(getattr(getattr(torch, "version", None), "hip", None)) or (
            "+rocm" in str(getattr(torch, "__version__", "")).lower()
        )
        _CUDA_CACHED = bool(not is_rocm and torch.cuda.is_available())
    except Exception:
        _CUDA_CACHED = False
    return _CUDA_CACHED


def resolve_gpu_vendor(settings: ExportSettings, gpu_encoders: set[str]) -> Optional[str]:
    """return active hardware encoder vendor ('nvidia', 'amf', 'qsv') or none."""
    if settings.codec == "copy" or params.codec_family(settings.codec) == "prores":
        return None
    if settings.hardware == "cpu":
        return None

    has_cuda = _cuda_available()
    has_amd = _rocm_available() or _windows_amd_adapter_present()

    if settings.hardware == "auto":
        if has_cuda:
            vendor_order = ("nvidia", "amf", "qsv")
        elif has_amd:
            vendor_order = ("amf", "qsv")
        else:
            return None
    elif settings.hardware == "gpu":
        if has_amd and not has_cuda:
            vendor_order = ("amf", "nvidia", "qsv")
        else:
            vendor_order = ("nvidia", "amf", "qsv")
    else:
        return None

    norm = params.normalize_codec(settings.codec)
    for vendor in vendor_order:
        entry = params.gpu_encoder_for(norm, vendor)
        if entry is not None and entry[0] in gpu_encoders:
            return vendor
    return None


def preferred_gpu_backends(plat: Optional[str] = None) -> tuple[str, ...]:
    """return gpu backends ordered by preference for the target platform."""
    p = (plat or sys.platform).lower()
    if p == "darwin":
        return ("videotoolbox", "nvidia", "amd", "intel", "vaapi")
    if p == "win32":
        return ("nvidia", "amd", "intel", "videotoolbox", "vaapi")
    return ("nvidia", "vaapi", "intel", "amd", "videotoolbox")


def _candidate_backends(settings: ExportSettings, plat: Optional[str] = None) -> tuple[str, ...]:
    req = (getattr(settings, "gpu_backend", "auto") or "auto").strip().lower()
    if req != "auto":
        norm = params._BACKEND_ALIASES.get(req, req)
        return (norm,) if norm in params.GPU_BACKENDS else ()
    return preferred_gpu_backends(plat)


def resolve_gpu_backend(
    settings: ExportSettings,
    gpu_encoders: set[str],
    *,
    plat: Optional[str] = None,
) -> Optional[str]:
    """return the working gpu backend for settings, or none to encode on cpu."""
    if settings.codec == "copy" or settings.hardware not in ("auto", "gpu"):
        return None
    codec = params.normalize_codec(settings.codec)
    for backend in _candidate_backends(settings, plat):
        enc = params.gpu_encoder_name(codec, backend)
        if enc and enc in gpu_encoders:
            return backend
    return None


def probe_gpu_backend(
    ffmpeg: str,
    settings: ExportSettings,
    *,
    plat: Optional[str] = None,
) -> Optional[str]:
    """lazily probe candidate hw encoders for settings.codec and stop at the first hit."""
    if settings.codec == "copy" or settings.hardware not in ("auto", "gpu"):
        return None
    codec = params.normalize_codec(settings.codec)
    candidates = [
        (backend, enc)
        for backend in _candidate_backends(settings, plat)
        if (enc := params.gpu_encoder_name(codec, backend))
    ]
    if not candidates:
        return None
    profile, is_10bit = _codec_probe_spec(codec)
    with _PROBE_LOCK:
        listed = _list_ffmpeg_encoders(ffmpeg)
        for backend, enc in candidates:
            if enc in listed and probe_hw_encoder(ffmpeg, enc, profile=profile, is_10bit=is_10bit):
                return backend
    return None


def resolve_use_gpu(settings: ExportSettings, gpu_encoders: set[str]) -> bool:
    """use gpu only when requested and the codec has a working hw encoder."""
    return resolve_gpu_backend(settings, gpu_encoders) is not None


def _probe_stream(ffprobe: str, path: str, kind: str) -> Optional[str]:
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                f"{kind}:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=nk=1:nw=1",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        name = (r.stdout or "").strip().splitlines()
        return name[0].strip().lower() if name and name[0].strip() else None
    except Exception:
        return None


def probe_video_codec(ffprobe: str, path: str) -> Optional[str]:
    return _probe_stream(ffprobe, path, "v")


def probe_audio_codec(ffprobe: str, path: str) -> Optional[str]:
    return _probe_stream(ffprobe, path, "a")


def probe_video_frame_rate(ffprobe: str, path: str) -> Optional[str]:
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate,r_frame_rate",
                "-of",
                "default=nk=1:nw=1",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        for value in (r.stdout or "").splitlines():
            numerator, separator, denominator = value.strip().partition("/")
            if separator and numerator.isdigit() and denominator.isdigit() and int(denominator) > 0 and int(numerator) > 0:
                return f"{numerator}/{denominator}"
    except Exception:
        pass
    return None


def probe_is_10bit(ffprobe: str, path: str) -> bool:
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=pix_fmt",
                "-of",
                "default=nk=1:nw=1",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        pix_fmt = (r.stdout or "").strip().lower()
        return pix_fmt.endswith(("10le", "10be", "12le", "12be", "14le", "14be", "16le", "16be"))
    except Exception:
        return False


def probe_frame_geometry(ffprobe: str, path: str) -> Optional[tuple[int, int, Fraction]]:
    """return upright (width, height, sar) as decoded, or none on failure."""
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,sample_aspect_ratio:stream_side_data=rotation",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        stream = json.loads(r.stdout or "{}")["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        num, _, den = str(stream.get("sample_aspect_ratio", "")).partition(":")
        sar = Fraction(int(num), int(den)) if num.isdigit() and den.isdigit() and int(num) and int(den) else Fraction(1)
        rotation = next((int(side["rotation"]) for side in stream.get("side_data_list", []) if "rotation" in side), 0)
        if rotation % 180:
            width, height, sar = height, width, 1 / sar
        return width, height, sar
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        return None


def _all_same_video_codec(ffprobe: str, inputs: list[str]) -> bool:
    """true if every input shares one known video codec for direct concat copy."""
    seen: set = set()
    for inp in inputs:
        seen.add(probe_video_codec(ffprobe, inp))
        if len(seen) > 1:
            return False
    return len(seen) == 1 and None not in seen


def _copy_concat_safe(ffprobe: str, path: str) -> bool:
    """true if path starts on a keyframe at t~0 so concat copy avoids join freezes."""
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=key_frame,pts_time",
                "-read_intervals",
                "%+#1",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        first = next((ln for ln in (r.stdout or "").splitlines() if ln.strip()), "")
        if not first:
            return False
        parts = [p.strip() for p in first.split(",")]
        if parts[0] != "1":
            return False
        start = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
        return start < 0.001
    except Exception:
        return False


def probe_audio_stream_count(ffprobe: str, path: str) -> int:
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        return len([ln for ln in (r.stdout or "").splitlines() if ln.strip()])
    except Exception:
        return 0


def probe_audio_languages(ffprobe: str, path: str) -> list[str]:
    """return language tag of each audio stream in order."""
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream_tags=language",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        return [ln.strip().lower() for ln in (r.stdout or "").splitlines()]
    except Exception:
        return []


def resolve_audio_track(languages: list[str], language: Optional[str]) -> Optional[int]:
    """return index of requested language in file, or none."""
    if not language or not languages:
        return None
    try:
        return languages.index(language.lower())
    except ValueError:
        return None


def probe_duration_ms(ffprobe: str, path: str) -> Optional[int]:
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nk=1:nw=1",
                path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        s = (r.stdout or "").strip()
        return int(float(s) * 1000) if s else None
    except Exception:
        return None


def _copy_streams(ffprobe: str, source: str, include_audio: bool) -> list[dict[str, str]]:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=index,codec_name,codec_type", "-of", "json", source],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        creationflags=CREATE_NO_WINDOW,
    )
    if result.returncode:
        raise ExportError((result.stderr or "ffprobe could not inspect input").strip())
    payload = json.loads(result.stdout or "{}")
    return [
        {key: str(value) for key, value in stream.items()}
        for stream in payload.get("streams", [])
        if stream.get("codec_type") == "video" or (include_audio and stream.get("codec_type") == "audio")
    ]


def _ffmpeg_video_copy_error(
    source: str,
    stream: dict[str, str],
    container: str,
    ffmpeg: str,
    ffprobe: str,
) -> str | None:
    """check if ffmpeg can stream-copy source's video stream into container."""
    codec = stream["codec_name"]
    with tempfile.TemporaryDirectory() as temp_dir:
        target = str(Path(temp_dir) / f"probe.{container}")
        args = [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-i",
            source,
            "-map",
            f"0:{stream['index']}",
            "-frames:v",
            "3",
            "-c",
            "copy",
        ]
        bsf = params.stream_copy_bsf(codec, container)
        if bsf:
            args += ["-bsf:v", bsf]
        args += params.copy_video_args(codec, container)
        args += ["-f", params.muxer_name(container), target]
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=CREATE_NO_WINDOW,
        )
        if result.returncode:
            return (result.stderr or "the muxer rejected the stream").strip()
        back = _copy_streams(ffprobe, target, include_audio=False)
        if not back or back[0]["codec_name"] != codec:
            return f"{container} stores {codec} as {back[0]['codec_name'] if back else 'nothing'}"
    return None


def check_copy_container(
    jobs: list[ExportJob],
    settings: ExportSettings,
    *,
    ffmpeg: str | None = None,
    ffprobe: str | None = None,
) -> None:
    """raise CopyContainerError when container cannot hold a stream copy of an input."""
    if settings.codec != "copy":
        return
    ffmpeg = ffmpeg or get_ffmpeg()
    ffprobe = ffprobe or get_ffprobe()

    for src in dict.fromkeys(job.input for job in jobs):
        streams = _copy_streams(ffprobe, src, include_audio=settings.audio == "copy")
        video = next((st for st in streams if st["codec_type"] == "video"), None)
        failures = []
        if video is None:
            failures.append({"stream_type": "video", "stream_index": "-1", "codec": "none", "reason": "no video stream"})
        else:
            reason = _ffmpeg_video_copy_error(src, video, settings.container, ffmpeg, ffprobe)
            if reason:
                failures.append(
                    {
                        "stream_type": "video",
                        "stream_index": video["index"],
                        "codec": video["codec_name"],
                        "reason": reason,
                    }
                )
        for st in streams:
            if st["codec_type"] == "audio" and not params.audio_copy_safe(st["codec_name"], settings.container):
                failures.append(
                    {
                        "stream_type": "audio",
                        "stream_index": st["index"],
                        "codec": st["codec_name"],
                        "reason": f"{settings.container} does not carry {st['codec_name']} audio",
                    }
                )
        if failures:
            failure = failures[0]
            others = [c for c in ("mp4", "mov", "avi") if c != settings.container]
            if failure["stream_type"] == "video" and video is not None:
                fits = [c for c in others if _ffmpeg_video_copy_error(src, video, c, ffmpeg, ffprobe) is None]
            else:
                fits = [c for c in others if params.audio_copy_safe(failure["codec"], c)]
            if fits:
                failure = {**failure, "alternatives": " or ".join(fits)}
            raise CopyContainerError(
                {
                    "code": "copy_container_incompatible",
                    "input": str(Path(src)),
                    "container": settings.container,
                    **failure,
                }
            )
