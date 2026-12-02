"""Vendor-agnostic FFmpeg hardware decode capability probing and command building.

Decouples video decode acceleration from PyTorch's compute device so:
- NVIDIA systems use NVDEC ``{codec}_cuvid -resize`` even if inference runs on CPU
- Linux AMD (ROCm) and Intel systems use ``vaapi + scale_vaapi`` instead of failing on ``cuvid``
- Windows Intel systems use ``qsv + scale_qsv`` (with ``d3d11va`` 8-bit fallback)
- Windows AMD/generic systems use ``d3d11va`` for 8-bit streams and skip it for 10-bit
  (where full-res ``p010le`` PCIe readback is slower than multi-threaded CPU decode)
- macOS uses ``videotoolbox`` with optional ``scale_vt`` -> CPU scale fallback
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .binaries import get_ffmpeg

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
NVDEC_CODECS = frozenset({"h264", "hevc", "av1", "vp9"})


@dataclass(frozen=True)
class DecodeCapabilities:
    """Available FFmpeg hardware decode backends for the current host."""

    has_nvidia_cuvid: bool
    has_qsv: bool
    has_d3d11va: bool
    has_vaapi: bool
    has_videotoolbox: bool

    def available_labels(self) -> list[str]:
        labels: list[str] = []
        if self.has_nvidia_cuvid:
            labels.append("cuvid")
        if self.has_qsv:
            labels.append("qsv")
        if self.has_d3d11va:
            labels.append("d3d11va")
        if self.has_vaapi:
            labels.append("vaapi")
        if self.has_videotoolbox:
            labels.append("videotoolbox")
        return labels


def _has_nvidia_gpu() -> bool:
    try:
        from .hardware import detect_hardware_profile

        profile = detect_hardware_profile()
        if profile.is_nvidia:
            return True
        if profile.is_rocm:
            return False
    except Exception:
        pass

    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        return res.returncode == 0 and "GPU" in (res.stdout or "")
    except Exception:
        return False


def _has_intel_gpu() -> bool:
    try:
        from .hardware import detect_hardware_profile

        if detect_hardware_profile().backend == "xpu":
            return True
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import winreg

            class_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_path) as key:
                for idx in range(32):
                    try:
                        sub_name = winreg.EnumKey(key, idx)
                    except OSError:
                        break
                    try:
                        with winreg.OpenKey(key, sub_name) as sub:
                            for val_name in ("DriverDesc", "ProviderName"):
                                try:
                                    val, _ = winreg.QueryValueEx(sub, val_name)
                                    if "intel" in str(val).lower():
                                        return True
                                except OSError:
                                    continue
                    except OSError:
                        continue
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for vendor_file in Path("/sys/class/drm").glob("card*/device/vendor"):
                if "0x8086" in vendor_file.read_text(encoding="utf-8", errors="ignore").lower():
                    return True
        except Exception:
            pass
    return False


@functools.lru_cache(maxsize=4)
def probe_decode_capabilities(ffmpeg_exe: Optional[str] = None) -> DecodeCapabilities:
    """Probe FFmpeg `-hwaccels` and host GPU vendor capabilities once per executable."""
    ffmpeg = ffmpeg_exe or get_ffmpeg()
    hwaccels: set[str] = set()
    try:
        res = subprocess.run(
            [ffmpeg, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            for line in (res.stdout or "").splitlines():
                token = line.strip().lower()
                if token and not token.endswith(":"):
                    hwaccels.add(token)
    except Exception:
        pass

    nvidia = _has_nvidia_gpu()
    intel = _has_intel_gpu()

    return DecodeCapabilities(
        has_nvidia_cuvid=nvidia and ("cuda" in hwaccels or "cuvid" in hwaccels or sys.platform in ("win32", "linux")),
        has_qsv=(sys.platform == "win32") and intel and ("qsv" in hwaccels),
        has_d3d11va=(sys.platform == "win32") and ("d3d11va" in hwaccels),
        has_vaapi=sys.platform.startswith("linux") and ("vaapi" in hwaccels),
        has_videotoolbox=(sys.platform == "darwin") and ("videotoolbox" in hwaccels or True),
    )


def _is_rocm_torch() -> bool:
    try:
        import torch

        return bool(getattr(getattr(torch, "version", None), "hip", None))
    except Exception:
        return False


def build_ffmpeg_decode_candidates(
    video_path: str | Path,
    *,
    codec: Optional[str],
    target_w: int,
    target_h: int,
    high_bit_depth: bool = False,
    post_scale: Optional[str] = None,
    device_hint: Optional[str] = None,
    ffmpeg_exe: Optional[str] = None,
    hwaccel_env_var: str = "AMVERGE_SCOUT_HWACCEL",
    caps: Optional[DecodeCapabilities] = None,
    plat: Optional[str] = None,
) -> list[tuple[str, list[str]]]:
    """Build ordered ``(label, argv)`` FFmpeg raw-RGB decode candidates with CPU fallback."""
    ffmpeg = ffmpeg_exe or get_ffmpeg()
    src = str(video_path)
    eff_plat = plat or sys.platform
    out_tail = ["-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]

    final_scale = post_scale or f"scale={target_w}:{target_h}:flags=fast_bilinear"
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
        final_scale,
        *out_tail,
    ]
    if os.environ.get(hwaccel_env_var, "").strip() == "0":
        return [("cpu", cpu_cmd)]

    dev_str = str(device_hint or "").strip().lower()
    is_rocm_hint = dev_str == "rocm" or (dev_str.startswith("cuda") and _is_rocm_torch())
    skip_h264_10bit = codec == "h264" and high_bit_depth
    cuvid_supported = codec in NVDEC_CODECS and not skip_h264_10bit

    def _cuvid_entry() -> tuple[str, list[str]]:
        cmd = [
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
        ]
        if post_scale:
            cmd.extend(["-vf", post_scale])
        cmd.extend(out_tail)
        return (f"cuvid:{codec}", cmd)

    # Fast path: when caps isn't injected and CUDA (non-ROCm) is selected, emit NVDEC + CPU
    # directly without spawning external probe subprocesses.
    if caps is None and dev_str.startswith("cuda") and not is_rocm_hint and eff_plat in ("win32", "linux"):
        if cuvid_supported:
            return [_cuvid_entry(), ("cpu", cpu_cmd)]
        return [("cpu", cpu_cmd)]

    eff_caps = caps if caps is not None else probe_decode_capabilities(ffmpeg)
    allow_nvidia = eff_caps.has_nvidia_cuvid and not is_rocm_hint

    candidates: list[tuple[str, list[str]]] = []

    if eff_plat == "win32":
        if allow_nvidia and cuvid_supported:
            candidates.append(_cuvid_entry())
        else:
            if eff_caps.has_qsv and codec in NVDEC_CODECS:
                qsv_vf = f"scale_qsv=w={target_w}:h={target_h},hwdownload,format=nv12"
                if post_scale:
                    qsv_vf = f"{qsv_vf},{post_scale}"
                candidates.append((
                    f"qsv:{codec}",
                    [
                        ffmpeg,
                        "-nostdin",
                        "-y",
                        "-hwaccel",
                        "qsv",
                        "-hwaccel_output_format",
                        "qsv",
                        "-i",
                        src,
                        "-an",
                        "-sn",
                        "-dn",
                        "-vf",
                        qsv_vf,
                        *out_tail,
                    ],
                ))
            if eff_caps.has_d3d11va and not high_bit_depth:
                candidates.append((
                    "d3d11va",
                    [
                        ffmpeg,
                        "-nostdin",
                        "-y",
                        "-hwaccel",
                        "d3d11va",
                        "-i",
                        src,
                        "-an",
                        "-sn",
                        "-dn",
                        "-vf",
                        final_scale,
                        *out_tail,
                    ],
                ))
    elif eff_plat == "darwin":
        if eff_caps.has_videotoolbox:
            vt_vf = f"scale_vt=w={target_w}:h={target_h},hwdownload"
            if post_scale:
                vt_vf = f"{vt_vf},{post_scale}"
            candidates.append((
                "videotoolbox:scale_vt",
                [
                    ffmpeg,
                    "-nostdin",
                    "-y",
                    "-hwaccel",
                    "videotoolbox",
                    "-hwaccel_output_format",
                    "videotoolbox",
                    "-i",
                    src,
                    "-an",
                    "-sn",
                    "-dn",
                    "-vf",
                    vt_vf,
                    *out_tail,
                ],
            ))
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
                    final_scale,
                    *out_tail,
                ],
            ))
    elif eff_plat.startswith("linux"):
        if allow_nvidia and cuvid_supported:
            cmd = [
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
            ]
            if post_scale:
                cmd.extend(["-vf", post_scale])
            cmd.extend(out_tail)
            candidates.append((f"cuvid:{codec}", cmd))
        elif eff_caps.has_vaapi:
            vaapi_vf = f"scale_vaapi=w={target_w}:h={target_h},hwdownload"
            if post_scale:
                vaapi_vf = f"{vaapi_vf},{post_scale}"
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
                    vaapi_vf,
                    *out_tail,
                ],
            ))

    candidates.append(("cpu", cpu_cmd))
    return candidates
