"""Opening and closing a video for Scene Scout's decodes, on the GPU when it can.

Decoding is nearly all of the time spent sampling frames and measuring motion. PyAV's hardware decoders produce the same
pixels as the CPU (checked on 10-bit HEVC: zero difference) about a third
faster, and leave the CPU free. A file the GPU cannot decode (10-bit H.264, an
unusual codec) falls back to the CPU on its own.

``AMVERGE_SCOUT_HWACCEL=0`` turns it off.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

# tried in order; the first one this pyav build offers is used
_PREFERRED = {
    "win32": ("cuda", "d3d11va"),
    "darwin": ("videotoolbox",),
}
_OTHER = ("cuda", "vaapi")


@lru_cache(maxsize=1)
def _hw_device() -> Optional[str]:
    if os.environ.get("AMVERGE_SCOUT_HWACCEL", "").strip() == "0":
        return None
    try:
        from av.codec.hwaccel import hwdevices_available

        available = set(hwdevices_available())
    except Exception:  # noqa: BLE001 - an older PyAV without the api decodes on the CPU as before
        return None

    skip_cuda = False
    try:
        from ..infra.hardware import detect_hardware_profile, is_rocm_torch

        # PyAV lists compiled-in hwaccels, not physical adapters; probe host hardware with "auto"
        # (ignoring AMVERGE_AI_DEVICE=cpu) so ROCm/XPU skips NVDEC cuda and uses d3d11va / vaapi.
        if is_rocm_torch():
            skip_cuda = True
        else:
            profile = detect_hardware_profile("auto")
            if profile.is_rocm or profile.backend == "xpu":
                skip_cuda = True
    except Exception:
        pass

    candidates = _PREFERRED.get(sys.platform, _OTHER)
    if skip_cuda:
        candidates = tuple(d for d in candidates if d != "cuda")
    return next((d for d in candidates if d in available), None)


_DISCRETE_HW_BACKENDS = frozenset({"cuda", "d3d11va", "vaapi"})


def _is_high_bit_depth(path: str | Path) -> bool:
    """True when the first video stream is 10-bit or deeper (e.g. yuv420p10le)."""
    import av

    try:
        with av.open(str(path), options={"err_detect": "ignore_err"}) as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                return False
            ctx = stream.codec_context
            pix_fmt = (ctx.pix_fmt or "").lower()
            if any(tag in pix_fmt for tag in ("10", "12", "16", "p010", "p016")):
                return True
            bits = getattr(ctx, "bits_per_raw_sample", 0) or 0
            return int(bits) > 8
    except Exception:
        return False


def open_video(path: str | Path):
    """``av.open`` for a decode, using a GPU decoder when it is actually faster."""
    import av

    options = {"err_detect": "ignore_err"}
    device = _hw_device()
    # on discrete pcie gpus, 10-bit hw decode forces 6.2 MB/frame p010le readback over pcie,
    # making sparse cpu decode with thread_type="auto" ~1.8x faster and bit-exact
    if device is not None and not (device in _DISCRETE_HW_BACKENDS and _is_high_bit_depth(path)):
        try:
            from av.codec.hwaccel import HWAccel

            return av.open(str(path), options=options, hwaccel=HWAccel(device_type=device, allow_software_fallback=True))
        except Exception:  # noqa: BLE001 - a device that will not start leaves the CPU decode
            pass
    return av.open(str(path), options=options)


_RESIZABLE_CUVID_CODECS = frozenset({"h264", "hevc", "av1", "vp9"})


class ResizedCuvidDecoder:
    """Hardware-resized PyAV CUVID decoder using NVDEC silicon ``-resize WxH``.

    Shrinks 1080p/4K 8-bit and 10-bit streams directly in NVDEC before PCIe readback,
    avoiding multi-megabyte full-res transfers in sparse Pass 2 sampling.
    """

    def __init__(self, stream, target_w: int, target_h: int) -> None:
        import av

        self._stream = stream
        codec_name = (stream.codec_context.name or "").lower()
        cuvid_name = f"{codec_name}_cuvid"
        self._bsf_name = (
            "hevc_mp4toannexb" if codec_name == "hevc"
            else ("h264_mp4toannexb" if codec_name == "h264" else None)
        )
        self._bsf = av.BitStreamFilterContext(self._bsf_name, stream) if self._bsf_name else None
        self._ctx = av.Codec(cuvid_name, "r").create()
        if not self._bsf_name and stream.codec_context.extradata:
            self._ctx.extradata = stream.codec_context.extradata
        self._ctx.options = {"resize": f"{int(target_w)}x{int(target_h)}"}
        self._ctx.open()
        self.decoded_any = False

    @classmethod
    def try_create(cls, stream, target_w: int, target_h: int) -> Optional["ResizedCuvidDecoder"]:
        import av

        if os.environ.get("AMVERGE_SCOUT_HWACCEL", "").strip() == "0":
            return None
        if _hw_device() != "cuda" or sys.platform not in ("win32", "linux"):
            return None
        try:
            from ..infra.hardware import detect_hardware_profile, is_rocm_torch

            if is_rocm_torch() or detect_hardware_profile("auto").is_rocm:
                return None
        except Exception:
            pass
        ctx = stream.codec_context
        codec_name = (ctx.name or "").lower()
        if codec_name not in _RESIZABLE_CUVID_CODECS:
            return None
        pix_fmt = (ctx.pix_fmt or "").lower()
        bits = getattr(ctx, "bits_per_raw_sample", 0) or 0
        high_bit_depth = any(tag in pix_fmt for tag in ("10", "12", "16", "p010", "p016")) or int(bits) > 8
        if codec_name == "h264" and high_bit_depth:
            return None
        src_w = int(ctx.width or stream.width or 0)
        src_h = int(ctx.height or stream.height or 0)
        if src_w <= 0 or src_h <= 0 or target_w >= src_w or target_h >= src_h:
            return None
        try:
            rot = (stream.metadata or {}).get("rotate")
            if rot and float(rot) % 360 != 0:
                return None
        except Exception:
            pass
        try:
            av.Codec(f"{codec_name}_cuvid", "r")
            return cls(stream, target_w, target_h)
        except Exception:
            return None

    def decode_packet(self, packet) -> list:
        if self._bsf is not None:
            frames = []
            for fpkt in self._bsf.filter(packet):
                frames.extend(self._ctx.decode(fpkt))
        else:
            frames = self._ctx.decode(packet)
        if frames:
            self.decoded_any = True
        return frames

    def flush(self) -> list:
        frames = []
        if self._bsf is not None:
            for fpkt in self._bsf.filter(None):
                frames.extend(self._ctx.decode(fpkt))
        frames.extend(self._ctx.decode(None))
        return frames

    def reset(self) -> None:
        import av

        self._ctx.flush_buffers()
        if self._bsf_name:
            self._bsf = av.BitStreamFilterContext(self._bsf_name, self._stream)


def close_video(container, stream) -> None:
    """Closes a decode, safe to call partway through the video.

    Freeing a frame-threaded decoder that still has packets in flight deadlocks
    (PyAV 17.1, CPU and GPU alike), so a decode that stops early has to drain first.
    """
    import av

    try:
        for _ in stream.codec_context.decode(None):
            pass
    except (av.FFmpegError, ValueError):
        pass
    container.close()
