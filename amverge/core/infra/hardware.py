"""Cross-hardware capability detection, precision/batch tuning, and lifecycle helpers.

All PyTorch/psutil imports inside this module are lazy so CLI commands that do
not require the ML extras stay lightweight and fail gracefully.
"""

from __future__ import annotations

import functools
import os
import platform
import sys
from dataclasses import dataclass
from typing import Literal, Optional, Protocol, runtime_checkable

BackendKind = Literal["cuda", "rocm", "xpu", "dml", "mps", "cpu"]

_BACKGROUND_PRIORITY_SET = False


@dataclass(frozen=True)
class HardwareProfile:
    """Resolved runtime hardware profile and adaptive tuning parameters."""

    backend: BackendKind
    torch_device: str
    is_nvidia: bool
    is_rocm: bool
    device_name: str
    vram_gb: float
    compute_capability: Optional[tuple[int, int]]
    embed_dtype_name: Literal["float16", "bfloat16", "float32"]
    transnet_amp_dtype_name: Optional[Literal["float16", "bfloat16"]]
    default_embed_batch_size: int
    default_window_batch: int
    supports_discrete_standby: bool
    device_index: int = 0

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "torch_device": self.torch_device,
            "is_nvidia": self.is_nvidia,
            "is_rocm": self.is_rocm,
            "device_name": self.device_name,
            "vram_gb": round(self.vram_gb, 2),
            "compute_capability": list(self.compute_capability) if self.compute_capability else None,
            "embed_dtype": self.embed_dtype_name,
            "transnet_amp_dtype": self.transnet_amp_dtype_name,
            "default_embed_batch_size": self.default_embed_batch_size,
            "default_window_batch": self.default_window_batch,
            "supports_discrete_standby": self.supports_discrete_standby,
            "device_index": self.device_index,
        }


@dataclass(frozen=True)
class ComputeDeviceInfo:
    """Enumerated compute device entry for selection and ranking."""

    id: str
    backend: BackendKind
    index: Optional[int]
    name: str
    vram_gb: float
    is_integrated: bool
    label: str
    compute_capability: Optional[tuple[int, int]] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "backend": self.backend,
            "index": self.index,
            "name": self.name,
            "vram_gb": round(self.vram_gb, 2),
            "is_integrated": self.is_integrated,
            "label": self.label,
        }


@runtime_checkable
class InferenceBackend(Protocol):
    """Minimal contract for Scene Scout embedding backends (PyTorch today, ONNX/DirectML later)."""

    @property
    def device(self) -> str: ...

    @property
    def dtype(self) -> object: ...

    def standby(self) -> bool: ...

    def activate(self) -> bool: ...

    def unload(self) -> bool: ...


def physical_cpu_count() -> int:
    """Return estimated physical CPU core count (>= 1)."""
    cores: Optional[int] = None
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
    except Exception:
        cores = None

    if not cores:
        total = os.cpu_count() or 1
        if platform.machine().lower() in ("x86_64", "amd64"):
            cores = max(1, total // 2)
        else:
            cores = total
    return max(1, int(cores))


def tune_cpu_threads(reserve_for_io: int = 1) -> int:
    """Tune PyTorch intra-op CPU threads, keeping a core free for FFmpeg/UI when possible."""
    cores = physical_cpu_count()
    target = max(1, cores - reserve_for_io) if cores > 2 and reserve_for_io > 0 else cores
    try:
        import torch

        torch.set_num_threads(int(target))
    except Exception:
        pass
    return int(target)


@functools.lru_cache(maxsize=1)
def cpu_supports_fast_bf16() -> bool:
    """True only when native hardware BF16 ISA is positively detected."""
    try:
        import torch

        cpu_ns = getattr(torch, "cpu", None)
        amx_fn = getattr(cpu_ns, "_is_amx_tile_supported", None)
        if callable(amx_fn) and amx_fn():
            return True
    except Exception:
        return False

    try:
        if sys.platform.startswith("linux") and os.path.isfile("/proc/cpuinfo"):
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                content = fh.read().lower()
            has_isa = ("avx512_bf16" in content) or ("asimdbf16" in content) or ("bf16" in content and "features" in content)
            if has_isa:
                import torch

                mkldnn = getattr(torch.backends, "mkldnn", None)
                if mkldnn is not None and mkldnn.is_available():
                    return True
    except Exception:
        pass
    return False


def _system_ram_gb() -> float:
    try:
        import psutil

        return float(psutil.virtual_memory().total) / (1024 ** 3)
    except Exception:
        return 0.0


_BACKEND_RANK: dict[BackendKind, int] = {
    "cuda": 0,
    "rocm": 0,
    "xpu": 1,
    "dml": 2,
    "mps": 3,
    "cpu": 4,
}

_INTEGRATED_GPU_KEYWORDS = (
    "radeon(tm) graphics",
    "radeon graphics",
    "radeon(tm) 890m",
    "radeon(tm) 880m",
    "radeon(tm) 860m",
    "radeon(tm) 840m",
    "radeon(tm) 820m",
    "radeon 890m",
    "radeon 880m",
    "radeon 860m",
    "radeon 840m",
    "radeon 820m",
    "radeon(tm) 780m",
    "radeon(tm) 760m",
    "radeon(tm) 740m",
    "radeon 780m",
    "radeon 760m",
    "radeon 740m",
    "radeon(tm) 680m",
    "radeon(tm) 660m",
    "radeon 680m",
    "radeon 660m",
    "radeon(tm) vega",
    "uhd graphics",
    "hd graphics",
    "iris",
    "intel(r) graphics",
    "arc graphics",
    "microsoft basic render",
)


def is_rocm_torch(torch_mod: Optional[object] = None) -> bool:
    """Return True when the active PyTorch build targets AMD ROCm / HIP (Windows or Linux)."""
    if torch_mod is None:
        try:
            import torch as torch_mod
        except Exception:
            return False
    if bool(getattr(getattr(torch_mod, "version", None), "hip", None)):
        return True
    return "+rocm" in str(getattr(torch_mod, "__version__", "")).lower()


def _is_integrated_gpu_name(name: str) -> bool:
    lowered = name.strip().lower()
    return any(kw in lowered for kw in _INTEGRATED_GPU_KEYWORDS)


def _parse_device_spec(spec: Optional[str]) -> tuple[str, Optional[int]]:
    raw = (spec or "").strip().lower()
    if raw in ("", "auto", "gpu"):
        return raw, None
    base, sep, idx_part = raw.partition(":")
    idx = int(idx_part.strip()) if (sep and idx_part.strip().isdigit()) else None
    return base, idx


def _safe_device_count(mod: object, available: bool) -> int:
    if not available or mod is None:
        return 0
    fn = getattr(mod, "device_count", None)
    if callable(fn):
        try:
            return max(0, int(fn()))
        except Exception:
            pass
    return 1


def _format_gpu_label(prefix: str, idx: int, name: str, vram_gb: float, is_integrated: bool) -> str:
    tags: list[str] = []
    if vram_gb >= 0.5:
        tags.append(f"{vram_gb:.1f} GB")
    if is_integrated:
        tags.append("iGPU")
    suffix = f" ({', '.join(tags)})" if tags else ""
    return f"{prefix} {idx} - {name}{suffix}"


def _build_cuda_or_rocm_profile(torch, dev_idx: int = 0) -> HardwareProfile:
    is_rocm = is_rocm_torch(torch)
    is_nvidia = not is_rocm
    try:
        device_name = str(torch.cuda.get_device_name(dev_idx))
    except Exception:
        device_name = "AMD GPU (ROCm)" if is_rocm else "NVIDIA GPU"
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        vram_gb = float(getattr(props, "total_memory", 0)) / (1024 ** 3)
    except Exception:
        vram_gb = 0.0

    cap: Optional[tuple[int, int]] = None
    if is_nvidia:
        try:
            major, minor = torch.cuda.get_device_capability(dev_idx)
            cap = (int(major), int(minor))
        except Exception:
            cap = None

    # Pascal (6.x) and older NVIDIA GPUs lack fast FP16 Tensor Cores.
    fast_fp16 = is_rocm or (cap is not None and cap[0] >= 7)
    embed_dtype: Literal["float16", "bfloat16", "float32"] = "float16" if fast_fp16 else "float32"
    transnet_amp: Optional[Literal["float16", "bfloat16"]] = "float16" if fast_fp16 else None

    default_embed_batch = 16 if (vram_gb == 0.0 or vram_gb >= 8.0) else 8
    default_window_batch = 16 if vram_gb >= 12.0 else 8

    return HardwareProfile(
        backend="rocm" if is_rocm else "cuda",
        torch_device="cuda" if dev_idx == 0 else f"cuda:{dev_idx}",
        is_nvidia=is_nvidia,
        is_rocm=is_rocm,
        device_name=device_name,
        vram_gb=vram_gb,
        compute_capability=cap,
        embed_dtype_name=embed_dtype,
        transnet_amp_dtype_name=transnet_amp,
        default_embed_batch_size=default_embed_batch,
        default_window_batch=default_window_batch,
        supports_discrete_standby=True,
        device_index=dev_idx,
    )


def _build_xpu_profile(torch, dev_idx: int = 0) -> HardwareProfile:
    try:
        device_name = str(torch.xpu.get_device_name(dev_idx))
    except Exception:
        device_name = "Intel GPU (XPU)"
    try:
        props = torch.xpu.get_device_properties(dev_idx)
        vram_gb = float(getattr(props, "total_memory", 0)) / (1024 ** 3)
    except Exception:
        vram_gb = 0.0

    default_embed_batch = 16 if vram_gb >= 8.0 else 8
    default_window_batch = 16 if vram_gb >= 12.0 else 8

    return HardwareProfile(
        backend="xpu",
        torch_device="xpu" if dev_idx == 0 else f"xpu:{dev_idx}",
        is_nvidia=False,
        is_rocm=False,
        device_name=device_name,
        vram_gb=vram_gb,
        compute_capability=None,
        embed_dtype_name="bfloat16",
        transnet_amp_dtype_name="bfloat16",
        default_embed_batch_size=default_embed_batch,
        default_window_batch=default_window_batch,
        supports_discrete_standby=True,
        device_index=dev_idx,
    )


def _build_mps_profile() -> HardwareProfile:
    ram_gb = _system_ram_gb()
    default_embed_batch = 16 if (ram_gb == 0.0 or ram_gb >= 16.0) else 8
    return HardwareProfile(
        backend="mps",
        torch_device="mps",
        is_nvidia=False,
        is_rocm=False,
        device_name="Apple Silicon (MPS)",
        vram_gb=ram_gb,
        compute_capability=None,
        embed_dtype_name="float16",
        transnet_amp_dtype_name="float16",
        default_embed_batch_size=default_embed_batch,
        default_window_batch=8,
        supports_discrete_standby=False,
    )


def _build_cpu_profile() -> HardwareProfile:
    fast_bf16 = cpu_supports_fast_bf16()
    dtype_name: Literal["float16", "bfloat16", "float32"] = "bfloat16" if fast_bf16 else "float32"
    amp_name: Optional[Literal["float16", "bfloat16"]] = "bfloat16" if fast_bf16 else None
    cpu_name = platform.processor() or platform.machine() or "CPU"
    return HardwareProfile(
        backend="cpu",
        torch_device="cpu",
        is_nvidia=False,
        is_rocm=False,
        device_name=cpu_name,
        vram_gb=_system_ram_gb(),
        compute_capability=None,
        embed_dtype_name=dtype_name,
        transnet_amp_dtype_name=amp_name,
        default_embed_batch_size=4,
        default_window_batch=4,
        supports_discrete_standby=False,
    )


def list_compute_devices(include_cpu: bool = True) -> list[ComputeDeviceInfo]:
    """Enumerate available compute devices sorted with discrete highest-VRAM GPUs first."""
    gpus: list[ComputeDeviceInfo] = []
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore

    if torch is not None:
        cuda_mod = getattr(torch, "cuda", None)
        if bool(cuda_mod is not None and cuda_mod.is_available()):
            is_rocm = is_rocm_torch(torch)
            backend_id: BackendKind = "rocm" if is_rocm else "cuda"
            tag = "ROCm" if is_rocm else "CUDA"
            raw_cuda: list[tuple[int, str, float, Optional[tuple[int, int]]]] = []
            max_vram = 0.0
            for idx in range(_safe_device_count(cuda_mod, True)):
                try:
                    name = str(cuda_mod.get_device_name(idx))
                except Exception:
                    name = "AMD GPU (ROCm)" if is_rocm else f"NVIDIA GPU {idx}"
                try:
                    props = cuda_mod.get_device_properties(idx)
                    vram_gb = float(getattr(props, "total_memory", 0)) / (1024 ** 3)
                except Exception:
                    vram_gb = 0.0
                max_vram = max(max_vram, vram_gb)
                cap: Optional[tuple[int, int]] = None
                if not is_rocm:
                    try:
                        maj, min_v = cuda_mod.get_device_capability(idx)
                        cap = (int(maj), int(min_v))
                    except Exception:
                        cap = None
                raw_cuda.append((idx, name, vram_gb, cap))

            for idx, name, vram_gb, cap in raw_cuda:
                integrated = _is_integrated_gpu_name(name) or (0.0 < vram_gb <= 1.0 and max_vram >= 2.0)
                gpus.append(
                    ComputeDeviceInfo(
                        id=f"{backend_id}:{idx}",
                        backend=backend_id,
                        index=idx,
                        name=name,
                        vram_gb=vram_gb,
                        is_integrated=integrated,
                        label=_format_gpu_label(tag, idx, name, vram_gb, integrated),
                        compute_capability=cap,
                    )
                )

        xpu_mod = getattr(torch, "xpu", None)
        if bool(xpu_mod is not None and xpu_mod.is_available()):
            raw_xpu: list[tuple[int, str, float]] = []
            max_vram = 0.0
            for idx in range(_safe_device_count(xpu_mod, True)):
                try:
                    name = str(xpu_mod.get_device_name(idx))
                except Exception:
                    name = f"Intel GPU {idx}"
                try:
                    props = xpu_mod.get_device_properties(idx)
                    vram_gb = float(getattr(props, "total_memory", 0)) / (1024 ** 3)
                except Exception:
                    vram_gb = 0.0
                max_vram = max(max_vram, vram_gb)
                raw_xpu.append((idx, name, vram_gb))

            for idx, name, vram_gb in raw_xpu:
                integrated = _is_integrated_gpu_name(name) or (0.0 < vram_gb <= 1.0 and max_vram >= 2.0)
                gpus.append(
                    ComputeDeviceInfo(
                        id=f"xpu:{idx}",
                        backend="xpu",
                        index=idx,
                        name=name,
                        vram_gb=vram_gb,
                        is_integrated=integrated,
                        label=_format_gpu_label("XPU", idx, name, vram_gb, integrated),
                    )
                )

        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if bool(mps_backend is not None and mps_backend.is_available()):
            ram_gb = _system_ram_gb()
            ram_note = f" ({ram_gb:.0f} GB Unified)" if ram_gb >= 1.0 else ""
            gpus.append(
                ComputeDeviceInfo(
                    id="mps",
                    backend="mps",
                    index=None,
                    name="Apple Silicon (MPS)",
                    vram_gb=ram_gb,
                    is_integrated=False,
                    label=f"Apple Silicon (MPS){ram_note}",
                )
            )

    gpus.sort(
        key=lambda d: (
            _BACKEND_RANK.get(d.backend, 99),
            1 if d.is_integrated else 0,
            -d.vram_gb,
            -(d.compute_capability[0] if d.compute_capability else 0),
            -(d.compute_capability[1] if d.compute_capability else 0),
            d.index if d.index is not None else 0,
        )
    )

    if include_cpu:
        cpu_name = platform.processor() or platform.machine() or "CPU"
        gpus.append(
            ComputeDeviceInfo(
                id="cpu",
                backend="cpu",
                index=None,
                name=cpu_name,
                vram_gb=_system_ram_gb(),
                is_integrated=False,
                label=f"CPU - {cpu_name}",
            )
        )
    return gpus


def set_active_torch_device(device_str: Optional[str]) -> None:
    """Activate indexed CUDA/ROCm/XPU device before loading weights."""
    base, idx = _parse_device_spec(device_str)
    if idx is None:
        return
    try:
        import torch

        if base in ("cuda", "rocm") and torch.cuda.is_available():
            if hasattr(torch.cuda, "set_device"):
                torch.cuda.set_device(idx)
        elif base == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            if hasattr(torch.xpu, "set_device"):
                torch.xpu.set_device(idx)
    except Exception:
        pass


def detect_hardware_profile(preferred: Optional[str] = None) -> HardwareProfile:
    """Detect available hardware and return adaptive inference tuning parameters.

    ``preferred`` accepts ``None`` (reads ``AMVERGE_AI_DEVICE`` if set, else auto-picks
    the highest-ranked discrete GPU), ``"auto"`` / ``"gpu"``, or an explicit backend
    (``"cuda"``, ``"rocm"``, ``"xpu"``, ``"mps"``, ``"cpu"``, with optional ``:N`` index).
    """
    import torch

    effective = preferred if preferred is not None else os.environ.get("AMVERGE_AI_DEVICE")
    base_pref, req_idx = _parse_device_spec(effective)

    if base_pref == "cpu":
        return _build_cpu_profile()

    devices = list_compute_devices(include_cpu=False)

    def _pick_for_backend(targets: tuple[BackendKind, ...]) -> Optional[ComputeDeviceInfo]:
        matches = [d for d in devices if d.backend in targets]
        if not matches:
            return None
        if req_idx is not None:
            for d in matches:
                if d.index == req_idx:
                    return d
        return matches[0]

    chosen: Optional[ComputeDeviceInfo] = None
    if base_pref == "rocm":
        chosen = _pick_for_backend(("rocm",))
        if chosen is None:
            return _build_cpu_profile()
    elif base_pref == "cuda":
        chosen = _pick_for_backend(("cuda", "rocm"))
        if chosen is None:
            return _build_cpu_profile()
    elif base_pref == "xpu":
        chosen = _pick_for_backend(("xpu",))
        if chosen is None:
            return _build_cpu_profile()
    elif base_pref == "mps":
        chosen = _pick_for_backend(("mps",))
        if chosen is None:
            return _build_cpu_profile()
    else:
        chosen = devices[0] if devices else None

    if chosen is None:
        return _build_cpu_profile()
    if chosen.backend in ("cuda", "rocm"):
        return _build_cuda_or_rocm_profile(torch, dev_idx=chosen.index or 0)
    if chosen.backend == "xpu":
        return _build_xpu_profile(torch, dev_idx=chosen.index or 0)
    if chosen.backend == "mps":
        return _build_mps_profile()
    return _build_cpu_profile()


def resolve_torch_dtype(dtype_name: Optional[str]):
    """Resolve ``"float16"`` / ``"bfloat16"`` / ``"float32"`` to a ``torch.dtype``."""
    if not dtype_name:
        return None
    import torch

    return getattr(torch, dtype_name, torch.float32)


def supports_discrete_standby(device: Optional[str]) -> bool:
    """True for discrete GPU backends where moving weights to CPU frees VRAM."""
    if not device:
        return False
    base = str(device).strip().lower().split(":", 1)[0]
    return base in ("cuda", "rocm", "xpu")


def empty_device_cache(device: Optional[str]) -> None:
    """Release cached allocator memory for CUDA/ROCm, Intel XPU, or Apple MPS."""
    if not device:
        return
    base = str(device).strip().lower().split(":", 1)[0]
    try:
        import torch

        if base in ("cuda", "rocm") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif base == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        elif base == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def set_background_priority() -> None:
    """Lower process priority slightly during batch indexing so UI stays responsive."""
    global _BACKGROUND_PRIORITY_SET
    if _BACKGROUND_PRIORITY_SET:
        return
    _BACKGROUND_PRIORITY_SET = True
    try:
        if sys.platform == "win32":
            import ctypes

            below_normal = 0x00004000
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            kernel32.SetPriorityClass(handle, below_normal)
        elif hasattr(os, "nice"):
            os.nice(5)
    except Exception:
        pass
