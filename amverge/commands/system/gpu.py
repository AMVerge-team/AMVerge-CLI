from __future__ import annotations

import json
from typing import Annotated

import typer

from ...ui import banner, console, make_table


def gpu(
    json_output: Annotated[bool, typer.Option("--json", help="Emit detected compute devices as JSON.")] = False,
) -> None:
    """Show PyTorch, CUDA, and GPU diagnostics."""
    if json_output:
        from ...core.infra.hardware import list_compute_devices

        devices = list_compute_devices(include_cpu=True)
        recommended = devices[0].id if devices else "cpu"
        payload = {
            "recommended": recommended,
            "devices": [d.to_dict() for d in devices],
        }
        print(json.dumps(payload, separators=(",", ":")))
        return

    banner("gpu")

    t = make_table(
        ("", "muted",  {"width": 22, "no_wrap": True}),
        ("", "label",  {}),
        title="PyTorch",
    )

    try:
        import torch
        torch_version = torch.__version__
        cuda_available = torch.cuda.is_available()

        t.add_row("torch version",   torch_version)
        t.add_row("CUDA available",  "[accent]yes[/]" if cuda_available else "[warn]no[/]")

        if cuda_available:
            hip_version = getattr(torch.version, "hip", None)
            if hip_version:
                t.add_row("ROCm / HIP",    hip_version)
            else:
                t.add_row("CUDA version",  torch.version.cuda or "-")
            device_count = torch.cuda.device_count()
            t.add_row("GPU count",       str(device_count))
            for i in range(device_count):
                name = torch.cuda.get_device_name(i)
                props = torch.cuda.get_device_properties(i)
                vram_gb = props.total_memory / (1024 ** 3)
                t.add_row(f"GPU {i}",    f"{name}  ({vram_gb:.1f} GB VRAM)")
        else:
            t.add_row("GPU",             "[muted]none - will use CPU[/]")

    except ImportError:
        t.add_row("torch",           "[error]not installed[/]")
        t.add_row("install",         "pip install amverge[ml]")

    console.print(t)

    t2 = make_table(
        ("", "muted",  {"width": 22, "no_wrap": True}),
        ("", "label",  {}),
        title="ML Dependencies",
    )

    try:
        from transnetv2_pytorch import TransNetV2  # noqa: F401
        t2.add_row("transnetv2-pytorch", "[accent]installed[/]")
    except ImportError:
        t2.add_row("transnetv2-pytorch", "[error]not installed[/]  pip install amverge[ml]")

    try:
        import tqdm  # noqa: F401
        t2.add_row("tqdm",               f"[accent]installed[/]  v{tqdm.__version__}")
    except ImportError:
        t2.add_row("tqdm",               "[error]not installed[/]  pip install amverge[ml]")

    try:
        from ...core.detection.nelux_runtime import _get_nelux_video_reader
        _get_nelux_video_reader()
        t2.add_row("nelux",              "[accent]available[/]")
    except ImportError as e:
        # installed but refusing, usually a pytorch version mismatch. worth printing
        if "could not be loaded" in str(e):
            t2.add_row("nelux",          f"[warn]unusable[/]  {e}")
        else:
            t2.add_row("nelux",          "[muted]not installed[/]  (optional, GPU decode)")
    except Exception:
        t2.add_row("nelux",              "[muted]not installed[/]  (optional, GPU decode)")

    console.print(t2)

    t3 = make_table(
        ("", "muted",  {"width": 22, "no_wrap": True}),
        ("", "label",  {}),
        title="Optional Extras",
    )

    try:
        import cv2  # noqa: F401
        t3.add_row("opencv (edge)",      f"[accent]installed[/]  v{cv2.__version__}")
    except ImportError:
        t3.add_row("opencv (edge)",      "[muted]not installed[/]  pip install amverge[edge]")

    try:
        import pypresence  # noqa: F401
        t3.add_row("pypresence (RPC)",   "[accent]installed[/]")
    except ImportError:
        t3.add_row("pypresence (RPC)",   "[muted]not installed[/]  pip install amverge[discord]")

    try:
        from ...core.depth import DEPTH_AVAILABLE
        if DEPTH_AVAILABLE:
            t3.add_row("depth (Depth Anything V2)", "[accent]installed[/]")
        else:
            t3.add_row("depth (Depth Anything V2)", "[muted]not installed[/]  pip install amverge[depth]")
    except ImportError:
        t3.add_row("depth (Depth Anything V2)", "[muted]not installed[/]  pip install amverge[depth]")

    try:
        from ...core.upscaling import UPSCALE_AVAILABLE
        if UPSCALE_AVAILABLE:
            t3.add_row("upscale", "[accent]installed[/]")
        else:
            t3.add_row("upscale", "[muted]not installed[/]  pip install amverge[upscale]")
    except ImportError:
        t3.add_row("upscale", "[muted]not installed[/]  pip install amverge[upscale]")

    try:
        from ...core.interpolation import INTERPOLATION_AVAILABLE
        if INTERPOLATION_AVAILABLE:
            t3.add_row("interpolation", "[accent]installed[/]")
        else:
            t3.add_row("interpolation", "[muted]not installed[/]  pip install amverge[interpolation]")
    except ImportError:
        t3.add_row("interpolation", "[muted]not installed[/]  pip install amverge[interpolation]")

    console.print(t3)
