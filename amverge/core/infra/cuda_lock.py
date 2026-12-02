"""Shared CUDA forward-pass guard to prevent multi-thread VRAM activation spikes."""

from __future__ import annotations

import contextlib
import threading

CUDA_FORWARD_LOCK = threading.RLock()


def cuda_forward_guard(device: object):
    """Return a lock around discrete-GPU forward passes, or a no-op context on MPS/CPU."""
    dev = str(device).strip().lower()
    if dev.startswith(("cuda", "xpu")):
        return CUDA_FORWARD_LOCK
    return contextlib.nullcontext()
