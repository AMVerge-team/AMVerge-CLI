"""Hardening tests for Scene Scout embedding lock ordering and text truncation."""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image

from amverge.core.infra import cuda_lock, hardware
from amverge.core.scenescout import embedding


class _FakeTensor:
    def __init__(self, arr, device: str = "cpu"):
        self._arr = np.asarray(arr, dtype=np.float32)
        self.device = types.SimpleNamespace(type=device.split(":")[0])

    is_floating_point = lambda self: True
    to = lambda self, target: _FakeTensor(self._arr, target if isinstance(target, str) else self.device.type)
    float = lambda self: self
    cpu = lambda self: _FakeTensor(self._arr, "cpu")
    numpy = lambda self: self._arr


class _FakeBatch(dict):
    def to(self, device: str):
        return _FakeBatch({k: v.to(device) if hasattr(v, "to") else v for k, v in self.items()})


class _FakeModel:
    dtype = np.float32

    def __init__(self, device: str = "cpu", move_delay: float = 0.0):
        self._device, self._move_delay = device, move_delay

    def parameters(self):
        yield types.SimpleNamespace(device=types.SimpleNamespace(type=self._device.split(":")[0]))

    def to(self, device: str):
        if self._move_delay:
            time.sleep(self._move_delay)
        self._device = device
        return self

    def get_text_features(self, **_inputs):
        return _FakeTensor([[3.0, 4.0, 0.0, 0.0]], self._device)

    def get_image_features(self, **inputs):
        return _FakeTensor(np.tile([[0.0, 3.0, 4.0, 0.0]], (int(inputs["batch_size"]), 1)), self._device)


def _install_fake_torch(monkeypatch):
    nn_f = types.ModuleType("torch.nn.functional")
    nn_f.normalize = lambda t, p=2, dim=1: _FakeTensor(
        t.numpy() / np.maximum(np.linalg.norm(t.numpy(), ord=p, axis=dim, keepdims=True), 1e-12), t.device.type
    )
    nn = types.ModuleType("torch.nn")
    nn.functional = nn_f
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor, torch_mod.float32, torch_mod.inference_mode, torch_mod.nn = _FakeTensor, np.float32, contextlib.nullcontext, nn
    for name, mod in (("torch", torch_mod), ("torch.nn", nn), ("torch.nn.functional", nn_f)):
        monkeypatch.setitem(sys.modules, name, mod)


def test_embed_text_passes_truncation_for_long_queries(monkeypatch):
    _install_fake_torch(monkeypatch)
    seen: list[dict] = []

    def fake_processor(**kwargs):
        seen.append(dict(kwargs))
        if len(kwargs["text"][0].split()) > kwargs["max_length"] and not kwargs.get("truncation"):
            raise RuntimeError("sequence length exceeds max_length")
        return _FakeBatch({"input_ids": _FakeTensor(np.zeros((1, kwargs["max_length"])))})

    monkeypatch.setattr(embedding, "_MODEL", _FakeModel("cpu"))
    monkeypatch.setattr(embedding, "_PROCESSOR", fake_processor)
    monkeypatch.setattr(embedding, "_DEVICE", "cpu")
    monkeypatch.setattr(cuda_lock, "cuda_forward_guard", lambda _d: contextlib.nullcontext())

    vec = embedding.embed_text(" ".join(f"word{i}" for i in range(100)), device="cpu")
    assert seen[0]["padding"] == "max_length" and seen[0]["max_length"] == 64 and seen[0]["truncation"] is True
    assert vec.dtype == np.float32 and vec.shape == (4,) and np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_concurrent_embed_and_standby_no_abba_deadlock(tmp_path: Path, monkeypatch):
    _install_fake_torch(monkeypatch)
    img_path = tmp_path / "ref.png"
    Image.new("RGB", (16, 16), (40, 100, 150)).save(img_path)

    def fake_processor(**kwargs):
        return _FakeBatch({"input_ids": _FakeTensor(np.zeros((1, 64)))} if "text" in kwargs else {"batch_size": len(kwargs["images"])})

    # start in cpu standby on discrete cuda so _load() repeatedly invokes activate_model()
    monkeypatch.setattr(embedding, "_MODEL", _FakeModel("cpu", move_delay=0.001))
    monkeypatch.setattr(embedding, "_PROCESSOR", fake_processor)
    monkeypatch.setattr(embedding, "_DEVICE", "cuda")
    monkeypatch.setattr(embedding, "_QUERY_IMAGE_CACHE", OrderedDict())
    monkeypatch.setattr(hardware, "supports_discrete_standby", lambda dev: dev == "cuda")
    monkeypatch.setattr(hardware, "empty_device_cache", lambda _dev: None)
    monkeypatch.setattr(hardware, "detect_hardware_profile", lambda _d=None: types.SimpleNamespace(torch_device="cuda", backend="cuda"))
    monkeypatch.setattr(cuda_lock, "cuda_forward_guard", lambda _d: contextlib.nullcontext())

    depth, infer_raw, load_raw, violations = threading.local(), threading.RLock(), threading.RLock(), []

    class _TrackedInfer:
        def __enter__(self):
            infer_raw.acquire()
            depth.n = getattr(depth, "n", 0) + 1
            return self
        def __exit__(self, *_exc):
            depth.n -= 1
            infer_raw.release()

    class _TrackedLoad:
        def __enter__(self):
            if getattr(depth, "n", 0) <= 0:
                violations.append("acquired _LOAD_LOCK without _INFER_LOCK")
            load_raw.acquire()
            return self
        def __exit__(self, *_exc):
            load_raw.release()

    monkeypatch.setattr(embedding, "_INFER_LOCK", _TrackedInfer())
    monkeypatch.setattr(embedding, "_LOAD_LOCK", _TrackedLoad())

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    errors, barrier = [], threading.Barrier(4)

    def _worker(step):
        try:
            barrier.wait(timeout=3.0)
            for _ in range(25):
                step()
        except BaseException as exc:
            errors.append(exc)

    steps = (
        lambda: embedding.embed_image(str(img_path), device="cuda"),
        lambda: embedding.embed_frames([frame], device="cuda", batch_size=1),
        lambda: embedding.embed_text("neon city rain", device="cuda"),
        lambda: (embedding.standby_model(), time.sleep(0.0005)),
    )
    threads = [threading.Thread(target=_worker, args=(s,), daemon=True) for s in steps]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "AB-BA deadlock detected across concurrent embed/standby calls"

    assert errors == [] and violations == []
