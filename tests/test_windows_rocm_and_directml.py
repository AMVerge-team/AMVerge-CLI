"""Unit tests for Windows ROCm hardware profile, decode/Nelux/TF32 guards, GPU reporting, and ArtCNN DirectML."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from typer.testing import CliRunner


def _make_win_rocm_torch(
    *,
    version: str = "2.15.0+rocm10.2.0",
    hip: str | None = "7.17.26434",
    devices: list[tuple[str, float]] | None = None,
    available: bool = True,
):
    """Build a minimal mock PyTorch module matching Windows ROCm 10.2.0 wheels."""
    devs = devices if devices is not None else [("AMD Radeon RX 9060 XT", 15.9)]
    ns = SimpleNamespace()
    ns.__version__ = version
    ns.float16 = "float16"
    ns.bfloat16 = "bfloat16"
    ns.float32 = "float32"
    ns.device = lambda spec: SimpleNamespace(type=str(spec).split(":", 1)[0], spec=str(spec))
    ns.version = SimpleNamespace(cuda=None, hip=hip)
    ns.cuda = SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: len(devs) if available else 0,
        get_device_name=lambda i=0: devs[i][0],
        get_device_capability=mock.MagicMock(side_effect=AssertionError("ROCm must not query CUDA compute_capability")),
        get_device_properties=lambda i=0: SimpleNamespace(total_memory=int(devs[i][1] * 1024**3)),
        set_device=mock.MagicMock(),
        empty_cache=mock.MagicMock(),
    )
    ns.xpu = SimpleNamespace(is_available=lambda: False)
    ns.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: False),
        mkldnn=SimpleNamespace(is_available=lambda: True),
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
        cudnn=SimpleNamespace(benchmark=False),
    )
    ns.mps = SimpleNamespace(empty_cache=mock.MagicMock())
    ns.cpu = SimpleNamespace(_is_amx_tile_supported=lambda: False)
    ns.set_num_threads = mock.MagicMock()
    return ns


def _make_nvidia_torch(*, name: str = "NVIDIA GeForce RTX 4070", cap=(8, 9), vram_gb: float = 12.0):
    ns = SimpleNamespace()
    ns.__version__ = "2.11.0+cu128"
    ns.float16 = "float16"
    ns.bfloat16 = "bfloat16"
    ns.float32 = "float32"
    ns.device = lambda spec: SimpleNamespace(type=str(spec).split(":", 1)[0], spec=str(spec))
    ns.version = SimpleNamespace(cuda="12.8", hip=None)
    ns.cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda _i=0: name,
        get_device_capability=lambda _i=0: cap,
        get_device_properties=lambda _i=0: SimpleNamespace(total_memory=int(vram_gb * 1024**3)),
        set_device=mock.MagicMock(),
        empty_cache=mock.MagicMock(),
    )
    ns.xpu = SimpleNamespace(is_available=lambda: False)
    ns.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: False),
        mkldnn=SimpleNamespace(is_available=lambda: True),
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
        cudnn=SimpleNamespace(benchmark=False),
    )
    ns.mps = SimpleNamespace(empty_cache=mock.MagicMock())
    ns.cpu = SimpleNamespace(_is_amx_tile_supported=lambda: False)
    ns.set_num_threads = mock.MagicMock()
    return ns


def test_windows_rocm_hardware_profile_and_multi_gpu_ranking(monkeypatch):
    from amverge.core.infra import hardware

    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)
    t_win_rocm = _make_win_rocm_torch(
        devices=[
            ("AMD Radeon 890M Graphics", 2.0),
            ("AMD Radeon RX 9060 XT", 15.9),
        ]
    )

    with mock.patch.dict("sys.modules", {"torch": t_win_rocm}), mock.patch.object(sys, "platform", "win32"):
        assert hardware.is_rocm_torch(t_win_rocm) is True

        devs = hardware.list_compute_devices()
        assert [d.id for d in devs] == ["rocm:1", "rocm:0", "cpu"]
        assert devs[0].backend == "rocm"
        assert devs[0].is_integrated is False
        assert devs[1].is_integrated is True

        prof = hardware.detect_hardware_profile()
        assert prof.backend == "rocm"
        assert prof.is_rocm is True
        assert prof.is_nvidia is False
        assert prof.torch_device == "cuda:1"
        assert prof.device_index == 1
        assert prof.device_name == "AMD Radeon RX 9060 XT"
        assert prof.compute_capability is None
        assert prof.embed_dtype_name == "float16"
        assert prof.transnet_amp_dtype_name == "float16"
        assert prof.supports_discrete_standby is True
        t_win_rocm.cuda.get_device_capability.assert_not_called()

        # Explicit rocm:0 override picks the indexed ROCm device
        prof0 = hardware.detect_hardware_profile("rocm:0")
        assert prof0.backend == "rocm"
        assert prof0.torch_device == "cuda"
        assert prof0.device_index == 0

        # Legacy "cuda" hint on a ROCm box still resolves to the ROCm profile (not NVIDIA)
        prof_legacy = hardware.detect_hardware_profile("cuda")
        assert prof_legacy.backend == "rocm"
        assert prof_legacy.is_rocm is True
        assert prof_legacy.is_nvidia is False


def test_rocm_torch_detected_from_version_tag_even_if_hip_attr_missing():
    from amverge.core.infra import hardware

    t_tag_only = _make_win_rocm_torch(version="2.15.0+rocm10.2.0", hip=None)
    with mock.patch.dict("sys.modules", {"torch": t_tag_only}):
        assert hardware.is_rocm_torch(t_tag_only) is True
        prof = hardware.detect_hardware_profile()
        assert prof.backend == "rocm"
        assert prof.is_rocm is True
        assert prof.is_nvidia is False


def test_explicit_rocm_preference_does_not_select_nvidia_cuda():
    from amverge.core.infra import hardware

    t_nv = _make_nvidia_torch()
    with mock.patch.dict("sys.modules", {"torch": t_nv}):
        prof = hardware.detect_hardware_profile("rocm")
        assert prof.backend == "cpu"
        assert prof.is_nvidia is False


def test_windows_rocm_decode_candidates_use_d3d11va_not_cuvid_or_vaapi():
    from amverge.core.infra.hw_decode import DecodeCapabilities, build_ffmpeg_decode_candidates

    t_win_rocm = _make_win_rocm_torch()
    # Even if a hybrid machine reports cuvid or vaapi flags, Windows ROCm must use d3d11va (8-bit) / cpu (10-bit)
    caps_win_amd = DecodeCapabilities(
        has_nvidia_cuvid=True,
        has_qsv=False,
        has_d3d11va=True,
        has_vaapi=False,
        has_videotoolbox=False,
    )

    with mock.patch.dict("sys.modules", {"torch": t_win_rocm}):
        for hint in ("rocm", "rocm:0", "cuda", "cuda:0"):
            cands_8bit = build_ffmpeg_decode_candidates(
                "ep.mkv",
                codec="hevc",
                target_w=336,
                target_h=189,
                high_bit_depth=False,
                device_hint=hint,
                ffmpeg_exe="ffmpeg",
                caps=caps_win_amd,
                plat="win32",
            )
            labels_8 = [lbl for lbl, _ in cands_8bit]
            assert labels_8 == ["d3d11va", "cpu"], f"hint={hint} produced {labels_8}"
            assert all("cuvid" not in lbl and "vaapi" not in lbl for lbl in labels_8)

            cands_10bit = build_ffmpeg_decode_candidates(
                "ep.mkv",
                codec="hevc",
                target_w=336,
                target_h=189,
                high_bit_depth=True,
                device_hint=hint,
                ffmpeg_exe="ffmpeg",
                caps=caps_win_amd,
                plat="win32",
            )
            assert [lbl for lbl, _ in cands_10bit] == ["cpu"]

        # Linux ROCm with indexed rocm:0 uses vaapi, never cuvid or d3d11va
        caps_lin_amd = DecodeCapabilities(True, False, False, True, False)
        cands_lin = build_ffmpeg_decode_candidates(
            "ep.mkv",
            codec="hevc",
            target_w=336,
            target_h=189,
            high_bit_depth=True,
            device_hint="rocm:0",
            ffmpeg_exe="ffmpeg",
            caps=caps_lin_amd,
            plat="linux",
        )
        assert [lbl for lbl, _ in cands_lin] == ["vaapi", "cpu"]


def test_scenescout_hw_device_skips_cuda_on_windows_and_linux_rocm(monkeypatch):
    from amverge.core.scenescout import decode as scout_decode

    fake_hwaccel = SimpleNamespace(hwdevices_available=lambda: ["cuda", "d3d11va", "vaapi"])
    fake_av_codec = SimpleNamespace(hwaccel=fake_hwaccel)
    fake_av = SimpleNamespace(codec=fake_av_codec)
    t_rocm = _make_win_rocm_torch()
    t_nv = _make_nvidia_torch()

    monkeypatch.delenv("AMVERGE_SCOUT_HWACCEL", raising=False)
    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)

    with mock.patch.dict(
        "sys.modules",
        {"av": fake_av, "av.codec": fake_av_codec, "av.codec.hwaccel": fake_hwaccel, "torch": t_rocm},
    ):
        scout_decode._hw_device.cache_clear()
        with mock.patch.object(sys, "platform", "win32"):
            assert scout_decode._hw_device() == "d3d11va"

        # AMVERGE_AI_DEVICE=cpu on a ROCm machine must still skip NVDEC cuda
        monkeypatch.setenv("AMVERGE_AI_DEVICE", "cpu")
        scout_decode._hw_device.cache_clear()
        with mock.patch.object(sys, "platform", "win32"):
            assert scout_decode._hw_device() == "d3d11va"
            fake_stream = SimpleNamespace(
                codec_context=SimpleNamespace(name="hevc", pix_fmt="yuv420p", bits_per_raw_sample=8, width=1920, height=1080),
                width=1920,
                height=1080,
                metadata={},
            )
            assert scout_decode.ResizedCuvidDecoder.try_create(fake_stream, 336, 189) is None

        scout_decode._hw_device.cache_clear()
        with mock.patch.object(sys, "platform", "linux"):
            assert scout_decode._hw_device() == "vaapi"

        monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)

    # Intel XPU with AMVERGE_AI_DEVICE=cpu must also skip NVDEC cuda and pick d3d11va
    t_xpu = SimpleNamespace(
        __version__="2.11.0+xpu",
        version=SimpleNamespace(cuda=None, hip=None),
        cuda=SimpleNamespace(is_available=lambda: False),
        xpu=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda _i=0: "Intel Arc A770",
            get_device_properties=lambda _i=0: SimpleNamespace(total_memory=16 * 1024**3),
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        cpu=SimpleNamespace(_is_amx_tile_supported=lambda: False),
    )
    monkeypatch.setenv("AMVERGE_AI_DEVICE", "cpu")
    with mock.patch.dict(
        "sys.modules",
        {"av": fake_av, "av.codec": fake_av_codec, "av.codec.hwaccel": fake_hwaccel, "torch": t_xpu},
    ):
        scout_decode._hw_device.cache_clear()
        with mock.patch.object(sys, "platform", "win32"):
            assert scout_decode._hw_device() == "d3d11va"
    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)

    with mock.patch.dict(
        "sys.modules",
        {"av": fake_av, "av.codec": fake_av_codec, "av.codec.hwaccel": fake_hwaccel, "torch": t_nv},
    ):
        scout_decode._hw_device.cache_clear()
        with mock.patch.object(sys, "platform", "win32"):
            assert scout_decode._hw_device() == "cuda"

    scout_decode._hw_device.cache_clear()


def test_windows_rocm_skips_nvidia_only_nelux_and_cudnn_benchmark():
    from amverge.core.detection import ai_scene_detection, nelux_runtime

    t_win_rocm = _make_win_rocm_torch()
    fake_nelux = SimpleNamespace(VideoReader=object)

    with mock.patch.dict("sys.modules", {"torch": t_win_rocm, "nelux": fake_nelux}):
        assert nelux_runtime.nelux_available() is False
        with pytest.raises(ImportError, match="NVIDIA CUDA"):
            nelux_runtime._get_nelux_video_reader()

        # TransNetV2 _WindowedScorer must NOT flip cudnn.benchmark or allow_tf32 on ROCm
        scorer = ai_scene_detection._WindowedScorer(model=object(), device="cuda", window_batch=4)
        assert scorer._device == "cuda"
        assert t_win_rocm.backends.cudnn.benchmark is False
        assert t_win_rocm.backends.cuda.matmul.allow_tf32 is False


def test_amverge_gpu_command_reports_windows_rocm_and_onnx_providers(monkeypatch):
    from amverge.cli import app

    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)
    t_win_rocm = _make_win_rocm_torch(devices=[("AMD Radeon RX 9060 XT", 15.9)])
    fake_ort = SimpleNamespace(
        __version__="1.24.4",
        get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )

    runner = CliRunner()
    with mock.patch.dict("sys.modules", {"torch": t_win_rocm, "onnxruntime": fake_ort}):
        res_json = runner.invoke(app, ["gpu", "--json"])
        assert res_json.exit_code == 0, res_json.stdout
        payload = json.loads(res_json.stdout.strip().splitlines()[-1])
        assert payload["recommended"] == "rocm:0"
        assert payload["devices"][0]["backend"] == "rocm"
        assert payload["devices"][0]["name"] == "AMD Radeon RX 9060 XT"

        res_table = runner.invoke(app, ["gpu"])
        assert res_table.exit_code == 0, res_table.stdout
        assert "ROCm (AMD)" in res_table.stdout
        assert "ROCm available" in res_table.stdout
        assert "7.17.26434" in res_table.stdout
        assert "AMD Radeon RX 9060 XT" in res_table.stdout
        assert "DmlExecutionProvider" in res_table.stdout
        assert "CUDA version" not in res_table.stdout


def test_artcnn_provider_ordering_and_directml_session_fallback(monkeypatch):
    from amverge.core.upscaling.artcnn import _create_artcnn_session, select_artcnn_providers

    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)

    # Full priority ordering: CUDA -> DirectML -> CPU
    assert select_artcnn_providers(
        ["CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"]
    ) == ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]

    # Windows AMD / Intel with onnxruntime-directml: DirectML -> CPU
    assert select_artcnn_providers(["DmlExecutionProvider", "CPUExecutionProvider"]) == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]

    # Linux ROCm ONNX Runtime: ROCm -> CPU
    assert select_artcnn_providers(["ROCMExecutionProvider", "CPUExecutionProvider"]) == [
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]

    # Standard onnxruntime without DirectML or CUDA: safe CPU fallback
    assert select_artcnn_providers(["AzureExecutionProvider", "CPUExecutionProvider"]) == [
        "CPUExecutionProvider",
    ]
    assert select_artcnn_providers([]) == ["CPUExecutionProvider"]

    # Explicit CPU override suppresses GPU providers
    monkeypatch.setenv("AMVERGE_AI_DEVICE", "cpu")
    assert select_artcnn_providers(["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]) == [
        "CPUExecutionProvider",
    ]
    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)

    # SessionOptions sets DirectML-safe ORT_SEQUENTIAL and falls back to CPU if DirectML init fails
    calls: list[tuple[list[str], object, bool, bool]] = []

    class _FakeSessionOptions:
        def __init__(self):
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True
            self.execution_mode = "PARALLEL"

    class _FakeOrt:
        ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="SEQUENTIAL")
        SessionOptions = _FakeSessionOptions

        @staticmethod
        def InferenceSession(path, sess_options=None, providers=None):
            calls.append(
                (
                    list(providers or []),
                    sess_options.execution_mode,
                    sess_options.enable_mem_pattern,
                    sess_options.enable_cpu_mem_arena,
                )
            )
            if "DmlExecutionProvider" in (providers or []):
                raise RuntimeError("DML adapter init failed")
            return SimpleNamespace(path=path, providers=list(providers or []))

    sess = _create_artcnn_session(_FakeOrt, "artcnn.onnx", ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert sess.providers == ["CPUExecutionProvider"]
    assert calls[0] == (["DmlExecutionProvider", "CPUExecutionProvider"], "SEQUENTIAL", False, False)
    assert calls[1] == (["CPUExecutionProvider"], "PARALLEL", False, False)


def test_artcnn_select_providers_reads_onnxruntime_module_safely(monkeypatch):
    from amverge.core.upscaling.artcnn import select_artcnn_providers

    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)
    fake_ort = SimpleNamespace(get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    with mock.patch.dict("sys.modules", {"onnxruntime": fake_ort}):
        assert select_artcnn_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]


def test_diagnostics_and_upscale_interpolation_device_on_windows_rocm(monkeypatch):
    from amverge.core.infra import diagnostics
    from amverge.core.interpolation import engine as interp_engine
    from amverge.core.upscaling import engine as upscale_engine

    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)
    t_win_rocm = _make_win_rocm_torch(
        devices=[("AMD Radeon 780M Graphics", 2.0), ("AMD Radeon RX 9060 XT", 15.9)]
    )

    with mock.patch.dict("sys.modules", {"torch": t_win_rocm}), mock.patch.object(sys, "platform", "win32"):
        info = diagnostics.get_gpu_info()
        assert info["backend"] == "rocm"
        assert info["rocm_available"] is True
        assert info["cuda_version"] == "7.17.26434"
        assert info["gpu_name"] == "AMD Radeon RX 9060 XT"

        with mock.patch.object(upscale_engine, "torch", t_win_rocm, create=True):
            dev = upscale_engine._get_device()
            assert dev.spec == "cuda:1"
            t_win_rocm.cuda.set_device.assert_called_with(1)

        with mock.patch.object(interp_engine, "torch", t_win_rocm, create=True):
            dev = interp_engine._get_device()
            assert dev.spec == "cuda:1"


def test_depth_anything_v2_image2tensor_uses_model_device():
    import importlib
    import types
    import numpy as np

    moved_to: list[object] = []

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = arr

        def unsqueeze(self, _dim):
            return self

        def to(self, device):
            moved_to.append(device)
            return self

    class _FakeModule:
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True)
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    fake_torch.device = lambda spec: SimpleNamespace(spec=str(spec))
    fake_torch.no_grad = lambda: (lambda fn: fn)
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = _FakeModule
    fake_nn.ReLU = lambda *_a, **_kw: None
    fake_nn.Sequential = lambda *_a, **_kw: None
    fake_nn.Conv2d = lambda *_a, **_kw: None
    fake_nn.BatchNorm2d = lambda *_a, **_kw: None
    fake_nn.ConvTranspose2d = lambda *_a, **_kw: None
    fake_nn.Identity = lambda *_a, **_kw: None
    fake_nn.Linear = lambda *_a, **_kw: None
    fake_nn.LayerNorm = lambda *_a, **_kw: None
    fake_nn.Dropout = lambda *_a, **_kw: None
    fake_nn.GELU = lambda *_a, **_kw: None
    fake_nn.Parameter = lambda *_a, **_kw: None
    fake_nn_f = types.ModuleType("torch.nn.functional")
    fake_nn_init = types.ModuleType("torch.nn.init")
    fake_nn.functional = fake_nn_f
    fake_nn.init = fake_nn_init
    fake_torch.nn = fake_nn

    fake_tv = types.ModuleType("torchvision")
    fake_tv_transforms = types.ModuleType("torchvision.transforms")
    fake_tv_transforms.Compose = lambda fns: (lambda sample: sample)
    fake_tv.transforms = fake_tv_transforms

    fake_dinov2 = types.ModuleType("amverge.vendor.depth_anything_v2.dinov2")
    fake_dinov2.DINOv2 = object
    fake_blocks = types.ModuleType("amverge.vendor.depth_anything_v2.util.blocks")
    fake_blocks.FeatureFusionBlock = object
    fake_blocks._make_scratch = lambda *_a, **_kw: None
    fake_transform = types.ModuleType("amverge.vendor.depth_anything_v2.util.transform")
    fake_transform.Resize = lambda **_kw: (lambda s: s)
    fake_transform.NormalizeImage = lambda **_kw: (lambda s: s)
    fake_transform.PrepareForNet = lambda **_kw: (lambda s: s)

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.INTER_CUBIC = 2
    fake_cv2.COLOR_BGR2RGB = 4
    fake_cv2.cvtColor = lambda img, _code: img

    patched_mods = {
        "cv2": fake_cv2,
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.functional": fake_nn_f,
        "torch.nn.init": fake_nn_init,
        "torchvision": fake_tv,
        "torchvision.transforms": fake_tv_transforms,
        "amverge.vendor.depth_anything_v2.dinov2": fake_dinov2,
        "amverge.vendor.depth_anything_v2.util.blocks": fake_blocks,
        "amverge.vendor.depth_anything_v2.util.transform": fake_transform,
    }
    sys.modules.pop("amverge.vendor.depth_anything_v2.dpt", None)
    try:
        with mock.patch.dict("sys.modules", patched_mods):
            dpt = importlib.import_module("amverge.vendor.depth_anything_v2.dpt")
            raw = np.zeros((16, 16, 3), dtype=np.uint8)
            for expected_dev in ("cpu", "cuda:1", "xpu:0"):
                moved_to.clear()
                model = object.__new__(dpt.DepthAnythingV2)
                model.parameters = lambda d=expected_dev: iter([SimpleNamespace(device=d)])
                _, shape = model.image2tensor(raw, input_size=14)
                assert shape == (16, 16)
                assert moved_to == [expected_dev]

            # Empty parameter list falls back safely without StopIteration
            moved_to.clear()
            empty_model = object.__new__(dpt.DepthAnythingV2)
            empty_model.parameters = lambda: iter(())
            empty_model.image2tensor(raw, input_size=14)
            assert len(moved_to) == 1 and moved_to[0].spec == "cuda"
    finally:
        sys.modules.pop("amverge.vendor.depth_anything_v2.dpt", None)


def test_interpolation_engine_skips_torch_autocast_on_mps_and_cpu(tmp_path):
    import contextlib
    import numpy as np
    from amverge.core.interpolation import engine as interp_engine

    autocast_calls: list[str] = []

    def _strict_autocast(device_type, enabled=True):
        autocast_calls.append(device_type)
        if device_type != "cuda":
            raise RuntimeError(f"User specified an unsupported autocast device_type '{device_type}'")
        return contextlib.nullcontext()

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = arr
            self.shape = arr.shape

        def float(self):
            return self

        def __truediv__(self, val):
            return _FakeTensor(self.arr.astype(np.float32) / val)

        def __mul__(self, val):
            return _FakeTensor(self.arr * val)

        def permute(self, *dims):
            return _FakeTensor(np.transpose(self.arr, dims))

        def unsqueeze(self, dim):
            return _FakeTensor(np.expand_dims(self.arr, dim))

        def squeeze(self, dim):
            return _FakeTensor(np.squeeze(self.arr, dim))

        def to(self, *args, **kwargs):
            return self

        def detach(self):
            return self

        def clamp(self, lo, hi):
            return _FakeTensor(np.clip(self.arr, lo, hi))

        def cpu(self):
            return self

        def numpy(self):
            return self.arr.astype(np.uint8)

        def __getitem__(self, item):
            return _FakeTensor(self.arr[item])

    fake_torch = SimpleNamespace(
        autocast=_strict_autocast,
        channels_last="channels_last",
        uint8="uint8",
        from_numpy=lambda arr: _FakeTensor(arr),
        nn=SimpleNamespace(
            functional=SimpleNamespace(
                pad=lambda t, _pad, mode="constant", value=0.0: t,
            )
        ),
    )

    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    class _FakeCap:
        def __init__(self):
            self._frames = [frame.copy(), frame.copy()]

        def isOpened(self):
            return True

        def get(self, prop):
            return {3: 32, 4: 32, 5: 24.0, 7: 2}.get(prop, 2)

        def read(self):
            if self._frames:
                return True, self._frames.pop(0)
            return False, None

        def release(self):
            pass

    class _FakePipe:
        def __init__(self):
            self.stdin = SimpleNamespace(write=lambda _b: None, close=lambda: None)
            self.stderr = iter(())

        def poll(self):
            return None

        def wait(self):
            return 0

    class _FakeRifeModel:
        def __init__(self):
            self.flownet = SimpleNamespace(f0=None, f1=None)

        def encode_pair(self, _a, _b):
            self.flownet.f0 = "f0"
            self.flownet.f1 = "f1"

        def __call__(self, p0, _p1, _alpha):
            return p0

    class _FakePervfiModel:
        def inference_rand_noise(self, p0, _p1, heat=0.3, time=0.5):
            return p0

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _p: _FakeCap(),
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_FRAME_COUNT=7,
        COLOR_BGR2RGB=4,
        COLOR_RGB2BGR=5,
        cvtColor=lambda img, _c: img,
    )

    with mock.patch.object(interp_engine, "torch", fake_torch, create=True), \
         mock.patch.object(interp_engine, "cv2", fake_cv2, create=True), \
         mock.patch.object(interp_engine, "is_weight_downloaded", return_value=True), \
         mock.patch.object(interp_engine, "_build_pipe", return_value=["ffmpeg"]), \
         mock.patch.object(interp_engine, "_mux_audio", return_value=False), \
         mock.patch.object(interp_engine, "empty_device_cache"), \
         mock.patch.object(interp_engine.subprocess, "Popen", side_effect=lambda *a, **kw: _FakePipe()):
        # 1. RIFE + PerVFI on MPS and CPU must NEVER invoke torch.autocast
        for dev_type in ("mps", "cpu"):
            autocast_calls.clear()
            dev = SimpleNamespace(type=dev_type)
            with mock.patch.object(interp_engine, "_get_device", return_value=dev), \
                 mock.patch.object(interp_engine, "load_weights_if_available", return_value=_FakeRifeModel()):
                interp_engine.interpolate_video(str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4"), factor=2)
            assert autocast_calls == []

            interp_engine._interpolate_pair_pervfi(
                _FakePipe(), _FakePervfiModel(), dev, _FakeTensor(np.zeros((1, 3, 32, 32), dtype=np.float32)), frame, 2, 32, 32
            )
            assert autocast_calls == []

        # 2. CUDA still enters torch.autocast(device_type="cuda")
        autocast_calls.clear()
        cuda_dev = SimpleNamespace(type="cuda")
        with mock.patch.object(interp_engine, "_get_device", return_value=cuda_dev), \
             mock.patch.object(interp_engine, "load_weights_if_available", return_value=_FakeRifeModel()):
            interp_engine.interpolate_video(str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4"), factor=2)
        assert autocast_calls == ["cuda"]

        autocast_calls.clear()
        interp_engine._interpolate_pair_pervfi(
            _FakePipe(), _FakePervfiModel(), cuda_dev, _FakeTensor(np.zeros((1, 3, 32, 32), dtype=np.float32)), frame, 2, 32, 32
        )
        assert autocast_calls == ["cuda"]


def test_amverge_gpu_command_apple_silicon_cpu_override_does_not_print_arm_gpu(monkeypatch):
    from amverge.cli import app
    from amverge.core.infra import hardware

    monkeypatch.setenv("AMVERGE_AI_DEVICE", "cpu")
    t_mps = SimpleNamespace(
        __version__="2.5.1",
        float16="float16",
        bfloat16="bfloat16",
        float32="float32",
        version=SimpleNamespace(cuda=None, hip=None),
        cuda=SimpleNamespace(is_available=lambda: False),
        xpu=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: True),
            mkldnn=SimpleNamespace(is_available=lambda: True),
        ),
        cpu=SimpleNamespace(_is_amx_tile_supported=lambda: False),
    )

    runner = CliRunner()
    with mock.patch.dict("sys.modules", {"torch": t_mps}), \
         mock.patch.object(hardware.platform, "processor", return_value="arm"), \
         mock.patch.object(hardware, "_system_ram_gb", return_value=24.0):
        res = runner.invoke(app, ["gpu"])
    assert res.exit_code == 0, res.stdout
    assert "CPU" in res.stdout
    assert "MPS available" in res.stdout
    assert "Apple Silicon (MPS)" in res.stdout
    assert "24.0 GB Unified" in res.stdout
    assert "arm  (24.0 GB Unified)" not in res.stdout


