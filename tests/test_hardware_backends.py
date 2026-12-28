from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest


def _fake_torch(
    *,
    cuda: bool = False,
    hip: str | None = None,
    cap: tuple[int, int] = (8, 6),
    cuda_mem_gb: float = 12.0,
    xpu: bool = False,
    xpu_mem_gb: float = 8.0,
    mps: bool = False,
    amx: bool = False,
):
    ns = SimpleNamespace()
    ns.float16 = "float16"
    ns.bfloat16 = "bfloat16"
    ns.float32 = "float32"
    ns.version = SimpleNamespace(cuda="12.8" if (cuda and not hip) else None, hip=hip)
    ns.cuda = SimpleNamespace(
        is_available=lambda: cuda,
        get_device_name=lambda _idx=0: "AMD Radeon RX" if hip else "NVIDIA RTX",
        get_device_capability=lambda _idx=0: cap,
        get_device_properties=lambda _idx=0: SimpleNamespace(total_memory=int(cuda_mem_gb * 1024**3)),
        empty_cache=mock.MagicMock(),
    )
    ns.xpu = SimpleNamespace(
        is_available=lambda: xpu,
        device_count=lambda: 1 if xpu else 0,
        get_device_name=lambda _idx=0: "Intel Arc A770",
        get_device_properties=lambda _idx=0: SimpleNamespace(total_memory=int(xpu_mem_gb * 1024**3)),
        empty_cache=mock.MagicMock(),
    )
    ns.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: mps),
        mkldnn=SimpleNamespace(is_available=lambda: True),
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
        cudnn=SimpleNamespace(benchmark=False),
    )
    ns.mps = SimpleNamespace(empty_cache=mock.MagicMock())
    ns.cpu = SimpleNamespace(_is_amx_tile_supported=lambda: amx)
    ns.set_num_threads = mock.MagicMock()
    return ns


def test_hardware_profile_detection_and_overrides():
    from amverge.core.infra import hardware

    hardware.cpu_supports_fast_bf16.cache_clear()

    # NVIDIA Turing+
    t_nvidia = _fake_torch(cuda=True, cap=(8, 6), cuda_mem_gb=12.0)
    with mock.patch.dict("sys.modules", {"torch": t_nvidia}):
        p = hardware.detect_hardware_profile()
        assert p.backend == "cuda"
        assert p.torch_device == "cuda"
        assert p.is_nvidia is True and p.is_rocm is False
        assert p.embed_dtype_name == "float16"
        assert p.transnet_amp_dtype_name == "float16"
        assert p.default_embed_batch_size == 16
        assert p.default_window_batch == 16
        assert p.supports_discrete_standby is True

        # Forced CPU override on GPU machine must stay CPU
        p_cpu = hardware.detect_hardware_profile("cpu")
        assert p_cpu.backend == "cpu"
        assert p_cpu.torch_device == "cpu"
        assert p_cpu.default_embed_batch_size == 4
        assert p_cpu.default_window_batch == 4
        assert p_cpu.embed_dtype_name == "float32"

    # NVIDIA Pascal -> FP32
    t_pascal = _fake_torch(cuda=True, cap=(6, 1), cuda_mem_gb=6.0)
    with mock.patch.dict("sys.modules", {"torch": t_pascal}):
        p = hardware.detect_hardware_profile()
        assert p.backend == "cuda"
        assert p.embed_dtype_name == "float32"
        assert p.transnet_amp_dtype_name is None
        assert p.default_embed_batch_size == 8
        assert p.default_window_batch == 8

    # AMD ROCm -> torch_device cuda, is_rocm=True, is_nvidia=False
    t_rocm = _fake_torch(cuda=True, hip="6.2.0", cuda_mem_gb=16.0)
    with mock.patch.dict("sys.modules", {"torch": t_rocm}):
        p = hardware.detect_hardware_profile()
        assert p.backend == "rocm"
        assert p.torch_device == "cuda"
        assert p.is_rocm is True and p.is_nvidia is False
        assert p.embed_dtype_name == "float16"
        assert p.transnet_amp_dtype_name == "float16"

    # Intel XPU auto-detected -> BF16, VRAM-scaled batch
    t_xpu = _fake_torch(xpu=True, xpu_mem_gb=16.0)
    with mock.patch.dict("sys.modules", {"torch": t_xpu}):
        p = hardware.detect_hardware_profile()
        assert p.backend == "xpu"
        assert p.torch_device == "xpu"
        assert p.embed_dtype_name == "bfloat16"
        assert p.transnet_amp_dtype_name == "bfloat16"
        assert p.default_embed_batch_size == 16
        assert p.default_window_batch == 16
        assert p.supports_discrete_standby is True

    # Apple Silicon MPS -> FP16 for both SigLIP2 and TransNetV2, unified memory
    t_mps = _fake_torch(mps=True)
    with mock.patch.dict("sys.modules", {"torch": t_mps}), \
         mock.patch.object(hardware, "_system_ram_gb", return_value=24.0):
        p = hardware.detect_hardware_profile()
        assert p.backend == "mps"
        assert p.torch_device == "mps"
        assert p.embed_dtype_name == "float16"
        assert p.transnet_amp_dtype_name == "float16"
        assert p.default_embed_batch_size == 16
        assert p.default_window_batch == 8
        assert p.supports_discrete_standby is False

    # Native BF16 CPU (AMX)
    hardware.cpu_supports_fast_bf16.cache_clear()
    t_amx = _fake_torch(amx=True)
    with mock.patch.dict("sys.modules", {"torch": t_amx}):
        p = hardware.detect_hardware_profile("cpu")
        assert p.embed_dtype_name == "bfloat16"
        assert p.transnet_amp_dtype_name == "bfloat16"
    hardware.cpu_supports_fast_bf16.cache_clear()


def test_tune_cpu_threads_and_empty_device_cache():
    from amverge.core.infra import hardware

    t_mock = _fake_torch(cuda=True, xpu=True, mps=True)
    with mock.patch.dict("sys.modules", {"torch": t_mock}), \
         mock.patch.object(hardware, "physical_cpu_count", return_value=8):
        used = hardware.tune_cpu_threads(reserve_for_io=1)
        assert used == 7
        t_mock.set_num_threads.assert_called_with(7)

    with mock.patch.dict("sys.modules", {"torch": t_mock}):
        hardware.empty_device_cache("cuda")
        t_mock.cuda.empty_cache.assert_called_once()
        hardware.empty_device_cache("xpu")
        t_mock.xpu.empty_cache.assert_called_once()
        hardware.empty_device_cache("mps")
        t_mock.mps.empty_cache.assert_called_once()


def test_multi_gpu_auto_ranking_and_env_override(monkeypatch):
    from amverge.core.infra import hardware

    t_multi = SimpleNamespace(
        float16="float16",
        bfloat16="bfloat16",
        float32="float32",
        version=SimpleNamespace(cuda="12.8", hip=None),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 3,
            get_device_name=lambda i: {
                0: "AMD Radeon(TM) Graphics",
                1: "NVIDIA GeForce RTX 3060",
                2: "NVIDIA GeForce RTX 4090",
            }[i],
            get_device_capability=lambda i: {0: (7, 0), 1: (8, 6), 2: (8, 9)}[i],
            get_device_properties=lambda i: SimpleNamespace(
                total_memory={0: 512 * 1024**2, 1: 12 * 1024**3, 2: 24 * 1024**3}[i]
            ),
            set_device=mock.MagicMock(),
            empty_cache=mock.MagicMock(),
        ),
        xpu=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: False),
            mkldnn=SimpleNamespace(is_available=lambda: True),
        ),
        cpu=SimpleNamespace(_is_amx_tile_supported=lambda: False),
    )

    with mock.patch.dict("sys.modules", {"torch": t_multi}):
        devs = hardware.list_compute_devices()
        assert [d.id for d in devs] == ["cuda:2", "cuda:1", "cuda:0", "cpu"]
        assert devs[2].is_integrated is True

        p_auto = hardware.detect_hardware_profile()
        assert p_auto.torch_device == "cuda:2"
        assert p_auto.device_index == 2

        monkeypatch.setenv("AMVERGE_AI_DEVICE", "cuda:1")
        p_env = hardware.detect_hardware_profile()
        assert p_env.torch_device == "cuda:1"
        assert p_env.device_index == 1

        hardware.set_active_torch_device("cuda:1")
        t_multi.cuda.set_device.assert_called_with(1)

        # Missing index falls back cleanly to highest-ranked adapter
        p_fallback = hardware.detect_hardware_profile("cuda:9")
        assert p_fallback.torch_device == "cuda:2"
        assert p_fallback.device_index == 2

        monkeypatch.setenv("AMVERGE_AI_DEVICE", "cpu")
        p_cpu = hardware.detect_hardware_profile()
        assert p_cpu.backend == "cpu"


def test_ffmpeg_decode_candidate_matrix_by_vendor_and_bitdepth():
    from amverge.core.infra.hw_decode import DecodeCapabilities, build_ffmpeg_decode_candidates

    # 1. Windows NVIDIA: cuvid only + cpu fallback
    caps_nv = DecodeCapabilities(True, False, True, False, False)
    nv_cands = build_ffmpeg_decode_candidates(
        "ep.mkv", codec="hevc", target_w=336, target_h=189, high_bit_depth=True,
        device_hint="cuda", ffmpeg_exe="ffmpeg", caps=caps_nv, plat="win32",
    )
    assert [lbl for lbl, _ in nv_cands] == ["cuvid:hevc", "cpu"]

    # 2. Windows Intel: qsv + d3d11va (8-bit), qsv-only (10-bit)
    caps_intel = DecodeCapabilities(False, True, True, False, False)
    intel_8bit = build_ffmpeg_decode_candidates(
        "ep.mkv", codec="hevc", target_w=336, target_h=189, high_bit_depth=False,
        device_hint="xpu", ffmpeg_exe="ffmpeg", caps=caps_intel, plat="win32",
    )
    assert [lbl for lbl, _ in intel_8bit] == ["qsv:hevc", "d3d11va", "cpu"]
    assert any("scale_qsv=w=336:h=189" in str(tok) for tok in intel_8bit[0][1])

    intel_10bit = build_ffmpeg_decode_candidates(
        "ep.mkv", codec="hevc", target_w=336, target_h=189, high_bit_depth=True,
        device_hint="xpu", ffmpeg_exe="ffmpeg", caps=caps_intel, plat="win32",
    )
    assert [lbl for lbl, _ in intel_10bit] == ["qsv:hevc", "cpu"]

    # 3. Windows AMD (no cuvid, no qsv): d3d11va on 8-bit, CPU on 10-bit
    caps_amd = DecodeCapabilities(False, False, True, False, False)
    amd_8 = build_ffmpeg_decode_candidates(
        "ep.mkv", codec="hevc", target_w=336, target_h=189, high_bit_depth=False,
        device_hint="cpu", ffmpeg_exe="ffmpeg", caps=caps_amd, plat="win32",
    )
    amd_10 = build_ffmpeg_decode_candidates(
        "ep.mkv", codec="hevc", target_w=336, target_h=189, high_bit_depth=True,
        device_hint="cpu", ffmpeg_exe="ffmpeg", caps=caps_amd, plat="win32",
    )
    assert [lbl for lbl, _ in amd_8] == ["d3d11va", "cpu"]
    assert [lbl for lbl, _ in amd_10] == ["cpu"]

    # 4. Linux ROCm (device_hint='cuda', caps.has_nvidia_cuvid=False): vaapi, NEVER cuvid
    caps_linux_amd = DecodeCapabilities(False, False, False, True, False)
    rocm_cands = build_ffmpeg_decode_candidates(
        "ep.mkv", codec="hevc", target_w=336, target_h=189, high_bit_depth=True,
        device_hint="cuda", ffmpeg_exe="ffmpeg", caps=caps_linux_amd, plat="linux",
    )
    assert [lbl for lbl, _ in rocm_cands] == ["vaapi", "cpu"]

    # 5. macOS VideoToolbox: scale_vt -> videotoolbox -> cpu
    caps_mac = DecodeCapabilities(False, False, False, False, True)
    mac_cands = build_ffmpeg_decode_candidates(
        "ep.mkv", codec="hevc", target_w=336, target_h=189, high_bit_depth=True,
        device_hint="mps", ffmpeg_exe="ffmpeg", caps=caps_mac, plat="darwin",
    )
    assert [lbl for lbl, _ in mac_cands] == ["videotoolbox:scale_vt", "videotoolbox", "cpu"]


def test_transnet_windowed_scorer_mps_autocast_fallback():
    from amverge.core.detection.ai_scene_detection import _WindowedScorer

    class _RejectAmpModel:
        def __init__(self):
            self.calls = 0

        def __call__(self, tensor):
            import torch

            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("autocast unsupported op on mock backend")
            scores = tensor.float().mean(dim=(2, 3, 4)).unsqueeze(-1) / 255.0
            return scores, None

    model = _RejectAmpModel()
    scorer = _WindowedScorer(model, "cpu", window_batch=2)
    scorer._amp_dtype = scorer._amp_dtype or __import__("torch").float16
    frames = np.zeros((130, 27, 48, 3), dtype=np.uint8)
    probs = scorer.push_batch_and_drain(frames)
    assert len(probs) == 100
    assert scorer._amp_dtype is None


def test_export_rocm_uses_amf_not_nvenc():
    from amverge.core.export import params, probe
    from amverge.core.export.engine import ExportSettings

    t_rocm = _fake_torch(cuda=True, hip="10.2.0", cuda_mem_gb=16.0)
    encoders = {"h264_nvenc", "hevc_nvenc", "h264_amf", "hevc_amf"}

    with mock.patch.dict("sys.modules", {"torch": t_rocm}), \
         mock.patch.object(probe, "_CUDA_CACHED", None), \
         mock.patch.object(probe, "_ROCM_CACHED", None), \
         mock.patch.object(probe, "_AMD_ADAPTER_CACHED", None), \
         mock.patch("subprocess.run", side_effect=FileNotFoundError):
        assert probe._cuda_available() is False
        assert probe._rocm_available() is True
        vendor = probe.resolve_gpu_vendor(ExportSettings(codec="h264_high", hardware="auto"), encoders)
        assert vendor == "amf"
        args = params.video_encode_args("h264_high", True, gpu_vendor=vendor)
        assert args[:2] == ["-c:v", "h264_amf"]


def test_rocm_never_selects_nvenc_and_probes_vaapi():
    from amverge.core.codec.codec_utils import resolve_gpu
    from amverge.core.export import ExportSettings
    from amverge.core.export import probe as export_probe

    export_probe.clear_gpu_probe_cache()
    t_rocm = _fake_torch(cuda=True, hip="6.2.0", cuda_mem_gb=16.0)
    with mock.patch.dict("sys.modules", {"torch": t_rocm}):
        assert resolve_gpu("auto", "h264_high") is False

    encoders_stdout = (
        " V..... h264_nvenc           NVIDIA NVENC H.264 encoder\n"
        " V..... hevc_nvenc           NVIDIA NVENC hevc encoder\n"
        " V..... h264_vaapi           H.264/AVC (VAAPI)\n"
        " V..... hevc_vaapi           H.265/HEVC (VAAPI)\n"
    )
    probe_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        if "-encoders" in cmd:
            return SimpleNamespace(returncode=0, stdout=encoders_stdout, stderr="")
        probe_cmds.append(list(cmd))
        enc = cmd[cmd.index("-c:v") + 1]
        # simulate multi-gpu linux host: nvenc fails, renderD128 fails vaapi, renderD129 succeeds
        dev = cmd[cmd.index("-vaapi_device") + 1] if "-vaapi_device" in cmd else None
        ok = enc.endswith("_vaapi") and dev == "/dev/dri/renderD129"
        return SimpleNamespace(returncode=0 if ok else 1, stdout="", stderr="" if ok else "failed")

    with mock.patch.object(export_probe.subprocess, "run", side_effect=fake_run), \
         mock.patch.object(export_probe, "find_vaapi_devices", return_value=["/dev/dri/renderD128", "/dev/dri/renderD129"]):
        working = export_probe.detect_gpu_encoders("ffmpeg-rocm")
        assert working == {"h264_vaapi", "hevc_vaapi"}
        # working render node is cached per (ffmpeg, encoder)
        n_before = len(probe_cmds)
        assert export_probe.probe_vaapi_device("ffmpeg-rocm", "h264_vaapi") == "/dev/dri/renderD129"
        assert export_probe.detect_gpu_encoders("ffmpeg-rocm") == working
        assert len(probe_cmds) == n_before

    vaapi_cmds = [c for c in probe_cmds if "-vaapi_device" in c]
    assert len(vaapi_cmds) == 4  # renderD128 (fail) -> renderD129 (pass) for h264_vaapi and hevc_vaapi
    for c in vaapi_cmds:
        assert "format=nv12,hwupload" in c

    settings = ExportSettings(codec="h264_high", hardware="auto")
    assert export_probe.resolve_gpu_backend(settings, working, plat="linux") == "vaapi"
    # when no hw encoder passes null-encode on rocm, cleanly fall back to cpu
    assert export_probe.resolve_gpu_backend(settings, set(), plat="linux") is None
    assert export_probe.resolve_use_gpu(settings, set()) is False
    export_probe.clear_gpu_probe_cache()


def test_lazy_probe_short_circuits_on_first_hit():
    from amverge.core.export import ExportSettings
    from amverge.core.export import probe as export_probe

    export_probe.clear_gpu_probe_cache()
    encoders_stdout = (
        " V..... h264_nvenc           NVENC H.264\n"
        " V..... hevc_nvenc           NVENC HEVC\n"
        " V..... h264_amf             AMF H.264\n"
        " V..... h264_qsv             QSV H.264\n"
    )
    probed: list[str] = []

    def fake_run(cmd, **_kwargs):
        if "-encoders" in cmd:
            return SimpleNamespace(returncode=0, stdout=encoders_stdout, stderr="")
        enc = cmd[cmd.index("-c:v") + 1]
        probed.append(enc)
        return SimpleNamespace(returncode=0 if enc == "h264_nvenc" else 1, stdout="", stderr="")

    with mock.patch.object(export_probe.subprocess, "run", side_effect=fake_run):
        # cpu-only codec skips even -encoders
        assert export_probe.probe_gpu_backend("ff-lazy", ExportSettings(codec="h264_high10", hardware="auto"), plat="win32") is None
        assert probed == []
        # hits h264_nvenc first and stops without probing hevc_nvenc, h264_amf, or h264_qsv
        assert export_probe.probe_gpu_backend("ff-lazy", ExportSettings(codec="h264_high", hardware="auto"), plat="win32") == "nvidia"
        assert probed == ["h264_nvenc"]
        # normalizes whitespace/case on gpu_backend
        assert export_probe.probe_gpu_backend("ff-lazy", ExportSettings(codec="h264_high", hardware="auto", gpu_backend=" NVIDIA "), plat="win32") == "nvidia"
    export_probe.clear_gpu_probe_cache()


def test_multi_vendor_gpu_selection_args_and_cpu_fallback():
    from amverge.core.export import ExportSettings, params
    from amverge.core.export.probe import resolve_gpu_backend

    all_working = set(params.ALL_GPU_ENCODERS)

    # explicit --gpu-backend selection for each vendor
    expected_h264 = {
        "nvidia": "h264_nvenc",
        "videotoolbox": "h264_videotoolbox",
        "amd": "h264_amf",
        "intel": "h264_qsv",
        "vaapi": "h264_vaapi",
    }
    for backend, enc in expected_h264.items():
        s = ExportSettings(codec="h264_high", hardware="auto", gpu_backend=backend)
        assert resolve_gpu_backend(s, all_working) == backend
        args = params.build_reencode_args("in.mp4", "out.mp4", "h264_high", "aac", True, gpu_backend=backend)
        assert args[args.index("-c:v") + 1] == enc

    # nvenc fixes -rc vbr -b:v 0 alongside -cq
    nv_args = params.build_reencode_args("in.mp4", "out.mp4", "h264_high", "aac", True, gpu_backend="nvidia")
    assert "-rc" in nv_args and nv_args[nv_args.index("-rc") + 1] == "vbr"
    assert "-b:v" in nv_args and nv_args[nv_args.index("-b:v") + 1] == "0"
    assert "-cq" in nv_args

    # vaapi adds -vaapi_device before -i and hwupload filter (p010 for 10-bit hevc, nv12 otherwise)
    va_8 = params.build_reencode_args(
        "in.mp4", "out.mp4", "av1_main", "aac", True, gpu_backend="vaapi", vaapi_device="/dev/dri/renderD129"
    )
    assert va_8.index("-vaapi_device") < va_8.index("-i")
    assert va_8[va_8.index("-vaapi_device") + 1] == "/dev/dri/renderD129"
    assert "format=nv12,hwupload" in va_8[va_8.index("-vf") + 1]
    assert va_8[va_8.index("-c:v") + 1] == "av1_vaapi"
    assert "-global_quality" in va_8

    va_10 = params.build_reencode_args(
        "in.mp4", "out.mp4", "h265_main10", "aac", True, gpu_backend="vaapi", vaapi_device="/dev/dri/renderD128"
    )
    assert "format=p010,hwupload" in va_10[va_10.index("-vf") + 1]
    assert va_10[va_10.index("-c:v") + 1] == "hevc_vaapi"

    # cpu fallback when codec has no hw encoder on that backend (av1 on videotoolbox, high10 on vaapi, prores on nvidia)
    assert resolve_gpu_backend(ExportSettings(codec="av1_main", hardware="gpu", gpu_backend="videotoolbox"), all_working) is None
    assert resolve_gpu_backend(ExportSettings(codec="h264_high10", hardware="gpu", gpu_backend="vaapi"), all_working) is None
    assert resolve_gpu_backend(ExportSettings(codec="prores_422_hq", hardware="gpu", gpu_backend="nvidia"), all_working) is None
    assert resolve_gpu_backend(ExportSettings(codec="prores_422_hq", hardware="auto", gpu_backend="videotoolbox"), all_working) == "videotoolbox"

    # vaapi fallback to cpu for h264_high10 must not emit -vaapi_device or hwupload
    va_fb = params.build_reencode_args("in.mp4", "out.mp4", "h264_high10", "aac", True, gpu_backend="vaapi")
    assert "-vaapi_device" not in va_fb
    assert "hwupload" not in va_fb[va_fb.index("-vf") + 1]
    assert va_fb[va_fb.index("-c:v") + 1] == "libx264"

    # hardware=cpu overrides gpu_backend
    assert resolve_gpu_backend(ExportSettings(codec="h264_high", hardware="cpu", gpu_backend="nvidia"), all_working) is None

    # platform auto priority
    assert resolve_gpu_backend(ExportSettings(codec="h264_high", hardware="auto"), {"h264_videotoolbox"}, plat="darwin") == "videotoolbox"
    assert resolve_gpu_backend(ExportSettings(codec="h264_high", hardware="auto"), {"h264_amf", "h264_qsv"}, plat="win32") == "amd"
    assert resolve_gpu_backend(ExportSettings(codec="h264_high", hardware="auto"), {"h264_qsv"}, plat="win32") == "intel"


def test_smart_cut_resolves_working_gpu_backend():
    from amverge.core.cutting.smart_cut import _resolve_preview_gpu_backend
    from amverge.core.export import probe as export_probe

    # cpu path does not touch probes
    with mock.patch.object(export_probe, "probe_gpu_backend") as m_probe:
        assert _resolve_preview_gpu_backend("ffmpeg", use_cuda=False) is None
        m_probe.assert_not_called()

    # rocm / non-nvenc machine: never returns nvidia when h264_nvenc is not working
    with mock.patch.object(export_probe, "probe_gpu_backend", return_value="vaapi"):
        assert _resolve_preview_gpu_backend("ffmpeg", use_cuda=True) == "vaapi"
    with mock.patch.object(export_probe, "probe_gpu_backend", return_value=None):
        assert _resolve_preview_gpu_backend("ffmpeg", use_cuda=True) is None


def test_resolve_gpu_rejects_rocm_version_tag_without_hip_attr():
    from amverge.core.codec.codec_utils import resolve_gpu

    t_rocm_tag = _fake_torch(cuda=True, hip=None, cuda_mem_gb=16.0)
    t_rocm_tag.__version__ = "2.15.0+rocm10.2.0"
    with mock.patch.dict("sys.modules", {"torch": t_rocm_tag}):
        assert resolve_gpu("auto", "h264_high") is False


def test_non_nvidia_preview_cuts_enable_multi_vendor_hw_probe(tmp_path):
    from pathlib import Path
    from amverge import pipeline
    from amverge.commands.detection import detect as detect_cmd
    from amverge.core.cutting import smart_cut
    from amverge.core.detection import ai_scene_detection
    from amverge.core.infra import hardware
    from amverge.core.wrappers.amverge_video import AmvergeVideo

    # 1. AmvergeVideo.cut_scene(..., use_cuda=None) enables multi-vendor GPU probing on non-CPU profiles
    video_path = tmp_path / "ep.mp4"
    video_path.write_bytes(b"")
    vid = object.__new__(AmvergeVideo)
    vid._path = video_path
    vid.__dict__["keyframes"] = [0.0]

    for backend, expected in (("mps", True), ("rocm", True), ("xpu", True), ("cuda", True), ("cpu", False)):
        seen: list[bool] = []

        def fake_cut(_src, _s, _e, _i, out_dir, _kf, _mode, use_cuda):
            seen.append(use_cuda)
            out = Path(out_dir) / "out.mp4"
            out.write_bytes(b"")
            return str(out), "reencode", 0.0

        fake_prof = SimpleNamespace(backend=backend, is_nvidia=(backend == "cuda"))
        with mock.patch.object(hardware, "detect_hardware_profile", return_value=fake_prof), \
             mock.patch.object(smart_cut, "cut_scene", side_effect=fake_cut):
            vid.cut_scene(0.0, 1.0, tmp_path / f"{backend}.mp4", mode="reencode", use_cuda=None)
        assert seen == [expected], f"AmvergeVideo backend={backend}"

    # 2. pipeline.detect_scenes passes use_cuda=(prof.backend != "cpu") for non-NVIDIA GPUs
    for backend, expected in (("mps", True), ("rocm", True), ("xpu", True), ("cpu", False)):
        captured: list[bool] = []

        def fake_two_phase(**kwargs):
            captured.append(kwargs["use_cuda"])
            return {0: {"clip_path": str(tmp_path / "s0.mp4"), "clip_mode": "reencode"}}

        fake_prof = SimpleNamespace(backend=backend, is_nvidia=False, torch_device=backend)
        with mock.patch.object(ai_scene_detection, "TRANSNET_AVAILABLE", True), \
             mock.patch.object(ai_scene_detection, "detect_transnet_with_fallback", return_value=([(0.0, 1.0)], [(0, 24)])), \
             mock.patch.object(hardware, "detect_hardware_profile", return_value=fake_prof), \
             mock.patch.object(smart_cut, "run_two_phase_cuts", side_effect=fake_two_phase):
            pipeline.detect_scenes(str(video_path), str(tmp_path / f"pipe_{backend}"), method="transnetv2", similarity=False)
        assert captured == [expected], f"pipeline backend={backend}"

    # 3. detect._detect_ipc passes use_cuda=(prof.backend != "cpu") for non-NVIDIA GPUs
    from amverge.core.infra import ipc as ipc_mod

    for backend, expected in (("mps", True), ("rocm", True), ("xpu", True), ("cpu", False)):
        captured_ipc: list[bool] = []

        def fake_two_phase_ipc(**kwargs):
            captured_ipc.append(kwargs["use_cuda"])
            return {0: {"clip_path": str(tmp_path / "s0.mp4"), "clip_mode": "reencode"}}

        fake_prof = SimpleNamespace(backend=backend, is_nvidia=False, torch_device=backend)
        with mock.patch.object(ai_scene_detection, "TRANSNET_AVAILABLE", True), \
             mock.patch.object(ai_scene_detection, "detect_transnet_with_fallback", return_value=([(0.0, 1.0)], [(0, 24)])), \
             mock.patch.object(hardware, "detect_hardware_profile", return_value=fake_prof), \
             mock.patch.object(smart_cut, "exact_copy_supported", return_value=False), \
             mock.patch.object(smart_cut, "run_two_phase_cuts", side_effect=fake_two_phase_ipc), \
             mock.patch.object(ipc_mod, "emit_progress"), \
             mock.patch.object(ipc_mod, "emit_event"):
            detect_cmd._detect_ipc(
                video_path,
                tmp_path / f"ipc_{backend}",
                "transnetv2",
                0.0,
                1,
                0.0,
                30.0,
                5.0,
            )
        assert captured_ipc == [expected], f"detect._detect_ipc backend={backend}"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS VideoToolbox only")
def test_videotoolbox_real_export_and_av1_fallback(media_files, tmp_path):
    from amverge.core.export import ExportJob, ExportSettings, export_scenes
    from amverge.core.export.probe import detect_gpu_encoders
    from amverge.core.infra.binaries import get_ffmpeg
    from tests.fixtures import BY_NAME
    from tests.fixtures.media import read_frames, video_stream

    working = detect_gpu_encoders(get_ffmpeg())
    if "h264_videotoolbox" not in working:
        pytest.skip("h264_videotoolbox unavailable on this host")

    spec = BY_NAME["h264_24_cuts"]
    start, end = spec.scene_secs[1]
    job = ExportJob(
        scene_index=1,
        input=str(media_files[spec.name]),
        seek_ms=int(round(start * 1000)),
        dur_ms=int(round((end - start) * 1000)),
    )
    expected_nums = list(range(*spec.scene_frames[1]))

    cases = [
        ("h264_high", "mp4", "h264", "High", "yuv420p"),
        ("h265_main", "mp4", "hevc", "Main", "yuv420p"),
        ("h265_main10", "mp4", "hevc", "Main 10", "yuv420p10le"),
    ]
    if "prores_videotoolbox" in working:
        cases.append(("prores_422_hq", "mov", "prores", "HQ", "yuv422p10le"))

    for codec, container, exp_codec, exp_profile, exp_pix in cases:
        (out,) = export_scenes(
            [job],
            str(tmp_path / codec),
            "vt",
            ExportSettings(codec=codec, container=container, audio="aac", hardware="gpu", gpu_backend="videotoolbox"),
        )
        v = video_stream(out)
        assert v["codec_name"] == exp_codec
        assert v.get("profile") == exp_profile
        assert v["pix_fmt"] == exp_pix
        assert [f.number for f in read_frames(out)] == expected_nums

    # av1 has no videotoolbox encoder -> cleanly falls back to cpu libsvtav1
    (av1_out,) = export_scenes(
        [job],
        str(tmp_path / "av1_fb"),
        "vt",
        ExportSettings(codec="av1_main", container="mp4", audio="aac", hardware="gpu", gpu_backend="videotoolbox"),
    )
    assert video_stream(av1_out)["codec_name"] == "av1"
    assert [f.number for f in read_frames(av1_out)] == expected_nums


def test_av1_amf_and_vaapi_use_255_qindex_scale():
    from amverge.core.export import params

    amf_args = params.video_encode_args("av1_main", use_gpu=True, gpu_backend="amd")
    assert amf_args[amf_args.index("-c:v") + 1] == "av1_amf"
    assert amf_args[amf_args.index("-qp_i") + 1] == "120"
    assert amf_args[amf_args.index("-qp_p") + 1] == "120"

    vaapi_args = params.video_encode_args("av1_main", use_gpu=True, gpu_backend="vaapi")
    assert vaapi_args[vaapi_args.index("-c:v") + 1] == "av1_vaapi"
    assert vaapi_args[vaapi_args.index("-rc_mode") + 1] == "CQP"
    assert vaapi_args[vaapi_args.index("-global_quality") + 1] == "120"

    # nvenc (0..63) and qsv ICQ (1..51) remain on their native scales
    nv_args = params.video_encode_args("av1_main", use_gpu=True, gpu_backend="nvidia")
    assert nv_args[nv_args.index("-cq") + 1] == "28"
    qsv_args = params.video_encode_args("av1_main", use_gpu=True, gpu_backend="intel")
    assert qsv_args[qsv_args.index("-global_quality") + 1] == "28"


def test_h265_main10_probed_at_10bit_with_distinct_cache_and_vaapi_filter_fallback():
    from amverge.core.export import ExportSettings
    from amverge.core.export import engine as export_engine
    from amverge.core.export import probe as export_probe

    export_probe.clear_gpu_probe_cache()
    encoders_stdout = (
        " V..... hevc_nvenc           NVIDIA NVENC hevc encoder\n"
        " V..... hevc_vaapi           H.265/HEVC (VAAPI)\n"
    )
    probe_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        if "-encoders" in cmd:
            return SimpleNamespace(returncode=0, stdout=encoders_stdout, stderr="")
        probe_cmds.append(list(cmd))
        enc = cmd[cmd.index("-c:v") + 1]
        is_main10 = "-profile:v" in cmd and cmd[cmd.index("-profile:v") + 1] == "main10"
        if enc == "hevc_nvenc":
            # older GPU supports 8-bit hevc_nvenc but rejects 10-bit main10 + p010le
            ok = not is_main10
            return SimpleNamespace(returncode=0 if ok else 1, stdout="", stderr="")
        if enc == "hevc_vaapi":
            dev = cmd[cmd.index("-vaapi_device") + 1]
            vf = cmd[cmd.index("-vf") + 1]
            # renderD128 supports only 8-bit nv12; renderD129 supports 10-bit p010 main10
            if is_main10:
                ok = dev == "/dev/dri/renderD129" and "format=p010,hwupload" in vf
            else:
                ok = dev == "/dev/dri/renderD128" and "format=nv12,hwupload" in vf
            return SimpleNamespace(returncode=0 if ok else 1, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    with mock.patch.object(export_probe.subprocess, "run", side_effect=fake_run), \
         mock.patch.object(export_probe, "find_vaapi_devices", return_value=["/dev/dri/renderD128", "/dev/dri/renderD129"]):
        # 1. NVIDIA: 8-bit passes, 10-bit must run its own p010le+main10 probe and reject GPU
        assert export_probe.probe_gpu_backend(
            "ff-10bit", ExportSettings(codec="h265_main", hardware="auto", gpu_backend="nvidia")
        ) == "nvidia"
        assert export_probe.probe_gpu_backend(
            "ff-10bit", ExportSettings(codec="h265_main10", hardware="auto", gpu_backend="nvidia")
        ) is None

        nv_10bit_cmds = [c for c in probe_cmds if "hevc_nvenc" in c and "-profile:v" in c]
        assert len(nv_10bit_cmds) == 1
        assert nv_10bit_cmds[0][nv_10bit_cmds[0].index("-profile:v") + 1] == "main10"
        assert nv_10bit_cmds[0][nv_10bit_cmds[0].index("-pix_fmt") + 1] == "p010le"

        # 2. VAAPI: 8-bit caches renderD128, 10-bit probes p010+main10 and caches renderD129 separately
        assert export_probe.probe_gpu_backend(
            "ff-10bit", ExportSettings(codec="h265_main", hardware="auto", gpu_backend="vaapi")
        ) == "vaapi"
        assert export_probe.probe_vaapi_device("ff-10bit", "hevc_vaapi") == "/dev/dri/renderD128"
        assert export_probe.probe_gpu_backend(
            "ff-10bit", ExportSettings(codec="h265_main10", hardware="auto", gpu_backend="vaapi")
        ) == "vaapi"
        assert export_probe.probe_vaapi_device(
            "ff-10bit", "hevc_vaapi", profile="main10", is_10bit=True
        ) == "/dev/dri/renderD129"
        # original 8-bit cache entry remains unaffected
        assert export_probe.probe_vaapi_device("ff-10bit", "hevc_vaapi") == "/dev/dri/renderD128"

    # 3. _is_gpu_session_error catches VAAPI filter negotiation errors without matching disk errors
    assert export_engine._is_gpu_session_error(
        "[Parsed_format_1 @ 0x55] Impossible to convert between the formats supported by the filter "
        "'Parsed_format_1' and the filter 'auto_scale_0'"
    ) is True
    assert export_engine._is_gpu_session_error(
        "[Parsed_hwupload_2 @ 0x55] Failed to configure output pad on Parsed_hwupload_2"
    ) is True
    assert export_engine._is_gpu_session_error("No space left on device") is False
    export_probe.clear_gpu_probe_cache()
