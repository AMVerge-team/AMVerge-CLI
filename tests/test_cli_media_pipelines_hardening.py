from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from amverge.cli import app
from amverge.core.cutting import segmenter
from amverge.core.deadframes import engine as df_engine
from amverge.core.interpolation import flowframes
from amverge.core.keyframes import keyframe_align
from amverge.core.thumbnails import thumbnails, thumbnails_streaming
from amverge.core.vocals import separator as vocal_sep

runner = CliRunner()


# ---------------------------------------------------------------------------
# 1. Flowframes wall-clock mtime, input exclusion, float flags (VC-P0-21)
# ---------------------------------------------------------------------------


def test_flowframes_find_newest_output_uses_wall_clock_and_excludes_input(tmp_path: Path):
    old_file = tmp_path / "old.mp4"
    old_file.write_bytes(b"old-video")
    old_ts = time.time() - 3600.0
    os.utime(old_file, (old_ts, old_ts))

    input_file = tmp_path / "input.mp4"
    input_file.write_bytes(b"user-input")

    start_wall = time.time()
    # old file is rejected and user's own input file is never selected even if newly written
    assert flowframes._find_newest_output(str(tmp_path), start_wall, exclude_path=str(input_file)) is None

    new_out = tmp_path / "input_2x.mp4"
    new_out.write_bytes(b"interpolated")
    found = flowframes._find_newest_output(str(tmp_path), start_wall, exclude_path=str(input_file))
    assert found == str(new_out)


def test_flowframes_preserves_float_args_fast_exit_and_ignores_unrelated_percent(tmp_path: Path):
    fake_exe = tmp_path / "Flowframes.exe"
    fake_exe.write_bytes(b"MZ")
    input_file = tmp_path / "clip.mp4"
    input_file.write_bytes(b"input-video")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # unrelated percentage lines must not trigger ai_complete
    assert flowframes._parse_progress_line("GPU usage: 100%") is None
    assert flowframes._parse_progress_line("Scene sensitivity: 100%") is None
    assert flowframes._parse_progress_line("Interpolated 50/100 Frames") == pytest.approx(50.0)
    assert flowframes._parse_progress_line("Encoding progress: 85.5%") == pytest.approx(85.5)

    captured_args: list[str] = []

    class _FastExitProc:
        def __init__(self, args, **_kwargs):
            captured_args.extend(args)
            # simulate Flowframes completing in < 1.5s and writing output before exit
            (out_dir / "clip_2x.mp4").write_bytes(b"fast-output")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    with patch.object(flowframes, "_find_flowframes_exe", return_value=str(fake_exe)), patch.object(
        flowframes, "_kill_existing", return_value=True
    ), patch("subprocess.Popen", side_effect=_FastExitProc):
        produced = flowframes.run_flowframes(
            str(input_file),
            str(out_dir),
            max_fps=23.976,
            scene_change=True,
            scene_sensitivity=0.18,
            quality=18,
        )

    assert produced == str(out_dir / "clip_2x.mp4")
    assert captured_args[captured_args.index("-fps") + 1] == "23.976"
    assert captured_args[captured_args.index("-scnv") + 1] == "0.18"
    assert captured_args[captured_args.index("-q") + 1] == "18"


# ---------------------------------------------------------------------------
# 2. Streaming thumbnails 1-arg emit_event & RGBA JPEG thumbnail (VC-P0-24)
# ---------------------------------------------------------------------------


def test_thumbnails_streaming_emits_single_arg_ipc_events(tmp_path: Path):
    emitted: list[str] = []

    def _strict_emit_event(line: str) -> None:
        assert isinstance(line, str)
        emitted.append(line)

    # 1. Empty scenes list must not crash with 2-arg TypeError
    with patch.object(thumbnails_streaming, "emit_event", side_effect=_strict_emit_event), patch.object(
        thumbnails_streaming, "emit_progress"
    ):
        thumbnails_streaming.generate_thumbnails_streaming(str(tmp_path), [], "ep")
    assert emitted == ["INITIAL_CLIPS_READY|[]", "PROCESSING_COMPLETE"]

    # 2. Non-empty scenes emit THUMBNAIL_READY, INITIAL_CLIPS_READY, PAIR_RESULT, PROCESSING_COMPLETE
    emitted.clear()
    (tmp_path / "ep_0000.mp4").write_bytes(b"clip0")
    (tmp_path / "ep_0001.mp4").write_bytes(b"clip1")
    scenes = [{"scene_index": 0}, {"scene_index": 1}]

    with patch.object(thumbnails_streaming, "emit_event", side_effect=_strict_emit_event), patch.object(
        thumbnails_streaming, "emit_progress"
    ), patch.object(
        thumbnails_streaming, "make_thumbnail", return_value=True
    ), patch.object(
        thumbnails_streaming, "check_pair_similar", return_value=True
    ):
        thumbnails_streaming.generate_thumbnails_streaming(str(tmp_path), scenes, "ep")

    assert "THUMBNAIL_READY|0" in emitted
    assert "THUMBNAIL_READY|1" in emitted
    assert "PAIR_RESULT|0|1|1" in emitted
    assert any(line.startswith("INITIAL_CLIPS_READY|[") for line in emitted)
    init_line = next(line for line in emitted if line.startswith("INITIAL_CLIPS_READY|"))
    parsed = json.loads(init_line.split("|", 1)[1])
    assert all(item["thumbnail_ready"] is True for item in parsed)
    assert emitted[-1] == "PROCESSING_COMPLETE"


def test_make_thumbnail_converts_rgba_to_rgb_and_handles_seek_overshoot(tmp_path: Path):
    thumb_path = tmp_path / "rgba_thumb.jpg"
    rgba_img = Image.new("RGBA", (320, 180), (40, 180, 90, 128))

    class _FakeFrame:
        def __init__(self, t: float):
            self.time = t

        def to_image(self):
            return rgba_img

    class _FakeContainer:
        def __init__(self):
            self.streams = SimpleNamespace(
                video=[SimpleNamespace(time_base=1.0 / 24.0, start_time=0)]
            )

        def seek(self, *_a, **_kw):
            pass

        def decode(self, _stream):
            # frame time (0.5s) is below seek_sec (5.0s) to also test overshoot fallback
            yield _FakeFrame(0.5)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    with patch.object(thumbnails.av, "open", return_value=_FakeContainer()):
        ok = thumbnails.make_thumbnail("/fake/prores4444.mov", str(thumb_path), seek_sec=5.0)

    assert ok is True
    assert thumb_path.is_file()
    with Image.open(thumb_path) as saved:
        assert saved.format == "JPEG"
        assert saved.mode == "RGB"
        assert saved.size == (thumbnails.THUMB_WIDTH, 360)


# ---------------------------------------------------------------------------
# 3. RIFE bounded _WARP_GRID_CACHE (VC-P0-20 disjoint part)
# ---------------------------------------------------------------------------


def test_rife_warp_grid_cache_is_bounded_and_clearable(monkeypatch):
    # test with real torch if installed, otherwise with a lightweight numpy-backed stub
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            class _FakeTensor:
                def __init__(self, arr: np.ndarray, device: str = "cpu"):
                    self.arr = arr
                    self.device = device
                    self.dtype = arr.dtype
                    self.shape = arr.shape

                def unsqueeze(self, axis: int):
                    return _FakeTensor(np.expand_dims(self.arr, axis), self.device)

                def expand(self, *sizes):
                    target = tuple(s if s != -1 else d for s, d in zip(sizes, self.arr.shape))
                    return _FakeTensor(np.broadcast_to(self.arr, target).copy(), self.device)

                def to(self, dtype):
                    return _FakeTensor(self.arr.astype(dtype), self.device)

                def __getitem__(self, item):
                    return _FakeTensor(self.arr[item], self.device)

                def __truediv__(self, other):
                    return _FakeTensor(self.arr / other, self.device)

                def __add__(self, other):
                    return _FakeTensor(self.arr + other.arr, self.device)

            class _NoGrad:
                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    pass

            fake_F = SimpleNamespace(
                grid_sample=lambda img, grid, **_kw: grid,
            )
            fake_nn = SimpleNamespace(Module=object, Sequential=object, functional=fake_F)
            fake_torch = SimpleNamespace(
                Tensor=_FakeTensor,
                float32=np.float32,
                nn=fake_nn,
                no_grad=lambda: _NoGrad(),
                linspace=lambda a, b, n, device=None, dtype=np.float32: _FakeTensor(
                    np.linspace(a, b, n, dtype=dtype), device=device or "cpu"
                ),
                meshgrid=lambda ys, xs, indexing="ij": (
                    _FakeTensor(np.meshgrid(ys.arr, xs.arr, indexing=indexing)[0], ys.device),
                    _FakeTensor(np.meshgrid(ys.arr, xs.arr, indexing=indexing)[1], xs.device),
                ),
                stack=lambda tensors, dim=-1: _FakeTensor(
                    np.stack([t.arr for t in tensors], axis=dim), tensors[0].device
                ),
            )
            monkeypatch.setitem(sys.modules, "torch", fake_torch)
            monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
            monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
            monkeypatch.delitem(sys.modules, "amverge.core.interpolation.rife_arch", raising=False)

    rife_arch = importlib.import_module("amverge.core.interpolation.rife_arch")
    import torch

    rife_arch.clear_warp_grid_cache()
    assert len(rife_arch._WARP_GRID_CACHE) == 0

    for idx in range(rife_arch._MAX_WARP_GRID_CACHE + 5):
        h = 16 + idx * 2
        w = 16 + idx * 2
        if hasattr(torch, "zeros"):
            img = torch.zeros((1, 3, h, w), dtype=torch.float32)
            flow = torch.zeros((1, 2, h, w), dtype=torch.float32)
        else:
            img = torch.Tensor(np.zeros((1, 3, h, w), dtype=np.float32))
            flow = torch.Tensor(np.zeros((1, 2, h, w), dtype=np.float32))
        rife_arch._warp(img, flow)
        assert len(rife_arch._WARP_GRID_CACHE) <= rife_arch._MAX_WARP_GRID_CACHE

    # 1x1 edge case must not divide by zero, and 2x2 must divide by 0.5 (not clamped 1.0)
    if hasattr(torch, "zeros"):
        img1 = torch.zeros((1, 3, 1, 1), dtype=torch.float32)
        flow1 = torch.zeros((1, 2, 1, 1), dtype=torch.float32)
        img2 = torch.tensor(
            [[[[0.0, 10.0], [20.0, 30.0]]]], dtype=torch.float32
        )
        # flow = (+0.5, 0.0) on iw=2 -> normalized dx = +0.5 / 0.5 = +1.0 (shifts x=-1 to x=0 -> midpoint 5.0)
        flow2 = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
        flow2[:, 0, :, :] = 0.5
        out2 = rife_arch._warp(img2, flow2)
        assert float(out2[0, 0, 0, 0]) == pytest.approx(5.0, abs=1e-4)
    else:
        img1 = torch.Tensor(np.zeros((1, 3, 1, 1), dtype=np.float32))
        flow1 = torch.Tensor(np.zeros((1, 2, 1, 1), dtype=np.float32))
        img2 = torch.Tensor(np.zeros((1, 3, 2, 2), dtype=np.float32))
        flow2_arr = np.zeros((1, 2, 2, 2), dtype=np.float32)
        flow2_arr[:, 0, :, :] = 0.5
        out2 = rife_arch._warp(img2, torch.Tensor(flow2_arr))
        # at (y=0, x=0), base x=-1.0 + (0.5 / 0.5) = 0.0 (would be -0.5 if clamped to 1.0)
        assert float(out2.arr[0, 0, 0, 0]) == pytest.approx(0.0, abs=1e-5)
    rife_arch._warp(img1, flow1)

    # concurrent threads calling _warp stay thread-safe and bounded
    import threading

    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for step in range(20):
                sz = 16 + ((tid + step) % 12) * 2
                if hasattr(torch, "zeros"):
                    im = torch.zeros((1, 3, sz, sz), dtype=torch.float32)
                    fl = torch.zeros((1, 2, sz, sz), dtype=torch.float32)
                else:
                    im = torch.Tensor(np.zeros((1, 3, sz, sz), dtype=np.float32))
                    fl = torch.Tensor(np.zeros((1, 2, sz, sz), dtype=np.float32))
                rife_arch._warp(im, fl)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(rife_arch._WARP_GRID_CACHE) <= rife_arch._MAX_WARP_GRID_CACHE

    rife_arch.clear_warp_grid_cache()
    assert len(rife_arch._WARP_GRID_CACHE) == 0


def test_interpolation_engine_clears_warp_grid_cache_in_finally(tmp_path: Path):
    from amverge.core.interpolation import engine as interp_engine

    cleared = []

    class _EmptyCap:
        def isOpened(self):
            return True

        def get(self, _prop):
            return 32

        def read(self):
            return False, None

        def release(self):
            pass

    class _FakePipe:
        stdin = SimpleNamespace(close=lambda: None)
        stderr = iter(())

        def wait(self):
            return 0

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _p: _EmptyCap(),
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_FRAME_COUNT=7,
    )
    fake_rife = SimpleNamespace(clear_warp_grid_cache=lambda: cleared.append("cleared"))

    with patch.object(interp_engine, "cv2", fake_cv2, create=True), patch.object(
        interp_engine, "is_weight_downloaded", return_value=True
    ), patch.object(
        interp_engine, "_get_device", return_value=SimpleNamespace(type="cpu", __str__=lambda self: "cpu")
    ), patch.object(
        interp_engine, "load_weights_if_available", return_value=object()
    ), patch.object(
        interp_engine, "_build_pipe", return_value=["ffmpeg"]
    ), patch.object(
        interp_engine.subprocess, "Popen", return_value=_FakePipe()
    ), patch.dict(
        sys.modules, {"amverge.core.interpolation.rife_arch": fake_rife}
    ):
        with pytest.raises(RuntimeError, match="No decodable frames"):
            interp_engine.interpolate_video(str(tmp_path / "empty.mp4"), str(tmp_path / "out.mp4"))

    assert cleared == ["cleared"]


# ---------------------------------------------------------------------------
# 4. Deadframes edge cases, filter script, detect_scale & cap leak (CLI-P1-02)
# ---------------------------------------------------------------------------


def test_deadframes_get_video_info_handles_zero_fps_vfr_1000_and_na_duration():
    payload_vfr = json.dumps({
        "streams": [{
            "avg_frame_rate": "24000/1001",
            "r_frame_rate": "1000/1",
            "width": 1280,
            "height": 720,
            "pix_fmt": "yuv420p",
            "duration": "N/A",
        }],
        "format": {"duration": "12.5"},
    })
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=payload_vfr, stderr="")):
        info = df_engine._get_video_info("/fake/vfr.mkv")
    assert info["fps"] == pytest.approx(24000 / 1001, rel=1e-4)
    assert info["duration"] == pytest.approx(12.5)

    payload_zero = json.dumps({
        "streams": [{
            "avg_frame_rate": "0/0",
            "r_frame_rate": "1000/1",
            "width": 640,
            "height": 360,
            "pix_fmt": "yuv420p",
            "duration": "N/A",
            "nb_frames": "N/A",
        }],
        "format": {"duration": "N/A"},
    })
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=payload_zero, stderr="")):
        info2 = df_engine._get_video_info("/fake/broken.mkv")
    assert info2["fps"] == pytest.approx(30.0)
    assert info2["duration"] == 0.0


def test_deadframes_filter_complex_script_safe_copy_and_detect_scale(tmp_path: Path):
    script_file = tmp_path / "graph.ffscript"
    cmd = df_engine._build_ffmpeg_cmd(
        input_path="in.mp4",
        output_path="out.mp4",
        frame_ranges=[(0, 5), (10, 15)],
        fps=24.0,
        pix_fmt="yuv420p",
        no_audio=True,
        filter_script_path=str(script_file),
    )
    assert "-filter_complex_script" in cmd
    assert "-filter_complex" not in cmd
    assert "between(n,0,5)+between(n,10,15)" in script_file.read_text(encoding="utf-8")

    # same-file passthrough copy must not raise SameFileError
    same = tmp_path / "clip.mp4"
    same.write_bytes(b"video")
    df_engine._safe_copy_passthrough(str(same), str(same))
    assert same.read_bytes() == b"video"

    # explicit detect_scale=1.0 must not be overridden to 360p; cap.release runs on callback error
    released = False

    class _FakeCap:
        def isOpened(self):
            return True

        def get(self, _prop):
            return 20

        def read(self):
            return True, np.zeros((1080, 1920, 3), dtype=np.uint8)

        def release(self):
            nonlocal released
            released = True

    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _p: _FakeCap(),
        CAP_PROP_FRAME_COUNT=7,
        COLOR_BGR2GRAY=6,
        NORM_HAMMING=6,
        cvtColor=lambda f, _c: f[:, :, 0],
        ORB_create=lambda nfeatures=500: SimpleNamespace(),
        BFMatcher=lambda *_a, **_kw: SimpleNamespace(),
    )
    with patch.object(df_engine, "cv2", fake_cv2), patch.object(
        df_engine, "DEADFRAMES_AVAILABLE", True
    ), patch.object(
        df_engine, "_get_video_info",
        return_value={"fps": 24.0, "width": 1920, "height": 1080, "pix_fmt": "yuv420p", "duration": 1.0},
    ):
        det = df_engine.DeadFrameDetector(detect_scale=1.0)
        with pytest.raises(RuntimeError, match="cb boom"):
            det.process_video("/fake/v.mp4", progress_cb=lambda _p, _m: (_ for _ in ()).throw(RuntimeError("cb boom")))
        assert released is True

        captured_scales: list[float] = []
        orig_init = df_engine.DeadFrameDetector.__init__

        def _spy_init(self, *a, **kw):
            captured_scales.append(kw.get("detect_scale"))
            orig_init(self, *a, **kw)

        with patch.object(df_engine.DeadFrameDetector, "__init__", _spy_init), patch.object(
            df_engine.DeadFrameDetector, "process_video", return_value=[True, True, True]
        ):
            out = tmp_path / "sub" / "out.mp4"
            df_engine.run_deadframes(str(same), str(out), detect_scale=1.0)
            df_engine.run_deadframes(str(same), str(out), detect_scale=None)
        assert captured_scales[0] == pytest.approx(1.0)
        assert captured_scales[1] == pytest.approx(360.0 / 1080.0)


# ---------------------------------------------------------------------------
# 5. Vocals range/seek validation, providers, atomic encode & IPC (CLI-P1-03)
# ---------------------------------------------------------------------------


def test_vocals_decode_validation_and_post_input_duration(tmp_path: Path):
    with pytest.raises(ValueError, match="end"):
        vocal_sep.decode_audio_pcm(tmp_path / "in.mp4", end=0.0)
    with pytest.raises(ValueError, match="greater than start"):
        vocal_sep.decode_audio_pcm(tmp_path / "in.mp4", start=5.0, end=5.0)
    with pytest.raises(ValueError, match="Invalid start"):
        vocal_sep.decode_audio_pcm(tmp_path / "in.mp4", start=-1.0, end=2.0)

    captured_cmd: list[str] = []
    pcm = np.zeros((16, 2), dtype=np.float32).tobytes()

    def _fake_run(cmd, **_kwargs):
        captured_cmd.extend(cmd)
        return SimpleNamespace(returncode=0, stdout=pcm, stderr=b"")

    with patch("subprocess.run", side_effect=_fake_run):
        audio = vocal_sep.decode_audio_pcm(tmp_path / "in.mkv", start=1.5, end=4.0)

    assert audio.shape == (2, 16)
    i_idx = captured_cmd.index("-i")
    assert captured_cmd.index("-ss") < i_idx
    t_idx = captured_cmd.index("-t")
    assert t_idx > i_idx
    assert float(captured_cmd[t_idx + 1]) == pytest.approx(2.5)
    assert "-to" not in captured_cmd
    assert "-map" in captured_cmd and captured_cmd[captured_cmd.index("-map") + 1] == "0:a:0"


def test_vocals_providers_dml_sequential_cpu_fallback_and_atomic_encode(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AMVERGE_AI_DEVICE", "cpu")
    assert vocal_sep.select_execution_providers(["CUDAExecutionProvider", "CPUExecutionProvider"]) == [
        "CPUExecutionProvider"
    ]
    monkeypatch.setenv("AMVERGE_AI_DEVICE", "rocm")
    assert vocal_sep.select_execution_providers(["ROCMExecutionProvider", "CPUExecutionProvider"]) == [
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]
    # Windows AMD (AMVERGE_AI_DEVICE=rocm:0 + onnxruntime-directml) uses DirectML instead of CPU
    monkeypatch.setenv("AMVERGE_AI_DEVICE", "rocm:0")
    assert vocal_sep.select_execution_providers(["DmlExecutionProvider", "CPUExecutionProvider"]) == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)

    # DML sets ORT_SEQUENTIAL and falls back to CPUExecutionProvider if GPU session init raises
    seen_providers: list[list[str]] = []
    seen_modes: list[object] = []

    class _FakeSO:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        execution_mode = None

    def _fake_infer_session(_path, sess_options=None, providers=None):
        seen_providers.append(list(providers))
        seen_modes.append(sess_options.execution_mode)
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError("DML init failed")
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])

    fake_ort = SimpleNamespace(
        SessionOptions=_FakeSO,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="SEQ"),
        InferenceSession=_fake_infer_session,
        get_available_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    sep = vocal_sep.VocalSeparator()
    with patch.object(vocal_sep, "is_vocal_model_downloaded", return_value=True), patch.object(
        vocal_sep, "get_vocal_model_path", return_value="/fake/model.onnx"
    ):
        sep._ensure_session()

    assert seen_providers == [["DmlExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]
    assert seen_modes[0] == "SEQ"

    # atomic encode leaves original file untouched and cleans temp file on failure
    out_mp3 = tmp_path / "vocals.mp3"
    out_mp3.write_bytes(b"existing-good")
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=1, stdout=b"", stderr=b"encode fail")):
        with pytest.raises(RuntimeError, match="encode fail"):
            vocal_sep.encode_audio_pcm(np.zeros((2, 32), dtype=np.float32), out_mp3, fmt="mp3")
    assert out_mp3.read_bytes() == b"existing-good"
    assert list(tmp_path.glob("*.tmp*")) == []

    # multiline error in vocals CLI --ipc is collapsed to single line
    in_f = tmp_path / "in.mp4"
    in_f.write_bytes(b"x")
    with patch("amverge.commands.vocals.vocals.extract_vocals", side_effect=RuntimeError("err1\nerr2")):
        res = runner.invoke(app, ["vocals", "extract", "-i", str(in_f), "-o", str(out_mp3), "--ipc"])
    assert res.exit_code == 1
    assert "ERROR|err1 err2" in res.stdout.splitlines()

    # extract_vocals emits progress(99) immediately after stage("encode") so desktop progress stays high
    events: list[tuple[str, object]] = []
    with patch.object(vocal_sep, "decode_audio_pcm", return_value=np.zeros((2, 32), dtype=np.float32)), patch.object(
        vocal_sep, "encode_audio_pcm"
    ), patch.object(
        vocal_sep.VocalSeparator, "separate", return_value=np.zeros((2, 32), dtype=np.float32)
    ):
        vocal_sep.extract_vocals(
            in_f,
            out_mp3,
            progress_cb=lambda pct, _msg: events.append(("progress", pct)),
            stage_cb=lambda st, _msg: events.append(("stage", st)),
        )
    enc_idx = events.index(("stage", "encode"))
    assert events[enc_idx + 1] == ("progress", 99)


# ---------------------------------------------------------------------------
# 6. Segmenter '%' dirs, MPEG-TS open-GOP, >1500 chunking & keyframe_align
# ---------------------------------------------------------------------------


def test_segmenter_percent_escaping_mpegts_opengop_chunking_and_child_cleanup(tmp_path: Path):
    # 1. '%' in parent directory and stem never crashes formatting or FFmpeg segment muxer
    pat = "/tmp/Mob Psycho 100%_scenes/Mob Psycho 100%_%04d.mp4"
    norm = segmenter._normalize_segment_pattern(pat)
    assert norm == "/tmp/Mob Psycho 100%%_scenes/Mob Psycho 100%%_%04d.mp4"
    assert segmenter._format_single_output(pat, 0) == "/tmp/Mob Psycho 100%_scenes/Mob Psycho 100%_0000.mp4"
    # idempotent when stem was already escaped by caller, including adjacent '%%' + '%04d' and literal '%%' dir
    pat2 = "/tmp/50%d_dir/Mob Psycho 100%%_%04d.mp4"
    assert segmenter._format_single_output(pat2, 3) == "/tmp/50%d_dir/Mob Psycho 100%_0003.mp4"
    pat3 = "/tmp/100%%_dir/clip100%%%04d.mp4"
    assert segmenter._format_single_output(pat3, 7) == "/tmp/100%%_dir/clip100%0007.mp4"
    # stems containing literal '%d' / '%<digits>d' before final '%04d' preserve only the final specifier
    assert segmenter._normalize_segment_pattern("/tmp/100%done_%04d.mp4") == "/tmp/100%%done_%04d.mp4"
    assert segmenter._format_single_output("/tmp/100%done_%04d.mp4", 0) == "/tmp/100%done_0000.mp4"
    assert segmenter._format_single_output("/tmp/50%dub_%04d.mp4", 2) == "/tmp/50%dub_0002.mp4"
    assert segmenter._format_single_output("/tmp/100%02days_%04d.mp4", 5) == "/tmp/100%02days_0005.mp4"
    assert segmenter._normalize_segment_pattern("/tmp/100%%done_%04d.mp4") == "/tmp/100%%done_%04d.mp4"
    assert "-vf" in segmenter._REENCODE_VIDEO_ARGS
    assert "pad=ceil(iw/2)*2:ceil(ih/2)*2" in segmenter._REENCODE_VIDEO_ARGS

    # 2. MPEG-TS open-GOP detection uses single-pass scan_keyframes + subtracts positive start_time
    with patch.object(segmenter, "scan_keyframes", return_value=([1.4, 3.4, 5.4], [3.4])) as mock_scan, patch.object(
        segmenter, "probe_video_start", return_value=1.4
    ):
        assert segmenter._cuts_on_open_gop_keyframes("/fake/ts.ts", [2.0]) is True
        assert segmenter._cuts_on_open_gop_keyframes("/fake/ts.ts", [4.0]) is False
        assert mock_scan.call_count == 2

    # 3. >1500-cut chunking excludes chunk[-1] on non-final chunks (no 1ms stub)
    recorded_chunks: list[tuple[list[float], int, float, float | None]] = []

    def _spy_chunk(_vp, _pat, rel, start_num, start_t, end_t, _ff, _vargs):
        recorded_chunks.append((rel, start_num, start_t, end_t))

    cuts = [float(i + 1) for i in range(segmenter.CHUNK_SIZE + 5)]
    with patch.object(segmenter, "_cuts_on_open_gop_keyframes", return_value=False), patch.object(
        segmenter, "_run_chunk", side_effect=_spy_chunk
    ):
        segmenter.run_ffmpeg_segment("/fake/v.mp4", "/tmp/seg_%04d.mp4", cuts, ffmpeg="ffmpeg")

    assert len(recorded_chunks) == 2
    rel0, start0, st0, end0 = recorded_chunks[0]
    assert start0 == 0 and st0 == 0.0 and end0 == float(segmenter.CHUNK_SIZE)
    assert len(rel0) == segmenter.CHUNK_SIZE - 1
    assert rel0[-1] == float(segmenter.CHUNK_SIZE - 1)
    rel1, start1, st1, end1 = recorded_chunks[1]
    assert start1 == segmenter.CHUNK_SIZE and st1 == float(segmenter.CHUNK_SIZE) and end1 is None
    assert len(rel1) == 5

    # 4. Callback error in _run_chunk_streaming kills & waits FFmpeg child process
    killed = False
    waited = False

    class _FakeProc:
        stderr = iter(["Opening '/tmp/seg_0000.mp4' for writing\n", "Opening '/tmp/seg_0001.mp4' for writing\n"])

        def poll(self):
            return None if not killed else -9

        def kill(self):
            nonlocal killed
            killed = True

        def wait(self, timeout=None):
            nonlocal waited
            waited = True
            return -9

    with patch("subprocess.Popen", return_value=_FakeProc()):
        with pytest.raises(RuntimeError, match="callback failed"):
            segmenter._run_chunk_streaming(
                "/fake/v.mp4",
                "/tmp/seg_%04d.mp4",
                [1.0],
                0,
                0.0,
                None,
                "ffmpeg",
                on_segment=lambda _i, _p: (_ for _ in ()).throw(RuntimeError("callback failed")),
                on_progress=None,
                total_duration=2.0,
                video_args=segmenter._COPY_VIDEO_ARGS,
            )
    assert killed is True and waited is True


def test_keyframe_align_audio_only_and_mpegts_near_scan():
    # Audio-only file returns empty lists cleanly instead of IndexError
    class _AudioOnlyContainer:
        streams = SimpleNamespace(video=[])

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    with patch.object(keyframe_align.av, "open", return_value=_AudioOnlyContainer()):
        assert keyframe_align.get_keyframe_timestamps_pyav("/fake/audio.m4a") == []
        assert keyframe_align.get_open_gop_keyframes("/fake/audio.m4a") == []
        assert keyframe_align.scan_keyframes("/fake/audio.m4a") == ([], [])

    # MPEG-TS stream with start_time=1.4s: 0-based query [0.0, 2.0] shifts to [1.4, 3.4]
    seeks: list[int] = []
    tb = 1.0 / 90000.0
    stream = SimpleNamespace(time_base=tb, start_time=int(1.4 / tb))
    pkts = [
        SimpleNamespace(pts=int(1.4 / tb), dts=int(1.4 / tb), is_keyframe=True, time_base=tb),
        SimpleNamespace(pts=int(3.4 / tb), dts=int(3.4 / tb), is_keyframe=True, time_base=tb),
        SimpleNamespace(pts=int(5.4 / tb), dts=int(5.4 / tb), is_keyframe=True, time_base=tb),
    ]

    class _TsContainer:
        streams = SimpleNamespace(video=[stream])

        def seek(self, pts, **_kw):
            seeks.append(pts)

        def demux(self, _s):
            return iter(pkts)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    with patch.object(keyframe_align.av, "open", return_value=_TsContainer()):
        kfs, _ = keyframe_align.scan_keyframes_near("/fake/ep.ts", [0.0, 2.0])

    assert any(abs(k - 3.4) < 0.01 for k in kfs)
    assert seeks and seeks[0] >= int(1.1 / tb)

    # MPEG-TS with all 0-based query points >= start_offset (1.4s): must still shift to [13.4, 19.4]
    seeks_hi: list[int] = []
    pkts_hi = [
        SimpleNamespace(pts=int(13.4 / tb), dts=int(13.4 / tb), is_keyframe=True, time_base=tb),
        SimpleNamespace(pts=int(19.4 / tb), dts=int(19.4 / tb), is_keyframe=True, time_base=tb),
    ]

    class _TsHiContainer:
        streams = SimpleNamespace(video=[stream])

        def seek(self, pts, **_kw):
            seeks_hi.append(pts)

        def demux(self, _s):
            return iter(pkts_hi)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    with patch.object(keyframe_align.av, "open", return_value=_TsHiContainer()):
        kfs_zb, _ = keyframe_align.scan_keyframes_near("/fake/ep.ts", [12.0, 18.0])
    seek_secs = [p * tb for p in seeks_hi]
    assert any(abs(s - 13.15) < 0.05 for s in seek_secs)
    assert any(abs(s - 19.15) < 0.05 for s in seek_secs)
    assert any(abs(k - 13.4) < 0.01 for k in kfs_zb)

    # Explicit zero_based=False uses raw stream PTS without double-shifting
    seeks_hi.clear()
    with patch.object(keyframe_align.av, "open", return_value=_TsHiContainer()):
        keyframe_align.scan_keyframes_near("/fake/ep.ts", [13.4, 19.4], zero_based=False)
    seek_secs_raw = [p * tb for p in seeks_hi]
    assert any(abs(s - 13.15) < 0.05 for s in seek_secs_raw)
    assert any(abs(s - 19.15) < 0.05 for s in seek_secs_raw)
    assert not any(abs(s - 14.55) < 0.05 for s in seek_secs_raw)


def test_deadframes_cli_and_pipeline_default_detect_scale_to_none(tmp_path: Path):
    from amverge.commands.deadframes import deadframes as df_cmd
    from amverge.commands.pipeline import pipeline as pipeline_cmd

    src = tmp_path / "in.mp4"
    src.write_bytes(b"video")
    out = tmp_path / "out.mp4"

    seen_scales: list[object] = []

    def _spy_run_deadframes(**kwargs):
        seen_scales.append(kwargs.get("detect_scale"))
        return {"kept_frames": 10, "dropped_frames": 0, "total_frames": 10, "duration_after": 1.0}

    with patch.object(df_cmd, "_ensure_ffmpeg_interactive"), patch.object(
        df_cmd, "_ensure_model_downloaded"
    ), patch("amverge.core.deadframes.engine.DEADFRAMES_AVAILABLE", True), patch(
        "amverge.core.deadframes.run_deadframes", side_effect=_spy_run_deadframes
    ):
        res_default = runner.invoke(app, ["deadframes", str(src), "-o", str(out), "--ipc"])
        assert res_default.exit_code == 0, res_default.output
        res_explicit = runner.invoke(app, ["deadframes", str(src), "-o", str(out), "--ipc", "--detect-scale", "1.0"])
        assert res_explicit.exit_code == 0, res_explicit.output

    assert seen_scales == [None, pytest.approx(1.0)]

    # pipeline._run_step_deadframes also defaults detect_scale to None and honors explicit 1.0
    pipe_scales: list[object] = []

    def _spy_pipe_df(**kwargs):
        pipe_scales.append(kwargs.get("detect_scale"))
        return {}

    with patch("amverge.core.deadframes.DEADFRAMES_AVAILABLE", True), patch(
        "amverge.core.deadframes.engine.run_deadframes", side_effect=_spy_pipe_df
    ):
        pipeline_cmd._run_step_deadframes(str(src), str(out), {}, None)
        pipeline_cmd._run_step_deadframes(str(src), str(out), {"detect_scale": 1.0}, None)

    assert pipe_scales == [None, pytest.approx(1.0)]


def test_flowframes_cli_preserves_float_quality(tmp_path: Path):
    from amverge.commands.interpolation import flowframes as ff_cmd

    src = tmp_path / "in.mp4"
    src.write_bytes(b"video")
    out = tmp_path / "out.mp4"
    captured: dict[str, object] = {}

    def _spy_run_flowframes(**kwargs):
        captured.update(kwargs)
        out.write_bytes(b"done")
        return str(out)

    with patch.object(ff_cmd, "flowframes_available", return_value=True), patch.object(
        ff_cmd, "_ensure_ffmpeg_interactive"
    ), patch.object(ff_cmd, "get_flowframes_path", return_value="Flowframes.exe"), patch.object(
        ff_cmd, "get_gpu_info", return_value={"cuda_available": False}
    ), patch.object(
        ff_cmd, "run_flowframes", side_effect=_spy_run_flowframes
    ):
        res = runner.invoke(
            app, ["flowframes", str(src), "-o", str(out), "--quality", "18.5", "--no-monitor"]
        )
    assert res.exit_code == 0, res.output
    assert captured["quality"] == pytest.approx(18.5)


def test_live_ffmpeg_segment_into_percent_directory_zero_and_multi_cut(tmp_path: Path):
    from amverge.core.infra.binaries import get_ffmpeg

    ff = get_ffmpeg()
    if not os.path.isfile(ff):
        pytest.skip("ffmpeg not available")

    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=65x64:r=24:d=2",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-g", "24", "-keyint_min", "24", "-pix_fmt", "yuv420p",
            str(src),
        ],
        check=True,
        capture_output=True,
    )

    out_dir = tmp_path / "Mob Psycho 100%_scenes"
    out_dir.mkdir()
    pattern = str(out_dir / "Mob Psycho 100%_%04d.mp4")

    # zero-cut path
    segmenter.run_ffmpeg_segment(str(src), pattern, [])
    assert (out_dir / "Mob Psycho 100%_0000.mp4").is_file()

    # multi-cut path
    out_dir2 = tmp_path / "100% multi"
    out_dir2.mkdir()
    pattern2 = str(out_dir2 / "scene_%04d.mp4")
    segmenter.run_ffmpeg_segment(str(src), pattern2, [1.0])
    assert (out_dir2 / "scene_0000.mp4").is_file()
    assert (out_dir2 / "scene_0001.mp4").is_file()
