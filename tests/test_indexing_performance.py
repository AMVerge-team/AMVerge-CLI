from __future__ import annotations

from unittest import mock

import numpy as np


def test_windowed_scorer_push_batch_matches_push():
    from amverge.core.detection.ai_scene_detection import _WindowedScorer

    class _DummyModel:
        def __call__(self, tensor):
            scores = tensor.float().mean(dim=(2, 3, 4)).unsqueeze(-1) / 255.0
            return scores, None

    rng = np.random.default_rng(42)
    frames = rng.integers(0, 256, size=(283, 27, 48, 3), dtype=np.uint8)

    s_single = _WindowedScorer(_DummyModel(), "cpu", window_batch=4)
    for frame in frames:
        s_single.push(frame)
    p_single = s_single.finish()

    s_batch = _WindowedScorer(_DummyModel(), "cpu", window_batch=4)
    for i in range(0, len(frames), 64):
        s_batch.push_batch(frames[i : i + 64])
    p_batch = s_batch.finish()

    assert p_single.shape == (283,)
    assert np.array_equal(p_single, p_batch)


def test_windowed_scorer_push_batch_and_drain_matches_finish():
    from amverge.core.detection.ai_scene_detection import _WindowedScorer

    class _DummyModel:
        def __call__(self, tensor):
            scores = tensor.float().mean(dim=(2, 3, 4)).unsqueeze(-1) / 255.0
            return scores, None

    rng = np.random.default_rng(11)
    frames = rng.integers(0, 256, size=(283, 27, 48, 3), dtype=np.uint8)

    ref_scorer = _WindowedScorer(_DummyModel(), "cpu", window_batch=4)
    ref_scorer.push_batch(frames)
    ref = ref_scorer.finish()

    stream_scorer = _WindowedScorer(_DummyModel(), "cpu", window_batch=4)
    chunks = []
    for i in range(0, len(frames), 64):
        chunks.append(stream_scorer.push_batch_and_drain(frames[i : i + 64]))
    chunks.append(stream_scorer.finish_delta())
    combined = np.concatenate(chunks)

    assert combined.shape == ref.shape == (283,)
    assert np.array_equal(ref, combined)


def test_ffmpeg_hwaccel_fallback_to_cpu(tmp_path):
    from amverge.core.detection.ai_scene_detection import _open_ffmpeg_frame_stream
    from amverge.core.transnet.transnet_constants import FRAME_BYTES

    fake_frame = b"\x11" * FRAME_BYTES

    class _FakeStdout:
        def __init__(self, data: bytes):
            self._data = data
            self._pos = 0

        def read(self, n: int) -> bytes:
            chunk = self._data[self._pos : self._pos + n]
            self._pos += len(chunk)
            return chunk

        def close(self) -> None:
            pass

    class _FakeProc:
        def __init__(self, data: bytes):
            self.stdout = _FakeStdout(data)

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def wait(self) -> int:
            return 0

    calls: list[list[str]] = []

    def _fake_popen(cmd, **kwargs):
        calls.append(cmd)
        return _FakeProc(b"" if len(calls) == 1 else fake_frame)

    with mock.patch("amverge.core.detection.ai_scene_detection.subprocess.Popen", side_effect=_fake_popen), \
         mock.patch("amverge.core.detection.ai_scene_detection.sys.platform", "win32"):
        label, proc, first_chunk = _open_ffmpeg_frame_stream(tmp_path / "ep.mkv", "hevc", "cuda", FRAME_BYTES * 4)

    assert len(calls) == 2
    assert label == "cpu"
    assert first_chunk == fake_frame
    proc.wait()


def test_merge_short_scenes_in_memory():
    from amverge.core.detection.short_scenes import merge_short_scenes

    fps = 24.0
    frames = np.zeros((48, 27, 48, 3), dtype=np.uint8)
    frames[:18, :, :, 0] = 200
    frames[18:22, :, :, 2] = 220
    frames[22:, :, :, 2] = 210

    scenes = [
        {"scene_index": 0, "start_sec": 0.0, "end_sec": 0.75, "duration_sec": 0.75},
        {"scene_index": 1, "start_sec": 0.75, "end_sec": 0.916, "duration_sec": 0.166},
        {"scene_index": 2, "start_sec": 0.916, "end_sec": 2.0, "duration_sec": 1.084},
    ]
    merged = merge_short_scenes(scenes, "nonexistent.mkv", decoded_frames=frames, fps=fps)
    assert len(merged) == 2
    assert merged[0]["end_sec"] == 0.75
    assert merged[1]["start_sec"] == 0.75
    assert [s["scene_index"] for s in merged] == [0, 1]


def test_decode_skips_discrete_hwaccel_for_10bit():
    from amverge.core.scenescout import decode

    with mock.patch.object(decode, "_hw_device", return_value="cuda"), \
         mock.patch.object(decode, "_is_high_bit_depth", return_value=True), \
         mock.patch("av.open", return_value="cpu_container") as mock_open:
        res = decode.open_video("sample.mkv")

    assert res == "cpu_container"
    assert mock_open.call_count == 1
    assert "hwaccel" not in mock_open.call_args.kwargs


def test_streaming_scene_tracker_matches_predictions_to_scenes():
    from transnetv2_pytorch import TransNetV2
    from amverge.core.scenescout.fused_decode import _StreamingSceneTracker

    cases = [
        np.zeros(120, dtype=np.float32),
        np.ones(80, dtype=np.float32),
        np.array([0.0] * 30 + [0.9, 0.9] + [0.1] * 40 + [0.8] + [0.2] * 25, dtype=np.float32),
        np.array([0.8] + [0.1] * 19 + [0.9], dtype=np.float32),
    ]
    rng = np.random.default_rng(7)
    cases.append(rng.random(350, dtype=np.float32))

    for probs in cases:
        expected = TransNetV2.predictions_to_scenes(probs, threshold=0.5).tolist()
        tracker = _StreamingSceneTracker(threshold=0.5)
        got: list[list[int]] = []
        for start in range(0, len(probs), 17):
            for sf, ef in tracker.push_probs(probs[start : start + 17]):
                got.append([sf, ef])
        for sf, ef in tracker.finish():
            got.append([sf, ef])
        assert got == expected


def test_scene_ring_buffer_compacts_long_scenes_and_samples_sharpest():
    from amverge.core.scenescout.fused_decode import _SceneRingBuffer
    from amverge.core.scenescout.pooling import resolve_pooling_config

    ring = _SceneRingBuffer(fps=24.0, max_frames=120, compact_bin_ms=200)
    rng = np.random.default_rng(5)
    sharp = rng.integers(10, 245, (192, 336, 3), dtype=np.uint8)
    blank = np.full((192, 336, 3), 240, dtype=np.uint8)

    # Feed 300 frames (> max_frames=120) simulating a 12.5s single uncut scene
    for idx in range(0, 300, 30):
        chunk = np.stack([sharp if (idx + j) % 3 == 0 else blank for j in range(30)], axis=0)
        ring.append_chunk(idx, chunk)

    assert len(ring._frames) <= 120
    sampled = ring.sample_scene(0, 299, 0, 12500, resolve_pooling_config("balanced"))
    assert sampled is not None
    ts_list, fr_list, q_list, b_list = sampled
    assert len(fr_list) == 4  # balanced <14s -> 4 slots
    assert not any(b_list)


def test_fused_detect_and_sample_e2e_writes_cache_and_indexes(tmp_path, monkeypatch):
    import sqlite3
    import av
    from amverge.core.scenescout import db as scoutdb
    from amverge.core.scenescout import indexing
    from amverge.core.scenescout import search as scoutsearch
    from amverge.core.scenescout.types import SearchOptions

    video_path = tmp_path / "fused_test.mp4"
    fps = 24
    width, height = 320, 180
    rng = np.random.default_rng(99)
    tex = rng.integers(0, 60, (height, width, 3), dtype=np.uint8)

    with av.open(str(video_path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "12", "x264-params": "keyint=24:min-keyint=24:scenecut=0"}
        # 96 frames = 4s: 0..47 red, 48..95 blue (plus a single ultra-short cut test via probs)
        for idx in range(96):
            frame = tex.copy()
            if idx < 48:
                frame[:, :, 0] += 180
            else:
                frame[:, :, 2] += 180
            for pkt in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    # Dummy TransNetV2 model that fires a cut probability > 0.5 at frame 48 based on blue dominance
    class _ColorCutTransNet:
        def __call__(self, tensor):
            import torch
            # tensor: [B, 100, 27, 48, 3] uint8
            blue_dom = (tensor[..., 2].float().mean(dim=(2, 3)) > tensor[..., 0].float().mean(dim=(2, 3)))
            logits = torch.full(blue_dom.shape, -5.0, dtype=torch.float32, device=tensor.device)
            # Mark boundary transition frames where blue turns on
            prev = torch.cat([blue_dom[:, :1], blue_dom[:, :-1]], dim=1)
            transition = blue_dom & (~prev)
            logits[transition] = 5.0
            return logits.unsqueeze(-1), None

    def fake_embed_frames(frames, **_kw):
        out = []
        for f in frames:
            dom = int(np.argmax(f.mean(axis=(0, 1))))
            v = np.zeros(8, dtype=np.float32)
            v[dom] = 1.0
            out.append(v)
        return np.vstack(out)

    monkeypatch.setattr("amverge.core.detection.ai_scene_detection.get_transnet_model", lambda _d: _ColorCutTransNet())
    monkeypatch.setattr("amverge.core.scenescout.embedding.embed_frames", fake_embed_frames)
    monkeypatch.setattr("amverge.core.scenescout.embedding.is_model_loaded", lambda: True)
    monkeypatch.setenv("AMVERGE_SCOUT_HWACCEL", "0")
    monkeypatch.setenv("AMVERGE_SCOUT_FUSED", "1")

    cache_dir = tmp_path / "cache"
    db_file = scoutdb.create_database("fused_e2e", root=tmp_path)
    out_scenes: list[tuple[int, int]] = []
    written = indexing.index_video(
        db_file,
        video_path,
        method=indexing.DETECTOR_AI,
        indexing_quality="balanced",
        batch_size=4,
        merge_short=True,
        scene_cache_dir=cache_dir,
        out_scenes=out_scenes,
        generate_thumbnails=True,
    )
    assert written == 2
    assert len(out_scenes) == 2
    assert len(list(cache_dir.glob("*_transnet_secs.npy"))) == 1
    assert len(list(cache_dir.glob("*_transnet_frames.npy"))) == 1

    with sqlite3.connect(str(db_file)) as conn:
        det = conn.execute("SELECT detector FROM preprocessing_configs LIMIT 1").fetchone()[0]
        assert det == "transnetv2"

    q_blue = np.zeros(8, dtype=np.float32)
    q_blue[2] = 1.0
    hits = scoutsearch.search(q_blue, SearchOptions(databases=[str(db_file)], include_thumbnails=True))
    assert hits[0].scene_index == 1
    assert hits[0].score > 0.99


def test_resized_cuvid_decoder_and_cpu_fallback(tmp_path, monkeypatch):
    import av
    from amverge.core.scenescout import decode, sampling

    video_path = tmp_path / "cuvid_10bit.mkv"
    rng = np.random.default_rng(31)
    base = rng.integers(30, 220, (720, 1280, 3), dtype=np.uint8)
    with av.open(str(video_path), "w") as out_c:
        st = out_c.add_stream("libx265", rate=24)
        st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p10le"
        st.options = {"preset": "ultrafast", "crf": "28", "log-level": "none", "x265-params": "keyint=24:min-keyint=24:no-scenecut=1"}
        for i in range(48):
            arr = np.roll(base, i * 4, axis=1)
            f = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p10le")
            for p in st.encode(f):
                out_c.mux(p)
        for p in st.encode():
            out_c.mux(p)

    # Disabled env var -> returns None
    monkeypatch.setenv("AMVERGE_SCOUT_HWACCEL", "0")
    with av.open(str(video_path), "r") as c:
        assert decode.ResizedCuvidDecoder.try_create(c.streams.video[0], 336, 192) is None
    monkeypatch.delenv("AMVERGE_SCOUT_HWACCEL", raising=False)

    # Run sparse adaptive sampling across both GOPs (exercises ResizedCuvidDecoder if CUDA present, else CPU)
    from amverge.core.scenescout.pooling import resolve_pooling_config

    bundles = sampling.sample_scene_frames_adaptive(
        video_path,
        [(0, 1000), (1000, 2000)],
        pooling_config=resolve_pooling_config("fast"),
        max_patches=256,
    )
    assert len(bundles) == 2
    assert bundles[0][3][0].shape[:2] == (192, 336)
    assert bundles[1][3][0].shape[:2] == (192, 336)


def test_default_window_batch_vram_budget(monkeypatch):
    import types
    import torch
    from amverge.core.detection.ai_scene_detection import _default_window_batch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: types.SimpleNamespace(total_memory=8 * 1024**3),
    )
    assert _default_window_batch("cuda") == 8

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
    )
    assert _default_window_batch("cuda") == 16
    assert _default_window_batch("mps") == 8
    assert _default_window_batch("cpu") == 4


def test_downsample_chunk_for_transnet_cpu_accuracy_and_shapes():
    from amverge.core.scenescout.fused_decode import _downsample_chunk_for_transnet

    empty = _downsample_chunk_for_transnet(np.empty((0, 192, 336, 3), dtype=np.uint8), "cuda")
    assert empty.shape == (0, 27, 48, 3)
    assert empty.dtype == np.uint8

    exact = np.full((3, 27, 48, 3), 77, dtype=np.uint8)
    assert np.array_equal(_downsample_chunk_for_transnet(exact, "cpu"), exact)

    const = np.full((4, 192, 336, 3), 123, dtype=np.uint8)
    const_out = _downsample_chunk_for_transnet(const, "cuda")
    assert const_out.shape == (4, 27, 48, 3)
    assert const_out.dtype == np.uint8
    assert np.all(const_out == 123)

    small = np.full((2, 16, 20, 3), 45, dtype=np.uint8)
    small_out = _downsample_chunk_for_transnet(small, "cpu")
    assert small_out.shape == (2, 27, 48, 3)
    assert np.all(small_out == 45)

    grad = np.broadcast_to(np.linspace(0, 255, 336, dtype=np.uint8)[None, None, :, None], (2, 192, 336, 3)).copy()
    grad_out = _downsample_chunk_for_transnet(grad, "cpu")
    assert grad_out.shape == (2, 27, 48, 3)
    assert np.all(np.diff(grad_out[0, 10, :, 0].astype(np.int16)) >= 0)


def test_adaptive_embedder_add_scene_propagates_error_without_deadlock(monkeypatch):
    import pytest
    from amverge.core.scenescout.indexing import _AdaptiveBackgroundEmbedder
    from amverge.core.scenescout.pooling import resolve_pooling_config

    def _boom(*_a, **_kw):
        raise RuntimeError("boom-embed")

    monkeypatch.setattr("amverge.core.scenescout.embedding.embed_frames", _boom)
    embedder = _AdaptiveBackgroundEmbedder(
        device="cpu",
        max_patches=256,
        batch_size=1,
        pooling_config=resolve_pooling_config("fast"),
        generate_thumbnails=False,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="boom-embed"):
        for idx in range(100):
            embedder.add_scene(idx, 500, [250], [frame], [10.0], [False])
        embedder.finish(100, lambda _d, _t: None)
    embedder.abandon()


def test_stream_detect_and_sample_clean_shutdown_on_callback_error(tmp_path, monkeypatch):
    import av
    import pytest
    from amverge.core.scenescout import fused_decode
    from amverge.core.scenescout.pooling import resolve_pooling_config

    video_path = tmp_path / "abort_test.mp4"
    rng = np.random.default_rng(17)
    frame_base = rng.integers(0, 80, (180, 320, 3), dtype=np.uint8)
    with av.open(str(video_path), "w") as c:
        st = c.add_stream("libx264", rate=24)
        st.width, st.height, st.pix_fmt = 320, 180, "yuv420p"
        st.options = {"crf": "18"}
        for idx in range(72):
            f = frame_base.copy()
            if idx >= 36:
                f[:, :, 2] += 150
            else:
                f[:, :, 0] += 150
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)

    class _ColorCutTransNet:
        def __call__(self, tensor):
            import torch

            blue_dom = tensor[..., 2].float().mean(dim=(2, 3)) > tensor[..., 0].float().mean(dim=(2, 3))
            logits = torch.full(blue_dom.shape, -5.0, dtype=torch.float32, device=tensor.device)
            prev = torch.cat([blue_dom[:, :1], blue_dom[:, :-1]], dim=1)
            logits[blue_dom & (~prev)] = 5.0
            return logits.unsqueeze(-1), None

    def _abort_callback(*_args):
        raise RuntimeError("abort-callback")

    monkeypatch.setenv("AMVERGE_SCOUT_HWACCEL", "0")
    with pytest.raises(RuntimeError, match="abort-callback"):
        fused_decode.stream_detect_and_sample(
            video_path,
            pooling_config=resolve_pooling_config("fast"),
            transnet_model=_ColorCutTransNet(),
            device="cpu",
            chunk_frames=16,
            on_scene_ready=_abort_callback,
        )


def test_stream_detect_and_sample_never_drops_eof_when_queue_full(tmp_path, monkeypatch):
    import time
    import av
    from amverge.core.scenescout import fused_decode
    from amverge.core.scenescout.pooling import resolve_pooling_config

    video_path = tmp_path / "eof_full_queue.mp4"
    rng = np.random.default_rng(23)
    base = rng.integers(0, 80, (180, 320, 3), dtype=np.uint8)
    with av.open(str(video_path), "w") as c:
        st = c.add_stream("libx264", rate=24)
        st.width, st.height, st.pix_fmt = 320, 180, "yuv420p"
        st.options = {"crf": "18"}
        for idx in range(64):
            f = base.copy()
            if idx >= 32:
                f[:, :, 2] += 150
            else:
                f[:, :, 0] += 150
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)

    class _SlowFirstCallTransNet:
        def __init__(self):
            self.calls = 0

        def __call__(self, tensor):
            import torch

            if self.calls == 0:
                time.sleep(0.75)
            self.calls += 1
            blue_dom = tensor[..., 2].float().mean(dim=(2, 3)) > tensor[..., 0].float().mean(dim=(2, 3))
            logits = torch.full(blue_dom.shape, -5.0, dtype=torch.float32, device=tensor.device)
            prev = torch.cat([blue_dom[:, :1], blue_dom[:, :-1]], dim=1)
            logits[blue_dom & (~prev)] = 5.0
            return logits.unsqueeze(-1), None

    monkeypatch.setenv("AMVERGE_SCOUT_HWACCEL", "0")
    emitted: list[int] = []
    res = fused_decode.stream_detect_and_sample(
        video_path,
        pooling_config=resolve_pooling_config("fast"),
        transnet_model=_SlowFirstCallTransNet(),
        device="cpu",
        chunk_frames=4,
        on_scene_ready=lambda s_idx, *_rest: emitted.append(s_idx),
    )
    assert res is not None
    assert len(res[0]) == 2
    assert emitted == [0, 1]


def test_stream_detect_and_sample_raises_on_ffmpeg_stall(tmp_path, monkeypatch):
    import threading
    import pytest
    from amverge.core.scenescout import fused_decode
    from amverge.core.scenescout.pooling import resolve_pooling_config

    stop_event = threading.Event()
    first_frame = np.zeros((192, 336, 3), dtype=np.uint8).tobytes()

    class _StallingStdout:
        def read(self, _n: int) -> bytes:
            stop_event.wait(timeout=10.0)
            return b""

        def close(self) -> None:
            stop_event.set()

    class _StallingProc:
        def __init__(self):
            self.stdout = _StallingStdout()
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True
            stop_event.set()

        def kill(self) -> None:
            self.terminated = True
            stop_event.set()

        def wait(self, timeout=None) -> int:
            return 0

    proc = _StallingProc()

    class _DummyTransNet:
        def __call__(self, tensor):
            import torch

            return torch.zeros((*tensor.shape[:2], 1), dtype=torch.float32, device=tensor.device), None

    monkeypatch.setattr(
        fused_decode,
        "_open_scaled_ffmpeg_stream",
        lambda *_a, **_kw: ("cpu", proc, first_frame),
    )
    with pytest.raises(TimeoutError, match="stalled"):
        fused_decode.stream_detect_and_sample(
            tmp_path / "dummy.mkv",
            pooling_config=resolve_pooling_config("fast"),
            transnet_model=_DummyTransNet(),
            device="cpu",
            width=336,
            height=192,
            fps=24.0,
            codec="hevc",
            chunk_frames=1,
            stall_timeout_sec=0.4,
        )
    assert proc.terminated is True


def test_transnet_scenes_to_seconds_with_pts_vfr_and_fallback():
    from amverge.core.video.scene_utils import transnet_scenes_to_seconds_with_pts

    # 30 frames at 30fps (0.0 .. 0.966667s) followed by 24 frames at 24fps (1.000 .. 1.958333s)
    pts_30 = np.arange(30, dtype=np.float64) / 30.0
    pts_24 = 1.0 + np.arange(24, dtype=np.float64) / 24.0
    frame_pts = np.concatenate([pts_30, pts_24])
    scenes_frames = np.array([[0, 29], [30, 53]], dtype=np.int32)

    secs = transnet_scenes_to_seconds_with_pts(
        scenes_frames,
        24.0,
        frame_pts=frame_pts,
        duration_sec=2.0,
        total_frames=len(frame_pts),
    )
    assert secs.shape == (2, 2)
    assert secs[0, 0] == 0.0
    assert abs(secs[0, 1] - 1.0) < 1e-6
    assert abs(secs[1, 0] - 1.0) < 1e-6
    assert abs(secs[1, 1] - 2.0) < 1e-6

    # Mismatched total_frames (>2 frames off) safely falls back to CFR fps division
    fallback = transnet_scenes_to_seconds_with_pts(
        np.array([[0, 23]], dtype=np.int32),
        24.0,
        frame_pts=frame_pts,
        total_frames=len(frame_pts) + 10,
    )
    assert abs(fallback[0, 1] - 1.0) < 1e-6


def test_transnet_ffmpeg_commands_use_passthrough_fps_mode(tmp_path):
    from amverge.core.detection.ai_scene_detection import _transnet_ffmpeg_candidates
    from amverge.core.scenescout.fused_decode import _scaled_ffmpeg_candidates

    for _lbl, cmd in _transnet_ffmpeg_candidates(tmp_path / "x.mkv", "hevc", "cuda"):
        idx = cmd.index("-fps_mode")
        assert cmd[idx + 1] == "passthrough"

    for _lbl, cmd in _scaled_ffmpeg_candidates(tmp_path / "x.mkv", "hevc", "cuda", 336, 192):
        idx = cmd.index("-fps_mode")
        assert cmd[idx + 1] == "passthrough"


def test_vfr_mkv_probe_and_fused_detect_preserve_exact_pts(tmp_path, monkeypatch):
    import av
    import torch
    from fractions import Fraction
    from amverge.core.scenescout import fused_decode
    from amverge.core.scenescout.pooling import resolve_pooling_config
    from amverge.core.video.probe_utils import probe_video_frame_pts

    vfr_path = tmp_path / "vfr_anime.mkv"
    # Build a real VFR MKV with 1/1000 timebase:
    # 30 red frames @ 30fps (0..1000ms), 24 blue frames @ 24fps (1000..2000ms), 24 green frames @ 24fps (2000..3000ms)
    with av.open(str(vfr_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = 64
        stream.height = 36
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)

        specs = [
            (30, 1000.0 / 30.0, 0.0, (230, 20, 20)),
            (24, 1000.0 / 24.0, 1000.0, (20, 20, 230)),
            (24, 1000.0 / 24.0, 2000.0, (20, 230, 20)),
        ]
        for count, step_ms, base_ms, rgb in specs:
            for k in range(count):
                arr = np.full((36, 64, 3), rgb, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                frame.pts = int(round(base_ms + k * step_ms))
                frame.time_base = Fraction(1, 1000)
                for pkt in stream.encode(frame):
                    container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    pts = probe_video_frame_pts(vfr_path)
    assert len(pts) == 78
    assert abs(pts[30] - 1.0) <= 0.002
    assert abs(pts[54] - 2.0) <= 0.002

    class _ColorCutTransNet:
        def __call__(self, tensor):
            rgb = tensor.float().mean(dim=(2, 3))
            diff = (rgb[:, 1:, :] - rgb[:, :-1, :]).abs().sum(dim=-1)
            logits = torch.full(tensor.shape[:2], -5.0, dtype=torch.float32, device=tensor.device)
            logits[:, :-1][diff > 40.0] = 5.0
            return logits.unsqueeze(-1), None

    monkeypatch.setenv("AMVERGE_SCOUT_HWACCEL", "0")
    res = fused_decode.stream_detect_and_sample(
        vfr_path,
        pooling_config=resolve_pooling_config("fast"),
        transnet_model=_ColorCutTransNet(),
        device="cpu",
        chunk_frames=16,
    )
    assert res is not None
    emitted_ms, raw_secs, raw_frames = res
    assert raw_frames.tolist() == [[0, 29], [30, 53], [54, 77]]
    assert abs(raw_secs[0, 1] - 1.0) <= 0.002
    assert abs(raw_secs[1, 0] - 1.0) <= 0.002
    assert abs(raw_secs[1, 1] - 2.0) <= 0.002
    assert abs(raw_secs[2, 0] - 2.0) <= 0.002
    assert abs(emitted_ms[0][1] - 1000) <= 2
    assert abs(emitted_ms[1][1] - 2000) <= 2


def test_smart_cut_encode_segment_vfr_preserves_exact_frames(tmp_path):
    import av
    from fractions import Fraction
    from amverge.core.cutting.smart_cut import _encode_segment
    from amverge.core.video.probe_utils import probe_video_frame_pts

    vfr_path = tmp_path / "vfr_cut.mkv"
    with av.open(str(vfr_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = 64
        stream.height = 36
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        specs = [
            (31, 1000.0 / 30.0, 0.0, (230, 20, 20)),
            (24, 1000.0 / 24.0, 31 * (1000.0 / 30.0), (20, 20, 230)),
            (24, 1000.0 / 24.0, 31 * (1000.0 / 30.0) + 1000.0, (20, 230, 20)),
        ]
        for count, step_ms, base_ms, rgb in specs:
            for k in range(count):
                arr = np.full((36, 64, 3), rgb, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                frame.pts = int(round(base_ms + k * step_ms))
                frame.time_base = Fraction(1, 1000)
                for pkt in stream.encode(frame):
                    container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    pts = probe_video_frame_pts(vfr_path)
    expected_specs = [
        (0, 31, 0),    # red channel dominant
        (31, 55, 2),   # blue channel dominant
        (55, 79, 1),   # green channel dominant
    ]
    for idx, (sf, ef, dom_ch) in enumerate(expected_specs):
        out_mp4 = tmp_path / f"scene_{idx:04d}.mp4"
        s_sec = float(pts[sf])
        e_sec = float(pts[ef]) if ef < len(pts) else float(pts[-1]) + 1.0 / 24.0
        _encode_segment(vfr_path, s_sec, e_sec, out_mp4, use_cuda=False)
        with av.open(str(out_mp4)) as c:
            decoded = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        assert len(decoded) == ef - sf
        for f in (decoded[0], decoded[-1]):
            mean_rgb = f.mean(axis=(0, 1))
            assert int(np.argmax(mean_rgb)) == dom_ch
