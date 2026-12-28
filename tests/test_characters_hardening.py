from __future__ import annotations

import io
import json
import math
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from amverge.cli import app
from amverge.core.characters import anilist, detector, scanner, tagger
from amverge.core.characters.cluster import ClusterParams, TrackInput, cluster_tracks
from amverge.core.characters.detector import Det, create_ort_session, select_providers
from amverge.core.characters.embedder import EMBED_DIM, DinoReIdEmbedder
from amverge.core.characters.registry import CHARACTER_REGISTRY
from amverge.core.characters.scanner import (
    SequentialVideoReader,
    _normalize_nelux_frames,
    detect_compute_budget,
    scan_episodes,
)
from amverge.core.characters.store import CharacterStore

runner = CliRunner()


def _basis(axis: int, dim: int = 32) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[axis] = 1.0
    return v


def _blend(a: int, b: int, cos: float, dim: int = 32) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[a] = cos
    v[b] = math.sqrt(max(0.0, 1.0 - cos * cos))
    return v


# ---------------------------------------------------------------------------
# 1. Transactional scan, abort preservation & rename/pin survival (VC-P0-18)
# ---------------------------------------------------------------------------


def test_failed_rescan_preserves_existing_db_and_cleans_staging(tmp_path: Path):
    db = tmp_path / "chars.db"
    thumbs = tmp_path / "thumbs"

    frame_rgb = np.full((360, 640, 3), 140, dtype=np.uint8)
    input_data = {
        "episodes": [
            {
                "episodeId": "ep1",
                "episodeName": "Ep 1",
                "sourcePath": "",
                "scenes": [
                    {"clipId": "c1", "startSec": 0.0, "endSec": 3.0},
                    {"clipId": "c2", "startSec": 5.0, "endSec": 8.0},
                ],
            }
        ]
    }

    class _GoodDet:
        def detect(self, _rgb):
            return [Det(bbox=(200.0, 60.0, 320.0, 200.0), score=0.95)]

    class _GoodEmb:
        def embed_crops(self, crops):
            return [(_basis(0, EMBED_DIM), 380.0) for _ in crops]

    def _good_reader(_path, timestamps):
        return [(int(round(t * 24)), frame_rgb) for t in timestamps], 24.0

    # initial scan + user rename
    first = scan_episodes(
        input_data,
        db_path=db,
        thumbs_dir=thumbs,
        detector=_GoodDet(),
        embedder=_GoodEmb(),
        frame_reader=_good_reader,
    )
    assert len(first["characters"]) == 1
    cid = first["characters"][0]["id"]
    with CharacterStore(db) as store:
        store.rename_character(cid, "Frieren")

    # second scan crashes mid-way after writing a live preview
    calls = 0

    def _crashing_reader(_path, timestamps):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated OOM during decode")
        return [(int(round(t * 24)), frame_rgb) for t in timestamps], 24.0

    with pytest.raises(RuntimeError, match="simulated OOM"):
        scan_episodes(
            input_data,
            db_path=db,
            thumbs_dir=thumbs,
            detector=_GoodDet(),
            embedder=_GoodEmb(),
            frame_reader=_crashing_reader,
            preview_cb=lambda _p: None,
        )

    # original db and user rename remain completely intact
    with CharacterStore(db) as store:
        clusters = store.build_character_clusters()
        assert len(clusters) == 1
        assert clusters[0]["name"] == "Frieren"
        assert clusters[0]["sceneCount"] == 2
    assert list(tmp_path.glob("*.tmp.db*")) == []
    assert list(thumbs.glob("_live_*.webp")) == []


def test_successful_rescan_preserves_user_renames_and_pins(tmp_path: Path):
    db = tmp_path / "rescan.db"
    thumbs = tmp_path / "thumbs"
    frame_a = np.full((360, 640, 3), (200, 30, 30), dtype=np.uint8)
    frame_b = np.full((360, 640, 3), (30, 30, 200), dtype=np.uint8)

    # two distinct visual looks that the user merges into one character and renames
    input_data = {
        "episodes": [
            {
                "episodeId": "ep1",
                "episodeName": "Ep 1",
                "sourcePath": "",
                "scenes": [
                    {"clipId": "c1", "startSec": 0.0, "endSec": 3.0},
                    {"clipId": "c2", "startSec": 4.0, "endSec": 7.0},
                    {"clipId": "c3", "startSec": 8.0, "endSec": 11.0},
                    {"clipId": "c4", "startSec": 12.0, "endSec": 15.0},
                ],
            }
        ]
    }

    class _Det:
        def detect(self, _rgb):
            return [Det(bbox=(200.0, 60.0, 320.0, 200.0), score=0.95)]

    class _Emb:
        def embed_crops(self, crops):
            out = []
            for c in crops:
                is_red = int(c[c.shape[0] // 2, c.shape[1] // 2, 0]) > 150
                out.append((_basis(0 if is_red else 5, EMBED_DIM), 390.0))
            return out

    def _reader(_path, timestamps):
        frame = frame_a if timestamps[0] < 7.5 else frame_b
        return [(int(round(t * 24)), frame) for t in timestamps], 24.0

    first = scan_episodes(
        input_data, db_path=db, thumbs_dir=thumbs, detector=_Det(), embedder=_Emb(), frame_reader=_reader
    )
    assert len(first["characters"]) == 2
    c1_id = first["characters"][0]["id"]
    c2_id = first["characters"][1]["id"]

    with CharacterStore(db) as store:
        store.rename_character(c1_id, "Fern")
        store.merge_characters(c1_id, [c2_id])

    # rescan carries both the pin (keeping the two orthogonal looks merged) and the rename
    second = scan_episodes(
        input_data, db_path=db, thumbs_dir=thumbs, detector=_Det(), embedder=_Emb(), frame_reader=_reader
    )
    assert len(second["characters"]) == 1
    assert second["characters"][0]["name"] == "Fern"
    assert second["characters"][0]["sceneCount"] == 4


def test_delete_characters_rebuilds_solo_flags(tmp_path: Path):
    db = tmp_path / "solo.db"
    with CharacterStore(db) as store:
        store.upsert_episode("ep1", "Ep 1", "/ep1.mkv")
        sk = store.upsert_scene("ep1", "c1", 0.0, 3.0)
        t1 = store.insert_track(sk, "ep1", 0, 72, [0, 24], 2, 0.9, 0.25, _basis(0))
        t2 = store.insert_track(sk, "ep1", 0, 72, [0, 24], 2, 0.8, 0.20, _basis(1))
        store.upsert_character("char_001", "A", None, _basis(0))
        store.upsert_character("char_002", "B", None, _basis(1))
        store.set_track_assignment(t1, "char_001", "auto", 1.0)
        store.set_track_assignment(t2, "char_002", "auto", 1.0)
        store.conn.commit()
        store.rebuild_scene_characters()

        before = store.build_character_clusters()
        assert before[0]["scenes"][0]["solo"] is False

        after = store.delete_characters(["char_002"])
        assert len(after) == 1
        assert after[0]["scenes"][0]["solo"] is True


# ---------------------------------------------------------------------------
# 2. Nelux 10-bit uint16 scaling, PyAV drain, ROCm/codec gate & leak (VC-P0-19)
# ---------------------------------------------------------------------------


def test_normalize_nelux_10bit_uint16_preserves_midtones_instead_of_all_white():
    # full-range uint16 (0..65535) as returned by Nelux for 10-bit HEVC/AV1
    raw = np.array([[[0, 512, 32768], [16384, 49152, 65280]]], dtype=np.uint16)
    norm = _normalize_nelux_frames(raw)
    assert norm.dtype == np.uint8
    assert norm[0, 0].tolist() == [0, 2, 128]
    assert norm[0, 1].tolist() == [64, 192, 255]

    # SequentialVideoReader.read with a mocked Nelux reader returning uint16 batch
    reader = SequentialVideoReader("/fake/10bit.mkv")
    reader.fps = 24.0
    reader._nelux_total = 100
    gray_u16 = np.full((1, 3, 64, 64), 32768, dtype=np.uint16)
    reader._nelux = SimpleNamespace(get_batch=lambda _indices: gray_u16)

    frames, fps = reader.read([1.0])
    assert fps == 24.0
    assert len(frames) == 1
    assert frames[0][1].dtype == np.uint8
    assert int(frames[0][1].mean()) == 128


def test_pyav_drains_decoder_before_close():
    events: list[str] = []

    class _FakeCodecCtx:
        def decode(self, pkt):
            assert pkt is None
            events.append("drain")
            return []

    class _FakeStream:
        def __init__(self):
            self.codec_context = _FakeCodecCtx()
            self.thread_type = None
            self.thread_count = 1
            self.average_rate = 24
            self.time_base = 1.0 / 24.0
            self.start_time = 24  # 1.0s MPEG-TS offset

    class _FakeFrame:
        def __init__(self, pts):
            self.pts = pts
            self.width = 64
            self.height = 64

        def reformat(self, width, height, format):
            return SimpleNamespace(to_ndarray=lambda: np.zeros((height, width, 3), dtype=np.uint8))

    class _FakeContainer:
        def __init__(self):
            self.stream = _FakeStream()
            self.streams = SimpleNamespace(video=[self.stream])
            self.seeks: list[int] = []

        def seek(self, pts, stream=None, any_frame=False, backward=True):
            self.seeks.append(pts)

        def decode(self, stream):
            # emit frames starting at 1.0s (pts=24) -> 0.0s relative after start_time subtraction
            yield _FakeFrame(24)
            yield _FakeFrame(48)

        def close(self):
            events.append("close")

    fake_container = _FakeContainer()
    fake_av = SimpleNamespace(open=lambda _p: fake_container)

    with patch.dict(sys.modules, {"av": fake_av}):
        frames, fps = scanner._read_frames_pyav("/fake/stream.ts", [0.0])

    assert fps == 24.0
    assert len(frames) == 1
    assert frames[0][0] == 0
    # seek included the +1.0s MPEG-TS start_time offset
    assert fake_container.seeks == [24]
    assert events == ["drain", "close"]

    # SequentialVideoReader.close() also drains before closing
    events.clear()
    sr = SequentialVideoReader("/fake/stream.ts")
    sr._container = fake_container
    sr._stream = fake_container.stream
    sr.close()
    assert events == ["drain", "close"]


def test_try_open_nelux_respects_nvidia_gate_and_closes_probe_reader():
    closed_readers: list[str] = []

    class _FakeVideoReader:
        calls = 0

        def __init__(self, path, **kwargs):
            _FakeVideoReader.calls += 1
            self.tag = f"reader-{_FakeVideoReader.calls}"
            self.width = 1920
            self.height = 1080
            self.fps = 24.0
            self.total_frames = 240
            self.kwargs = kwargs

        def close(self):
            closed_readers.append(self.tag)

    # 1. Blocked on ROCm / CPU profiles (is_nvidia=False)
    rocm_profile = SimpleNamespace(is_nvidia=False)
    sr = SequentialVideoReader("/fake/ep.mkv")
    with patch("amverge.core.infra.hardware.detect_hardware_profile", return_value=rocm_profile):
        assert sr._try_open_nelux() is False

    # 2. On NVIDIA with resize needed, probe_reader is explicitly closed before opening resized reader
    nv_profile = SimpleNamespace(is_nvidia=True)
    _FakeVideoReader.calls = 0
    closed_readers.clear()
    sr2 = SequentialVideoReader("/fake/ep.mkv")
    with patch("amverge.core.infra.hardware.detect_hardware_profile", return_value=nv_profile), patch.object(
        scanner, "_probe_nvdec_compatible", return_value=True
    ), patch(
        "amverge.core.detection.nelux_runtime._get_nelux_video_reader", return_value=_FakeVideoReader
    ):
        assert sr2._try_open_nelux() is True
    assert closed_readers == ["reader-1"]
    sr2.close()
    assert closed_readers == ["reader-1", "reader-2"]


def test_sequential_reader_resets_exhausted_decoder_on_eof():
    class _FakeFrame:
        def __init__(self, pts):
            self.pts = pts
            self.width = 64
            self.height = 64

        def reformat(self, width, height, format):
            return SimpleNamespace(to_ndarray=lambda: np.full((height, width, 3), pts_val(self.pts), dtype=np.uint8))

    def pts_val(p):
        return int(p) % 255

    class _FakeContainer:
        def __init__(self):
            self.seeks = 0
            self.stream = SimpleNamespace(
                codec_context=SimpleNamespace(decode=lambda _: []),
                time_base=1.0,
                start_time=0,
            )

        def seek(self, pts, stream=None, any_frame=False, backward=True):
            self.seeks += 1

        def decode(self, stream):
            # only yields a frame at t=5.0s; asking for t=10.0s reaches EOF
            yield _FakeFrame(5)

        def close(self):
            pass

    sr = SequentialVideoReader("/fake/ep.mkv")
    sr._container = _FakeContainer()
    sr._stream = sr._container.stream
    sr.fps = 24.0
    sr._time_base = 1.0
    sr._decoder = sr._container.decode(sr._stream)
    sr._last_ts = 0.0

    # request timestamp past EOF -> loop finishes without hitting target, clearing _decoder
    sr.read([10.0])
    assert sr._decoder is None

    # next read re-seeks instead of reading from an exhausted generator
    frames, _ = sr.read([5.0])
    assert len(frames) == 1
    assert sr._container.seeks >= 1


# ---------------------------------------------------------------------------
# 3. Providers, compute budget, masked characters, DINOv2 AniList, CLI (CLI-P1-06)
# ---------------------------------------------------------------------------


def test_select_providers_honors_env_rocm_and_session_falls_back_to_cpu(monkeypatch):
    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    monkeypatch.setenv("AMVERGE_AI_DEVICE", "cpu")
    assert select_providers() == ["CPUExecutionProvider"]

    # Windows AMD (AMVERGE_AI_DEVICE=rocm:0 with onnxruntime-directml) falls through to DirectML, not CPU
    fake_ort.get_available_providers.return_value = ["DmlExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setenv("AMVERGE_AI_DEVICE", "rocm:0")
    assert select_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]

    # Linux ROCm (ROCMExecutionProvider present) prefers ROCm over DirectML
    fake_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_providers() == ["ROCMExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.delenv("AMVERGE_AI_DEVICE", raising=False)
    providers = select_providers()
    assert providers.index("ROCMExecutionProvider") < providers.index("DmlExecutionProvider")
    assert providers[-1] == "CPUExecutionProvider"

    # GPU session creation failure falls back cleanly to CPUExecutionProvider
    calls: list[list[str]] = []

    def _fake_session(model_path, sess_options=None, providers=None):
        calls.append(list(providers))
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError("GPU EP init failed")
        return "cpu-session"

    fake_ort.InferenceSession.side_effect = _fake_session
    sess = create_ort_session("/model.onnx", ["CUDAExecutionProvider", "CPUExecutionProvider"], object())
    assert sess == "cpu-session"
    assert calls == [["CUDAExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]


def test_detect_compute_budget_handles_coreml_rocm_and_onnx_only_cuda():
    with patch.object(scanner, "_detect_system_ram_gb", return_value=32.0), patch.object(
        scanner, "_detect_vram_gb", return_value=None
    ):
        coreml_b = detect_compute_budget(["CoreMLExecutionProvider", "CPUExecutionProvider"])
        assert coreml_b.device == "coreml"
        assert coreml_b.yolo_batch_size >= 4

        cuda_onnx_b = detect_compute_budget(["CUDAExecutionProvider", "CPUExecutionProvider"])
        assert cuda_onnx_b.device == "cuda"
        assert cuda_onnx_b.yolo_batch_size >= 4

        rocm_b = detect_compute_budget(["ROCMExecutionProvider", "CPUExecutionProvider"])
        assert rocm_b.device == "rocm"
        assert rocm_b.yolo_batch_size >= 4


def test_masked_character_clusters_even_when_other_tracks_have_faces():
    face_emb = _basis(0)
    masked_emb = _basis(5)
    tracks = [
        TrackInput(1, "ep1", "ep1::s1", 0, 20, [0, 6], face_emb, quality=0.85, dets=3, has_face=True),
        TrackInput(2, "ep1", "ep1::s2", 30, 50, [30, 36], face_emb, quality=0.82, dets=3, has_face=True),
        # masked character: has_face=False, clear multi-det tracks
        TrackInput(3, "ep1", "ep1::s3", 60, 80, [60, 66], masked_emb, quality=0.70, dets=3, has_face=False),
        TrackInput(4, "ep1", "ep1::s4", 90, 110, [90, 96], masked_emb, quality=0.68, dets=3, has_face=False),
    ]
    res = cluster_tracks(tracks, ClusterParams(min_tracks=2))
    assert len(res.clusters) == 2
    assert res.assignments[2].cluster_idx is not None
    assert res.assignments[2].cluster_idx == res.assignments[3].cluster_idx
    assert res.assignments[2].cluster_idx != res.assignments[0].cluster_idx


def test_fast_mode_short_consecutive_scenes_do_not_collide_frames(tmp_path: Path):
    db = tmp_path / "short.db"
    thumbs = tmp_path / "thumbs"
    frame_rgb = np.full((360, 640, 3), 150, dtype=np.uint8)

    # four consecutive 0.12s scenes (~3 frames each at 24fps): old `base_frame + sample_idx` collided across scenes
    input_data = {
        "episodes": [
            {
                "episodeId": "ep1",
                "episodeName": "Ep 1",
                "sourcePath": "",
                "scenes": [
                    {"clipId": "c1", "startSec": 0.00, "endSec": 0.125},
                    {"clipId": "c2", "startSec": 0.125, "endSec": 0.250},
                    {"clipId": "c3", "startSec": 0.250, "endSec": 0.375},
                    {"clipId": "c4", "startSec": 0.375, "endSec": 0.500},
                ],
            }
        ]
    }

    class _Det:
        def detect(self, _rgb):
            return [Det(bbox=(200.0, 60.0, 320.0, 200.0), score=0.95)]

    class _Emb:
        def embed_crops(self, crops):
            return [(_basis(0, EMBED_DIM), 390.0) for _ in crops]

    def _reader(_path, timestamps):
        return [(int(round(t * 24)), frame_rgb) for t in timestamps], 24.0

    res = scan_episodes(
        input_data,
        db_path=db,
        thumbs_dir=thumbs,
        mode="fast",
        detector=_Det(),
        embedder=_Emb(),
        frame_reader=_reader,
    )
    # same character across all 4 short scenes must unify into 1 cluster with no false cannot-link split
    assert len(res["characters"]) == 1
    assert res["characters"][0]["sceneCount"] == 4


def test_anilist_suggest_names_uses_dinov2_for_dinov2_db_and_rejects_non_https_portraits(tmp_path: Path):
    db = tmp_path / "dino.db"
    with CharacterStore(db) as store:
        store.set_metadata("embedder_name", "dinov2")
        store.upsert_character("char_001", "Character 1", None, _basis(0, 16))
        store.conn.commit()

    used: list[str] = []

    class _FakeDino:
        def __init__(self):
            used.append("dinov2")

        def embed_crops(self, crops):
            return [(_basis(0, 16), 1.0) for _ in crops]

    def _forbid_ccip(*_args, **_kwargs):
        raise AssertionError("CCIP must not be loaded for a dinov2 database")

    fake_crop = np.zeros((384, 384, 3), dtype=np.uint8)
    with patch.object(anilist, "DinoReIdEmbedder", _FakeDino), patch.object(
        anilist, "CcipEmbedder", side_effect=_forbid_ccip
    ):
        suggestions = anilist.suggest_names(
            str(db),
            "Frieren",
            cast_fetcher=lambda _t: [{"name": "Frieren", "portraitUrl": "https://img/frieren.jpg"}],
            portrait_loader=lambda _u: fake_crop,
        )

    assert used == ["dinov2"]
    assert len(suggestions) == 1
    assert suggestions[0]["suggestedName"] == "Frieren"

    # non-https portrait URLs must be rejected without invoking urlopen
    with patch("urllib.request.urlopen", side_effect=AssertionError("must not fetch non-https URL")):
        assert anilist._download_portrait_crop("file:///etc/passwd") is None
        assert anilist._download_portrait_crop("http://example.com/p.jpg") is None


def test_cli_missing_db_does_not_create_empty_file_and_emits_json_errors(tmp_path: Path):
    missing_db = tmp_path / "nonexistent.db"

    for args in (
        ["characters", "list", "--db", str(missing_db), "--json"],
        ["characters", "merge", "--db", str(missing_db), "--target", "c1", "--sources", "c2", "--json"],
        ["characters", "rename", "--db", str(missing_db), "--id", "c1", "--name", "X", "--json"],
        ["characters", "delete", "--db", str(missing_db), "--ids", "c1", "--json"],
        ["characters", "suggest-names", "--db", str(missing_db), "--anime", "Frieren", "--json"],
        ["characters", "auto-name", "--db", str(missing_db), "--json"],
    ):
        res = runner.invoke(app, args)
        assert res.exit_code == 1, args
        payload = json.loads(res.stdout)
        assert "error" in payload
        assert not missing_db.exists(), f"{args} unexpectedly created empty DB"

    # suggest-names --json catches runtime errors cleanly
    real_db = tmp_path / "real.db"
    with CharacterStore(real_db):
        pass
    with patch("amverge.core.characters.anilist.suggest_names", side_effect=RuntimeError("boom")):
        res = runner.invoke(app, ["characters", "suggest-names", "--db", str(real_db), "--anime", "X", "--json"])
    assert res.exit_code == 1
    assert json.loads(res.stdout) == {"error": "boom"}

    # scan --ipc flattens multiline exceptions into a single ERROR| line
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps({"episodes": []}), encoding="utf-8")
    with patch("amverge.core.characters.scanner.scan_episodes", side_effect=RuntimeError("line1\nline2")):
        res_ipc = runner.invoke(
            app,
            [
                "characters", "scan",
                "--input-json", str(inp),
                "--db", str(tmp_path / "ipc.db"),
                "--thumbs-dir", str(tmp_path / "thumbs"),
                "--ipc",
            ],
        )
    assert res_ipc.exit_code == 1
    err_lines = [ln for ln in res_ipc.stdout.splitlines() if ln.strip()]
    assert err_lines == ["ERROR|line1 line2"]


def test_anime_face_hash_pinned_and_tagger_skips_corrupt_thumbnail(tmp_path: Path):
    face_entry = CHARACTER_REGISTRY["anime-face-v14s"]
    assert face_entry["hash"] == "403b5bc93b6ff789b7d183418df4a1364049bac00c24acd927604a7ff6891483"
    assert "/resolve/main/" not in face_entry["url"]

    bad_thumb = tmp_path / "corrupt.webp"
    bad_thumb.write_bytes(b"not-a-valid-image")
    db = tmp_path / "corrupt_thumb.db"
    with CharacterStore(db) as store:
        store.upsert_character("char_001", "Character 1", str(bad_thumb), _basis(0, 16))
        store.conn.commit()

    fake_tagger = MagicMock()
    fake_tagger.predict_character.side_effect = OSError("cannot identify image file")
    assert tagger.auto_name_characters(str(db), tagger=fake_tagger) == []


def test_probe_nvdec_rejects_10bit_h264_and_allows_10bit_hevc():
    def _make_av(codec_name: str, pix_fmt: str, bits: int = 8):
        cctx = SimpleNamespace(name=codec_name, pix_fmt=pix_fmt, bits_per_raw_sample=bits)
        stream = SimpleNamespace(codec_context=cctx)
        container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), close=lambda: None)
        return SimpleNamespace(open=lambda _p: container)

    with patch.dict(sys.modules, {"av": _make_av("h264", "yuv420p10le", 10)}):
        assert scanner._probe_nvdec_compatible("/fake/hi10p.mkv") is False
    with patch.dict(sys.modules, {"av": _make_av("hevc", "yuv420p10le", 10)}):
        assert scanner._probe_nvdec_compatible("/fake/hevc10.mkv") is True
    with patch.dict(sys.modules, {"av": _make_av("prores", "yuv422p10le", 10)}):
        assert scanner._probe_nvdec_compatible("/fake/prores.mov") is False


def test_dino_reid_embedder_uses_hardware_profile_for_device_and_dtype(monkeypatch):
    moved: dict[str, object] = {}

    class _FakeModel:
        def to(self, device=None, dtype=None):
            moved["device"] = device
            moved["dtype"] = dtype
            return self

        def eval(self):
            return self

    fake_torch = SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        set_num_threads=lambda _n: None,
    )
    fake_transformers = SimpleNamespace(
        AutoImageProcessor=SimpleNamespace(),
        AutoModel=SimpleNamespace(),
    )
    pascal_profile = SimpleNamespace(
        backend="cuda",
        torch_device="cuda:1",
        embed_dtype_name="float32",
    )
    activated: list[str] = []

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with patch("amverge.core.infra.hardware.detect_hardware_profile", return_value=pascal_profile), patch(
        "amverge.core.infra.hardware.resolve_torch_dtype", return_value="fp32"
    ), patch(
        "amverge.core.infra.hardware.set_active_torch_device", side_effect=lambda d: activated.append(d)
    ), patch(
        "amverge.core.characters.embedder._load_dino_reid_pretrained", return_value=("proc", _FakeModel())
    ):
        emb = DinoReIdEmbedder()

    assert emb.device == "cuda:1"
    assert activated == ["cuda:1"]
    assert moved == {"device": "cuda:1", "dtype": "fp32"}


def test_rescan_renamed_char_002_sorting_first_never_collides_or_overwrites(tmp_path: Path):
    db = tmp_path / "collide.db"
    thumbs = tmp_path / "thumbs"
    red_frame = np.full((360, 640, 3), (220, 30, 30), dtype=np.uint8)
    blue_frame = np.full((360, 640, 3), (30, 30, 220), dtype=np.uint8)

    class _Det:
        def detect(self, _rgb):
            return [Det(bbox=(200.0, 60.0, 320.0, 200.0), score=0.95)]

    class _Emb:
        def embed_crops(self, crops):
            out = []
            for c in crops:
                is_red = int(c[c.shape[0] // 2, c.shape[1] // 2, 0]) > 150
                out.append((_basis(0 if is_red else 5, EMBED_DIM), 390.0))
            return out

    # Scan 1: red has 3 scenes -> char_001 (unnamed), blue has 2 scenes -> char_002
    scan1_input = {
        "episodes": [{
            "episodeId": "ep1",
            "episodeName": "Ep 1",
            "sourcePath": "",
            "scenes": [
                {"clipId": f"r{i}", "startSec": float(i * 4), "endSec": float(i * 4 + 3)} for i in range(3)
            ] + [
                {"clipId": f"b{i}", "startSec": float(20 + i * 4), "endSec": float(20 + i * 4 + 3)} for i in range(2)
            ],
        }]
    }

    def _reader1(_path, timestamps):
        frame = red_frame if timestamps[0] < 18.0 else blue_frame
        return [(int(round(t * 24)), frame) for t in timestamps], 24.0

    first = scan_episodes(
        scan1_input, db_path=db, thumbs_dir=thumbs, detector=_Det(), embedder=_Emb(), frame_reader=_reader1
    )
    assert [(c["id"], c["sceneCount"]) for c in first["characters"]] == [("char_001", 3), ("char_002", 2)]

    # Rename char_002 -> "Frieren"
    with CharacterStore(db) as store:
        store.rename_character("char_002", "Frieren")

    # Scan 2: blue ("Frieren") now has 4 scenes and sorts FIRST (idx=1); red (unnamed) has 2 scenes (idx=2)
    scan2_input = {
        "episodes": [{
            "episodeId": "ep1",
            "episodeName": "Ep 1",
            "sourcePath": "",
            "scenes": [
                {"clipId": f"r{i}", "startSec": float(i * 4), "endSec": float(i * 4 + 3)} for i in range(2)
            ] + [
                {"clipId": f"b{i}", "startSec": float(20 + i * 4), "endSec": float(20 + i * 4 + 3)} for i in range(4)
            ],
        }]
    }
    second = scan_episodes(
        scan2_input, db_path=db, thumbs_dir=thumbs, detector=_Det(), embedder=_Emb(), frame_reader=_reader1
    )
    by_id = {c["id"]: c for c in second["characters"]}
    assert len(by_id) == 2
    assert by_id["char_002"]["name"] == "Frieren"
    assert by_id["char_002"]["sceneCount"] == 4
    assert by_id["char_001"]["name"] != "Frieren"
    assert by_id["char_001"]["sceneCount"] == 2

    # Also verify reverse case: rename char_001 -> "Stark", then Scan 3 gives blue (unnamed) 4 scenes, red 2 scenes
    with CharacterStore(db) as store:
        store.rename_character("char_001", "Stark")
    third = scan_episodes(
        scan2_input, db_path=db, thumbs_dir=thumbs, detector=_Det(), embedder=_Emb(), frame_reader=_reader1
    )
    by_id3 = {c["id"]: c for c in third["characters"]}
    assert by_id3["char_002"]["name"] == "Frieren"
    assert by_id3["char_001"]["name"] == "Stark"


def test_failed_db_replace_preserves_existing_thumbnails_and_cleans_staged_thumbs(tmp_path: Path):
    import os

    db = tmp_path / "thumbs_atomic.db"
    thumbs = tmp_path / "thumbs"
    frame_v1 = np.full((360, 640, 3), (200, 40, 40), dtype=np.uint8)
    frame_v2 = np.full((360, 640, 3), (40, 200, 40), dtype=np.uint8)
    input_data = {
        "episodes": [{
            "episodeId": "ep1",
            "episodeName": "Ep 1",
            "sourcePath": "",
            "scenes": [
                {"clipId": "c1", "startSec": 0.0, "endSec": 3.0},
                {"clipId": "c2", "startSec": 4.0, "endSec": 7.0},
            ],
        }]
    }

    class _Det:
        def detect(self, _rgb):
            return [Det(bbox=(200.0, 60.0, 320.0, 200.0), score=0.95)]

    class _Emb:
        def embed_crops(self, crops):
            return [(_basis(0, EMBED_DIM), 390.0) for _ in crops]

    first = scan_episodes(
        input_data,
        db_path=db,
        thumbs_dir=thumbs,
        detector=_Det(),
        embedder=_Emb(),
        frame_reader=lambda _p, ts: ([(int(round(t * 24)), frame_v1) for t in ts], 24.0),
    )
    thumb_file = Path(first["characters"][0]["thumbnailPath"])
    assert thumb_file.is_file()
    orig_thumb_bytes = thumb_file.read_bytes()

    real_replace = os.replace

    def _fail_db_replace(src, dst):
        if Path(dst) == db:
            raise PermissionError("simulated locked db on Windows")
        return real_replace(src, dst)

    with patch("os.replace", side_effect=_fail_db_replace):
        with pytest.raises(PermissionError, match="locked db"):
            scan_episodes(
                input_data,
                db_path=db,
                thumbs_dir=thumbs,
                detector=_Det(),
                embedder=_Emb(),
                frame_reader=lambda _p, ts: ([(int(round(t * 24)), frame_v2) for t in ts], 24.0),
            )

    # live thumbnail bytes must be completely untouched and staged temps cleaned up
    assert thumb_file.read_bytes() == orig_thumb_bytes
    assert list(thumbs.glob("*.stage.webp")) == []
    assert list(tmp_path.glob("*.tmp.db*")) == []


def test_merge_and_delete_characters_rollback_atomically_on_rebuild_error(tmp_path: Path):
    db = tmp_path / "atomic_tx.db"
    with CharacterStore(db) as store:
        store.upsert_episode("ep1", "Ep 1", "/ep1.mkv")
        sk = store.upsert_scene("ep1", "c1", 0.0, 3.0)
        t1 = store.insert_track(sk, "ep1", 0, 72, [0, 24], 2, 0.9, 0.25, _basis(0))
        t2 = store.insert_track(sk, "ep1", 0, 72, [0, 24], 2, 0.8, 0.20, _basis(1))
        store.upsert_character("char_001", "A", None, _basis(0))
        store.upsert_character("char_002", "B", None, _basis(1))
        store.set_track_assignment(t1, "char_001", "auto", 1.0)
        store.set_track_assignment(t2, "char_002", "auto", 1.0)
        store.conn.commit()
        store.rebuild_scene_characters()

        # 1. merge_characters failure during rebuild_scene_characters rolls back all mutations
        with patch.object(store, "rebuild_scene_characters", side_effect=RuntimeError("rebuild boom")):
            with pytest.raises(RuntimeError, match="rebuild boom"):
                store.merge_characters("char_001", ["char_002"])

        clusters_after_failed_merge = store.build_character_clusters()
        assert {c["id"] for c in clusters_after_failed_merge} == {"char_001", "char_002"}
        assert store.get_pins() == {}

        # 2. delete_characters failure during rebuild_scene_characters rolls back all deletions
        with patch.object(store, "rebuild_scene_characters", side_effect=RuntimeError("delete rebuild boom")):
            with pytest.raises(RuntimeError, match="delete rebuild boom"):
                store.delete_characters(["char_002"])

        clusters_after_failed_delete = store.build_character_clusters()
        assert {c["id"] for c in clusters_after_failed_delete} == {"char_001", "char_002"}
        assert len(clusters_after_failed_delete[0]["scenes"]) == 1
        assert clusters_after_failed_delete[0]["scenes"][0]["solo"] is False
