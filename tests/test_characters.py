from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import urllib.error

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from amverge.cli import app
from amverge.core.characters.anilist import fetch_anilist_cast, match_cast_embeddings, suggest_names
from amverge.core.characters.cluster import (
    ClusterParams,
    TrackInput,
    ahc_cluster,
    build_prototypes,
    cluster_tracks,
    compute_cohesion,
    tracks_together,
)
from amverge.core.characters.detector import (
    AnimeDetector,
    Det,
    DetectorParams,
    YoloDetector,
    box_iou,
    one_head,
    person_head,
    sits_on,
    union_heads,
)
from amverge.core.characters.embedder import (
    CLIP_MEAN,
    CLIP_STD,
    CROP_SIZE,
    EMBED_DIM,
    CcipEmbedder,
    _load_dino_reid_pretrained,
    compute_clarity,
    crop_head,
    preprocess_crops,
    unit_normalize,
)
from amverge.core.characters.registry import CHARACTER_REGISTRY, REQUIRED_CHARACTER_MODELS
from amverge.core.characters.scanner import sample_scene_timestamps, scan_episodes
from amverge.core.characters.store import CharacterStore, compute_duration_score, compute_edit_score
from amverge.core.characters.tracker import Observation, TrackerParams, track_scene

runner = CliRunner()


def _basis_vec(axis: int, dim: int = 32) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[axis] = 1.0
    return v


def _blend_vec(a: int, b: int, cos: float, dim: int = 32) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[a] = cos
    v[b] = math.sqrt(max(0.0, 1.0 - cos * cos))
    return v


class _FakeSession:
    def __init__(self, output_fn, input_shape=(1, 3, 640, 640)):
        self._output_fn = output_fn
        self._input = SimpleNamespace(name="images", shape=list(input_shape))

    def get_inputs(self):
        return [self._input]

    def run(self, output_names, feed_dict):
        tensor = next(iter(feed_dict.values()))
        return [self._output_fn(tensor)]


# ---------------------------------------------------------------------------
# 1. Registry & `amverge models --json`
# ---------------------------------------------------------------------------

class TestCharacterRegistry:
    def test_required_models_present_with_exact_hashes_and_licenses(self):
        assert set(REQUIRED_CHARACTER_MODELS) == {"anime-head-v2m", "anime-person-v1m", "anime-ccip-b36"}

        head = CHARACTER_REGISTRY["anime-head-v2m"]
        assert head["file"] == "anime_head_detect_v2m.onnx"
        assert head["hash"] == "2cecb8d89d38d8902b27d232ff3b69b30ce83d8621fa3f80940b89f5c412e3dd"
        assert head["size_bytes"] == 103461826
        assert head["license"] == "MIT"

        person = CHARACTER_REGISTRY["anime-person-v1m"]
        assert person["file"] == "anime_person_detect_v1m.onnx"
        assert person["hash"] == "c80365a98ca8388fd2f01fd5abea0439e92265bceceb048bef38b0849303467c"
        assert person["size_bytes"] == 103459671
        assert person["license"] == "MIT"

        ccip = CHARACTER_REGISTRY["anime-ccip-b36"]
        assert ccip["file"] == "anime_ccip_b36.onnx"
        assert ccip["hash"] == "c1e7333a55c2ad9e03cd340c635e96c9c1d86f0836fa7eae65720e7c9c94ee51"
        assert ccip["size_bytes"] == 383591416
        assert ccip["license"] == "OpenRAIL"

    def test_models_json_lists_characters_category(self):
        res = runner.invoke(app, ["models", "--json"])
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        assert "characters" in payload
        keys = {m["key"] for m in payload["characters"]}
        assert keys == {"anime-head-v2m", "anime-person-v1m", "anime-ccip-b36", "anime-face-v14s"}
        for m in payload["characters"]:
            assert m["sizeBytes"] > 0
            assert "downloaded" in m
            assert m["method"] == "onnx"


# ---------------------------------------------------------------------------
# 2. Detector: sits_on, one_head, union_heads, YoloDetector
# ---------------------------------------------------------------------------

class TestDetector:
    def test_sits_on_one_figure_one_head(self):
        person = (100.0, 100.0, 220.0, 400.0)
        own_head = (125.0, 105.0, 195.0, 185.0)
        assert sits_on(own_head, person, union_reach=1.0)

        # Head too far down inside the person box (someone standing in front)
        front_head = (130.0, 260.0, 190.0, 320.0)
        assert not sits_on(front_head, person, union_reach=1.0)

        # Head outside person box horizontally
        beside_head = (240.0, 110.0, 300.0, 170.0)
        assert not sits_on(beside_head, person, union_reach=1.0)

        # Head wider than 1.25x person width
        huge_head = (50.0, 100.0, 270.0, 180.0)
        assert not sits_on(huge_head, person, union_reach=1.0)

    def test_union_heads_adds_missed_person_head_and_deduplicates_found(self):
        p = DetectorParams()
        frame_h = 720
        # Person A already has a detected head sitting on top -> no duplicate added
        head_a = Det(bbox=(120.0, 105.0, 190.0, 185.0), score=0.92)
        person_a = Det(bbox=(100.0, 100.0, 210.0, 420.0), score=0.88)
        # Person B was missed by the head detector -> implied top 35% head added
        person_b = Det(bbox=(400.0, 120.0, 520.0, 420.0), score=0.85)
        # Tiny head below min_height (0.04 * 720 = 28.8px) -> dropped
        tiny_head = Det(bbox=(600.0, 100.0, 615.0, 115.0), score=0.95)

        out = union_heads([head_a, tiny_head], [person_a, person_b], frame_h, p)
        assert len(out) == 2
        assert out[0] == head_a
        expected_b = person_head(person_b.bbox, p.person_head)
        assert out[1].bbox == expected_b
        assert out[1].score == pytest.approx(0.85)

    def test_union_heads_two_overlapping_person_boxes_yield_one_head(self):
        p = DetectorParams()
        person_1 = Det(bbox=(100.0, 100.0, 220.0, 400.0), score=0.9)
        person_2 = Det(bbox=(105.0, 102.0, 215.0, 395.0), score=0.8)
        out = union_heads([], [person_1, person_2], 720, p)
        assert len(out) == 1

    def test_yolo_detector_decodes_both_layouts(self):
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        # Frame 640x360 letterboxed into 640x640 -> scale=1.0, ox=0, oy=140.
        # Box (100, 50, 200, 150) -> cx=150, cy=100+140=240, w=100, h=100.
        raw_5n = np.zeros((1, 5, 2), dtype=np.float32)
        raw_5n[0, :, 0] = [150.0, 240.0, 100.0, 100.0, 0.91]
        raw_5n[0, :, 1] = [150.0, 240.0, 100.0, 100.0, 0.12]  # below conf

        det_5n = YoloDetector(session=_FakeSession(lambda _: raw_5n))
        res_5n = det_5n.detect(rgb, conf=0.5)
        assert len(res_5n) == 1
        assert res_5n[0].bbox == pytest.approx((100.0, 50.0, 200.0, 150.0), abs=1e-3)

        raw_n5 = raw_5n.transpose(0, 2, 1)
        det_n5 = YoloDetector(session=_FakeSession(lambda _: raw_n5))
        res_n5 = det_n5.detect(rgb, conf=0.5)
        assert len(res_n5) == 1
        assert res_n5[0].bbox == pytest.approx((100.0, 50.0, 200.0, 150.0), abs=1e-3)


# ---------------------------------------------------------------------------
# 3. Embedder: CCIP 1.9x crop, CLIP normalization, clarity score
# ---------------------------------------------------------------------------

class TestEmbedder:
    def test_crop_head_scale_and_out_of_bounds_black_padding(self):
        rgb = np.full((200, 200, 3), 255, dtype=np.uint8)
        # Box near top-left corner: 1.9x crop extends into negative coordinates -> black padding
        crop = crop_head(rgb, (0.0, 0.0, 40.0, 40.0), scale=1.9, out_size=CROP_SIZE)
        assert crop.shape == (CROP_SIZE, CROP_SIZE, 3)
        assert crop.dtype == np.uint8
        assert tuple(crop[0, 0]) == (0, 0, 0)
        assert tuple(crop[CROP_SIZE // 2, CROP_SIZE // 2]) == (255, 255, 255)

    def test_preprocess_crops_clip_mean_std(self):
        black = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        white = np.full((CROP_SIZE, CROP_SIZE, 3), 255, dtype=np.uint8)
        tensor = preprocess_crops([black, white])
        assert tensor.shape == (2, 3, CROP_SIZE, CROP_SIZE)
        assert tensor.dtype == np.float32
        for c in range(3):
            assert tensor[0, c, 0, 0] == pytest.approx(-CLIP_MEAN[c] / CLIP_STD[c], abs=1e-5)
            assert tensor[1, c, 0, 0] == pytest.approx((1.0 - CLIP_MEAN[c]) / CLIP_STD[c], abs=1e-5)

    def test_clarity_score_math(self):
        assert compute_clarity(200.0, 0.12) == pytest.approx(0.0)
        assert compute_clarity(150.0, 0.20) == pytest.approx(0.0)
        assert compute_clarity(400.0, 0.12) == pytest.approx(1.0)
        assert compute_clarity(500.0, 0.24) == pytest.approx(1.0)
        # Midpoint norm=300 -> n=0.5, height=0.03 -> s=sqrt(0.25)=0.5 => 0.25
        assert compute_clarity(300.0, 0.03) == pytest.approx(0.25, abs=1e-6)

    def test_ccip_embedder_returns_unit_768d_and_raw_norm(self):
        def fake_ccip(tensor):
            batch = tensor.shape[0]
            out = np.zeros((batch, EMBED_DIM), dtype=np.float32)
            out[:, 0] = 300.0
            out[:, 1] = 400.0  # L2 norm = 500
            return out

        embedder = CcipEmbedder(session=_FakeSession(fake_ccip, input_shape=(1, 3, CROP_SIZE, CROP_SIZE)))
        crop = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
        res = embedder.embed_crops([crop, crop])
        assert len(res) == 2
        vec, raw_norm = res[0]
        assert vec.shape == (EMBED_DIM,)
        assert raw_norm == pytest.approx(500.0, abs=1e-4)
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)
        assert vec[0] == pytest.approx(0.6, abs=1e-5)
        assert vec[1] == pytest.approx(0.8, abs=1e-5)

        zero_vec, zero_norm = unit_normalize(np.array([float("nan"), 1.0], dtype=np.float32))
        assert zero_norm == 0.0
        assert np.all(zero_vec == 0.0)


# ---------------------------------------------------------------------------
# 4. Within-scene tracker
# ---------------------------------------------------------------------------

class TestTracker:
    def _obs(self, frame: int, x: float, axis: int, quality: float = 0.8, h: float = 0.2) -> Observation:
        return Observation(
            frame=frame,
            bbox=(x, 0.2, x + 0.1, 0.2 + h),
            score=0.9,
            norm=350.0,
            quality=quality,
            embedding=_basis_vec(axis),
        )

    def test_two_crossing_characters_stay_separate_tracks(self):
        samples = [
            (i * 6, [self._obs(i * 6, 0.1 + 0.05 * i, 1), self._obs(i * 6, 0.3 - 0.05 * i, 2)])
            for i in range(5)
        ]
        tracks = track_scene(0, 60, samples, TrackerParams.anime())
        assert len(tracks) == 2
        axes = sorted(int(np.argmax(t.embedding)) for t in tracks)
        assert axes == [1, 2]
        assert all(len(t.dets) == 5 for t in tracks)

    def test_far_relink_and_quality_squared_weighting(self):
        # Seen early, disappears for many frames, returns on other side with high quality -> relinks via `far`
        weak_emb = _blend_vec(3, 4, 0.7)
        strong_emb = _basis_vec(3)
        samples = [
            (0, [Observation(0, (0.1, 0.2, 0.2, 0.4), 0.9, 250.0, 0.2, weak_emb)]),
            (6, [Observation(6, (0.1, 0.2, 0.2, 0.4), 0.9, 380.0, 0.9, strong_emb)]),
            (180, [Observation(180, (0.7, 0.2, 0.8, 0.4), 0.9, 390.0, 0.95, strong_emb)]),
        ]
        tracks = track_scene(0, 200, samples, TrackerParams.anime())
        assert len(tracks) == 1
        t = tracks[0]
        assert len(t.dets) == 3
        # Quality^2 weights make the strong_emb dominate over weak_emb
        assert float(np.dot(t.embedding, strong_emb)) > 0.995
        assert t.best_obs.frame == 180

    def test_low_quality_track_dropped_and_nan_ignored(self):
        bad_emb = _basis_vec(1)
        bad_emb[0] = float("nan")
        samples = [
            (0, [self._obs(0, 0.1, 1, quality=0.01), Observation(0, (0.5, 0.2, 0.6, 0.4), 0.9, 350.0, 0.8, bad_emb)]),
            (6, [self._obs(6, 0.6, 2, quality=0.6)]),
        ]
        tracks = track_scene(0, 24, samples, TrackerParams.anime())
        assert len(tracks) == 1
        assert int(np.argmax(tracks[0].embedding)) == 2


# ---------------------------------------------------------------------------
# 5. Constrained AHC + cannot-link + copy-merge + pinned merge
# ---------------------------------------------------------------------------

class TestClustering:
    def _track(
        self,
        tid: int,
        ep: str,
        start: int,
        end: int,
        emb: np.ndarray,
        *,
        quality: float = 0.8,
        dets: int = 3,
        seen: list[int] | None = None,
        pin: str | None = None,
    ) -> TrackInput:
        return TrackInput(
            track_id=tid,
            episode_id=ep,
            scene_key=f"{ep}::s{tid}",
            start_frame=start,
            end_frame=end,
            seen_frames=seen if seen is not None else [start],
            embedding=emb,
            quality=quality,
            dets=dets,
            pin=pin,
        )

    def test_cannot_link_keeps_same_frame_lookalikes_apart(self):
        # Two twins with cos=0.60 (> link=0.45, < copy_link=0.70) always seen in the same frames
        e_a = _basis_vec(0)
        e_b = _blend_vec(0, 1, 0.60)
        tracks = [
            self._track(1, "ep1", 0, 20, e_a, seen=[0, 6]),
            self._track(2, "ep1", 0, 20, e_b, seen=[0, 6]),
            self._track(3, "ep1", 40, 60, e_a, seen=[40, 46]),
            self._track(4, "ep1", 40, 60, e_b, seen=[40, 46]),
        ]
        assert tracks_together(tracks[0], tracks[1])
        res = cluster_tracks(tracks, ClusterParams(min_tracks=2))
        assert len(res.clusters) == 2
        c0 = res.assignments[0].cluster_idx
        c1 = res.assignments[1].cluster_idx
        assert c0 is not None and c1 is not None and c0 != c1
        assert res.assignments[2].cluster_idx == c0
        assert res.assignments[3].cluster_idx == c1

    def test_pass2_copy_merge_merges_mirror_reflection_and_steps_aside(self):
        # Group A (3 tracks) and Group B (3 tracks) are identical person (cos=0.98 >= copy_link=0.70),
        # with just 1 pair seen in the same frame (mirror reflection).
        e_main = _basis_vec(0)
        e_copy = _blend_vec(0, 1, 0.98)
        tracks = [
            self._track(1, "ep1", 0, 20, e_main, seen=[0]),
            self._track(2, "ep1", 30, 50, e_main, seen=[30]),
            self._track(3, "ep1", 60, 80, e_main, seen=[60]),
            # Mirror pair at frame 0:
            self._track(4, "ep1", 0, 20, e_copy, quality=0.4, seen=[0]),
            self._track(5, "ep1", 90, 110, e_copy, seen=[90]),
            self._track(6, "ep1", 120, 140, e_copy, seen=[120]),
        ]
        groups, aside = ahc_cluster(tracks, list(range(len(tracks))), ClusterParams())
        # Pass 2 merges the two groups and steps aside the lower-quality reflection track (idx 3)
        assert len(groups) == 1
        assert len(aside) == 1
        assert aside[0] == 3

    def test_pinned_merge_unifies_two_looks_and_keeps_different_pins_apart(self):
        # Two completely orthogonal looks pinned to "hero", plus another character pinned to "rival"
        look1 = _basis_vec(0)
        look2 = _basis_vec(5)
        rival = _basis_vec(10)
        tracks = [
            self._track(1, "ep1", 0, 20, look1, pin="hero"),
            self._track(2, "ep1", 30, 50, look1),
            self._track(3, "ep1", 60, 80, look2, pin="hero"),
            self._track(4, "ep1", 90, 110, look2),
            self._track(5, "ep1", 120, 140, rival, pin="rival"),
            self._track(6, "ep1", 150, 170, rival),
            # Loose low-quality track matching look2 should be assigned to "hero" via multi-prototype!
            self._track(7, "ep1", 200, 220, look2, quality=0.10, dets=1),
        ]
        res = cluster_tracks(tracks, ClusterParams(min_tracks=2))
        hero_ci = next(i for i, c in enumerate(res.clusters) if c.pin_key == "hero")
        rival_ci = next(i for i, c in enumerate(res.clusters) if c.pin_key == "rival")
        assert hero_ci != rival_ci
        assert res.assignments[0].cluster_idx == hero_ci
        assert res.assignments[2].cluster_idx == hero_ci
        assert res.assignments[6].cluster_idx == hero_ci
        assert res.assignments[4].cluster_idx == rival_ci


# ---------------------------------------------------------------------------
# 6. SQLite Store round-trip, edit score, merge, rename
# ---------------------------------------------------------------------------

class TestCharacterStore:
    def _seed_store(self, db_path: Path) -> None:
        with CharacterStore(db_path) as store:
            store.upsert_episode("ep1", "Episode 1", "/videos/ep1.mkv")
            sk1 = store.upsert_scene("ep1", "clip_1", 0.0, 3.0, "/clips/c1.mp4", "/thumbs/c1.webp")
            sk2 = store.upsert_scene("ep1", "clip_2", 10.0, 12.0, "/clips/c2.mp4", "/thumbs/c2.webp")

            t1 = store.insert_track(sk1, "ep1", 0, 72, [0, 24, 48], 3, 0.90, 0.30, _basis_vec(0))
            t2 = store.insert_track(sk2, "ep1", 240, 288, [240, 264], 2, 0.70, 0.20, _basis_vec(0))
            t3 = store.insert_track(sk2, "ep1", 240, 288, [240, 264], 2, 0.80, 0.25, _basis_vec(1))

            store.upsert_character("char_001", "Character 1", "/thumbs/char_001.webp", _basis_vec(0))
            store.upsert_character("char_002", "Character 2", "/thumbs/char_002.webp", _basis_vec(1))

            store.set_track_assignment(t1, "char_001", "auto", 1.0)
            store.set_track_assignment(t2, "char_001", "auto", 1.0)
            store.set_track_assignment(t3, "char_002", "auto", 1.0)
            store.conn.commit()
            store.rebuild_scene_characters()

    def test_edit_score_formula_exact(self):
        # quality=0.8, faceScale=0.5, coverage=1.0, duration=3.0 (score=1.0), solo=True (1.0)
        expected = round(0.35 * 0.8 + 0.30 * 0.5 + 0.20 * 1.0 + 0.10 * 1.0 + 0.05 * 1.0, 4)
        assert compute_edit_score(0.8, 0.5, 1.0, 3.0, True) == pytest.approx(expected)
        assert compute_duration_score(0.75) == pytest.approx(0.5)
        assert compute_duration_score(3.0) == pytest.approx(1.0)

    def test_store_roundtrip_merge_and_rename(self, tmp_path: Path):
        db = tmp_path / "chars.db"
        self._seed_store(db)

        with CharacterStore(db) as store:
            clusters = store.build_character_clusters()
            assert len(clusters) == 2
            c1 = clusters[0]
            assert c1["id"] == "char_001"
            assert c1["sceneCount"] == 2
            assert c1["totalDurationSec"] == pytest.approx(5.0)
            # First scene of char_001 should be clip_1 (solo + higher quality & faceScale -> higher score)
            assert c1["scenes"][0]["clipId"] == "clip_1"
            assert c1["scenes"][0]["solo"] is True
            assert c1["scenes"][1]["clipId"] == "clip_2"
            assert c1["scenes"][1]["solo"] is False

            # Rename
            renamed = store.rename_character("char_001", "Frieren")
            assert next(c for c in renamed if c["id"] == "char_001")["name"] == "Frieren"

            # Merge char_002 into char_001 -> pins anchors, clip_2 becomes solo!
            merged = store.merge_characters("char_001", ["char_002"])
            assert len(merged) == 1
            assert merged[0]["id"] == "char_001"
            assert merged[0]["name"] == "Frieren"
            assert all(s["solo"] is True for s in merged[0]["scenes"])
            pins = store.get_pins()
            assert len(pins) >= 2
            assert all(v == "char_001" for v in pins.values())


# ---------------------------------------------------------------------------
# 7. AniList matching & offline handling
# ---------------------------------------------------------------------------

class TestAniList:
    def test_match_cast_embeddings_threshold_and_one_to_one(self):
        chars = [
            {"id": "char_001", "centroid": _basis_vec(0)},
            {"id": "char_002", "centroid": _basis_vec(1)},
        ]
        cast = [
            {"name": "Hero", "portraitUrl": "https://img/hero.jpg", "embedding": _blend_vec(0, 2, 0.82)},
            {"name": "Weak", "portraitUrl": "https://img/weak.jpg", "embedding": _blend_vec(1, 2, 0.40)},
        ]
        suggestions = match_cast_embeddings(chars, cast, min_cos=0.60)
        assert len(suggestions) == 1
        assert suggestions[0]["characterId"] == "char_001"
        assert suggestions[0]["suggestedName"] == "Hero"
        assert suggestions[0]["confidence"] == pytest.approx(0.82, abs=1e-4)

    def test_fetch_anilist_cast_offline_graceful(self):
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            assert fetch_anilist_cast("Frieren") == []


# ---------------------------------------------------------------------------
# 8. Scanner & CLI commands
# ---------------------------------------------------------------------------

class TestScannerAndCli:
    def test_sample_scene_timestamps_fast_and_full(self):
        fast_short = sample_scene_timestamps(10.0, 13.0, mode="fast")
        assert len(fast_short) == 3
        assert fast_short == pytest.approx([10.6, 11.5, 12.4])

        fast_long = sample_scene_timestamps(0.0, 6.0, mode="fast")
        assert len(fast_long) == 5
        assert fast_long == pytest.approx([0.9, 1.92, 3.0, 4.08, 5.1])

        full = sample_scene_timestamps(0.0, 2.0, mode="full", fps=24.0)
        assert len(full) == 8  # 2.0 / (6/24) = 8

    def test_scan_episodes_end_to_end_mocked(self, tmp_path: Path):
        db = tmp_path / "scan.db"
        thumbs = tmp_path / "thumbs"

        # Two scenes in episode 1: same character appears in both
        input_data = {
            "episodes": [
                {
                    "episodeId": "ep1",
                    "episodeName": "Episode 1",
                    "sourcePath": "/fake/ep1.mkv",
                    "scenes": [
                        {"clipId": "c1", "startSec": 0.0, "endSec": 3.0, "clipPath": None, "thumbPath": None},
                        {"clipId": "c2", "startSec": 5.0, "endSec": 8.0, "clipPath": None, "thumbPath": None},
                    ],
                }
            ]
        }

        frame_rgb = np.full((360, 640, 3), 120, dtype=np.uint8)

        def fake_reader(_path, timestamps):
            return [(i * 12, frame_rgb) for i in range(len(timestamps))], 24.0

        class _MockDetector:
            def detect(self, _rgb):
                return [Det(bbox=(200.0, 60.0, 320.0, 200.0), score=0.95)]

        class _MockEmbedder:
            def embed_crops(self, crops):
                return [(_basis_vec(0, dim=EMBED_DIM), 380.0) for _ in crops]

        stages = []
        progress = []
        previews = []
        preview_sizes = []

        def on_preview(payload):
            previews.append(payload)
            p = Path(payload["thumbPath"])
            assert p.is_file()
            with Image.open(p) as im:
                assert im.format == "WEBP"
                preview_sizes.append(im.size)

        result = scan_episodes(
            input_data,
            db_path=db,
            thumbs_dir=thumbs,
            mode="fast",
            detector=_MockDetector(),  # type: ignore[arg-type]
            embedder=_MockEmbedder(),  # type: ignore[arg-type]
            frame_reader=fake_reader,
            stage_cb=lambda s, m: stages.append((s, m)),
            progress_cb=lambda cur, tot, pct, m: progress.append((cur, tot, pct, m)),
            preview_cb=on_preview,
        )

        assert result["totalScenes"] == 2
        assert result["totalTracks"] == 2
        assert len(result["characters"]) == 1
        ch = result["characters"][0]
        assert ch["sceneCount"] == 2
        assert ch["thumbnailPath"] is not None
        assert Path(ch["thumbnailPath"]).is_file()
        with Image.open(ch["thumbnailPath"]) as im:
            assert im.format == "WEBP"
            assert im.size == (224, 224)
        assert any(s == "detect" for s, _ in stages)
        assert any(s == "cluster" for s, _ in stages)
        assert any(s == "done" for s, _ in stages)
        # Per-scene progress updates include episode name, scene index, heads, and tracks
        scene_progress = [p for p in progress if "Scene " in p[3]]
        assert len(scene_progress) == 2
        assert scene_progress[0][0] == 1 and scene_progress[0][1] == 2
        assert "Episode 1" in scene_progress[0][3]
        assert "Scene 1/2" in scene_progress[0][3]
        assert scene_progress[1][0] == 2 and scene_progress[1][1] == 2
        assert progress[-1][2] == 100
        # Live previews emitted for both scenes (first 6 immediate), 128x128 WebP, and cleaned up after scan
        assert len(previews) == 2
        assert preview_sizes == [(128, 128), (128, 128)]
        assert previews[0]["episodeName"] == "Episode 1"
        assert previews[0]["sceneIndex"] == 1
        assert previews[0]["totalScenes"] == 2
        assert previews[0]["facesFound"] > 0
        assert previews[0]["tracksFound"] == 1
        assert previews[0]["quality"] >= 0.35
        assert previews[1]["sceneIndex"] == 2
        assert previews[1]["tracksFound"] == 2
        assert list(thumbs.glob("_live_*.webp")) == []

    def test_cli_list_rename_merge_and_scan_ipc(self, tmp_path: Path):
        db = tmp_path / "cli.db"
        with CharacterStore(db) as store:
            store.upsert_episode("ep1", "Episode 1", "/ep1.mkv")
            sk1 = store.upsert_scene("ep1", "c1", 0.0, 3.0)
            sk2 = store.upsert_scene("ep1", "c2", 4.0, 7.0)
            t1 = store.insert_track(sk1, "ep1", 0, 72, [0, 24], 2, 0.85, 0.25, _basis_vec(0))
            t2 = store.insert_track(sk2, "ep1", 96, 168, [96, 120], 2, 0.80, 0.22, _basis_vec(1))
            store.upsert_character("char_001", "Character 1", None, _basis_vec(0))
            store.upsert_character("char_002", "Character 2", None, _basis_vec(1))
            store.set_track_assignment(t1, "char_001", "auto", 1.0)
            store.set_track_assignment(t2, "char_002", "auto", 1.0)
            store.conn.commit()
            store.rebuild_scene_characters()

        # list --json
        res_list = runner.invoke(app, ["characters", "list", "--db", str(db), "--json"])
        assert res_list.exit_code == 0, res_list.output
        data_list = json.loads(res_list.stdout)
        assert data_list["dbPath"] == str(db)
        assert len(data_list["characters"]) == 2

        # rename --json
        res_rename = runner.invoke(
            app, ["characters", "rename", "--db", str(db), "--id", "char_001", "--name", "Fern", "--json"]
        )
        assert res_rename.exit_code == 0, res_rename.output
        data_rename = json.loads(res_rename.stdout)
        assert any(c["id"] == "char_001" and c["name"] == "Fern" for c in data_rename["characters"])

        # merge --json
        res_merge = runner.invoke(
            app,
            ["characters", "merge", "--db", str(db), "--target", "char_001", "--sources", "char_002", "--json"],
        )
        assert res_merge.exit_code == 0, res_merge.output
        data_merge = json.loads(res_merge.stdout)
        assert len(data_merge["characters"]) == 1
        assert data_merge["characters"][0]["id"] == "char_001"
        assert data_merge["characters"][0]["sceneCount"] == 2

        # suggest-names --json (mocked offline/no match)
        with patch("amverge.core.characters.anilist.suggest_names", return_value=[]):
            res_suggest = runner.invoke(
                app, ["characters", "suggest-names", "--db", str(db), "--anime", "Frieren", "--json"]
            )
        assert res_suggest.exit_code == 0, res_suggest.output
        assert json.loads(res_suggest.stdout) == {"suggestions": []}

        # scan --ipc emits STAGE|, PREVIEW|, PROGRESS|, RESULT| on stdout
        inp = tmp_path / "input.json"
        inp.write_text(json.dumps({"episodes": []}), encoding="utf-8")
        thumbs = tmp_path / "thumbs_ipc"

        def _fake_scan(
            input_data,
            db_path,
            thumbs_dir,
            mode="fast",
            embedder_name="ccip",
            stage_cb=None,
            progress_cb=None,
            preview_cb=None,
        ):
            if stage_cb:
                stage_cb("detect", "Scanning")
            if preview_cb:
                preview_cb(
                    {
                        "thumbPath": str(Path(thumbs_dir) / "_live_0000.webp"),
                        "episodeName": "Episode 1",
                        "sceneIndex": 1,
                        "totalScenes": 2,
                        "facesFound": 3,
                        "tracksFound": 1,
                        "quality": 0.85,
                    }
                )
            if progress_cb:
                progress_cb(1, 2, 43, "Episode 1 · Scene 1/2 (3 heads · 1 tracks)")
                progress_cb(2, 2, 85, "Episode 1 · Scene 2/2 (6 heads · 2 tracks)")
                progress_cb(2, 2, 100, "Done")
            return {"dbPath": str(db_path), "characters": [], "totalTracks": 0, "totalScenes": 0}

        with patch("amverge.core.characters.scanner.scan_episodes", side_effect=_fake_scan):
            res_ipc = runner.invoke(
                app,
                [
                    "characters",
                    "scan",
                    "--input-json",
                    str(inp),
                    "--db",
                    str(tmp_path / "ipc.db"),
                    "--thumbs-dir",
                    str(thumbs),
                    "--mode",
                    "fast",
                    "--ipc",
                ],
            )
        assert res_ipc.exit_code == 0, res_ipc.output
        lines = [ln for ln in res_ipc.stdout.splitlines() if ln.strip()]
        assert lines[0] == "STAGE|detect|Scanning"
        assert lines[1].startswith("PREVIEW|")
        preview_payload = json.loads(lines[1].split("|", 1)[1])
        assert preview_payload["episodeName"] == "Episode 1"
        assert preview_payload["sceneIndex"] == 1
        assert preview_payload["facesFound"] == 3
        assert preview_payload["tracksFound"] == 1
        assert lines[2] == "PROGRESS|1|2|43|Episode 1 · Scene 1/2 (3 heads · 1 tracks)"
        assert lines[3] == "PROGRESS|2|2|85|Episode 1 · Scene 2/2 (6 heads · 2 tracks)"
        assert lines[4] == "PROGRESS|2|2|100|Done"
        assert lines[5].startswith("RESULT|")
        res_payload = json.loads(lines[5].split("|", 1)[1])
        assert res_payload["totalScenes"] == 0
        assert res_payload["characters"] == []


# ---------------------------------------------------------------------------
# 8. SOTA Tiers: k-Reciprocal Re-Ranking, Frontal-Face Gate, Embedder, Auto-Name
# ---------------------------------------------------------------------------

class TestSotaTiers:
    def test_k_reciprocal_rerank_skips_small_and_sharpens_clusters(self):
        from amverge.core.characters.cluster import k_reciprocal_rerank

        small = np.eye(4, dtype=np.float32)
        assert np.allclose(k_reciprocal_rerank(small), small)

        # Build two clear 4-item clusters (N = 8) with slight cross-cluster noise.
        rng = np.random.default_rng(42)
        c1 = np.array([_basis_vec(0, 16) + 0.05 * rng.standard_normal(16) for _ in range(4)], dtype=np.float32)
        c2 = np.array([_basis_vec(1, 16) + 0.05 * rng.standard_normal(16) for _ in range(4)], dtype=np.float32)
        embs = np.vstack([c1, c2])
        embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
        sim = embs @ embs.T

        reranked = k_reciprocal_rerank(sim, k1=4, k2=2, lambda_val=0.30)
        assert reranked.shape == (8, 8)
        assert np.allclose(reranked, reranked.T, atol=1e-5)
        # Intra-cluster similarity remains higher than inter-cluster similarity.
        intra = float(np.mean(reranked[:4, :4][~np.eye(4, dtype=bool)]))
        inter = float(np.mean(reranked[:4, 4:]))
        assert intra > inter + 0.5

    def test_anilist_top_k_prototypes_and_hungarian_assignment(self):
        # Greedy would pair char_a with Alice (0.90), leaving char_b with Bob (0.62) -> sum 1.52.
        # Hungarian pairs char_a with Bob (0.88) and char_b with Alice (0.85) -> sum 1.73.
        alice = _basis_vec(0, 16)
        bob = _basis_vec(1, 16)
        chars = [
            {
                "id": "char_a",
                "centroid": _blend_vec(0, 1, 0.5, 16),
                "prototypes": [
                    0.90 * alice + 0.4359 * _basis_vec(2, 16),
                    0.88 * bob + 0.475 * _basis_vec(3, 16),
                ],
            },
            {
                "id": "char_b",
                "centroid": _blend_vec(0, 1, 0.5, 16),
                "prototypes": [
                    0.85 * alice + 0.5268 * _basis_vec(4, 16),
                    0.62 * bob + 0.7846 * _basis_vec(5, 16),
                ],
            },
        ]
        # Construct exact dot products via 2 prototypes each:
        chars[0]["prototypes"] = [
            np.array([0.90, 0.88] + [0.0] * 14, dtype=np.float32),
            np.array([0.90, 0.88] + [0.0] * 14, dtype=np.float32),
        ]
        chars[1]["prototypes"] = [
            np.array([0.85, 0.62] + [0.0] * 14, dtype=np.float32),
            np.array([0.85, 0.62] + [0.0] * 14, dtype=np.float32),
        ]
        cast = [
            {"name": "Alice", "portraitUrl": "https://img/alice.jpg", "embedding": alice},
            {"name": "Bob", "portraitUrl": "https://img/bob.jpg", "embedding": bob},
        ]
        matches = match_cast_embeddings(chars, cast, min_cos=0.60)
        by_id = {m["characterId"]: m["suggestedName"] for m in matches}
        assert len(by_id) == 2
        try:
            import scipy.optimize  # noqa: F401
            assert by_id == {"char_a": "Bob", "char_b": "Alice"}
        except ImportError:
            assert set(by_id.values()) == {"Alice", "Bob"}

    def test_frontal_face_portrait_preference(self, tmp_path):
        from amverge.core.characters.detector import face_overlaps_head

        assert face_overlaps_head((110.0, 110.0, 150.0, 150.0), (100.0, 100.0, 180.0, 180.0), 0.3)
        assert not face_overlaps_head((300.0, 300.0, 340.0, 340.0), (100.0, 100.0, 180.0, 180.0), 0.3)

        # Scene 1: red frame (back of head, NO face, slightly higher raw norm)
        # Scene 2: blue frame (frontal face, HAS face, slightly lower raw norm)
        red_frame = np.full((360, 640, 3), (220, 20, 20), dtype=np.uint8)
        blue_frame = np.full((360, 640, 3), (20, 20, 220), dtype=np.uint8)

        class _MockDetector:
            def detect(self, rgb):
                return [Det(bbox=(200.0, 80.0, 320.0, 200.0), score=0.95)]

            def detect_faces(self, rgb):
                # Only blue frame has a frontal face
                if int(rgb[0, 0, 2]) > 150:
                    return [Det(bbox=(220.0, 100.0, 300.0, 180.0), score=0.92)]
                return []

        class _MockEmbedder:
            def embed_crops(self, crops):
                out = []
                for c in crops:
                    is_blue = int(c[c.shape[0] // 2, c.shape[1] // 2, 2]) > 150
                    raw_norm = 340.0 if is_blue else 390.0
                    out.append((_basis_vec(0, 32), raw_norm))
                return out

        def _fake_reader(_video, timestamps):
            # Scene 1 starts at 0.0 -> red; Scene 2 starts at 5.0 -> blue
            frame = blue_frame if timestamps[0] >= 4.0 else red_frame
            return [(int(round(t * 24)), frame) for t in timestamps], 24.0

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
        thumbs = tmp_path / "thumbs"
        res = scan_episodes(
            input_data,
            db_path=tmp_path / "face.db",
            thumbs_dir=thumbs,
            mode="fast",
            detector=_MockDetector(),
            embedder=_MockEmbedder(),
            frame_reader=_fake_reader,
        )
        assert len(res["characters"]) == 1
        thumb_path = res["characters"][0]["thumbnailPath"]
        assert thumb_path is not None
        saved = np.asarray(Image.open(thumb_path).convert("RGB"))
        # Blue frontal-face frame should have won over red back-of-head frame!
        assert float(saved[:, :, 2].mean()) > float(saved[:, :, 0].mean())

    def test_scan_cli_embedder_flag_parsing(self, tmp_path):
        inp = tmp_path / "in.json"
        inp.write_text(json.dumps({"episodes": []}), encoding="utf-8")
        captured: dict[str, str] = {}

        def _fake_scan(_data, db_path, thumbs_dir, mode="fast", embedder_name="ccip", **_kw):
            captured["embedder_name"] = embedder_name
            return {"dbPath": str(db_path), "characters": [], "totalTracks": 0, "totalScenes": 0}

        with patch("amverge.core.characters.scanner.scan_episodes", side_effect=_fake_scan):
            res = runner.invoke(
                app,
                [
                    "characters",
                    "scan",
                    "--input-json",
                    str(inp),
                    "--db",
                    str(tmp_path / "emb.db"),
                    "--thumbs-dir",
                    str(tmp_path / "thumbs"),
                    "--embedder",
                    "dinov2",
                    "--json",
                ],
            )
        assert res.exit_code == 0, res.output
        assert captured["embedder_name"] == "dinov2"

    def test_auto_name_tag_formatting_and_cli(self, tmp_path):
        from amverge.core.characters.tagger import CamieTagger, format_danbooru_character_tag

        assert format_danbooru_character_tag("kurapika") == "Kurapika"
        assert format_danbooru_character_tag("gon_freecss") == "Gon Freecss"
        assert format_danbooru_character_tag("killua_zoldyck_(hunter_x_hunter)") == "Killua Zoldyck"

        # Save a dummy thumbnail and test CamieTagger with mocked ONNX session
        thumb_file = tmp_path / "char_001.webp"
        Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(str(thumb_file), format="WEBP")

        metadata = {
            "model_info": {"img_size": 64},
            "dataset_info": {
                "tag_mapping": {
                    "idx_to_tag": {"0": "1boy", "1": "gon_freecss", "2": "kurapika"},
                    "tag_to_category": {"1boy": "general", "gon_freecss": "character", "kurapika": "character"},
                }
            },
        }
        # Logits: 1boy=5.0 (general, ignored), gon_freecss=2.0 (~0.88), kurapika=-2.0 (~0.12)
        logits = np.array([[5.0, 2.0, -2.0]], dtype=np.float32)
        tagger = CamieTagger(
            session=_FakeSession(lambda _: logits, input_shape=(1, 3, 64, 64)),
            metadata=metadata,
        )
        pred = tagger.predict_character(thumb_file, min_confidence=0.35)
        assert pred is not None
        assert pred[0] == "Gon Freecss"
        assert pred[1] > 0.85

        db_path = tmp_path / "autoname.db"
        with CharacterStore(db_path) as store:
            store.upsert_character("char_001", "Character 1", str(thumb_file), _basis_vec(0, 16))
            store.conn.commit()

        with patch(
            "amverge.core.characters.tagger.auto_name_characters",
            return_value=[
                {
                    "characterId": "char_001",
                    "suggestedName": "Gon Freecss",
                    "confidence": 0.8808,
                    "portraitUrl": None,
                }
            ],
        ):
            res = runner.invoke(
                app,
                ["characters", "auto-name", "--db", str(db_path), "--json"],
            )
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        assert payload == {
            "suggestions": [
                {
                    "characterId": "char_001",
                    "suggestedName": "Gon Freecss",
                    "confidence": 0.8808,
                    "portraitUrl": None,
                }
            ]
        }


class TestDinoReIdPretrainedLoading:
    def _make_loader(self, calls: list[tuple[str, str, dict]], succeed_when):
        class _FakeLoader:
            def __init__(self, kind: str):
                self._kind = kind

            def from_pretrained(self, model_id: str, **kwargs):
                calls.append((self._kind, model_id, dict(kwargs)))
                if succeed_when(self._kind, kwargs):
                    return f"{self._kind}-ok"
                raise OSError("not cached")

        return _FakeLoader("processor"), _FakeLoader("model")

    def test_cached_backbone_loads_offline_without_online_fallback(self):
        calls: list[tuple[str, str, dict]] = []
        proc_cls, model_cls = self._make_loader(
            calls,
            lambda _kind, kw: kw.get("local_files_only") is True and kw.get("subfolder") == "backbone",
        )
        proc, model = _load_dino_reid_pretrained("org/model", proc_cls, model_cls)
        assert (proc, model) == ("processor-ok", "model-ok")
        assert calls == [
            ("processor", "org/model", {"local_files_only": True, "subfolder": "backbone"}),
            ("model", "org/model", {"local_files_only": True, "subfolder": "backbone"}),
        ]

    def test_cached_root_loads_offline_without_online_fallback(self):
        calls: list[tuple[str, str, dict]] = []
        proc_cls, model_cls = self._make_loader(
            calls,
            lambda _kind, kw: kw.get("local_files_only") is True and "subfolder" not in kw,
        )
        proc, model = _load_dino_reid_pretrained("org/model", proc_cls, model_cls)
        assert (proc, model) == ("processor-ok", "model-ok")
        assert all(kw["local_files_only"] is True for _, _, kw in calls)
        assert calls == [
            ("processor", "org/model", {"local_files_only": True, "subfolder": "backbone"}),
            ("processor", "org/model", {"local_files_only": True}),
            ("model", "org/model", {"local_files_only": True}),
        ]

    def test_uncached_falls_back_to_online_backbone_then_root(self):
        calls: list[tuple[str, str, dict]] = []
        proc_cls, model_cls = self._make_loader(
            calls,
            lambda _kind, kw: kw.get("local_files_only") is False and "subfolder" not in kw,
        )
        proc, model = _load_dino_reid_pretrained("org/model", proc_cls, model_cls)
        assert (proc, model) == ("processor-ok", "model-ok")
        assert calls == [
            ("processor", "org/model", {"local_files_only": True, "subfolder": "backbone"}),
            ("processor", "org/model", {"local_files_only": True}),
            ("processor", "org/model", {"local_files_only": False, "subfolder": "backbone"}),
            ("processor", "org/model", {"local_files_only": False}),
            ("model", "org/model", {"local_files_only": False}),
        ]
