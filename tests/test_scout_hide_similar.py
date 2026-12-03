import io
import math
import numpy as np
from PIL import Image, ImageDraw

from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout.search import search
from amverge.core.scenescout.types import SearchOptions


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _webp_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="WEBP", quality=75, method=0)
    return buf.getvalue()


def _make_pattern(seed: int, dark: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = tuple(int(x) for x in rng.integers(10, 45 if dark else 220, 3))
    img = Image.new("RGB", (320, 180), base)
    draw = ImageDraw.Draw(img)
    for _ in range(10):
        x0, y0 = int(rng.integers(0, 240)), int(rng.integers(0, 130))
        x1, y1 = x0 + int(rng.integers(30, 80)), y0 + int(rng.integers(25, 50))
        hi = 55 if dark else 255
        draw.rectangle([x0, y0, x1, y1], fill=tuple(int(x) for x in rng.integers(0, hi, 3)))
    return img


def _insert_video_with_vectors(
    db_path,
    name: str,
    scenes_vectors: list[tuple[int, int, list[np.ndarray]]],
    thumbnails: list[bytes | None] | None = None,
) -> None:
    video_id = scoutdb.upsert_video(db_path, name, 1.0, status="indexing")
    scene_rows = []
    flat_vecs = []
    scene_map = []
    for s_idx, (start_ms, end_ms, vecs) in enumerate(scenes_vectors):
        thumb = thumbnails[s_idx] if thumbnails and s_idx < len(thumbnails) else None
        scene_rows.append((s_idx, start_ms, end_ms, vecs[0].astype(np.float32).tobytes(), thumb))
        for v in vecs:
            flat_vecs.append(v.astype(np.float32))
            scene_map.append(s_idx)

    mat = np.vstack(flat_vecs).astype(np.float32)
    smap_bytes = np.asarray(scene_map, dtype=np.uint32).tobytes()
    scoutdb.insert_scenes(db_path, video_id, scene_rows)
    with scoutdb.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO video_embeddings
                (video_id, scene_count, vector_count, dim, dtype, embeddings, scene_map)
            VALUES (?, ?, ?, ?, 'float32', ?, ?)
            """,
            (video_id, len(scenes_vectors), len(flat_vecs), mat.shape[1], mat.tobytes(), smap_bytes),
        )
    scoutdb.mark_video_complete(db_path, video_id)


def test_hide_similar_collapses_cross_episode_and_cross_db_ops_and_backfills(tmp_path):
    db1 = scoutdb.create_database(str(tmp_path / "s1.scoutdb"))
    db2 = scoutdb.create_database(str(tmp_path / "s2.scoutdb"))

    query = _unit([1.0, 0.0, 0.0, 0.0])
    # Near-identical OP shot (cosine ~0.99 between variants)
    op_v1 = _unit([0.99, 0.14, 0.0, 0.0])
    op_v2 = _unit([0.985, 0.17, 0.02, 0.0])
    op_v3 = _unit([0.98, 0.19, 0.0, 0.01])

    # Distinct story scenes with progressively lower query relevance, orthogonal to each other
    story_a = _unit([0.80, 0.0, 0.60, 0.0])
    story_b = _unit([0.75, 0.0, 0.0, 0.66])
    story_c = _unit([0.65, -0.76, 0.0, 0.0])

    _insert_video_with_vectors(db1, "ep01.mkv", [(0, 1000, [op_v1]), (1000, 2000, [story_a])])
    _insert_video_with_vectors(db1, "ep02.mkv", [(0, 1000, [op_v2]), (1000, 2000, [story_b])])
    _insert_video_with_vectors(db2, "ep03.mkv", [(0, 1000, [op_v3]), (1000, 2000, [story_c])])

    raw_opts = SearchOptions(
        top_k=3,
        include_thumbnails=False,
        databases=[str(db1), str(db2)],
        hide_similar=False,
    )
    raw_hits = search(query, raw_opts)
    assert [h.video_path for h in raw_hits] == ["ep01.mkv", "ep02.mkv", "ep03.mkv"]
    assert all(h.scene_index == 0 for h in raw_hits)

    dedup_opts = SearchOptions(
        top_k=3,
        include_thumbnails=False,
        databases=[str(db1), str(db2)],
        hide_similar=True,
        similar_threshold=0.90,
    )
    dedup_hits = search(query, dedup_opts)
    assert len(dedup_hits) == 3
    assert [(h.video_path, h.scene_index) for h in dedup_hits] == [
        ("ep01.mkv", 0),
        ("ep01.mkv", 1),
        ("ep02.mkv", 1),
    ]


def test_hide_similar_catches_non_adjacent_duplicate_and_respects_threshold(tmp_path):
    db = scoutdb.create_database(str(tmp_path / "nonadj.scoutdb"))
    query = _unit([1.0, 0.0, 0.0, 0.0])

    # Rank 1: target A (~0.95 query sim)
    shot_a1 = _unit([0.95, 0.312, 0.0, 0.0])
    # Rank 2: distinct B (~0.85 query sim, orthogonal 3rd dim; cos(a1, b) ~0.808 < 0.90)
    shot_b = _unit([0.85, 0.0, 0.527, 0.0])
    # Rank 3: clone of shot_a1 (~0.82 query sim < B, cos(a1, a2) ~0.958 >= 0.90)
    shot_a2 = _unit([0.82, 0.572, 0.0, 0.0])
    # Rank 4: different scene in 4th dim (~0.70 query sim)
    shot_c = _unit([0.70, 0.0, 0.0, 0.714])

    _insert_video_with_vectors(
        db,
        "ep.mkv",
        [
            (0, 1000, [shot_a1]),
            (1000, 2000, [shot_b]),
            (2000, 3000, [shot_a2]),
            (3000, 4000, [shot_c]),
        ],
    )

    hits = search(
        query,
        SearchOptions(
            top_k=3,
            include_thumbnails=False,
            databases=[str(db)],
            hide_similar=True,
            similar_threshold=0.90,
        ),
    )
    assert [h.scene_index for h in hits] == [0, 1, 3]

    # Raising threshold above cosine(shot_a1, shot_a2) lets shot_a2 stay
    cos_a1_a2 = float(np.dot(shot_a1, shot_a2))
    assert 0.90 <= cos_a1_a2 < 0.97
    loose_hits = search(
        query,
        SearchOptions(
            top_k=3,
            include_thumbnails=False,
            databases=[str(db)],
            hide_similar=True,
            similar_threshold=0.97,
        ),
    )
    assert [h.scene_index for h in loose_hits] == [0, 1, 2]


def test_hide_similar_uses_winning_vector_in_multivector_scenes(tmp_path):
    db = scoutdb.create_database(str(tmp_path / "multivec.scoutdb"))
    query = _unit([1.0, 0.0, 0.0, 0.0])

    decoy = _unit([0.1, 0.0, math.sqrt(0.99), 0.0])
    matched_beat = _unit([0.98, 0.20, 0.0, 0.0])
    other_scene = _unit([0.75, -0.66, 0.0, 0.0])

    # Scene 0 has matched_beat as vec #1; scene 1 has decoy first and matched_beat second.
    # Greedy NMS should compare the winning vector (matched_beat == matched_beat, cos=1.0),
    # not decoy, and suppress scene 1 cleanly.
    _insert_video_with_vectors(
        db,
        "ep.mkv",
        [
            (0, 1000, [decoy, matched_beat]),
            (1000, 2000, [decoy, matched_beat]),
            (2000, 3000, [other_scene]),
        ],
    )

    hits = search(
        query,
        SearchOptions(
            top_k=2,
            include_thumbnails=False,
            databases=[str(db)],
            hide_similar=True,
            similar_threshold=0.90,
        ),
    )
    assert [h.scene_index for h in hits] == [0, 2]


def test_hide_similar_stage2_hides_identical_and_keeps_visually_different_scenes(tmp_path):
    db = scoutdb.create_database(str(tmp_path / "framecheck.scoutdb"))
    query = _unit([1.0, 0.0, 0.0, 0.0])

    # All 4 scenes have near-identical embeddings (>= 0.98 cosine with one another)
    v0 = _unit([0.99, 0.14, 0.0, 0.0])
    v1 = _unit([0.985, 0.17, 0.02, 0.0])
    v2 = _unit([0.98, 0.19, 0.0, 0.02])
    v3 = _unit([0.975, 0.21, 0.01, 0.01])

    img_op = _make_pattern(10)
    # 5px horizontal pan simulates slight temporal offset on the same OP frame
    img_op_shifted = Image.fromarray(np.roll(np.asarray(img_op), 5, axis=1))
    # Visually distinct scene + visually distinct dark scene
    img_diff = _make_pattern(99)
    img_dark_diff = _make_pattern(202, dark=True)

    _insert_video_with_vectors(
        db,
        "ep.mkv",
        [
            (0, 1000, [v0]),
            (1000, 2000, [v1]),
            (2000, 3000, [v2]),
            (3000, 4000, [v3]),
        ],
        thumbnails=[
            _webp_bytes(img_op),
            _webp_bytes(img_op_shifted),
            _webp_bytes(img_diff),
            _webp_bytes(img_dark_diff),
        ],
    )

    hits = search(
        query,
        SearchOptions(
            top_k=3,
            include_thumbnails=False,
            databases=[str(db)],
            hide_similar=True,
            similar_threshold=0.90,
        ),
    )
    # Scene 1 is hidden (matches scene 0 both in embedding & frame), while scenes 2 and 3
    # are kept because their thumbnails do not match scene 0 despite high embedding cosine.
    assert [h.scene_index for h in hits] == [0, 2, 3]


def test_hide_similar_stage2_rejects_two_different_dark_scenes_and_backfills(tmp_path):
    db = scoutdb.create_database(str(tmp_path / "darkscenes.scoutdb"))
    query = _unit([1.0, 0.0, 0.0, 0.0])

    dark_a = _make_pattern(301, dark=True)
    dark_b = _make_pattern(302, dark=True)
    dark_a_clone = Image.fromarray(np.roll(np.asarray(dark_a), 4, axis=1))

    v0 = _unit([0.99, 0.10, 0.0, 0.0])
    v1 = _unit([0.985, 0.12, 0.0, 0.0])
    v2 = _unit([0.98, 0.14, 0.0, 0.0])

    _insert_video_with_vectors(
        db,
        "dark.mkv",
        [(0, 1000, [v0]), (1000, 2000, [v1]), (2000, 3000, [v2])],
        thumbnails=[_webp_bytes(dark_a), _webp_bytes(dark_a_clone), _webp_bytes(dark_b)],
    )

    hits = search(
        query,
        SearchOptions(
            top_k=2,
            include_thumbnails=False,
            databases=[str(db)],
            hide_similar=True,
            similar_threshold=0.90,
        ),
    )
    assert [h.scene_index for h in hits] == [0, 2]


def _make_striped_bg_pose(pose: str) -> Image.Image:
    """Render two different character silhouettes on the exact same bright striped background."""
    img = Image.new("RGB", (320, 180), (245, 225, 130))
    draw = ImageDraw.Draw(img)
    for x in range(0, 320, 64):
        draw.rectangle([x, 0, x + 31, 180], fill=(235, 185, 70))
    if pose == "stand":
        # Two upright figures with raised right hands
        draw.rectangle([50, 25, 105, 155], fill=(35, 75, 195))
        draw.rectangle([195, 25, 250, 155], fill=(135, 85, 190))
    else:
        # Figures leaning sharply sideways/low across different columns
        draw.rectangle([15, 75, 145, 140], fill=(35, 75, 195))
        draw.rectangle([140, 65, 285, 135], fill=(135, 85, 190))
    return img


def test_hide_similar_stage2_keeps_different_poses_on_same_striped_background(tmp_path):
    db = scoutdb.create_database(str(tmp_path / "samebg_poses.scoutdb"))
    query = _unit([1.0, 0.0, 0.0, 0.0])

    pose_a = _make_striped_bg_pose("stand")
    pose_a_shifted = Image.fromarray(np.roll(np.asarray(pose_a), 3, axis=1))
    pose_b = _make_striped_bg_pose("lean")

    v0 = _unit([0.99, 0.10, 0.0, 0.0])
    v1 = _unit([0.985, 0.12, 0.0, 0.0])
    v2 = _unit([0.98, 0.14, 0.0, 0.0])

    _insert_video_with_vectors(
        db,
        "op_poses.mkv",
        [(0, 1000, [v0]), (1000, 2000, [v1]), (2000, 3000, [v2])],
        thumbnails=[_webp_bytes(pose_a), _webp_bytes(pose_a_shifted), _webp_bytes(pose_b)],
    )

    hits = search(
        query,
        SearchOptions(
            top_k=2,
            include_thumbnails=False,
            databases=[str(db)],
            hide_similar=True,
            similar_threshold=0.90,
        ),
    )
    assert [h.scene_index for h in hits] == [0, 2]
