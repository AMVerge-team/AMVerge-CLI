"""Similarity search over one or more Scene Scout databases (v4 + v3 fallback).

Scoring runs over contiguous per-video ``float32`` matrices from ``video_embeddings``
(cached on-demand up to 512 MiB in persistent workers via :mod:`cache`), and fetches
timestamps, WebP/JPEG thumbnails, and motion tags only for the final ``top_k`` hits.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import json
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import db as scoutdb
from . import motion as scoutmotion
from .cache import CachedVideoEmbeddings, EMBEDDING_CACHE
from .pooling import (
    FrameFingerprint,
    decode_thumbnail_fingerprint,
    extract_unit_vector,
    frame_fingerprint_similarity,
    frame_similarity_cutoff,
    reduce_maxsim,
    select_opening_indices,
    winning_row_for_scene,
)
from .types import SceneHit, SearchOptions

_THUMB_FP_MAX = 1024
_THUMB_FP_LOCK = threading.Lock()
_THUMB_FP_CACHE: OrderedDict[tuple[str, int, int, int, int], Optional[FrameFingerprint]] = OrderedDict()


@dataclass
class _SearchCandidate:
    score: float
    db_path: Path
    db_stem: str
    video_id: int
    scene_index: int
    filepath: str
    pre_motion: Optional[dict[str, Any]]
    winning_row: int
    ep: CachedVideoEmbeddings


def _norm_path(path: str) -> str:
    try:
        return str(Path(path).resolve()).replace("\\", "/").lower()
    except OSError:
        return str(path).replace("\\", "/").lower()


def _norm_raw(path: str) -> str:
    return str(path).replace("\\", "/").lower()


def _scene_motion(start_raw: Optional[str], end_raw: Optional[str], has_row: bool) -> Optional[dict[str, Any]]:
    if not has_row:
        return None
    return scoutmotion.scene_tags(
        json.loads(start_raw) if start_raw else None,
        json.loads(end_raw) if end_raw else None,
    )


_UNMEASURED = {"subject": "unclear", "camera": "unclear", "speed": None}


def _passes_motion(motion: Optional[dict[str, Any]], options: SearchOptions) -> bool:
    """Whether a scene survives the start direction filter (no filter keeps all)."""
    if not options.start_subjects:
        return True
    subject = (motion["start"] if motion else _UNMEASURED)["subject"]
    return subject in options.start_subjects or (options.include_unclear and subject == "unclear")


def _load_db_videos(db_path: Path) -> list[CachedVideoEmbeddings]:
    out: list[CachedVideoEmbeddings] = []
    conn = scoutdb._open_strict_ro(db_path)
    try:
        conn.execute(f"PRAGMA mmap_size={scoutdb.MMAP_SIZE}")
        rows = conn.execute(
            """
            SELECT v.id, v.filepath, v.duration_ms, ve.scene_count,
                   COALESCE(ve.vector_count, ve.scene_count),
                   ve.dim, ve.dtype, ve.embeddings, ve.scene_map
            FROM video_embeddings ve
            JOIN processed_videos v ON v.id = ve.video_id
            WHERE v.status = 'completed'
            ORDER BY v.id ASC
            """
        ).fetchall()
    finally:
        conn.close()
    for vid, filepath, duration_ms, scene_count, vector_count, dim, dtype, blob, scene_map in rows:
        if not blob or scene_count <= 0 or vector_count <= 0 or dim <= 0:
            continue
        itemsize = 2 if dtype == "float16" else 4
        if len(blob) != int(vector_count) * int(dim) * itemsize:
            continue
        smap_bytes = bytes(scene_map) if scene_map is not None else None
        if smap_bytes is not None and len(smap_bytes) != int(vector_count) * 4:
            continue
        out.append(
            CachedVideoEmbeddings(
                video_id=int(vid),
                filepath=str(filepath),
                norm_filepath=_norm_raw(filepath),
                duration_ms=int(duration_ms) if duration_ms is not None else None,
                scene_count=int(scene_count),
                vector_count=int(vector_count),
                dim=int(dim),
                dtype=str(dtype),
                blob=bytes(blob),
                scene_map=smap_bytes,
            )
        )
    return out


def _is_v4_database(path: Path) -> bool:
    try:
        with scoutdb.connect_ro(path) as conn:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='video_embeddings'"
            ).fetchone()
            return row is not None
    except Exception:
        return False


def _score_db_v4(
    query: np.ndarray,
    path: Path,
    options: SearchOptions,
) -> list[_SearchCandidate]:
    if options.top_k <= 0:
        return []
    videos = EMBEDDING_CACHE.get_or_load(path, _load_db_videos)
    if not videos:
        return []

    q_dim = int(query.shape[0])
    include_set = {_norm_raw(p) for p in options.video_paths} if options.video_paths else None
    exclude_set = {_norm_raw(p) for p in options.exclude_video_paths} if options.exclude_video_paths else None
    excluded = options.exclude_range
    excluded_norm = _norm_path(excluded[0]) if excluded else None
    filter_motion = bool(options.start_subjects)
    skip_ms = max(0, int(options.skip_edges_ms))
    # Oversample per episode when hiding similar shots so deduplication still backfills up to top_k
    per_ep_cap = max(options.top_k * 2, 48) if options.hide_similar else options.top_k

    candidates: list[_SearchCandidate] = []
    ro_conn = None
    has_motion = False
    try:
        for ep in videos:
            if ep.dim != q_dim:
                continue
            if include_set is not None and ep.norm_filepath not in include_set:
                continue
            if exclude_set is not None and ep.norm_filepath in exclude_set:
                continue

            ep_excluded = excluded is not None and _norm_path(ep.filepath) == excluded_norm
            needs_scene_scan = skip_ms > 0 or ep_excluded or filter_motion

            keep_mask: Optional[np.ndarray] = None
            motion_map: dict[int, Optional[dict[str, Any]]] = {}

            if needs_scene_scan:
                if ro_conn is None:
                    ro_conn = scoutdb._open_strict_ro(path)
                    ro_conn.execute(f"PRAGMA mmap_size={scoutdb.MMAP_SIZE}")
                    has_motion = scoutdb.has_motion_table(ro_conn)

                join_motion = filter_motion and has_motion
                scene_rows = ro_conn.execute(
                    f"""
                    SELECT s.scene_index, s.start_time_ms, s.end_time_ms,
                           {"m.start_raw, m.end_raw, m.scene_id IS NOT NULL" if join_motion else "NULL, NULL, 0"}
                    FROM scenes s
                    {"LEFT JOIN scene_motion m ON m.scene_id = s.id" if join_motion else ""}
                    WHERE s.video_id = ?
                    ORDER BY s.scene_index ASC
                    """,
                    (ep.video_id,),
                ).fetchall()

                total_ms = ep.duration_ms
                if total_ms is None and scene_rows:
                    total_ms = max(int(r[2]) for r in scene_rows)
                apply_edge_cut = skip_ms > 0 and total_ms is not None and total_ms > 2 * skip_ms

                keep_mask = np.zeros(ep.scene_count, dtype=bool)
                for s_idx, start_ms, end_ms, start_raw, end_raw, has_m in scene_rows:
                    idx = int(s_idx)
                    if idx < 0 or idx >= ep.scene_count:
                        continue
                    if apply_edge_cut and (start_ms < skip_ms or end_ms > total_ms - skip_ms):  # type: ignore[operator]
                        continue
                    if ep_excluded and excluded is not None and start_ms < excluded[2] and end_ms > excluded[1]:
                        continue
                    if filter_motion:
                        m_tags = _scene_motion(start_raw, end_raw, bool(has_m))
                        if not _passes_motion(m_tags, options):
                            continue
                        motion_map[idx] = m_tags
                    keep_mask[idx] = True

                if not np.any(keep_mask):
                    continue

            np_dtype = np.float16 if ep.dtype == "float16" else np.float32
            mat = np.frombuffer(ep.blob, dtype=np_dtype).reshape(ep.vector_count, ep.dim)
            raw_scores: Optional[np.ndarray] = None
            open_row_for_scene: Optional[np.ndarray] = None
            if options.match_opening_only and ep.scene_map is not None:
                sel = select_opening_indices(ep.scene_count, ep.scene_map)
                if sel is None:
                    raw_scores = (mat if mat.dtype == np.float32 else mat.astype(np.float32)) @ query
                    scores = reduce_maxsim(raw_scores, ep.scene_count, ep.scene_map)
                else:
                    scene_ids, first_rows = sel
                    open_mat = mat[first_rows]
                    open_scores = (open_mat if open_mat.dtype == np.float32 else open_mat.astype(np.float32)) @ query
                    scores = np.full(ep.scene_count, -np.inf, dtype=np.float32)
                    scores[scene_ids] = open_scores
                    if options.hide_similar:
                        open_row_for_scene = np.zeros(ep.scene_count, dtype=np.int64)
                        open_row_for_scene[scene_ids] = first_rows
            else:
                raw_scores = (mat if mat.dtype == np.float32 else mat.astype(np.float32)) @ query
                scores = reduce_maxsim(raw_scores, ep.scene_count, ep.scene_map)

            if keep_mask is not None:
                scores = scores.copy()
                scores[~keep_mask] = -np.inf

            if options.similarity_threshold >= 0:
                picks = np.flatnonzero(scores >= options.similarity_threshold)
            else:
                picks = np.flatnonzero(np.isfinite(scores))

            if picks.size == 0:
                continue
            if len(picks) > per_ep_cap:
                picks = picks[np.argpartition(-scores[picks], per_ep_cap - 1)[:per_ep_cap]]

            smap_arr = (
                np.frombuffer(ep.scene_map, dtype=np.uint32)
                if (options.hide_similar and ep.scene_map is not None and open_row_for_scene is None)
                else None
            )

            for i in picks:
                idx = int(i)
                if options.hide_similar:
                    if open_row_for_scene is not None:
                        win_row = int(open_row_for_scene[idx])
                    elif raw_scores is not None:
                        win_row = winning_row_for_scene(raw_scores, idx, smap_arr)
                    else:
                        win_row = idx
                else:
                    win_row = -1
                candidates.append(
                    _SearchCandidate(
                        score=float(scores[idx]),
                        db_path=path,
                        db_stem=path.stem,
                        video_id=ep.video_id,
                        scene_index=idx,
                        filepath=ep.filepath,
                        pre_motion=motion_map.get(idx),
                        winning_row=win_row,
                        ep=ep,
                    )
                )
        return candidates
    finally:
        if ro_conn is not None:
            ro_conn.close()


def _fetch_thumbnail_fingerprint(
    cand: _SearchCandidate,
    ro_conns: dict[Path, Any],
    stat_cache: dict[Path, tuple[int, int]],
) -> Optional[FrameFingerprint]:
    """Lazily read, decode, and cache a 16x16 frame fingerprint from ``scene_thumbnails``."""
    sig = stat_cache.get(cand.db_path)
    if sig is None:
        try:
            st = cand.db_path.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            sig = (0, 0)
        stat_cache[cand.db_path] = sig

    key = (_norm_path(str(cand.db_path)), sig[0], sig[1], cand.video_id, cand.scene_index)
    with _THUMB_FP_LOCK:
        if key in _THUMB_FP_CACHE:
            _THUMB_FP_CACHE.move_to_end(key)
            return _THUMB_FP_CACHE[key]

    conn = ro_conns.get(cand.db_path)
    if conn is None:
        conn = scoutdb._open_strict_ro(cand.db_path)
        conn.execute(f"PRAGMA mmap_size={scoutdb.MMAP_SIZE}")
        ro_conns[cand.db_path] = conn

    row = conn.execute(
        """
        SELECT t.thumbnail
        FROM scenes s
        LEFT JOIN scene_thumbnails t ON t.scene_id = s.id
        WHERE s.video_id = ? AND s.scene_index = ?
        LIMIT 1
        """,
        (cand.video_id, cand.scene_index),
    ).fetchone()
    fp = decode_thumbnail_fingerprint(row[0] if row else None)

    with _THUMB_FP_LOCK:
        _THUMB_FP_CACHE[key] = fp
        _THUMB_FP_CACHE.move_to_end(key)
        while len(_THUMB_FP_CACHE) > _THUMB_FP_MAX:
            _THUMB_FP_CACHE.popitem(last=False)
    return fp


def _dedupe_similar_candidates(
    candidates: list[_SearchCandidate],
    top_k: int,
    q_dim: int,
    threshold: float,
) -> list[_SearchCandidate]:
    """2-stage greedy NMS over sorted candidates: embedding cosine gate then lazy frame verification."""
    embed_cutoff = float(np.clip(threshold, 0.50, 0.99))
    frame_cutoff = frame_similarity_cutoff(embed_cutoff)
    accepted_vecs = np.empty((top_k, q_dim), dtype=np.float32)
    n_acc = 0
    chosen: list[_SearchCandidate] = []
    ro_conns: dict[Path, Any] = {}
    stat_cache: dict[Path, tuple[int, int]] = {}
    try:
        for cand in candidates:
            vec = extract_unit_vector(
                cand.ep.blob,
                cand.ep.dtype,
                cand.ep.vector_count,
                cand.ep.dim,
                cand.winning_row,
            )
            if n_acc > 0:
                sims = accepted_vecs[:n_acc] @ vec
                close_indices = np.flatnonzero(sims >= embed_cutoff)
                if close_indices.size > 0:
                    cand_fp = _fetch_thumbnail_fingerprint(cand, ro_conns, stat_cache)
                    if cand_fp is None:
                        continue
                    order = close_indices[np.argsort(-sims[close_indices])]
                    is_duplicate = False
                    for idx in order:
                        acc_fp = _fetch_thumbnail_fingerprint(chosen[int(idx)], ro_conns, stat_cache)
                        if acc_fp is None or frame_fingerprint_similarity(cand_fp, acc_fp) >= frame_cutoff:
                            is_duplicate = True
                            break
                    if is_duplicate:
                        continue
            accepted_vecs[n_acc] = vec
            n_acc += 1
            chosen.append(cand)
            if n_acc >= top_k:
                break
        return chosen
    finally:
        for conn in ro_conns.values():
            conn.close()


def _hydrate_candidates(
    chosen: list[_SearchCandidate],
    options: SearchOptions,
) -> list[SceneHit]:
    """Batch-fetch SQLite timestamps, thumbnails, and motion for the final selected hits."""
    if not chosen:
        return []

    filter_motion = bool(options.start_subjects)
    by_db: dict[Path, list[_SearchCandidate]] = {}
    for cand in chosen:
        by_db.setdefault(cand.db_path, []).append(cand)

    fetched: dict[tuple[Path, int, int], tuple[int, int, Any, Optional[str], Optional[str], int]] = {}
    for db_p, db_cands in by_db.items():
        ro_conn = scoutdb._open_strict_ro(db_p)
        try:
            ro_conn.execute(f"PRAGMA mmap_size={scoutdb.MMAP_SIZE}")
            has_motion = scoutdb.has_motion_table(ro_conn)
            by_video: dict[int, list[int]] = {}
            for cand in db_cands:
                by_video.setdefault(cand.video_id, []).append(cand.scene_index)

            thumb_col = "t.thumbnail" if options.include_thumbnails else "NULL"
            motion_cols = (
                "m.start_raw, m.end_raw, m.scene_id IS NOT NULL"
                if (has_motion and not filter_motion)
                else "NULL, NULL, 0"
            )
            thumb_join = "LEFT JOIN scene_thumbnails t ON t.scene_id = s.id" if options.include_thumbnails else ""
            motion_join = "LEFT JOIN scene_motion m ON m.scene_id = s.id" if (has_motion and not filter_motion) else ""

            for vid, indices in by_video.items():
                placeholders = ",".join("?" for _ in indices)
                for row in ro_conn.execute(
                    f"""
                    SELECT s.scene_index, s.start_time_ms, s.end_time_ms, {thumb_col}, {motion_cols}
                    FROM scenes s
                    {thumb_join}
                    {motion_join}
                    WHERE s.video_id = ? AND s.scene_index IN ({placeholders})
                    """,
                    (vid, *indices),
                ):
                    fetched[(db_p, vid, int(row[0]))] = (
                        int(row[1]),
                        int(row[2]),
                        row[3],
                        row[4],
                        row[5],
                        int(row[6]),
                    )
        finally:
            ro_conn.close()

    hits: list[SceneHit] = []
    for cand in chosen:
        row = fetched.get((cand.db_path, cand.video_id, cand.scene_index))
        if row is None:
            continue
        start_ms, end_ms, thumb, start_raw, end_raw, has_m = row
        hits.append(
            SceneHit(
                video_path=cand.filepath,
                scene_index=cand.scene_index,
                start_ms=start_ms,
                end_ms=end_ms,
                score=cand.score,
                database=cand.db_stem,
                thumbnail_b64=base64.b64encode(thumb).decode("ascii") if thumb else None,
                motion=cand.pre_motion if filter_motion else _scene_motion(start_raw, end_raw, bool(has_m)),
            )
        )
    return hits


def _search_one(
    query: np.ndarray,
    database: str | Path,
    options: SearchOptions,
) -> list[SceneHit]:
    """Score every scene in one database against ``query``."""
    return search(query, replace(options, databases=[str(database)]))


def search(query: np.ndarray, options: SearchOptions) -> list[SceneHit]:
    """Search every selected database, merge globally, and optionally hide near-duplicate scenes."""
    if options.top_k <= 0:
        return []

    candidates: list[_SearchCandidate] = []
    for database in options.databases:
        path = Path(database)
        if path.is_file():
            scoutdb.ensure_v4_ready(path)
            candidates.extend(_score_db_v4(query, path, options))

    if not candidates:
        return []

    candidates.sort(key=lambda c: (-c.score, c.db_stem, c.video_id, c.scene_index))
    if options.hide_similar:
        chosen = _dedupe_similar_candidates(
            candidates,
            options.top_k,
            int(query.shape[0]),
            options.similar_threshold,
        )
    else:
        chosen = candidates[: options.top_k]

    return _hydrate_candidates(chosen, options)


def search_text(text: str, options: SearchOptions) -> list[SceneHit]:
    from .embedding import embed_text

    query = embed_text(text, device=options.device, max_patches=options.max_patches)
    return search(query, options)


def search_image(image_path: str, options: SearchOptions) -> list[SceneHit]:
    from .embedding import embed_image

    query = embed_image(image_path, device=options.device, max_patches=options.max_patches)
    return search(query, options)


def search_flow(
    clip_path: str,
    options: SearchOptions,
    text: Optional[str] = None,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
) -> tuple[list[SceneHit], dict[str, Any]]:
    """Scenes that flow out of the end of a clip, most visually similar first."""
    from .embedding import embed_frames, embed_text

    measured = scoutmotion.measure_clip(clip_path, start_ms, end_ms)
    clip_tags = scoutmotion.scene_tags(measured["start"], measured["end"])
    if end_ms is not None:
        options.exclude_range = (clip_path, start_ms or 0, end_ms)

    if text:
        query = embed_text(text, device=options.device, max_patches=options.max_patches)
        eff_options = replace(options, match_opening_only=False)
    elif measured["lastFrame"] is not None:
        query = embed_frames(
            [measured["lastFrame"]], device=options.device, max_patches=options.max_patches, batch_size=1
        )[0]
        eff_options = replace(options, match_opening_only=True)
    else:
        raise ValueError("Could not read a frame from the clip to search with")
    return search(query, eff_options), clip_tags
