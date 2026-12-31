from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .cluster import compute_centroid

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    episode_name TEXT NOT NULL,
    source_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scenes (
    scene_key TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL,
    clip_id TEXT NOT NULL,
    clip_path TEXT,
    thumb_path TEXT,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    duration_sec REAL NOT NULL,
    FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
);

CREATE TABLE IF NOT EXISTS tracks (
    track_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scene_key TEXT NOT NULL,
    episode_id TEXT NOT NULL,
    start_frame INTEGER NOT NULL,
    end_frame INTEGER NOT NULL,
    seen_frames TEXT NOT NULL,
    dets INTEGER NOT NULL,
    quality REAL NOT NULL,
    face_scale REAL NOT NULL,
    embedding BLOB NOT NULL,
    best_thumb_path TEXT,
    FOREIGN KEY(scene_key) REFERENCES scenes(scene_key)
);

CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    thumbnail_path TEXT,
    centroid BLOB,
    is_renamed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS character_pins (
    track_id INTEGER PRIMARY KEY,
    character_id TEXT NOT NULL,
    FOREIGN KEY(track_id) REFERENCES tracks(track_id),
    FOREIGN KEY(character_id) REFERENCES characters(id)
);

CREATE TABLE IF NOT EXISTS track_assignments (
    track_id INTEGER PRIMARY KEY,
    character_id TEXT NOT NULL,
    assignment TEXT NOT NULL,
    similarity REAL NOT NULL,
    FOREIGN KEY(track_id) REFERENCES tracks(track_id),
    FOREIGN KEY(character_id) REFERENCES characters(id)
);

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scene_characters (
    scene_key TEXT NOT NULL,
    character_id TEXT NOT NULL,
    quality REAL NOT NULL,
    face_scale REAL NOT NULL,
    coverage REAL NOT NULL,
    solo INTEGER NOT NULL,
    score REAL NOT NULL,
    PRIMARY KEY(scene_key, character_id),
    FOREIGN KEY(scene_key) REFERENCES scenes(scene_key),
    FOREIGN KEY(character_id) REFERENCES characters(id)
);
"""


def encode_vec(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def decode_vec(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def make_scene_key(episode_id: str, clip_id: str) -> str:
    return f"{episode_id}::{clip_id}"


def compute_duration_score(duration_sec: float) -> float:
    """Duration score in [0, 1] favoring edit-friendly 1.5s-5.0s clips."""
    if duration_sec <= 0.0:
        return 0.0
    if duration_sec < 1.5:
        return float(duration_sec / 1.5)
    if duration_sec <= 5.0:
        return 1.0
    return float(max(0.3, 1.0 - (duration_sec - 5.0) / 15.0))


def compute_edit_score(
    quality: float,
    face_scale: float,
    coverage: float,
    duration_sec: float,
    solo: bool,
) -> float:
    """AutoScene edit-quality score:
    0.35*quality + 0.30*faceScale + 0.20*coverage + 0.10*durationScore + 0.05*solo
    """
    q = max(0.0, min(1.0, float(quality)))
    fs = max(0.0, min(1.0, float(face_scale)))
    cov = max(0.0, min(1.0, float(coverage)))
    dur = compute_duration_score(float(duration_sec))
    solo_val = 1.0 if solo else 0.0
    return round(0.35 * q + 0.30 * fs + 0.20 * cov + 0.10 * dur + 0.05 * solo_val, 4)


class CharacterStore:
    """SQLite persistence layer for anime character recognition."""

    def __init__(self, db_path: str | Path, *, journal_mode: str = "WAL") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self.db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout = 5000")
        if self.db_path != ":memory:" and journal_mode:
            try:
                self.conn.execute(f"PRAGMA journal_mode = {journal_mode}")
            except sqlite3.OperationalError:
                pass
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CharacterStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def set_metadata(self, key: str, value: str) -> None:
        self.conn.execute(
            """
            INSERT INTO metadata (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(key), str(value)),
        )

    def get_metadata(self, key: str, default: Optional[str] = None) -> Optional[str]:
        try:
            row = self.conn.execute(
                "SELECT value FROM metadata WHERE key = ?",
                (str(key),),
            ).fetchone()
        except sqlite3.OperationalError:
            return default
        if row is None:
            return default
        return str(row["value"])

    def snapshot_renamed_identities(self) -> list[dict[str, Any]]:
        """Return renamed characters with their centroids and top track embeddings."""
        renamed = [c for c in self.get_characters_with_centroids() if c["isRenamed"]]
        if not renamed:
            return []
        top_embs = self.get_character_top_embeddings(top_k=5)
        for ch in renamed:
            ch["prototypes"] = top_embs.get(ch["id"], [])
        return renamed

    def snapshot_pin_anchors(self) -> list[dict[str, Any]]:
        """Return pinned track anchors keyed by scene for carrying pins across rescans."""
        rows = self.conn.execute(
            """
            SELECT p.character_id, t.scene_key, t.embedding
            FROM character_pins p
            JOIN tracks t ON t.track_id = p.track_id
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            vec = decode_vec(r["embedding"])
            if vec is not None and vec.size > 0:
                out.append(
                    {
                        "characterId": str(r["character_id"]),
                        "sceneKey": str(r["scene_key"]),
                        "embedding": vec,
                    }
                )
        return out

    def clear_scan_data(self) -> None:
        """Reset episodes/scenes/tracks/assignments/characters for a fresh scan."""
        cur = self.conn.cursor()
        cur.execute("DELETE FROM scene_characters")
        cur.execute("DELETE FROM track_assignments")
        cur.execute("DELETE FROM character_pins")
        cur.execute("DELETE FROM tracks")
        cur.execute("DELETE FROM scenes")
        cur.execute("DELETE FROM episodes")
        cur.execute("DELETE FROM characters")
        self.conn.commit()

    def upsert_episode(self, episode_id: str, episode_name: str, source_path: str) -> None:
        self.conn.execute(
            """
            INSERT INTO episodes (episode_id, episode_name, source_path)
            VALUES (?, ?, ?)
            ON CONFLICT(episode_id) DO UPDATE SET
                episode_name = excluded.episode_name,
                source_path = excluded.source_path
            """,
            (episode_id, episode_name, source_path),
        )

    def upsert_scene(
        self,
        episode_id: str,
        clip_id: str,
        start_sec: float,
        end_sec: float,
        clip_path: Optional[str] = None,
        thumb_path: Optional[str] = None,
    ) -> str:
        scene_key = make_scene_key(episode_id, clip_id)
        duration_sec = max(0.0, float(end_sec) - float(start_sec))
        self.conn.execute(
            """
            INSERT INTO scenes (scene_key, episode_id, clip_id, clip_path, thumb_path, start_sec, end_sec, duration_sec)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(scene_key) DO UPDATE SET
                clip_path = excluded.clip_path,
                thumb_path = excluded.thumb_path,
                start_sec = excluded.start_sec,
                end_sec = excluded.end_sec,
                duration_sec = excluded.duration_sec
            """,
            (scene_key, episode_id, clip_id, clip_path, thumb_path, float(start_sec), float(end_sec), duration_sec),
        )
        return scene_key

    def insert_track(
        self,
        scene_key: str,
        episode_id: str,
        start_frame: int,
        end_frame: int,
        seen_frames: Sequence[int],
        dets: int,
        quality: float,
        face_scale: float,
        embedding: np.ndarray,
        best_thumb_path: Optional[str] = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO tracks (
                scene_key, episode_id, start_frame, end_frame, seen_frames,
                dets, quality, face_scale, embedding, best_thumb_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scene_key,
                episode_id,
                int(start_frame),
                int(end_frame),
                json.dumps(list(seen_frames)),
                int(dets),
                float(quality),
                float(face_scale),
                encode_vec(embedding),
                best_thumb_path,
            ),
        )
        return int(cur.lastrowid)

    def upsert_character(
        self,
        char_id: str,
        name: str,
        thumbnail_path: Optional[str],
        centroid: Optional[np.ndarray],
        is_renamed: bool = False,
    ) -> None:
        blob = encode_vec(centroid) if centroid is not None and centroid.size > 0 else None
        self.conn.execute(
            """
            INSERT INTO characters (id, name, thumbnail_path, centroid, is_renamed)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                thumbnail_path = excluded.thumbnail_path,
                centroid = excluded.centroid,
                is_renamed = excluded.is_renamed
            """,
            (char_id, name, thumbnail_path, blob, 1 if is_renamed else 0),
        )

    def set_track_assignment(
        self,
        track_id: int,
        character_id: str,
        assignment: str,
        similarity: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO track_assignments (track_id, character_id, assignment, similarity)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(track_id) DO UPDATE SET
                character_id = excluded.character_id,
                assignment = excluded.assignment,
                similarity = excluded.similarity
            """,
            (int(track_id), character_id, assignment, float(similarity)),
        )

    def pin_track(self, track_id: int, character_id: str) -> None:
        self.conn.execute(
            """
            INSERT INTO character_pins (track_id, character_id)
            VALUES (?, ?)
            ON CONFLICT(track_id) DO UPDATE SET character_id = excluded.character_id
            """,
            (int(track_id), character_id),
        )

    def get_pins(self) -> dict[int, str]:
        rows = self.conn.execute("SELECT track_id, character_id FROM character_pins").fetchall()
        return {int(r["track_id"]): str(r["character_id"]) for r in rows}

    def get_characters_with_centroids(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, name, thumbnail_path, centroid, is_renamed FROM characters ORDER BY id"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": str(r["id"]),
                    "name": str(r["name"]),
                    "thumbnailPath": r["thumbnail_path"],
                    "centroid": decode_vec(r["centroid"]),
                    "isRenamed": bool(r["is_renamed"]),
                }
            )
        return out

    def get_character_top_embeddings(self, top_k: int = 5) -> dict[str, list[np.ndarray]]:
        """Return up to `top_k` highest-quality track embeddings per character."""
        rows = self.conn.execute(
            """
            SELECT ta.character_id, t.embedding
            FROM track_assignments ta
            JOIN tracks t ON t.track_id = ta.track_id
            WHERE ta.assignment IN ('auto', 'pinned')
            ORDER BY ta.character_id ASC, t.quality DESC
            """
        ).fetchall()
        by_char: dict[str, list[np.ndarray]] = {}
        limit = max(1, int(top_k))
        for r in rows:
            cid = str(r["character_id"])
            bucket = by_char.setdefault(cid, [])
            if len(bucket) >= limit:
                continue
            vec = decode_vec(r["embedding"])
            if vec is not None and vec.size > 0:
                bucket.append(vec)
        return by_char

    def rebuild_scene_characters(self, *, commit: bool = True) -> None:
        """Recompute `scene_characters` scores from current `track_assignments`."""
        cur = self.conn.cursor()
        cur.execute("DELETE FROM scene_characters")

        rows = cur.execute(
            """
            SELECT
                ta.character_id,
                t.scene_key,
                t.start_frame,
                t.end_frame,
                t.quality,
                t.face_scale,
                s.duration_sec
            FROM track_assignments ta
            JOIN tracks t ON t.track_id = ta.track_id
            JOIN scenes s ON s.scene_key = t.scene_key
            WHERE ta.assignment IN ('auto', 'pinned')
            """
        ).fetchall()

        # Group by scene_key -> character_id -> list of track rows
        by_scene: dict[str, dict[str, list[sqlite3.Row]]] = {}
        scene_frame_span: dict[str, tuple[int, int]] = {}
        for r in rows:
            sk = str(r["scene_key"])
            cid = str(r["character_id"])
            by_scene.setdefault(sk, {}).setdefault(cid, []).append(r)
            sf, ef = int(r["start_frame"]), int(r["end_frame"])
            if sk not in scene_frame_span:
                scene_frame_span[sk] = (sf, ef)
            else:
                cur_s, cur_e = scene_frame_span[sk]
                scene_frame_span[sk] = (min(cur_s, sf), max(cur_e, ef))

        for sk, char_map in by_scene.items():
            solo = len(char_map) == 1
            s_min, s_max = scene_frame_span[sk]
            total_span = max(1, s_max - s_min)
            for cid, t_rows in char_map.items():
                best_q = max(float(r["quality"]) for r in t_rows)
                best_fs = max(float(r["face_scale"]) for r in t_rows)
                covered = sum(max(1, int(r["end_frame"]) - int(r["start_frame"])) for r in t_rows)
                coverage = min(1.0, float(covered) / float(total_span))
                dur_sec = float(t_rows[0]["duration_sec"])
                score = compute_edit_score(best_q, best_fs, coverage, dur_sec, solo)
                cur.execute(
                    """
                    INSERT INTO scene_characters (
                        scene_key, character_id, quality, face_scale, coverage, solo, score
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sk, cid, best_q, best_fs, coverage, 1 if solo else 0, score),
                )

        if commit:
            self.conn.commit()

    def build_character_clusters(self) -> list[dict[str, Any]]:
        """Return ranked CharacterCluster list in exact camelCase JSON schema."""
        chars = self.conn.execute(
            "SELECT id, name, thumbnail_path FROM characters"
        ).fetchall()

        scene_rows = self.conn.execute(
            """
            SELECT
                sc.character_id,
                sc.quality,
                sc.face_scale,
                sc.solo,
                sc.score,
                s.episode_id,
                e.episode_name,
                e.source_path,
                s.clip_id,
                s.clip_path,
                s.thumb_path,
                s.start_sec,
                s.end_sec,
                s.duration_sec
            FROM scene_characters sc
            JOIN scenes s ON s.scene_key = sc.scene_key
            JOIN episodes e ON e.episode_id = s.episode_id
            ORDER BY sc.score DESC, s.episode_id ASC, s.start_sec ASC
            """
        ).fetchall()

        scenes_by_char: dict[str, list[dict[str, Any]]] = {}
        for r in scene_rows:
            cid = str(r["character_id"])
            scenes_by_char.setdefault(cid, []).append(
                {
                    "episodeId": str(r["episode_id"]),
                    "episodeName": str(r["episode_name"]),
                    "sourcePath": str(r["source_path"]),
                    "clipId": str(r["clip_id"]),
                    "clipPath": r["clip_path"],
                    "thumbPath": r["thumb_path"],
                    "startSec": round(float(r["start_sec"]), 4),
                    "endSec": round(float(r["end_sec"]), 4),
                    "durationSec": round(float(r["duration_sec"]), 4),
                    "quality": round(float(r["quality"]), 4),
                    "faceScale": round(float(r["face_scale"]), 4),
                    "solo": bool(r["solo"]),
                    "score": round(float(r["score"]), 4),
                }
            )

        clusters: list[dict[str, Any]] = []
        for c in chars:
            cid = str(c["id"])
            c_scenes = scenes_by_char.get(cid, [])
            total_dur = round(sum(s["durationSec"] for s in c_scenes), 4)
            avg_q = (
                round(sum(s["quality"] for s in c_scenes) / len(c_scenes), 4)
                if c_scenes
                else 0.0
            )
            clusters.append(
                {
                    "id": cid,
                    "name": str(c["name"]),
                    "thumbnailPath": c["thumbnail_path"],
                    "sceneCount": len(c_scenes),
                    "totalDurationSec": total_dur,
                    "avgQuality": avg_q,
                    "scenes": c_scenes,
                }
            )

        clusters.sort(key=lambda item: (-item["sceneCount"], -item["totalDurationSec"], item["id"]))
        return clusters

    def merge_characters(self, target_id: str, source_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Merge `source_ids` into `target_id`, pin anchor tracks, and return updated clusters."""
        cur = self.conn.cursor()
        target = cur.execute(
            "SELECT id, name, thumbnail_path FROM characters WHERE id = ?",
            (target_id,),
        ).fetchone()
        if target is None:
            raise KeyError(f"Target character not found: {target_id}")

        sources = [s for s in dict.fromkeys(source_ids) if s and s != target_id]
        if not sources:
            return self.build_character_clusters()

        for sid in sources:
            row = cur.execute("SELECT id FROM characters WHERE id = ?", (sid,)).fetchone()
            if row is None:
                raise KeyError(f"Source character not found: {sid}")

        with self.conn:
            cur = self.conn.cursor()
            # Move assignments and pins from sources to target, and pin anchor tracks.
            placeholders = ",".join("?" for _ in sources)
            source_tracks = cur.execute(
                f"SELECT track_id FROM track_assignments WHERE character_id IN ({placeholders})",
                sources,
            ).fetchall()
            target_anchors = cur.execute(
                """
                SELECT ta.track_id
                FROM track_assignments ta
                JOIN tracks t ON t.track_id = ta.track_id
                WHERE ta.character_id = ?
                ORDER BY t.quality DESC
                LIMIT 4
                """,
                (target_id,),
            ).fetchall()

            cur.execute(
                f"UPDATE track_assignments SET character_id = ?, assignment = 'pinned' WHERE character_id IN ({placeholders})",
                [target_id, *sources],
            )
            cur.execute(
                f"UPDATE character_pins SET character_id = ? WHERE character_id IN ({placeholders})",
                [target_id, *sources],
            )

            for r in source_tracks:
                self.pin_track(int(r["track_id"]), target_id)
            for r in target_anchors:
                self.pin_track(int(r["track_id"]), target_id)

            # Keep a thumbnail if target didn't have one.
            thumb = target["thumbnail_path"]
            if not thumb:
                for sid in sources:
                    srow = cur.execute("SELECT thumbnail_path FROM characters WHERE id = ?", (sid,)).fetchone()
                    if srow and srow["thumbnail_path"]:
                        thumb = srow["thumbnail_path"]
                        break

            # Recompute centroid from all assigned tracks.
            t_rows = cur.execute(
                """
                SELECT t.embedding, t.quality
                FROM track_assignments ta
                JOIN tracks t ON t.track_id = ta.track_id
                WHERE ta.character_id = ?
                """,
                (target_id,),
            ).fetchall()
            embs = [decode_vec(r["embedding"]) for r in t_rows]
            embs_clean = [e for e in embs if e is not None]
            ws = [max(float(r["quality"]), 0.05) for r, e in zip(t_rows, embs) if e is not None]
            new_centroid = compute_centroid(embs_clean, ws) if embs_clean else None

            cur.execute(
                "UPDATE characters SET thumbnail_path = ?, centroid = ? WHERE id = ?",
                (thumb, encode_vec(new_centroid) if new_centroid is not None else None, target_id),
            )
            cur.execute(f"DELETE FROM scene_characters WHERE character_id IN ({placeholders})", sources)
            cur.execute(f"DELETE FROM characters WHERE id IN ({placeholders})", sources)
            self.rebuild_scene_characters(commit=False)

        return self.build_character_clusters()

    def rename_character(self, char_id: str, new_name: str) -> list[dict[str, Any]]:
        """Rename character and return updated clusters."""
        cur = self.conn.execute(
            "UPDATE characters SET name = ?, is_renamed = 1 WHERE id = ?",
            (new_name, char_id),
        )
        if cur.rowcount == 0:
            raise KeyError(f"Character not found: {char_id}")
        self.conn.commit()
        return self.build_character_clusters()

    def delete_characters(self, char_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Delete one or more irrelevant character clusters and return updated clusters."""
        ids = [c.strip() for c in char_ids if c and c.strip()]
        if not ids:
            return self.build_character_clusters()
        placeholders = ",".join("?" for _ in ids)
        with self.conn:
            cur = self.conn.cursor()
            cur.execute(f"DELETE FROM character_pins WHERE character_id IN ({placeholders})", ids)
            cur.execute(f"DELETE FROM track_assignments WHERE character_id IN ({placeholders})", ids)
            cur.execute(f"DELETE FROM scene_characters WHERE character_id IN ({placeholders})", ids)
            cur.execute(f"DELETE FROM characters WHERE id IN ({placeholders})", ids)
            self.rebuild_scene_characters(commit=False)
        return self.build_character_clusters()
