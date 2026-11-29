"""thumbnail encoding, header inspection, and missing-thumbnail backfill for scene scout."""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Callable, Optional

from . import db as scoutdb

ProgressCallback = Callable[[str, int, int], None]

# 320w webp keeps multi-season databases compact while staying sharp
THUMBNAIL_WIDTH = 320
THUMBNAIL_QUALITY = 75


def encode_thumbnail(frame) -> bytes:
    """encode a frame as 320w webp bytes for scene_thumbnails."""
    from PIL import Image

    image = Image.fromarray(frame)
    if image.width > THUMBNAIL_WIDTH:
        height = max(1, round(image.height * THUMBNAIL_WIDTH / image.width))
        image = image.resize((THUMBNAIL_WIDTH, height), Image.LANCZOS)

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="WEBP", quality=THUMBNAIL_QUALITY, method=0)
    return buffer.getvalue()


def _fast_image_width(blob: bytes) -> Optional[int]:
    """read webp or jpeg width directly from header bytes without decoding."""
    n = len(blob)
    # webp: riff <size> webp <chunk>
    if n >= 30 and blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        chunk = blob[12:16]
        if chunk == b"VP8 " and n >= 30 and blob[23:26] == b"\x9d\x01\x2a":
            return struct.unpack_from("<H", blob, 26)[0] & 0x3FFF
        if chunk == b"VP8L" and n >= 25 and blob[20] == 0x2F:
            bits = struct.unpack_from("<I", blob, 21)[0]
            return (bits & 0x3FFF) + 1
        if chunk == b"VP8X" and n >= 30:
            return (blob[24] | (blob[25] << 8) | (blob[26] << 16)) + 1
    # jpeg: ff d8 ... sof marker
    if n >= 4 and blob[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < n:
            if blob[i] != 0xFF:
                break
            while i < n and blob[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = blob[i]
            i += 1
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack_from(">H", blob, i)[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if i + 7 <= n:
                    return struct.unpack_from(">H", blob, i + 5)[0]
                break
            i += seg_len
    return None


def thumbnail_needs_redo(thumbnail: Optional[bytes], *, upgrade_low_res: bool = True) -> bool:
    """true for missing, corrupt, or narrow thumbnails."""
    if not thumbnail:
        return True

    fast_w = _fast_image_width(thumbnail)
    if fast_w is not None:
        return fast_w < THUMBNAIL_WIDTH if upgrade_low_res else False

    from PIL import Image

    try:
        with Image.open(io.BytesIO(thumbnail)) as image:
            w = image.width
            return w < THUMBNAIL_WIDTH if upgrade_low_res else False
    except Exception:
        return True


def generate_missing_thumbnails(
    database: str | Path,
    *,
    upgrade_low_res: bool = True,
    on_progress: Optional[ProgressCallback] = None,
) -> int:
    """fill in missing thumbnails and optionally upgrade low-res ones."""
    from ..infra.ipc import log
    from .sampling import sample_frames

    db_path = scoutdb.resolve_db_path(database)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database does not exist: {db_path}")

    scoutdb.ensure_v4_ready(db_path)

    updated_count = 0
    with scoutdb.connect(db_path) as conn:
        todo_by_video: dict[int, list[tuple[int, int, int]]] = {}
        # inspect only the 64-byte header prefix to avoid loading full blobs
        for scene_id, video_id, start_ms, end_ms, header_prefix in conn.execute(
            """
            SELECT s.id, s.video_id, s.start_time_ms, s.end_time_ms, SUBSTR(t.thumbnail, 1, 64)
            FROM scenes s
            LEFT JOIN scene_thumbnails t ON t.scene_id = s.id
            ORDER BY s.video_id, s.scene_index
            """
        ):
            if header_prefix is None:
                needs = True
            else:
                fast_w = _fast_image_width(bytes(header_prefix))
                if fast_w is not None:
                    needs = fast_w < THUMBNAIL_WIDTH if upgrade_low_res else False
                else:
                    full_row = conn.execute(
                        "SELECT thumbnail FROM scene_thumbnails WHERE scene_id = ?", (scene_id,)
                    ).fetchone()
                    needs = thumbnail_needs_redo(full_row[0] if full_row else None, upgrade_low_res=upgrade_low_res)
            if needs:
                todo_by_video.setdefault(video_id, []).append((scene_id, start_ms, end_ms))

        total_missing = sum(len(rows) for rows in todo_by_video.values())
        if total_missing == 0:
            return 0

        filepaths = dict(conn.execute("SELECT id, filepath FROM processed_videos"))
        handled = 0
        log(
            f"[diag] scene scout generate-thumbnails | {total_missing} thumbnails to make "
            f"across {len(todo_by_video)} videos"
        )
        if on_progress:
            on_progress("thumbnails", 0, total_missing)

        for video_id, scene_rows in todo_by_video.items():
            filepath = filepaths.get(video_id)
            v_path = Path(filepath) if filepath else None
            if v_path is None or not v_path.is_file():
                log(f"[diag] scene scout generate-thumbnails | skipping missing video file: {filepath}")
                handled += len(scene_rows)
                if on_progress:
                    on_progress("thumbnails", handled, total_missing)
                continue

            log(f"[diag] scene scout generate-thumbnails | {v_path.name}: {len(scene_rows)} thumbnails")

            def report_frames(done: int, _total: int, offset: int = handled) -> None:
                if on_progress:
                    on_progress("thumbnails", offset + done, total_missing)

            scenes = [(row[1], row[2]) for row in scene_rows]
            try:
                frames = sample_frames(v_path, scenes, on_progress=report_frames, max_patches=256)
            except Exception as e:
                log(f"[diag] scene scout generate-thumbnails | decode error on {v_path.name}: {e}")
                handled += len(scene_rows)
                continue

            batch_updates = [
                (scene_id, encode_thumbnail(frame))
                for (scene_id, _, _), frame in zip(scene_rows, frames)
            ]
            conn.executemany(
                "INSERT OR REPLACE INTO scene_thumbnails (scene_id, thumbnail) VALUES (?, ?)",
                batch_updates,
            )
            conn.commit()

            updated_count += len(batch_updates)
            handled += len(scene_rows)
            if on_progress:
                on_progress("thumbnails", handled, total_missing)

        if updated_count > 0:
            scoutdb._touch_updated_metadata(conn)

    if updated_count > 0:
        scoutdb.run_incremental_vacuum(db_path)
    return updated_count
