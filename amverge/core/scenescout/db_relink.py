"""media root consolidation and smart path relinking for scene scout."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from .cache import invalidate_embedding_cache
from .db_schema import _touch_updated_metadata, _utc_now_iso, connect
from .fingerprint import verify_content_fingerprint

_SHALLOW_POSIX_ROOTS = {"", "/", "/users", "/home", "/volumes", "/mnt", "/media", "/var", "/tmp"}


def _norm_slash_path(raw: str) -> str:
    s = str(raw).replace("\\", "/").strip()
    while "//" in s and not s.startswith("//"):
        s = s.replace("//", "/")
    if len(s) > 1 and s.endswith("/"):
        s = s.rstrip("/")
    return s


def _is_usable_media_root(norm_dir: str) -> bool:
    """reject bare drive letters or top-level os user dirs as media roots."""
    if not norm_dir:
        return False
    low = norm_dir.lower()
    if low in _SHALLOW_POSIX_ROOTS:
        return False
    # windows drive root like "c:" or "c:/"
    if 2 <= len(low) <= 3 and low[1] == ":":
        return False
    if low in ("c:/users",):
        return False
    parts = [p for p in norm_dir.split("/") if p]
    if low.startswith("/users/") or low.startswith("/home/") or (
        len(parts) >= 2 and parts[0].endswith(":") and parts[1].lower() == "users"
    ):
        # require at least <drive_or_root>/users/<username>/<folder>
        expected = 4 if parts[0].endswith(":") else 3
        return len(parts) >= expected
    if low.startswith("/volumes/") or low.startswith("/mnt/") or low.startswith("/media/"):
        return len(parts) >= 3
    return len(parts) >= 2


def _common_dir_prefix(dir_a: str, dir_b: str) -> Optional[str]:
    pa = dir_a.split("/")
    pb = dir_b.split("/")
    common: list[str] = []
    for a, b in zip(pa, pb):
        if a.lower() == b.lower():
            common.append(a)
        else:
            break
    if not common:
        return None
    joined = "/".join(common)
    if dir_a.startswith("/") and not joined.startswith("/"):
        joined = "/" + joined
    return joined


def _path_is_under_root(norm_filepath: str, norm_root: str) -> bool:
    fp_low = norm_filepath.lower()
    rt_low = norm_root.lower().rstrip("/")
    return fp_low.startswith(rt_low + "/")


def record_media_root(conn: sqlite3.Connection, filepath: str, explicit_root: Optional[str] = None) -> None:
    """record or consolidate a common root directory hint for filepath."""
    now = _utc_now_iso()
    if explicit_root:
        cand = _norm_slash_path(explicit_root)
        if _is_usable_media_root(cand):
            conn.execute(
                "INSERT OR IGNORE INTO media_roots (root_path, added_at) VALUES (?, ?)",
                (cand, now),
            )
            return

    norm_fp = _norm_slash_path(filepath)
    if "/" not in norm_fp:
        return
    parent = str(PurePosixPath(norm_fp).parent)
    if not _is_usable_media_root(parent):
        return

    existing = [r[0] for r in conn.execute("SELECT root_path FROM media_roots").fetchall()]
    for root in existing:
        if _path_is_under_root(norm_fp, root):
            return
        if _path_is_under_root(root + "/x", parent) and root.lower() != parent.lower():
            # new file sits in an ancestor directory of an existing narrower root
            conn.execute("DELETE FROM media_roots WHERE root_path = ?", (root,))
            conn.execute("INSERT OR IGNORE INTO media_roots (root_path, added_at) VALUES (?, ?)", (parent, now))
            return
        common = _common_dir_prefix(root, parent)
        if common and _is_usable_media_root(common):
            conn.execute("DELETE FROM media_roots WHERE root_path = ?", (root,))
            conn.execute("INSERT OR IGNORE INTO media_roots (root_path, added_at) VALUES (?, ?)", (common, now))
            return

    conn.execute("INSERT OR IGNORE INTO media_roots (root_path, added_at) VALUES (?, ?)", (parent, now))


def _derive_relative_candidates(old_filepath: str, roots: list[str]) -> list[str]:
    """derive candidate relative paths for old_filepath against stored media_roots."""
    norm_fp = _norm_slash_path(old_filepath)
    candidates: list[str] = []
    # longest matching root first
    matching = sorted(
        (r for r in roots if _path_is_under_root(norm_fp, r)),
        key=lambda r: len(r),
        reverse=True,
    )
    for root in matching:
        rel = norm_fp[len(root.rstrip("/")) + 1 :]
        if rel and rel not in candidates:
            candidates.append(rel)
        # include <root_tail>/<rel> in case user pointed at the parent of root
        root_tail = PurePosixPath(root.rstrip("/")).name
        if root_tail:
            prefixed = f"{root_tail}/{rel}"
            if prefixed not in candidates:
                candidates.append(prefixed)
    return candidates


def relink_database_paths(
    path: str | Path,
    search_roots: list[str | Path],
    *,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """relink missing processed_videos rows under search_roots."""
    from .db_migrations import ensure_v4_ready

    p = Path(path).resolve()
    ensure_v4_ready(p)

    dirs = [Path(sr).expanduser().resolve() for sr in search_roots if Path(sr).expanduser().is_dir()]
    with connect(p) as conn:
        roots = [r[0] for r in conn.execute("SELECT root_path FROM media_roots").fetchall()]
        videos = conn.execute(
            "SELECT id, filepath, file_size, content_fingerprint FROM processed_videos ORDER BY id"
        ).fetchall()
        existing_paths = {str(Path(r[1])) for r in videos}

        missing = [r for r in videos if not Path(r[1]).is_file()]
        if not missing or not dirs:
            return {
                "database": str(p),
                "checked": len(videos),
                "missing": len(missing),
                "relinked": 0,
                "unresolved": len(missing),
                "updated": [],
            }

        # lazy index of candidate files by size and lowercase basename
        walked = False
        by_size: dict[int, list[Path]] = {}
        by_name: dict[str, list[Path]] = {}

        def ensure_walked() -> None:
            nonlocal walked
            if walked:
                return
            walked = True
            for base in dirs:
                for root_dir, _subdirs, files in os.walk(base):
                    for fn in files:
                        cand = Path(root_dir) / fn
                        try:
                            sz = cand.stat().st_size
                        except OSError:
                            continue
                        by_size.setdefault(sz, []).append(cand)
                        by_name.setdefault(fn.lower(), []).append(cand)

        def matches_video(cand: Path, exp_size: Optional[int], exp_fp: Optional[str]) -> bool:
            if not cand.is_file():
                return False
            if verify_hash and (exp_size is not None or exp_fp):
                return verify_content_fingerprint(cand, exp_size, exp_fp)
            return True

        updated: list[dict[str, Any]] = []
        for vid_id, old_fp, f_size, c_fp in missing:
            chosen: Optional[Path] = None
            rel_candidates = _derive_relative_candidates(old_fp, roots)
            basename = Path(_norm_slash_path(old_fp)).name

            # 1. try media_roots relative paths directly under each search_root
            for base in dirs:
                for rel in rel_candidates:
                    cand = base.joinpath(*rel.split("/"))
                    if matches_video(cand, f_size, c_fp):
                        chosen = cand.resolve()
                        break
                if chosen:
                    break

            # 2. try direct basename in search_root
            if chosen is None:
                for base in dirs:
                    cand = base / basename
                    if matches_video(cand, f_size, c_fp):
                        chosen = cand.resolve()
                        break

            # 3. walk search_roots by basename, then content fingerprint for renames
            if chosen is None:
                ensure_walked()
                for cand in by_name.get(basename.lower(), []):
                    if matches_video(cand, f_size, c_fp):
                        chosen = cand.resolve()
                        break

            if chosen is None and f_size is not None and c_fp:
                ensure_walked()
                for cand in by_size.get(int(f_size), []):
                    if verify_content_fingerprint(cand, f_size, c_fp):
                        chosen = cand.resolve()
                        break

            if chosen is not None:
                new_str = str(chosen)
                if new_str in existing_paths and new_str != old_fp:
                    continue
                try:
                    conn.execute(
                        "UPDATE processed_videos SET filepath = ? WHERE id = ?",
                        (new_str, vid_id),
                    )
                    existing_paths.discard(old_fp)
                    existing_paths.add(new_str)
                    record_media_root(conn, new_str)
                    updated.append({"id": vid_id, "oldPath": old_fp, "newPath": new_str})
                except sqlite3.IntegrityError:
                    continue

        if updated:
            _touch_updated_metadata(conn)

    if updated:
        invalidate_embedding_cache(p)

    return {
        "database": str(p),
        "checked": len(videos),
        "missing": len(missing),
        "relinked": len(updated),
        "unresolved": len(missing) - len(updated),
        "updated": updated,
    }
