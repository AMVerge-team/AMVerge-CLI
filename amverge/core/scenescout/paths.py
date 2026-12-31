"""Where Scene Scout databases live.

One rule decides everything here: **the app owns the location, the CLI is told
about it.** The desktop app keeps every kind of storage under one user-chosen
root and moves the whole tree when that root changes, so the CLI must never
compute a path of its own when the app has given it one.

Resolution order, highest first:

1. ``--root`` on the command line
2. ``AMVERGE_SCENE_SCOUT_DIR`` in the environment
3. the standalone default under the user's data directory

The app always passes (1), so its databases follow the storage location the user
picked in Settings. A developer running the CLI on its own gets (3) and never has
to configure anything.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# shared with the app's `resolve_scene_scout_storage_dir`; changing one side orphans every database
STORAGE_DIR_NAME = "amverge-scene-scout"

DB_SUFFIX = ".scoutdb"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def default_root() -> Path:
    """Standalone location, used when neither the app nor the user says otherwise."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif os.uname().sysname == "Darwin":  # type: ignore[attr-defined]
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "AMVerge" / STORAGE_DIR_NAME


def resolve_root(explicit: str | Path | None = None) -> Path:
    """The directory holding every Scene Scout database."""
    from ..infra.config import configure_app_storage

    configure_app_storage()
    if explicit:
        return Path(explicit).expanduser().resolve()

    from_env = os.environ.get("AMVERGE_SCENE_SCOUT_DIR", "").strip()
    if from_env:
        return Path(from_env).expanduser().resolve()

    return default_root()


def sanitize_db_name(name: str) -> str:
    """Turn a user-typed database name into a safe file stem.

    The name reaches this from a text field in the app, so it is untrusted: path
    separators and ``..`` here would let a database be written outside the
    storage root.
    """
    cleaned = _UNSAFE.sub("_", name.strip()).strip("._-")
    return cleaned[:64].strip("._-") or "database"


SUPPORTED_DB_SUFFIXES = {".scoutdb", ".db", ".scdb", ".sqlite", ".sqlite3"}
_ALLOWED_SUFFIXES = ", ".join(sorted(SUPPORTED_DB_SUFFIXES))

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def has_supported_db_suffix(path: str | Path) -> bool:
    s = str(path).strip()
    if not s or s.endswith(("/", "\\")):
        return False
    return Path(s).suffix.lower() in SUPPORTED_DB_SUFFIXES


def _is_absolute_or_home_path(s: str) -> bool:
    return s.startswith(("/", "\\", "~/", "~\\")) or bool(_WIN_DRIVE_RE.match(s))


def _has_parent_ref(s: str) -> bool:
    return ".." in re.split(r"[\\/]+", re.sub(r"^[A-Za-z]:", "", s))


def looks_like_path(value: str | Path) -> bool:
    """True when `value` names an explicit file path rather than a database name."""
    s = str(value).strip()
    if not s:
        return False
    if _is_absolute_or_home_path(s):
        return True
    if _has_parent_ref(s):
        return False
    return s.startswith(("./", ".\\")) or has_supported_db_suffix(s)


def db_path(name: str | Path, root: str | Path | None = None) -> Path:
    s = str(name).strip()
    if _has_parent_ref(s) and not _is_absolute_or_home_path(s):
        raise ValueError(
            f"Parent directory traversal ('..') is not allowed in database path '{name}'; pass an absolute path instead"
        )
    if looks_like_path(s):
        path = Path(s).expanduser()
        if not has_supported_db_suffix(path):
            raise ValueError(f"Unsupported database path '{name}' (expected one of: {_ALLOWED_SUFFIXES})")
        resolved = path.resolve()
        if not has_supported_db_suffix(resolved):
            raise ValueError(f"Resolved path '{resolved}' is not a supported database file (expected one of: {_ALLOWED_SUFFIXES})")
        return resolved
    return resolve_root(root) / f"{sanitize_db_name(s)}{DB_SUFFIX}"


def resolve_db_path(database: str | Path, root: str | Path | None = None) -> Path:
    return db_path(database, root)


def list_db_paths(root: str | Path | None = None) -> list[Path]:
    directory = resolve_root(root)
    if not directory.is_dir():
        return []
    found: list[Path] = []
    for suffix in sorted(SUPPORTED_DB_SUFFIXES):
        found.extend(directory.glob(f"*{suffix}"))
    seen = set()
    result = []
    for p in sorted(found):
        resolved = p.resolve()
        if p.is_file() and resolved not in seen:
            seen.add(resolved)
            result.append(p)
    return result


def ensure_root(root: str | Path | None = None) -> Path:
    directory = resolve_root(root)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
