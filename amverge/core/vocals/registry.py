from __future__ import annotations

import os
from typing import Any, Callable, Optional

from ..infra.config import get_amverge_config_dir
from ..infra.model_store import download_with_resume, load_registry_json

_registry_data = load_registry_json(__file__)
_sources = _registry_data.get("_source", {})

DEFAULT_VOCAL_MODEL = "uvr_mdx_voc_ft"


def _build_model_entry(key: str, raw: dict[str, Any]) -> dict[str, Any]:
    entry = dict(raw)
    entry["key"] = key
    if "url" not in entry:
        base = _sources.get("uvr", "")
        entry["url"] = base + entry["file"]
    return entry


VOCALS_REGISTRY: dict[str, dict[str, Any]] = {
    key: _build_model_entry(key, raw)
    for key, raw in _registry_data.get("models", {}).items()
}
VOCAL_REGISTRY = VOCALS_REGISTRY


def get_vocal_model(key: str = DEFAULT_VOCAL_MODEL) -> Optional[dict[str, Any]]:
    return VOCALS_REGISTRY.get(key)


def get_vocals_dir() -> str:
    return os.path.join(get_amverge_config_dir(), "models", "vocals")


get_vocal_models_dir = get_vocals_dir


def get_vocal_model_path(key: str = DEFAULT_VOCAL_MODEL) -> str:
    entry = get_vocal_model(key)
    if entry is None or "file" not in entry:
        raise ValueError(f"Unknown vocal model: {key}")
    return os.path.join(get_vocals_dir(), entry["file"])


def is_vocal_model_downloaded(key: str = DEFAULT_VOCAL_MODEL) -> bool:
    entry = get_vocal_model(key)
    if entry is None or "file" not in entry:
        return False
    path = get_vocal_model_path(key)
    return os.path.isfile(path) and os.path.getsize(path) > 0


def download_vocal_model(
    key: str = DEFAULT_VOCAL_MODEL,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    retries: int = 3,
) -> bool:
    entry = get_vocal_model(key)
    if entry is None:
        raise ValueError(f"Unknown vocal model: {key}")
    dest = get_vocal_model_path(key)
    if is_vocal_model_downloaded(key):
        return True
    label = entry["file"]
    try:
        return download_with_resume(
            entry["url"],
            dest,
            expected_hash=entry.get("hash"),
            retries=retries,
            progress_cb=progress_cb,
            progress_formatter=lambda pct, _dl, _tot: f"Downloading {label}... {pct}%",
            done_message=f"Downloaded {label}",
            remove_dest_on_hash_mismatch=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Download failed for {label}: {exc}") from exc


def ensure_vocal_model(
    key: str = DEFAULT_VOCAL_MODEL,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    retries: int = 3,
) -> str:
    """Ensure the vocal isolation model is downloaded and return its local path."""
    if not is_vocal_model_downloaded(key):
        download_vocal_model(key, progress_cb=progress_cb, retries=retries)
    return get_vocal_model_path(key)


def delete_vocal_model(key: str = DEFAULT_VOCAL_MODEL) -> bool:
    """Delete a downloaded vocal isolation model file. Returns True if removed."""
    path = get_vocal_model_path(key)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False
