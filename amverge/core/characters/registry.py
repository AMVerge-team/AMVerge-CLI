from __future__ import annotations

import os
from typing import Any, Callable, Optional

from ..infra.config import get_amverge_config_dir
from ..infra.model_store import download_with_resume, load_registry_json, verify_sha256

_REGISTRY_DATA = load_registry_json(__file__)
CHARACTER_REGISTRY: dict[str, dict[str, Any]] = _REGISTRY_DATA["models"]

REQUIRED_CHARACTER_MODELS: tuple[str, ...] = (
    "anime-head-v2m",
    "anime-person-v1m",
    "anime-ccip-b36",
)


def get_character_models_dir() -> str:
    return os.path.join(get_amverge_config_dir(), "models", "characters")


def get_model_entry(key: str) -> Optional[dict[str, Any]]:
    return CHARACTER_REGISTRY.get(key)


def get_model_path(key: str) -> str:
    entry = CHARACTER_REGISTRY.get(key)
    if entry is None:
        raise KeyError(f"Unknown character model key: {key}")
    return os.path.join(get_character_models_dir(), entry["file"])


def is_model_downloaded(key: str, verify_hash: bool = False) -> bool:
    entry = CHARACTER_REGISTRY.get(key)
    if entry is None:
        return False
    path = os.path.join(get_character_models_dir(), entry["file"])
    if not os.path.isfile(path) or os.path.getsize(path) <= 0:
        return False
    if verify_hash:
        return verify_sha256(path, entry.get("hash"))
    return True


def download_model(
    key: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> str:
    entry = CHARACTER_REGISTRY.get(key)
    if entry is None:
        raise KeyError(f"Unknown character model key: {key}")
    dest = get_model_path(key)
    if is_model_downloaded(key):
        return dest

    url = entry["url"]
    expected_hash = entry.get("hash")
    name = entry.get("name", key)

    download_with_resume(
        url,
        dest,
        expected_hash=expected_hash,
        progress_cb=progress_cb,
        progress_formatter=lambda pct, dl, tot: f"Downloading {name}... {pct}%",
        done_message=f"Downloaded {name}",
        remove_dest_on_hash_mismatch=True,
    )
    return dest


def ensure_models(
    keys: Optional[tuple[str, ...] | list[str]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, str]:
    target_keys = list(keys) if keys is not None else list(REQUIRED_CHARACTER_MODELS)
    paths: dict[str, str] = {}
    for key in target_keys:
        paths[key] = download_model(key, progress_cb=progress_cb)
    return paths


def delete_model(key: str) -> bool:
    path = get_model_path(key)
    if os.path.exists(path):
        os.unlink(path)
        return True
    return False
