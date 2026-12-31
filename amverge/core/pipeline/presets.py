import json
import os
import re
from pathlib import Path
from typing import Optional

from ..infra.config import get_amverge_config_dir

_PRESET_NAME_RE = re.compile(
    r"\A[^\s./\\<>:\"|?*\x00-\x1f\x7f](?:[^\x00-\x1f\x7f/\\<>:\"|?*]{0,126}[^\s./\\<>:\"|?*\x00-\x1f\x7f])?\Z"
)


def _get_pipelines_dir():
    d = os.path.join(get_amverge_config_dir(), "pipelines")
    os.makedirs(d, exist_ok=True)
    return d


def _preset_path(name: str) -> str:
    if not isinstance(name, str) or not _PRESET_NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(
            f"Invalid preset name: {name!r} (no path separators, '..', control/invalid filename chars, or leading/trailing dots/spaces)"
        )
    base_dir = Path(_get_pipelines_dir()).resolve()
    target = (base_dir / f"{name}.json").resolve()
    if target.parent != base_dir:
        raise ValueError(f"Invalid preset name: {name!r}")
    return str(target)


def list_presets():
    d = _get_pipelines_dir()
    presets = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            presets.append(f[:-5])
    return presets


def load_preset(name: str) -> Optional[dict]:
    path = _preset_path(name)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_preset(name: str, config: dict):
    path = _preset_path(name)
    payload = {**config, "name": name}
    tmp_path = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def delete_preset(name: str) -> bool:
    path = _preset_path(name)
    if os.path.exists(path):
        os.unlink(path)
        return True
    return False


def _resolve_top_level_config(config: dict) -> dict:
    if "deadframes" not in config:
        config["deadframes"] = {}
    if "upscale" not in config:
        config["upscale"] = {}
    if "interpolate" not in config:
        config["interpolate"] = {}
    return config
