from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer

from ...ui import banner, console, make_table, ok, fail
from ...core.infra.config import get_amverge_config_dir, get_ffmpeg_dir, get_models_dir
from ...core.upscaling.registry import (
    UPSCALE_REGISTRY, get_ml_models, get_onnx_models,
)
from ...core.upscaling.weight_loader import (
    get_weight_path,
    is_weight_downloaded as _upscale_is_downloaded,
    download_weights as _upscale_download,
)
from ...core.upscaling.anime4k import (
    download_anime4k_shaders, is_anime4k_downloaded as _anime4k_is_downloaded, list_shaders, get_shader_dir,
)
from ...core.interpolation.registry import INTERPOLATION_REGISTRY
from ...core.interpolation.weight_loader import (
    is_weight_downloaded as _interp_is_downloaded,
    download_weights as _interp_download,
    get_weight_path as _interp_weight_path,
    _get_flow_weights_path as _interp_flow_weight_path,
)
from ...core.interpolation.flowframes import FLOWFRAMES_MODELS, is_flowframes_model_installed, flowframes_available
from ...core.vocals.registry import (
    VOCALS_REGISTRY,
    download_vocal_model as _vocal_download,
    get_vocal_model_path as _vocal_model_path,
    get_vocals_dir as _vocals_dir,
    is_vocal_model_downloaded as _vocal_is_downloaded,
)
from ...core.characters.registry import (
    CHARACTER_REGISTRY,
    get_character_models_dir,
    get_model_path as _char_model_path,
    is_model_downloaded as _char_is_downloaded,
    download_model as _char_download,
    delete_model as _char_delete,
)


def _format_size(size_bytes):
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"


def _upscale_model_size_bytes(key):
    from ...core.upscaling.artcnn import get_artcnn_chroma_path, get_artcnn_path

    entry = UPSCALE_REGISTRY.get(key, {})
    method = entry.get("method")

    if method == "ml":
        path = get_weight_path(key)
        return os.path.getsize(path) if os.path.isfile(path) else 0
    if method == "onnx":
        total = 0
        path = get_artcnn_path(key)
        if os.path.isfile(path):
            total += os.path.getsize(path)
        chroma_path = get_artcnn_chroma_path(key)
        if chroma_path and os.path.isfile(chroma_path):
            total += os.path.getsize(chroma_path)
        return total
    if method == "shader":
        shader_dir = get_shader_dir()
        files = [os.path.join(shader_dir, f) for f in list_shaders()]
        return sum(os.path.getsize(f) for f in files if os.path.isfile(f))
    return 0


def _upscale_model_size(key):
    entry = UPSCALE_REGISTRY.get(key, {})
    method = entry.get("method")
    if method not in ("ml", "onnx", "shader"):
        return "-"
    size = _upscale_model_size_bytes(key)
    if size > 0:
        return _format_size(size)
    return "0 B" if method == "shader" else "-"


def _delete_anime4k_files() -> int:
    import glob

    shader_dir = get_shader_dir()
    deleted = 0
    if not os.path.isdir(shader_dir):
        return 0
    for fp in glob.glob(os.path.join(shader_dir, "*.glsl")):
        os.unlink(fp)
        deleted += 1
    zip_path = os.path.join(shader_dir, "Anime4K_v4.0.zip")
    if os.path.isfile(zip_path):
        os.unlink(zip_path)
        deleted += 1
    return deleted


def _installed_artcnn_dependents(key: str, base_file: str) -> list[str]:
    from ...core.upscaling.artcnn import get_artcnn_chroma_path

    dependents: list[str] = []
    for other_key, other_entry in get_onnx_models().items():
        if other_key == key or other_entry.get("file") != base_file:
            continue
        if other_entry.get("chroma_file"):
            other_chroma = get_artcnn_chroma_path(other_key)
            if other_chroma and os.path.isfile(other_chroma):
                dependents.append(other_key)
    return dependents


def _delete_artcnn_model(key: str) -> bool:
    from ...core.upscaling.artcnn import get_artcnn_chroma_path, get_artcnn_path

    entry = get_onnx_models().get(key)
    if entry is None:
        return False

    base_file = entry.get("file", "")
    base_path = get_artcnn_path(key)
    chroma_path = get_artcnn_chroma_path(key)
    if chroma_path:
        deleted = False
        if os.path.isfile(chroma_path):
            os.unlink(chroma_path)
            deleted = True
        if deleted and not _installed_artcnn_dependents(key, base_file):
            if os.path.isfile(base_path):
                os.unlink(base_path)
        return deleted

    if not os.path.isfile(base_path):
        return False
    dependents = _installed_artcnn_dependents(key, base_file)
    if dependents:
        raise RuntimeError(
            f"Cannot delete {key}: shared base file is required by installed model(s): {', '.join(dependents)}"
        )
    os.unlink(base_path)
    return True


def _delete_interp_model(key: str) -> bool:
    entry = INTERPOLATION_REGISTRY.get(key, {})
    path = _interp_weight_path(key)
    deleted = False
    if os.path.isfile(path):
        os.unlink(path)
        deleted = True

    flow_file = entry.get("flow_file")
    if flow_file:
        # remove shared gmflow weights once no other installed model references them
        still_used = any(
            other_key != key
            and other_entry.get("flow_file") == flow_file
            and _interp_is_downloaded(other_key)
            for other_key, other_entry in INTERPOLATION_REGISTRY.items()
        )
        if not still_used:
            flow_path = _interp_flow_weight_path(flow_file)
            if os.path.isfile(flow_path):
                os.unlink(flow_path)
                deleted = True
    return deleted


def _upscale_is_downloaded_check(key):
    from ...core.upscaling.artcnn import is_artcnn_downloaded as _artcnn_is_downloaded

    entry = UPSCALE_REGISTRY.get(key, {})

    if entry.get("method") == "ml":
        return _upscale_is_downloaded(key)
    elif entry.get("method") == "onnx":
        return _artcnn_is_downloaded(key)
    elif entry.get("method") == "shader":
        return _anime4k_is_downloaded()
    return False


def models(
    upscale_only: bool = typer.Option(False, "--upscale", "-u", help="Show only upscale models"),
    interpolation_only: bool = typer.Option(False, "--interpolation", "-i", help="Show only interpolation models"),
    flowframes_only: bool = typer.Option(False, "--flowframes", "-ff", help="Show only Flowframes models"),
    depth_only: bool = typer.Option(False, "--depth", "-d", help="Show only depth models"),
    vocals_only: bool = typer.Option(False, "--vocals", help="Show only vocal isolation models"),
    characters_only: bool = typer.Option(False, "--characters", "-c", help="Show only character recognition models"),
    delete: Optional[str] = typer.Option(None, "--delete", help="Delete a model by key"),
    download: Optional[str] = typer.Option(None, "--download", help="Download a model by key"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show file paths and hashes"),
    show_storage: bool = typer.Option(False, "--storage", help="Show storage directories"),
    emit_json: bool = typer.Option(False, "--json", hidden=True, help="Emit machine-readable JSON instead of tables"),
) -> None:
    """Manage model files (upscaling, interpolation, depth, characters, and Flowframes).

    Without options, lists all models from all registries with download status.
    Use --upscale, --interpolation, --depth, --characters, or --flowframes to filter. Use --delete to remove a model,
    --download to fetch one.
    """
    show_both = (
        not upscale_only
        and not interpolation_only
        and not flowframes_only
        and not depth_only
        and not vocals_only
        and not characters_only
    )

    if emit_json:
        _models_json(
            delete,
            download,
            depth=show_both or depth_only,
            interpolation=show_both or interpolation_only,
            upscale=show_both or upscale_only,
            vocals=show_both or vocals_only,
            characters=show_both or characters_only,
        )
        return

    banner("models")

    if show_storage:
        models_dir = get_models_dir()
        config_dir = get_amverge_config_dir()
        console.print(f"  Upscale:       [dim]{models_dir}[/dim]")
        console.print(f"  Anime4K:       [dim]{os.path.join(models_dir, 'anime4k')}[/dim]")
        console.print(f"  ArtCNN ONNX:   [dim]{os.path.join(models_dir, 'artcnn')}[/dim]")
        console.print(f"  Interpolation: [dim]{os.path.join(config_dir, 'models', 'interpolation')}[/dim]")
        console.print(f"  Flowframes:    [dim]%LOCALAPPDATA%\\Flowframes\\FlowframesData\\pkgs\\[/dim]")
        console.print(f"  Depth:         [dim]{os.path.join(config_dir, 'models', 'depth')}[/dim]")
        console.print(f"  Vocals:        [dim]{_vocals_dir()}[/dim]")
        console.print(f"  Characters:    [dim]{get_character_models_dir()}[/dim]")
        console.print(f"  FFmpeg:        [dim]{os.path.join(get_ffmpeg_dir(), 'bin')}[/dim]")
        return

    if delete:
        _handle_delete(delete, upscale_only, interpolation_only, flowframes_only, depth_only, vocals_only, characters_only, show_both)
        return

    if download:
        _handle_download_action(download, upscale_only, interpolation_only, flowframes_only, depth_only, vocals_only, characters_only, show_both)
        return

    if show_both or upscale_only:
        _show_upscale_table(verbose)
    if show_both or interpolation_only:
        if upscale_only:
            console.print()
        _show_interpolation_table(verbose)
    if show_both or flowframes_only:
        if upscale_only or interpolation_only:
            console.print()
        _show_flowframes_table(verbose)
    if show_both or depth_only:
        if upscale_only or interpolation_only or flowframes_only:
            console.print()
        _show_depth_table(verbose)
    if show_both or vocals_only:
        if upscale_only or interpolation_only or flowframes_only or depth_only:
            console.print()
        _show_vocals_table(verbose)
    if show_both or characters_only:
        if upscale_only or interpolation_only or flowframes_only or depth_only or vocals_only:
            console.print()
        _show_characters_table(verbose)


def _handle_delete(key, upscale_only, interpolation_only, flowframes_only, depth_only, vocals_only, characters_only, show_both):
    from ...core.depth.registry import MODEL_CONFIGS
    in_upscale = key in UPSCALE_REGISTRY or key in get_ml_models() or key in get_onnx_models() or key == "anime4k"
    in_interp = key in INTERPOLATION_REGISTRY
    in_ff = key in FLOWFRAMES_MODELS
    in_depth = key in MODEL_CONFIGS
    in_vocals = key in VOCALS_REGISTRY
    in_chars = key in CHARACTER_REGISTRY

    if not in_upscale and not in_interp and not in_ff and not in_depth and not in_vocals and not in_chars:
        fail(f"Unknown key: {key}")
        raise typer.Exit(1)

    if in_upscale and (show_both or upscale_only):
        _do_upscale_delete(key)
    if in_interp and (show_both or interpolation_only):
        _do_interp_delete(key)
    if in_depth and (show_both or depth_only):
        _do_depth_delete(key)
    if in_vocals and (show_both or vocals_only):
        _do_vocal_delete(key)
    if in_chars and (show_both or characters_only):
        _do_character_delete(key)
    if in_ff:
        fail("Flowframes models are managed by Flowframes.exe, not amverge")


def _do_upscale_delete(key):
    if key in get_ml_models():
        path = get_weight_path(key)
        if os.path.exists(path):
            os.unlink(path)
            ok(f"Deleted: {key}")
        else:
            fail(f"Not on disk: {key}")
    elif key == "anime4k":
        deleted = _delete_anime4k_files()
        if deleted > 0:
            ok(f"Deleted {deleted} shader files")
        else:
            fail(f"Not on disk: {key}")
    elif key in get_onnx_models():
        try:
            if _delete_artcnn_model(key):
                ok(f"Deleted: {key}")
            else:
                fail(f"Not on disk: {key}")
        except RuntimeError as exc:
            fail(str(exc))
            raise typer.Exit(1)


def _do_interp_delete(key):
    if _delete_interp_model(key):
        ok(f"Deleted: {key}")
    else:
        fail(f"Not on disk: {key}")


def _handle_download_action(key, upscale_only, interpolation_only, flowframes_only, depth_only, vocals_only, characters_only, show_both):
    from ...core.depth.registry import MODEL_CONFIGS
    in_upscale = key in get_ml_models() or key == "anime4k" or key in get_onnx_models()
    in_interp = key in INTERPOLATION_REGISTRY
    in_ff = key in FLOWFRAMES_MODELS
    in_depth = key in MODEL_CONFIGS
    in_vocals = key in VOCALS_REGISTRY
    in_chars = key in CHARACTER_REGISTRY

    if not in_upscale and not in_interp and not in_ff and not in_depth and not in_vocals and not in_chars:
        fail(f"Unknown key: {key}")
        raise typer.Exit(1)

    if in_upscale and (show_both or upscale_only):
        _do_upscale_download(key)
    if in_interp and (show_both or interpolation_only):
        _do_interp_download(key)
    if in_depth and (show_both or depth_only):
        _do_depth_download(key)
    if in_vocals and (show_both or vocals_only):
        _do_vocal_download(key)
    if in_chars and (show_both or characters_only):
        _do_character_download(key)
    if in_ff:
        fail("Flowframes models are managed by Flowframes.exe, not amverge")


def _do_upscale_download(key):
    from ...core.upscaling.artcnn import download_artcnn

    if key in get_ml_models():
        entry = get_ml_models()[key]
        console.print(f"  Downloading [accent]{entry.get('name', key)}[/accent]...")
        try:
            success = _upscale_download(key)
        except Exception as exc:
            fail(f"Failed: {key}: {exc}")
            raise typer.Exit(1)
        ok(f"Downloaded: {key}") if success else fail(f"Failed: {key}")
    elif key == "anime4k":
        console.print("  Downloading [accent]Anime4K shaders[/accent]...")
        shaders = download_anime4k_shaders()
        ok(f"Downloaded {len(shaders)} shader files")
    elif key in get_onnx_models():
        entry = get_onnx_models()[key]
        console.print(f"  Downloading [accent]{entry.get('name', key)}[/accent]...")
        download_artcnn(key)
        ok(f"Downloaded: {key}")


def _do_interp_download(key):
    entry = INTERPOLATION_REGISTRY[key]
    console.print(f"  Downloading [accent]{entry.get('name', key)}[/accent]...")
    _interp_download(key)
    ok(f"Downloaded: {key}")


def _models_json(delete, download, depth, interpolation, upscale, vocals=True, characters=True):
    import json

    if download:
        result = {"result": _json_download(download)}
    elif delete:
        result = {"result": _json_delete(delete)}
    else:
        payload = {"depth": [], "interpolation": [], "upscale": [], "vocals": [], "characters": []}
        if upscale:
            for key, entry in UPSCALE_REGISTRY.items():
                payload["upscale"].append(_upscale_json_entry(key, entry))
        if depth:
            from ...core.depth.registry import MODEL_CONFIGS
            for key, cfg in MODEL_CONFIGS.items():
                payload["depth"].append(_depth_json_entry(key, cfg))
        if interpolation:
            for key, entry in INTERPOLATION_REGISTRY.items():
                payload["interpolation"].append(_interp_json_entry(key, entry))
        if vocals:
            for key, entry in VOCALS_REGISTRY.items():
                payload["vocals"].append(_vocal_json_entry(key, entry))
        if characters:
            for key, entry in CHARACTER_REGISTRY.items():
                payload["characters"].append(_character_json_entry(key, entry))
        result = payload

    print(json.dumps(result), flush=True)


def _entry_size_bytes(path, entry):
    on_disk = os.path.getsize(path) if os.path.exists(path) else 0
    return on_disk or entry.get("size_bytes", 0)


def _print_model_footer(downloaded_count, total_count, label):
    console.print(
        f"  [dim]{downloaded_count}/{total_count} {label} downloaded[/]  "
        f"[dim]--download <key> | --delete <key> | --verbose | --storage[/]"
    )


def _vocal_json_entry(key, entry):
    path = _vocal_model_path(key)
    return {
        "key": key,
        "name": entry.get("name", key),
        "method": entry.get("method", "onnx"),
        "file": entry.get("file", ""),
        "sizeBytes": _entry_size_bytes(path, entry),
        "downloaded": _vocal_is_downloaded(key),
        "summary": entry.get("description", ""),
    }


def _character_json_entry(key, entry):
    path = _char_model_path(key)
    return {
        "key": key,
        "name": entry.get("name", key),
        "method": entry.get("method", "onnx"),
        "file": entry.get("file", ""),
        "sizeBytes": _entry_size_bytes(path, entry),
        "downloaded": _char_is_downloaded(key),
        "label": entry.get("license", ""),
        "summary": entry.get("description", ""),
        "license": entry.get("license", ""),
    }


def _depth_json_entry(key, cfg):
    from ...core.depth.registry import is_model_downloaded
    path = _depth_model_path(key)
    on_disk = os.path.getsize(path) if path and os.path.exists(path) else 0
    # fall back to the registry's declared size so a row can state what the
    # download costs before it happens, not only afterwards
    size = on_disk or cfg.get("size_bytes", 0)
    return {
        "key": key,
        "name": f"Depth-Anything-V2-{key.upper()}",
        "method": "depth",
        "file": cfg.get("file", ""),
        "sizeBytes": size,
        "downloaded": is_model_downloaded(key),
        "label": cfg.get("label", ""),
        "summary": cfg.get("summary", ""),
    }


def _interp_json_entry(key, entry):
    path = _interp_weight_path(key)
    size = os.path.getsize(path) if os.path.exists(path) else 0
    return {
        "key": key,
        "name": entry.get("name", key),
        "method": entry.get("method", "rife"),
        "file": entry.get("file", ""),
        "sizeBytes": size,
        "downloaded": _interp_is_downloaded(key),
    }


def _upscale_json_entry(key, entry):
    on_disk = _upscale_model_size_bytes(key)
    size = on_disk or entry.get("size_bytes", 0)
    method = entry.get("method")
    return {
        "key": key,
        "name": entry.get("name", key),
        "method": method,
        "file": entry.get("file", ""),
        "sizeBytes": size,
        "downloaded": _upscale_is_downloaded_check(key),
        "label": "/".join(f"{s}x" for s in entry.get("scales", [])),
        "summary": entry.get("description", ""),
        "scales": entry.get("scales", []),
    }


def _json_upscale_action(key, action):
    from ...core.upscaling.artcnn import download_artcnn

    method = UPSCALE_REGISTRY[key].get("method")
    if action == "download":
        if method == "ml":
            if not _upscale_download(key):
                raise RuntimeError(f"Failed: {key}")
        elif method == "onnx":
            download_artcnn(key)
        else:
            download_anime4k_shaders()
        return f"Downloaded: {key}"

    if method == "shader":
        if _delete_anime4k_files() == 0:
            raise RuntimeError(f"Not on disk: {key}")
        return f"Deleted: {key}"
    if method == "onnx":
        if not _delete_artcnn_model(key):
            raise RuntimeError(f"Not on disk: {key}")
        return f"Deleted: {key}"
    path = get_weight_path(key)
    if not os.path.exists(path):
        raise RuntimeError(f"Not on disk: {key}")
    os.unlink(path)
    return f"Deleted: {key}"


def _json_download(key):
    from ...core.depth.registry import MODEL_CONFIGS

    if key in UPSCALE_REGISTRY:
        try:
            message = _json_upscale_action(key, "download")
            return {"ok": True, "action": "download", "key": key, "message": message}
        except Exception as exc:
            return {"ok": False, "action": "download", "key": key, "message": str(exc)}

    if key in MODEL_CONFIGS:
        from ...core.depth.depth_map import download_model as _depth_download
        try:
            _depth_download(key)
            return {"ok": True, "action": "download", "key": key, "message": f"Downloaded: {key}"}
        except Exception as exc:
            return {"ok": False, "action": "download", "key": key, "message": str(exc)}

    if key in INTERPOLATION_REGISTRY:
        try:
            success = _interp_download(key)
        except Exception as exc:
            return {"ok": False, "action": "download", "key": key, "message": str(exc)}
        if success:
            return {"ok": True, "action": "download", "key": key, "message": f"Downloaded: {key}"}
        return {"ok": False, "action": "download", "key": key, "message": f"Failed: {key}"}

    if key in VOCALS_REGISTRY:
        try:
            _vocal_download(key)
            return {"ok": True, "action": "download", "key": key, "message": f"Downloaded: {key}"}
        except Exception as exc:
            return {"ok": False, "action": "download", "key": key, "message": str(exc)}

    if key in CHARACTER_REGISTRY:
        try:
            _char_download(key)
            return {"ok": True, "action": "download", "key": key, "message": f"Downloaded: {key}"}
        except Exception as exc:
            return {"ok": False, "action": "download", "key": key, "message": str(exc)}

    return {"ok": False, "action": "download", "key": key, "message": f"Unknown key: {key}"}


def _json_delete(key):
    from ...core.depth.registry import MODEL_CONFIGS

    if key in UPSCALE_REGISTRY:
        try:
            message = _json_upscale_action(key, "delete")
            return {"ok": True, "action": "delete", "key": key, "message": message}
        except Exception as exc:
            return {"ok": False, "action": "delete", "key": key, "message": str(exc)}

    if key in MODEL_CONFIGS:
        path = _depth_model_path(key)
        if path and os.path.exists(path):
            os.unlink(path)
            return {"ok": True, "action": "delete", "key": key, "message": f"Deleted: {key}"}
        return {"ok": False, "action": "delete", "key": key, "message": f"Not on disk: {key}"}

    if key in INTERPOLATION_REGISTRY:
        if _delete_interp_model(key):
            return {"ok": True, "action": "delete", "key": key, "message": f"Deleted: {key}"}
        return {"ok": False, "action": "delete", "key": key, "message": f"Not on disk: {key}"}

    if key in VOCALS_REGISTRY:
        path = _vocal_model_path(key)
        if os.path.exists(path):
            os.unlink(path)
            return {"ok": True, "action": "delete", "key": key, "message": f"Deleted: {key}"}
        return {"ok": False, "action": "delete", "key": key, "message": f"Not on disk: {key}"}

    if key in CHARACTER_REGISTRY:
        if _char_delete(key):
            return {"ok": True, "action": "delete", "key": key, "message": f"Deleted: {key}"}
        return {"ok": False, "action": "delete", "key": key, "message": f"Not on disk: {key}"}

    return {"ok": False, "action": "delete", "key": key, "message": f"Unknown key: {key}"}


def _show_upscale_table(verbose):
    if verbose:
        columns = ("Key", "bright_black", {}), ("File", "bright_black", {}), ("Size", "bright_black", {}), ("Hash", "bright_black", {}), ("Status", "bright_black", {})
    else:
        columns = ("Model", "bright_black", {}), ("Method", "bright_black", {"width": 8}), ("Size", "bright_black", {}), ("", "bright_black", {})

    table = make_table(*columns, title=None)

    for key, entry in UPSCALE_REGISTRY.items():
        size = _upscale_model_size(key)
        downloaded = _upscale_is_downloaded_check(key)
        method_tag = {"ml": "[accent]ml[/]", "shader": "[#facc15]shader[/]", "onnx": "[#60a5fa]onnx[/]"}.get(entry["method"], entry["method"])
        status = "[accent]downloaded[/]" if downloaded else "[muted]not downloaded[/]"

        if verbose:
            if entry.get("method") == "ml":
                file = entry.get("file", "-")
                hash_val = (entry.get("hash", "")[:12] + "...") if entry.get("hash") else "-"
            elif entry.get("method") == "onnx":
                file = entry.get("file", "-")
                hash_val = "-"
            else:
                file = "shaders.zip"
                hash_val = "-"
            table.add_row(f"[bold]{key}[/]", file, size, hash_val, status)
        else:
            table.add_row(f"[bold]{entry['name']}[/]", method_tag, size, status)

    console.print(table)
    console.print()
    total = sum(1 for k in UPSCALE_REGISTRY if _upscale_is_downloaded_check(k))
    console.print(f"  [dim]{total}/{len(UPSCALE_REGISTRY)} upscale models downloaded[/]  "
                  f"[dim]--download <key> | --delete <key> | --verbose | --storage[/]")


def _show_interpolation_table(verbose):
    if verbose:
        columns = ("Key", "bright_black", {}), ("File", "bright_black", {}), ("Size", "bright_black", {}), ("Hash", "bright_black", {}), ("Status", "bright_black", {})
    else:
        columns = ("Model", "bright_black", {}), ("Method", "bright_black", {"width": 10}), ("Size", "bright_black", {}), ("", "bright_black", {})

    table = make_table(*columns, title=None)

    for key, entry in INTERPOLATION_REGISTRY.items():
        downloaded = _interp_is_downloaded(key)
        path = _interp_weight_path(key)
        size = _format_size(os.path.getsize(path)) if os.path.exists(path) else "-"
        method = entry.get("method", "rife")
        method_tag = "[#a78bfa]rife[/]" if method == "rife" else f"[#a78bfa]{method}[/]"
        status = "[accent]downloaded[/]" if downloaded else "[muted]not downloaded[/]"

        if verbose:
            file = entry.get("file", "-")
            hash_val = (entry.get("hash", "")[:12] + "...") if entry.get("hash") else "-"
            table.add_row(f"[bold]{key}[/]", file, size, hash_val, status)
        else:
            table.add_row(f"[bold]{entry['name']}[/]", method_tag, size, status)

    console.print(table)
    console.print()
    total = sum(1 for k in INTERPOLATION_REGISTRY if _interp_is_downloaded(k))
    console.print(f"  [dim]{total}/{len(INTERPOLATION_REGISTRY)} interpolation models downloaded[/]  "
                  f"[dim]--download <key> | --delete <key> | --verbose | --storage[/]")


def _show_flowframes_table(verbose):
    if not flowframes_available():
        return

    if verbose:
        columns = ("Key", "bright_black", {}), ("Engine", "bright_black", {}), ("Model", "bright_black", {}), ("", "bright_black", {})
    else:
        columns = ("Model", "bright_black", {}), ("Engine", "bright_black", {"width": 14}), ("", "bright_black", {})

    table = make_table(*columns, title=None)

    for key, entry in FLOWFRAMES_MODELS.items():
        installed = is_flowframes_model_installed(key)
        engine_tag = "[#a78bfa]rife[/]" if entry["engine"].startswith("Rife") else f"[#facc15]{entry['engine']}[/]"
        status = "[accent]installed[/]" if installed else "[muted]not installed[/]"

        if verbose:
            table.add_row(f"[bold]{key}[/]", entry["engine"], entry["model_name"], status)
        else:
            table.add_row(f"[bold]{entry['name']}[/]", engine_tag, status)

    console.print(table)
    console.print()
    total = sum(1 for k in FLOWFRAMES_MODELS if is_flowframes_model_installed(k))
    console.print(f"  [dim]{total}/{len(FLOWFRAMES_MODELS)} Flowframes models installed[/]  "
                  f"[dim]managed by Flowframes.exe | --verbose | --storage[/]")


def _depth_model_path(key):
    from ...core.depth.registry import MODEL_CONFIGS
    config = MODEL_CONFIGS.get(key, {})
    file = config.get("file", "")
    if not file:
        return None
    return os.path.join(get_amverge_config_dir(), "models", "depth", file)


def _depth_model_size(key):
    path = _depth_model_path(key)
    if path and os.path.exists(path):
        return _format_size(os.path.getsize(path))
    return "-"


def _do_depth_delete(key):
    path = _depth_model_path(key)
    if path and os.path.exists(path):
        os.unlink(path)
        ok(f"Deleted: {key}")
    else:
        fail(f"Not on disk: {key}")


def _do_depth_download(key):
    from ...core.depth.depth_map import download_model as _depth_download
    console.print(f"  Downloading [accent]Depth-Anything-V2-{key}[/accent]...")
    _depth_download(key)
    ok(f"Downloaded: {key}")


def _show_depth_table(verbose):
    from ...core.depth.registry import MODEL_CONFIGS, is_model_downloaded as _depth_is_downloaded

    if verbose:
        columns = ("Key", "bright_black", {}), ("File", "bright_black", {}), ("Size", "bright_black", {}), ("URL", "bright_black", {}), ("Status", "bright_black", {})
    else:
        columns = ("Model", "bright_black", {}), ("Size", "bright_black", {}), ("", "bright_black", {})

    table = make_table(*columns, title=None)

    for key, config in MODEL_CONFIGS.items():
        downloaded = _depth_is_downloaded(key)
        size = _depth_model_size(key)
        status = "[accent]downloaded[/]" if downloaded else "[muted]not downloaded[/]"

        if verbose:
            file = config.get("file", "-")
            url = config.get("url", "-")
            table.add_row(f"[bold]{key}[/]", file, size, url[:80] + "..." if len(url) > 80 else url, status)
        else:
            name = f"Depth-Anything-V2-{key.upper()}"
            table.add_row(f"[bold]{name}[/]", size, status)

    console.print(table)
    console.print()
    total = sum(1 for k in MODEL_CONFIGS if _depth_is_downloaded(k))
    console.print(f"  [dim]{total}/{len(MODEL_CONFIGS)} depth models downloaded[/]  "
                  f"[dim]--download <key> | --delete <key> | --verbose | --storage[/]")


def _do_vocal_delete(key):
    path = _vocal_model_path(key)
    if os.path.exists(path):
        os.unlink(path)
        ok(f"Deleted: {key}")
    else:
        fail(f"Not on disk: {key}")


def _do_character_delete(key):
    if _char_delete(key):
        ok(f"Deleted: {key}")
    else:
        fail(f"Not on disk: {key}")


def _do_vocal_download(key):
    entry = VOCALS_REGISTRY[key]
    console.print(f"  Downloading [accent]{entry.get('name', key)}[/accent]...")
    _vocal_download(key)
    ok(f"Downloaded: {key}")


def _show_vocals_table(verbose):
    if verbose:
        columns = ("Key", "bright_black", {}), ("File", "bright_black", {}), ("Size", "bright_black", {}), ("URL", "bright_black", {}), ("Status", "bright_black", {})
    else:
        columns = ("Model", "bright_black", {}), ("Method", "bright_black", {"width": 8}), ("Size", "bright_black", {}), ("", "bright_black", {})

    table = make_table(*columns, title=None)

    for key, entry in VOCALS_REGISTRY.items():
        downloaded = _vocal_is_downloaded(key)
        path = _vocal_model_path(key)
        size = _format_size(os.path.getsize(path)) if os.path.exists(path) else _format_size(entry.get("size_bytes", 0))
        status = "[accent]downloaded[/]" if downloaded else "[muted]not downloaded[/]"

        if verbose:
            url = entry.get("url", "-")
            table.add_row(f"[bold]{key}[/]", entry.get("file", "-"), size, url[:80] + "..." if len(url) > 80 else url, status)
        else:
            table.add_row(f"[bold]{entry['name']}[/]", "[#60a5fa]onnx[/]", size, status)

    console.print(table)
    console.print()
    total = sum(1 for k in VOCALS_REGISTRY if _vocal_is_downloaded(k))
    _print_model_footer(total, len(VOCALS_REGISTRY), "vocal models")


def _do_character_download(key):
    entry = CHARACTER_REGISTRY[key]
    console.print(f"  Downloading [accent]{entry.get('name', key)}[/accent]...")
    _char_download(key)
    ok(f"Downloaded: {key}")


def _show_characters_table(verbose):
    if verbose:
        columns = ("Key", "bright_black", {}), ("File", "bright_black", {}), ("Size", "bright_black", {}), ("Hash", "bright_black", {}), ("Status", "bright_black", {})
    else:
        columns = ("Model", "bright_black", {}), ("License", "bright_black", {"width": 10}), ("Size", "bright_black", {}), ("", "bright_black", {})

    table = make_table(*columns, title=None)

    for key, entry in CHARACTER_REGISTRY.items():
        downloaded = _char_is_downloaded(key)
        path = _char_model_path(key)
        size = _format_size(os.path.getsize(path)) if os.path.exists(path) else _format_size(entry.get("size_bytes", 0))
        status = "[accent]downloaded[/]" if downloaded else "[muted]not downloaded[/]"

        if verbose:
            file = entry.get("file", "-")
            hash_val = (entry.get("hash", "")[:12] + "...") if entry.get("hash") else "-"
            table.add_row(f"[bold]{key}[/]", file, size, hash_val, status)
        else:
            table.add_row(f"[bold]{entry.get('name', key)}[/]", entry.get("license", "-"), size, status)

    console.print(table)
    console.print()
    total = sum(1 for k in CHARACTER_REGISTRY if _char_is_downloaded(k))
    _print_model_footer(total, len(CHARACTER_REGISTRY), "character models")
