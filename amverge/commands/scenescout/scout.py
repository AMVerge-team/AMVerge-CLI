"""`amverge scout` - natural-language scene search.

A Typer sub-app rather than a flat command, because Scene Scout has several
verbs that share one storage root. It is registered on the main app in
``amverge/cli.py``.

Every subcommand takes ``--root`` and ``--json``. Those two flags are the whole
app integration: AMVerge passes the storage folder the user chose in Settings
and parses the JSON, and a developer running the CLI by hand omits both and gets
a table against the standalone default.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import NoReturn, Optional

import typer

from ...ui import banner, console, make_table, fail


def _ensure_db_ready_cli(path: Path, as_json: bool) -> None:
    """Ensure ``path`` is v4-ready; prompt in interactive CLI or fail cleanly."""
    from ...core.scenescout import db as scoutdb
    from ...core.scenescout.types import SchemaUpgradeRequiredError, UnsupportedSchemaError

    try:
        scoutdb.ensure_v4_ready(path)
    except UnsupportedSchemaError as exc:
        if as_json:
            _emit({"error": str(exc), "schemaStatus": "unsupported_newer", "path": str(path)}, True)
            raise typer.Exit(1)
        fail(str(exc))
        raise typer.Exit(1)
    except SchemaUpgradeRequiredError as exc:
        if not as_json and sys.stdin.isatty():
            console.print(f"[yellow]{exc}[/yellow]")
            if typer.confirm("Upgrade this database to v4 now? (A .v3.bak backup will be saved)", default=False):
                _, bak = scoutdb.upgrade_database(path, backup=True)
                if bak:
                    console.print(f"[dim]Backup saved to {bak}[/dim]")
                return
        if as_json:
            _emit({"error": str(exc), "schemaStatus": "needs_upgrade", "path": str(path)}, True)
            raise typer.Exit(1)
        fail(f"{exc} Run: amverge scout upgrade \"{path}\"")
        raise typer.Exit(1)
    except ValueError as exc:
        if as_json:
            _emit({"error": str(exc), "path": str(path)}, True)
            raise typer.Exit(1)
        fail(str(exc))
        raise typer.Exit(1)

scout = typer.Typer(
    name="scout",
    help="Search video scenes by description (Scene Scout).",
    no_args_is_help=True,
)


def _emit(payload: object, as_json: bool) -> None:
    """JSON goes to stdout verbatim, so the app can parse it without stripping."""
    if as_json:
        print(json.dumps(payload, indent=None, separators=(",", ":")))


def _fail_cli(msg: str, as_json: bool, *, extra: Optional[dict] = None) -> NoReturn:
    if as_json:
        payload = dict(extra or {})
        payload["error"] = msg
        _emit(payload, True)
        raise typer.Exit(1)
    fail(msg)
    raise typer.Exit(1)


def _resolve_db_path_cli(
    database: str,
    root: Optional[Path],
    as_json: bool,
    *,
    extra: Optional[dict] = None,
) -> Path:
    from ...core.scenescout.paths import db_path

    try:
        return db_path(database, root)
    except ValueError as exc:
        _fail_cli(str(exc), as_json, extra=extra)


@scout.command("databases")
def databases(
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """List every Scene Scout database and what it holds."""
    from ...core.scenescout import db as scoutdb

    infos = scoutdb.list_databases(root)

    if as_json:
        _emit({"databases": [i.to_json() for i in infos]}, True)
        return

    banner("scout databases")
    if not infos:
        console.print("[dim]No databases yet. Create one with: amverge scout create <name>[/dim]")
        return

    table = make_table(
        ("Name", "bold", {}),
        ("Schema", None, {}),
        ("Videos", None, {"justify": "right"}),
        ("Scenes", None, {"justify": "right"}),
        ("Size", None, {"justify": "right"}),
        ("Path", "bright_black", {"overflow": "fold"}),
    )
    for info in infos:
        if info.schema_status == "needs_upgrade":
            schema_label = f"[yellow]v{info.schema_version} (needs upgrade)[/yellow]"
        elif info.schema_status == "unsupported_newer":
            schema_label = f"[red]v{info.schema_version} (unsupported)[/red]"
        else:
            schema_label = f"v{info.schema_version}"
        table.add_row(
            info.name,
            schema_label,
            str(info.video_count),
            str(info.scene_count),
            f"{info.size_bytes / 1_048_576:.1f} MB",
            info.path,
        )
    console.print(table)


@scout.command("create")
def create(
    name: str = typer.Argument(..., help="Database name"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Create an empty database."""
    from ...core.scenescout import db as scoutdb

    try:
        path = scoutdb.create_database(name, root)
    except ValueError as exc:
        _fail_cli(str(exc), as_json, extra={"name": name})
    info = scoutdb.database_info(path)

    if as_json:
        _emit({"database": info.to_json()}, True)
        return

    banner("scout create")
    console.print(f"Created [bold]{info.name}[/bold]")
    console.print(f"[dim]{info.path}[/dim]")


@scout.command("delete")
def delete(
    name: str = typer.Argument(..., help="Database name"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Delete a database and everything indexed into it."""
    from ...core.scenescout import db as scoutdb

    try:
        removed = scoutdb.delete_database(name, root)
    except ValueError as exc:
        _fail_cli(str(exc), as_json, extra={"deleted": False, "name": name})

    if as_json:
        _emit({"deleted": removed, "name": name}, True)
        return

    banner("scout delete")
    if removed:
        console.print(f"Deleted [bold]{name}[/bold]")
    else:
        fail(f"No database named {name}")
        raise typer.Exit(1)


@scout.command("info")
def info(
    database: str = typer.Argument(..., help="Database name or path"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Stats for one database, including one saved outside the storage folder."""
    from ...core.scenescout import db as scoutdb

    path = _resolve_db_path_cli(database, root, as_json)
    if not path.is_file():
        if as_json:
            _emit({"error": "database not found", "path": str(path)}, True)
            raise typer.Exit(1)
        fail(f"No database at {path}")
        raise typer.Exit(1)

    result = scoutdb.database_info(path)
    if as_json:
        _emit({"database": result.to_json()}, True)
        return

    banner("scout info")
    console.print(f"Name    : {result.name}")
    console.print(f"Path    : {result.path}")
    console.print(f"Schema  : v{result.schema_version}" + (f" ({result.database_id})" if result.database_id else ""))
    console.print(f"Videos  : {result.video_count}")
    console.print(f"Scenes  : {result.scene_count}")
    console.print(f"Model   : {result.model_version}")
    if result.created_by_app:
        console.print(f"Created : {result.created_by_app} {result.created_by_version or ''} ({result.created_at or 'n/a'})")
    if result.updated_by_app:
        console.print(f"Updated : {result.updated_by_app} {result.updated_by_version or ''} ({result.updated_at or 'n/a'})")
    if result.media_roots:
        console.print(f"Roots   : {', '.join(result.media_roots)}")


@scout.command("open")
def open_db(
    path: str = typer.Argument(..., help="Path to database file"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    from ...core.scenescout import db as scoutdb

    resolved = _resolve_db_path_cli(path, root, as_json)
    if not resolved.is_file():
        if as_json:
            _emit({"error": f"Database file not found: {resolved}", "path": str(resolved)}, True)
            raise typer.Exit(1)
        fail(f"Database file not found: {resolved}")
        raise typer.Exit(1)
    _ensure_db_ready_cli(resolved, as_json)
    result = scoutdb.open_database(resolved)

    if as_json:
        _emit({"database": result.to_json()}, True)
        return

    banner("scout open")
    console.print(f"Name   : {result.name}")
    console.print(f"Path   : {result.path}")
    console.print(f"Videos : {result.video_count}")
    console.print(f"Scenes : {result.scene_count}")


@scout.command("videos")
def videos(
    database: str = typer.Argument(..., help="Database name"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """List the videos indexed into a database."""
    from ...core.scenescout import db as scoutdb

    path = _resolve_db_path_cli(database, root, as_json, extra={"videos": []})
    if not path.is_file():
        if as_json:
            _emit({"videos": [], "error": "database not found"}, True)
            raise typer.Exit(1)
        fail(f"No database named {database}")
        raise typer.Exit(1)

    entries = scoutdb.list_videos(path)

    if as_json:
        _emit({"videos": [v.to_json() for v in entries]}, True)
        return

    banner("scout videos")
    if not entries:
        console.print("[dim]Nothing indexed yet.[/dim]")
        return

    table = make_table(
        ("ID", None, {"justify": "right"}),
        ("Name", "bold", {}),
        ("Scenes", None, {"justify": "right"}),
        ("Status", None, {}),
    )
    for video in entries:
        table.add_row(str(video.id), Path(video.filepath).name, str(video.scene_count), video.status)
    console.print(table)


@scout.command("delete-video")
def delete_video(
    database: str = typer.Argument(..., help="Database name or path"),
    video_identifier: Optional[str] = typer.Argument(None, help="Video ID or filepath to remove"),
    id: Optional[int] = typer.Option(None, "--id", help="Video ID to remove"),
    video: Optional[str] = typer.Option(None, "--video", help="Video filepath to remove"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    from ...core.scenescout import db as scoutdb

    if id is None and not video and video_identifier is not None:
        if video_identifier.isdigit():
            id = int(video_identifier)
        else:
            video = video_identifier

    path = _resolve_db_path_cli(database, root, as_json, extra={"deleted": False})
    if not path.is_file():
        if as_json:
            _emit({"deleted": False, "error": f"database not found at {path}"}, True)
            raise typer.Exit(1)
        fail(f"No database at {path}")
        raise typer.Exit(1)

    if id is None and not video:
        if as_json:
            _emit({"deleted": False, "error": "specify --id or --video to delete"}, True)
            raise typer.Exit(1)
        fail("Specify a video ID or filepath to delete")
        raise typer.Exit(1)

    removed = scoutdb.remove_video(path, video_id=id, filepath=video)

    if as_json:
        _emit({"deleted": removed, "database": str(path), "id": id, "video": video}, True)
        return

    banner("scout delete-video")
    if removed:
        console.print(f"Removed video from [bold]{path.name}[/bold]")
    else:
        fail(f"Video not found in {path.name}")
        raise typer.Exit(1)


scout.command("remove-video", hidden=True)(delete_video)


@scout.command("add")
def add(
    video: Path = typer.Argument(..., help="Video file to index", exists=True),
    database: str = typer.Option(..., "--db", help="Database name"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    device: Optional[str] = typer.Option(None, "--device", help="auto, cuda, xpu, mps or cpu"),
    max_patches: int = typer.Option(256, "--max-patches", help="Model patch budget"),
    batch_size: Optional[int] = typer.Option(None, "--batch-size", help="Frames per inference batch (auto-tuned by hardware when omitted)"),
    accurate: bool = typer.Option(False, "--accurate", help="Slower, more precise scene detection"),
    detector: str = typer.Option(
        "keyframe_detection",
        "--detector",
        help="Scene detector: keyframe_detection or transnetv2_gpu",
    ),
    no_thumbnails: bool = typer.Option(False, "--no-thumbnails", help="Skip thumbnail generation"),
    scenes_json: Optional[Path] = typer.Option(
        None,
        "--scenes-json",
        help="JSON [[start_ms, end_ms], ...] to index instead of detecting scenes",
        exists=True,
    ),
    merge_short: bool = typer.Option(False, "--merge-short", hidden=True),
    scene_cache_dir: Optional[Path] = typer.Option(None, "--scene-cache-dir", hidden=True),
    queue_item_id: Optional[int] = typer.Option(None, "--queue-item-id", hidden=True),
    source_folder: Optional[str] = typer.Option(None, "--source-folder", hidden=True),
    quality: str = typer.Option("balanced", "--quality", help="Indexing quality preset: instant, fast, balanced, or thorough"),
    append: bool = typer.Option(False, "--append", help="Append only new pre-cut scenes using the database's existing preset"),
    as_json: bool = typer.Option(False, "--json", help="Emit progress and result as JSON lines"),
) -> None:
    """Index a video into a database.

    ``--scenes-json`` skips detection and indexes the given ranges, for an episode
    the app has already imported and cut (its manifest's scene times).

    With ``--json`` this emits one JSON object per line: ``{"stage":...}``
    progress lines followed by a final ``{"done":true,...}``. The app reads it
    line by line to drive its progress bar, which is why progress is
    newline-delimited rather than one document at the end.
    """
    from ...core.scenescout import db as scoutdb
    from ...core.scenescout import indexing
    from ...core.scenescout.embedding import SceneScoutModelUnavailable
    from ...core.infra.ipc import log

    path = _resolve_db_path_cli(database, root, as_json)
    if not path.is_file() and root is None:
        scoutdb.create_database(database, root)

    if not path.is_file():
        if as_json:
            print(
                json.dumps(
                    {
                        "error": f"database not found at {path}; create it first with: amverge scout create <name>"
                    }
                ),
                flush=True,
            )
            raise typer.Exit(1)
        fail(f"No database at {path}. Create it first with: amverge scout create <name>")
        raise typer.Exit(1)

    def on_progress(stage: str, done: int, total: int) -> None:
        if as_json:
            print(json.dumps({"stage": stage, "done": done, "total": total}), flush=True)
        else:
            console.print(f"[dim]{stage}: {done}/{total}[/dim]")

    if not as_json:
        banner("scout add")

    started = time.perf_counter()
    precut = indexing.load_precut_scenes(scenes_json) if scenes_json else None
    if scenes_json and not precut:
        message = f"no usable scene ranges in {scenes_json}"
        if as_json:
            print(json.dumps({"error": message}), flush=True)
            raise typer.Exit(1)
        fail(message)
        raise typer.Exit(1)
    log(
        f"[diag] scene scout add | db={Path(database).name} video={Path(video).name} "
        + (f"precut={len(precut)} scenes" if precut else f"detector={detector} accurate={accurate}")
    )
    try:
        count = indexing.index_video(
            path,
            video,
            device=device,
            max_patches=max_patches,
            batch_size=batch_size,
            accurate=accurate,
            method=detector,
            generate_thumbnails=not no_thumbnails,
            scenes=precut,
            on_progress=on_progress,
            merge_short=merge_short,
            scene_cache_dir=scene_cache_dir,
            indexing_quality=quality,
            queue_item_id=queue_item_id,
            source_folder=source_folder,
            append=append,
        )
    except (NotImplementedError, SceneScoutModelUnavailable) as exc:
        if as_json:
            print(json.dumps({"error": str(exc)}), flush=True)
            raise typer.Exit(1)
        fail(str(exc))
        raise typer.Exit(1)
    log(f"[diag] scene scout add done: {count} scenes in {time.perf_counter() - started:.2f}s")

    if as_json:
        print(json.dumps({"done": True, "scenes": count, "video": str(video)}), flush=True)
    else:
        console.print(f"Indexed [bold]{count}[/bold] scenes from {Path(video).name}")


@scout.command("search")
def search(
    query: Optional[str] = typer.Argument(None, help="What to look for"),
    database: list[str] = typer.Option([], "--db", help="Database to search (repeatable)"),
    video: list[str] = typer.Option([], "--video", help="Filter search to specific video filepath(s)"),
    exclude_video: list[str] = typer.Option([], "--exclude-video", help="Exclude specific video filepath(s) from search"),
    image: Optional[Path] = typer.Option(
        None, "--image", help="Reference image to search with (can be combined with a text query)"
    ),
    text_weight: float = typer.Option(
        0.5, "--text-weight", min=0.0, max=1.0, help="Balance between text (1.0) and image (0.0) when both are provided"
    ),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    top_k: int = typer.Option(24, "--top-k", help="Maximum results"),
    threshold: float = typer.Option(-1.0, "--threshold", help="Minimum score, -1 disables"),
    device: Optional[str] = typer.Option(None, "--device", help="auto, cuda, xpu, mps or cpu"),
    max_patches: int = typer.Option(256, "--max-patches", help="Model patch budget"),
    no_thumbnails: bool = typer.Option(False, "--no-thumbnails", help="Omit thumbnails from output"),
    flow_from: Optional[Path] = typer.Option(
        None, "--flow-from", help="Find scenes that flow out of this clip: most similar to its last frame", exists=True
    ),
    flow_start_ms: Optional[int] = typer.Option(None, "--flow-start-ms", help="Range start inside --flow-from"),
    flow_end_ms: Optional[int] = typer.Option(None, "--flow-end-ms", help="Range end inside --flow-from"),
    start_subject: list[str] = typer.Option(
        [], "--start-subject", help="Keep scenes whose subject starts moving this way (repeatable)"
    ),
    include_unclear: bool = typer.Option(False, "--include-unclear", help="Keep scenes with unreadable motion"),
    skip_edges_ms: int = typer.Option(0, "--skip-edges-ms", help="Leave out scenes this close to their video's start or end"),
    hide_similar: bool = typer.Option(False, "--hide-similar", help="Hide repeated duplicate scenes and backfill up to top-k"),
    similar_threshold: float = typer.Option(0.90, "--similar-threshold", min=0.50, max=0.99, help="Cosine cutoff for --hide-similar"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Search indexed scenes by description, reference image, or a clip to continue."""
    from ...core.scenescout import search as scoutsearch
    from ...core.scenescout.embedding import SceneScoutModelUnavailable
    from ...core.scenescout.motion import SUBJECT_TAGS
    from ...core.scenescout.paths import list_db_paths
    from ...core.scenescout.types import SearchOptions
    from ...core.infra.ipc import log

    clean_query = (query or "").strip()
    if not clean_query and not image and not flow_from:
        fail("Give a search query, --image, or --flow-from")
        raise typer.Exit(1)
    unknown = [s for s in start_subject if s not in SUBJECT_TAGS]
    if unknown:
        fail(f"Unknown --start-subject {unknown}; use one of {', '.join(SUBJECT_TAGS)}")
        raise typer.Exit(1)

    targets = (
        [str(_resolve_db_path_cli(name, root, as_json, extra={"results": []})) for name in database]
        if database
        else [str(p) for p in list_db_paths(root)]
    )
    if not targets:
        if as_json:
            _emit({"results": [], "error": "no databases"}, True)
            raise typer.Exit(1)
        fail("No databases to search. Create one with: amverge scout create <name>")
        raise typer.Exit(1)

    started = time.perf_counter()
    if image and clean_query:
        focus = f"{clean_query} + image={Path(image).name} (text_weight={text_weight:.2f})"
    elif clean_query:
        focus = clean_query
    elif image:
        focus = f"image={Path(image).name}"
    else:
        focus = ""
    if flow_from:
        focus = f"{focus} flow-from={Path(flow_from).name}".strip()
    log(
        f"[diag] scene scout search | {focus} databases={len(targets)} "
        f"top_k={top_k} threshold={threshold}"
    )

    options = SearchOptions(
        top_k=top_k,
        similarity_threshold=threshold,
        include_thumbnails=not no_thumbnails,
        max_patches=max_patches,
        device=device,
        databases=targets,
        video_paths=video,
        exclude_video_paths=exclude_video,
        start_subjects=start_subject,
        include_unclear=include_unclear,
        skip_edges_ms=max(0, skip_edges_ms),
        hide_similar=hide_similar,
        similar_threshold=similar_threshold,
    )

    flow_tags = None
    try:
        if flow_from:
            hits, flow_tags = scoutsearch.search_flow(
                str(flow_from), options, text=clean_query or None, start_ms=flow_start_ms, end_ms=flow_end_ms
            )
        elif image and clean_query:
            hits = scoutsearch.search_hybrid(clean_query, str(image), options, text_weight=text_weight)
        elif image:
            hits = scoutsearch.search_image(str(image), options)
        else:
            hits = scoutsearch.search_text(clean_query, options)
    except Exception as exc:
        log(f"[diag] scene scout search error: {type(exc).__name__}: {exc}")
        if as_json:
            _emit({"results": [], "error": str(exc)}, True)
            raise typer.Exit(1)
        fail(str(exc))
        raise typer.Exit(1)
    log(f"[diag] scene scout search done: {len(hits)} results in {time.perf_counter() - started:.2f}s")

    if as_json:
        payload: dict = {"results": [h.to_json() for h in hits]}
        if flow_tags is not None:
            payload["flow"] = flow_tags
        _emit(payload, True)
        return

    if flow_tags is not None:
        end = flow_tags["end"]
        console.print(f"Clip ends: subject {end['subject']} {end['speed'] or ''} / camera {end['camera']}")

    banner("scout search")
    if not hits:
        console.print("[dim]No matches.[/dim]")
        return

    table = make_table(
        ("Score", "#22c55e", {"justify": "right"}),
        ("Video", "bold", {}),
        ("Scene", None, {"justify": "right"}),
        ("Start", None, {"justify": "right"}),
        ("Starts moving", None, {}),
        ("Database", "bright_black", {}),
    )
    for hit in hits:
        start = hit.motion["start"] if hit.motion else None
        table.add_row(
            f"{hit.score:.3f}",
            Path(hit.video_path).name,
            str(hit.scene_index),
            f"{hit.start_ms / 1000:.1f}s",
            f"{start['subject']} / {start['camera']}" if start else "-",
            hit.database,
        )
    console.print(table)


@scout.command("status")
def status(
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Report whether the model is installed and where databases live.

    The app calls this before showing the Scene Scout page, so it can explain a
    missing model instead of failing on the first search.
    """
    from ...core.scenescout import embedding
    from ...core.scenescout.paths import resolve_root, list_db_paths
    from ...core.infra.ipc import log

    available = embedding.is_available()
    directory = resolve_root(root)

    from ...core.infra.hardware import detect_hardware_profile
    from ...core.infra.hw_decode import probe_decode_capabilities

    device = None
    backend = None
    device_name = None
    if available:
        try:
            prof = detect_hardware_profile()
            device = prof.torch_device
            backend = prof.backend
            device_name = prof.device_name
        except Exception:
            device = None

    try:
        decode_backends = probe_decode_capabilities().available_labels()
    except Exception:
        decode_backends = []

    payload = {
        "modelAvailable": available,
        "modelVersion": embedding.model_version(),
        "device": device,
        "backend": backend,
        "deviceName": device_name,
        "decodeBackends": decode_backends,
        "root": str(directory),
        "databaseCount": len(list_db_paths(root)),
    }

    log(
        f"[diag] scene scout status | model={'available' if available else 'not installed'} "
        f"device={device or 'n/a'} databases={payload['databaseCount']}"
    )

    if as_json:
        _emit(payload, True)
        return

    banner("scout status")
    console.print(f"Model installed : {'yes' if available else 'no'}")
    console.print(f"Model version   : {payload['modelVersion']}")
    console.print(f"Device          : {device or 'n/a'}")
    console.print(f"Storage root    : {directory}")
    if not available:
        console.print(r"[yellow]Install the model extra:[/yellow] pip install 'amverge\[scout]'")


@scout.command("daemon")
def daemon(
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    device: Optional[str] = typer.Option(None, "--device", help="auto, cuda, xpu, mps or cpu"),
    idle_seconds: int = typer.Option(300, "--idle-seconds", help="Idle seconds before model standby"),
    prewarm_standby: bool = typer.Option(False, "--prewarm-standby", help="Load weights into CPU standby on startup"),
) -> None:
    from .daemon import run_daemon

    run_daemon(root=root, device=device, idle_seconds=idle_seconds, prewarm_standby=prewarm_standby)


@scout.command("motion")
def motion_cmd(
    database: str = typer.Option(..., "--db", help="Database name or path"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Emit progress and result as JSON lines"),
) -> None:
    """Measure start/end motion for indexed scenes that lack it (no model needed)."""
    from ...core.scenescout import indexing
    from ...core.infra.ipc import log

    path = _resolve_db_path_cli(database, root, as_json)
    if not path.is_file():
        if as_json:
            _emit({"error": f"database not found at {path}"}, True)
            raise typer.Exit(1)
        fail(f"Database does not exist: {path}")
        raise typer.Exit(1)

    def on_progress(stage: str, done: int, total: int) -> None:
        if as_json:
            print(json.dumps({"stage": stage, "done": done, "total": total}, separators=(",", ":")), flush=True)

    started = time.perf_counter()
    try:
        count = indexing.backfill_motion(path, on_progress=on_progress)
    except ImportError as exc:
        if as_json:
            _emit({"error": f"Motion tags need OpenCV: {exc}"}, True)
            raise typer.Exit(1)
        fail(f"Motion tags need OpenCV: {exc}")
        raise typer.Exit(1)
    log(f"[diag] scene scout motion | {path.name}: {count} scenes in {time.perf_counter() - started:.1f}s")

    if as_json:
        _emit({"done": True, "scenes": count, "database": str(path)}, True)
        return
    banner("scout motion")
    console.print(f"Measured motion for [bold]{count}[/bold] scenes in {path.name}")


@scout.command("clip-motion")
def clip_motion(
    clip: Path = typer.Argument(..., help="Clip, or a video with --start-ms/--end-ms", exists=True),
    start_ms: Optional[int] = typer.Option(None, "--start-ms", help="Range start"),
    end_ms: Optional[int] = typer.Option(None, "--end-ms", help="Range end"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Start/end motion tags of one clip, for the app's flow chip (no model needed)."""
    from ...core.scenescout import motion

    try:
        measured = motion.measure_clip(str(clip), start_ms, end_ms)
    except (ValueError, ImportError) as exc:
        if as_json:
            _emit({"error": str(exc)}, True)
            raise typer.Exit(1)
        fail(str(exc))
        raise typer.Exit(1)
    tags = motion.scene_tags(measured["start"], measured["end"])

    if as_json:
        _emit({"motion": tags}, True)
        return
    banner("scout clip-motion")
    for side in ("start", "end"):
        t = tags[side]
        console.print(f"{side:<5}: subject {t['subject']} {t['speed'] or ''} / camera {t['camera']}")


@scout.command("generate-thumbnails")
def generate_thumbnails_cmd(
    database: str = typer.Option(..., "--db", help="Database name or path"),
    missing_only: bool = typer.Option(False, "--missing-only", help="Only fill missing/corrupt thumbnails (keep legacy lower-res ones)"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Emit progress and result as JSON lines"),
) -> None:
    from ...core.scenescout import indexing
    from ...core.infra.ipc import log

    path = _resolve_db_path_cli(database, root, as_json)
    if not path.is_file():
        fail(f"Database does not exist: {path}")
        raise typer.Exit(1)

    log(f"[diag] scene scout generate-thumbnails | starting for {path.name}...")

    def on_progress(stage: str, done: int, total: int) -> None:
        if as_json:
            print(json.dumps({"stage": stage, "done": done, "total": total}, separators=(",", ":")), flush=True)

    count = indexing.generate_missing_thumbnails(path, upgrade_low_res=not missing_only, on_progress=on_progress)
    log(f"[diag] scene scout generate-thumbnails | done: generated {count} thumbnails")

    if as_json:
        _emit({"done": True, "generated": count, "database": str(path)}, True)
        return

    banner("scout generate-thumbnails")
    console.print(f"[green]> Generated {count} missing or low-resolution thumbnails for {path.name}[/green]")


@scout.command("relink")
def relink_cmd(
    database: str = typer.Argument(..., help="Database name or path"),
    search_dirs: list[Path] = typer.Argument(..., help="Directory(s) to search for moved video files"),
    no_verify_hash: bool = typer.Option(False, "--no-verify-hash", help="Skip content fingerprint verification"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Relink missing video files in a database using stored media roots and fingerprints."""
    from ...core.scenescout import db as scoutdb

    path = _resolve_db_path_cli(database, root, as_json)
    if not path.is_file():
        if as_json:
            _emit({"error": f"database not found at {path}"}, True)
            raise typer.Exit(1)
        fail(f"No database at {path}")
        raise typer.Exit(1)

    summary = scoutdb.relink_database_paths(path, search_dirs, verify_hash=not no_verify_hash)
    if as_json:
        _emit(summary, True)
        return

    banner("scout relink")
    console.print(
        f"Checked {summary['checked']} videos ({summary['missing']} missing) -> "
        f"relinked [bold]{summary['relinked']}[/bold], unresolved {summary['unresolved']}"
    )


@scout.command("upgrade")
def upgrade_cmd(
    database: str = typer.Argument(..., help="Database name or path"),
    backup: bool = typer.Option(True, "--backup/--no-backup", help="Save a .v3.bak backup before upgrading"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
    root: Optional[Path] = typer.Option(None, "--root", help="Scene Scout storage folder"),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Upgrade a pre-v4 Scene Scout database to schema v4."""
    from ...core.scenescout import db as scoutdb

    path = _resolve_db_path_cli(database, root, as_json)
    if not path.is_file():
        if as_json:
            _emit({"error": f"database not found at {path}", "path": str(path)}, True)
            raise typer.Exit(1)
        fail(f"No database at {path}")
        raise typer.Exit(1)

    inspected = scoutdb.inspect_database_schema(path)
    if inspected["status"] == "needs_upgrade" and not yes and not as_json:
        if not sys.stdin.isatty():
            fail(f"'{path.name}' is schema v{inspected['schema_version']}. Pass --yes to upgrade non-interactively.")
            raise typer.Exit(1)
        console.print(
            f"[yellow]'{path.name}' uses schema v{inspected['schema_version']}. "
            "Older versions of AMVerge and Scene Scout cannot read v4 databases.[/yellow]"
        )
        if not typer.confirm("Upgrade to schema v4 now?", default=False):
            console.print("[dim]Upgrade cancelled; database left untouched.[/dim]")
            raise typer.Exit(0)

    try:
        info_out, bak_path = scoutdb.upgrade_database(path, backup=backup)
    except ValueError as exc:
        if as_json:
            _emit({"error": str(exc), "path": str(path)}, True)
            raise typer.Exit(1)
        fail(str(exc))
        raise typer.Exit(1)

    if as_json:
        _emit({"database": info_out.to_json(), "backupPath": str(bak_path) if bak_path else None}, True)
        return

    banner("scout upgrade")
    console.print(f"Upgraded [bold]{info_out.name}[/bold] to schema v{info_out.schema_version}")
    if bak_path:
        console.print(f"[dim]Backup saved: {bak_path}[/dim]")

