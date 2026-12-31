from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from ...ui import banner, console, fail, make_table, ok

characters = typer.Typer(
    name="characters",
    help="Anime character recognition for scenepacks.",
    no_args_is_help=True,
)


def _emit_json(payload: object) -> None:
    print(json.dumps(payload, separators=(",", ":")), flush=True)


def _emit_ipc(line: str) -> None:
    print(line, flush=True)


def _single_line_error(exc: object) -> str:
    return " ".join(str(exc).splitlines()).strip() or "Unknown error"


def _fail_cmd(message: str, *, as_json: bool = False, ipc: bool = False) -> None:
    if ipc:
        _emit_ipc(f"ERROR|{_single_line_error(message)}")
    elif as_json:
        _emit_json({"error": str(message)})
    else:
        fail(str(message))
    raise typer.Exit(1)


def _require_db(db: Path, *, as_json: bool) -> None:
    if not db.is_file():
        _fail_cmd(f"Character database not found: {db}", as_json=as_json)


@characters.command("scan")
def scan(
    input_json: Path = typer.Option(..., "--input-json", help="Path to episodes/scenes JSON input"),
    db: Path = typer.Option(..., "--db", help="Path to SQLite character database"),
    thumbs_dir: Path = typer.Option(..., "--thumbs-dir", help="Directory to save character WebP thumbnails"),
    mode: str = typer.Option("fast", "--mode", help="Scan mode: fast or full"),
    embedder: str = typer.Option("ccip", "--embedder", help="Embedding backend: ccip or dinov2"),
    ipc: bool = typer.Option(False, "--ipc", help="Emit newline-delimited IPC lines on stdout"),
    as_json: bool = typer.Option(False, "--json", help="Emit final JSON result on stdout"),
) -> None:
    """Scan anime episodes/scenes to detect, track, and cluster characters."""
    from ...core.characters.scanner import scan_episodes

    try:
        with open(input_json, "r", encoding="utf-8") as f:
            input_data = json.load(f)
    except Exception as exc:
        _fail_cmd(f"Failed to read input JSON: {exc}", as_json=as_json, ipc=ipc)

    def on_stage(stage: str, message: str) -> None:
        if ipc:
            _emit_ipc(f"STAGE|{stage}|{message}")

    def on_progress(current: int, total: int, percent: int, message: str) -> None:
        if ipc:
            clamped = max(0, min(100, int(percent)))
            _emit_ipc(f"PROGRESS|{current}|{total}|{clamped}|{message}")

    def on_preview(payload: dict) -> None:
        if ipc:
            _emit_ipc(f"PREVIEW|{json.dumps(payload, separators=(',', ':'))}")

    try:
        result = scan_episodes(
            input_data,
            db_path=db,
            thumbs_dir=thumbs_dir,
            mode=mode,
            embedder_name=embedder,
            stage_cb=on_stage if ipc else None,
            progress_cb=on_progress if ipc else None,
            preview_cb=on_preview if ipc else None,
        )
    except Exception as exc:
        _fail_cmd(str(exc), as_json=as_json, ipc=ipc)

    if ipc:
        _emit_ipc(f"RESULT|{json.dumps(result, separators=(',', ':'))}")
    elif as_json:
        _emit_json(result)
    else:
        banner("characters scan")
        ok(
            f"Found {len(result['characters'])} characters "
            f"({result['totalTracks']} tracks across {result['totalScenes']} scenes)"
        )


@characters.command("list")
def list_characters(
    db: Path = typer.Option(..., "--db", help="Path to SQLite character database"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """List recognized character clusters and their ranked scenes."""
    from ...core.characters.store import CharacterStore

    _require_db(db, as_json=as_json)
    try:
        with CharacterStore(db) as store:
            clusters = store.build_character_clusters()
    except Exception as exc:
        _fail_cmd(str(exc), as_json=as_json)

    payload = {"dbPath": str(db), "characters": clusters}
    if as_json:
        _emit_json(payload)
        return

    banner("characters")
    if not clusters:
        console.print("[dim]No characters found in database.[/dim]")
        return

    table = make_table(
        ("ID", "bold", {}),
        ("Name", None, {}),
        ("Scenes", None, {"justify": "right"}),
        ("Duration", None, {"justify": "right"}),
        ("Avg Quality", None, {"justify": "right"}),
    )
    for c in clusters:
        table.add_row(
            c["id"],
            c["name"],
            str(c["sceneCount"]),
            f"{c['totalDurationSec']:.1f}s",
            f"{c['avgQuality']:.2f}",
        )
    console.print(table)


@characters.command("merge")
def merge_characters(
    db: Path = typer.Option(..., "--db", help="Path to SQLite character database"),
    target: str = typer.Option(..., "--target", help="Target character ID to merge into"),
    sources: str = typer.Option(..., "--sources", help="Comma-separated source character IDs"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Merge one or more source characters into a target character and pin anchors."""
    from ...core.characters.store import CharacterStore

    _require_db(db, as_json=as_json)
    source_list = [s.strip() for s in sources.split(",") if s.strip()]
    try:
        with CharacterStore(db) as store:
            clusters = store.merge_characters(target, source_list)
    except Exception as exc:
        _fail_cmd(str(exc), as_json=as_json)

    payload = {"dbPath": str(db), "characters": clusters}
    if as_json:
        _emit_json(payload)
    else:
        ok(f"Merged {', '.join(source_list)} into {target}")


@characters.command("rename")
def rename_character(
    db: Path = typer.Option(..., "--db", help="Path to SQLite character database"),
    char_id: str = typer.Option(..., "--id", help="Character ID to rename"),
    name: str = typer.Option(..., "--name", help="New character name"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Rename a recognized character."""
    from ...core.characters.store import CharacterStore

    _require_db(db, as_json=as_json)
    try:
        with CharacterStore(db) as store:
            clusters = store.rename_character(char_id, name)
    except Exception as exc:
        _fail_cmd(str(exc), as_json=as_json)

    payload = {"dbPath": str(db), "characters": clusters}
    if as_json:
        _emit_json(payload)
    else:
        ok(f"Renamed {char_id} to {name}")


@characters.command("delete")
def delete_characters_cmd(
    db: Path = typer.Option(..., "--db", help="Path to SQLite character database"),
    ids: str = typer.Option(..., "--ids", help="Comma-separated character IDs to delete"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Delete one or more irrelevant character clusters from the database."""
    from ...core.characters.store import CharacterStore

    _require_db(db, as_json=as_json)
    id_list = [s.strip() for s in ids.split(",") if s.strip()]
    try:
        with CharacterStore(db) as store:
            clusters = store.delete_characters(id_list)
    except Exception as exc:
        _fail_cmd(str(exc), as_json=as_json)

    payload = {"dbPath": str(db), "characters": clusters}
    if as_json:
        _emit_json(payload)
    else:
        ok(f"Removed {len(id_list)} character(s)")


@characters.command("suggest-names")
def suggest_names_cmd(
    db: Path = typer.Option(..., "--db", help="Path to SQLite character database"),
    anime: str = typer.Option(..., "--anime", help="Anime title to query on AniList"),
    min_cos: float = typer.Option(0.60, "--min-cos", help="Minimum cosine similarity threshold"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Match characters against AniList cast portraits using the database's embedder."""
    from ...core.characters.anilist import suggest_names

    _require_db(db, as_json=as_json)
    try:
        suggestions = suggest_names(str(db), anime, min_cos=min_cos)
    except Exception as exc:
        _fail_cmd(str(exc), as_json=as_json)

    payload = {"suggestions": suggestions}
    if as_json:
        _emit_json(payload)
        return

    banner("characters suggest-names")
    if not suggestions:
        console.print("[dim]No matches found.[/dim]")
        return

    table = make_table(
        ("Character ID", "bold", {}),
        ("Suggested Name", None, {}),
        ("Confidence", None, {"justify": "right"}),
    )
    for s in suggestions:
        table.add_row(s["characterId"], s["suggestedName"], f"{s['confidence']:.3f}")
    console.print(table)


@characters.command("auto-name")
def auto_name_cmd(
    db: Path = typer.Option(..., "--db", help="Path to SQLite character database"),
    min_confidence: float = typer.Option(0.35, "--min-confidence", help="Minimum Danbooru character tag confidence"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
) -> None:
    """Auto-name characters using Camais03/camie-tagger-v2 ONNX character tags."""
    from ...core.characters.tagger import auto_name_characters

    _require_db(db, as_json=as_json)
    try:
        suggestions = auto_name_characters(str(db), min_confidence=min_confidence)
    except Exception as exc:
        _fail_cmd(str(exc), as_json=as_json)

    payload = {"suggestions": suggestions}
    if as_json:
        _emit_json(payload)
        return

    banner("characters auto-name")
    if not suggestions:
        console.print("[dim]No character tag matches found.[/dim]")
        return

    table = make_table(
        ("Character ID", "bold", {}),
        ("Suggested Name", None, {}),
        ("Confidence", None, {"justify": "right"}),
    )
    for s in suggestions:
        table.add_row(s["characterId"], s["suggestedName"], f"{s['confidence']:.3f}")
    console.print(table)
