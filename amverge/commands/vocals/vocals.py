from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer

from ...core.vocals.registry import DEFAULT_VOCAL_MODEL
from ...core.vocals.separator import extract_vocals
from ...ui import banner, console, fail, ok

vocals = typer.Typer(
    name="vocals",
    help="AI vocal and voiceline isolation.",
    no_args_is_help=True,
)


def _ipc_emit(line: str) -> None:
    print(line, file=sys.stdout, flush=True)


@vocals.command("extract")
def extract(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input video or audio file"),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output audio file path"),
    start: Optional[float] = typer.Option(None, "--start", help="Optional start time in seconds"),
    end: Optional[float] = typer.Option(None, "--end", help="Optional end time in seconds"),
    fmt: str = typer.Option("mp3", "--format", "-f", help="Output format: mp3 or wav"),
    model: str = typer.Option(DEFAULT_VOCAL_MODEL, "--model", "-m", help="Vocal isolation model key"),
    ipc: bool = typer.Option(False, "--ipc", help="Emit newline-delimited IPC events to stdout"),
) -> None:
    """Isolate vocals / voicelines from a video or audio file."""
    fmt_norm = fmt.lower().lstrip(".")
    if fmt_norm not in ("mp3", "wav"):
        msg = f"Unsupported format '{fmt}'. Expected 'mp3' or 'wav'."
        if ipc:
            _ipc_emit(f"ERROR|{msg}")
        else:
            fail(msg)
        raise typer.Exit(1)

    if not ipc:
        banner("vocals extract")

    def _on_stage(stage: str, message: str) -> None:
        if ipc:
            _ipc_emit(f"STAGE|{stage}|{message}")
        else:
            console.print(f"  [accent]{stage}[/] {message}")

    def _on_progress(percent: int, message: str) -> None:
        clamped = max(0, min(100, int(percent)))
        if ipc:
            _ipc_emit(f"PROGRESS|{clamped}|{message}")

    try:
        result = extract_vocals(
            input_path=input_path,
            output_path=output_path,
            start=start,
            end=end,
            fmt=fmt_norm,
            model_key=model,
            stage_cb=_on_stage,
            progress_cb=_on_progress,
        )
    except Exception as exc:
        if ipc:
            msg = " ".join(str(exc).splitlines()).strip() or "Unknown error"
            _ipc_emit(f"ERROR|{msg}")
        else:
            fail(str(exc))
        raise typer.Exit(1)

    if ipc:
        _ipc_emit(f"RESULT|{json.dumps(result, separators=(',', ':'))}")
    else:
        ok(f"Saved vocals to {result['outputPath']} ({result['durationSec']:.2f}s)")
