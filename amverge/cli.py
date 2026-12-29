import typer

from .core.infra.config import configure_app_storage

configure_app_storage()

from .commands.detection.detect import detect
from .commands.export.export import export
from .commands.export.merge import merge
from .commands.info.info import info
from .commands.info.probe import probe
from .commands.system.gpu import gpu
from .commands.system.doctor import doctor
from .commands.system.version import version
from .commands.detection.bench import bench
from .commands.detection.cache import cache
from .commands.detection.keyframes import keyframes
from .commands.detection.scenes import scenes
from .commands.about.about import about
from .commands.about.credits import credits
from .commands.about.changelog import changelog, whatsnew
from .commands.about.usage import usage
from .commands.upscaling.upscale import upscale
from .commands.upscaling.models import models
from .commands.interpolation.flowframes import flowframes
from .commands.interpolation.flowframes_path import flowframes_path as flowframes_path_cmd
from .commands.interpolation.interpolate import interpolate
from .commands.sidecar.backend import backend
from .commands.sidecar.materialize_clips import materialize_clips
from .commands.sidecar.rpc_server import rpc_server
from .commands.depth.depth_map import depth_map
from .commands.deadframes.deadframes import deadframes
from .commands.pipeline.pipeline import pipeline
from .commands.preview.proxy import preview_proxy
from .commands.scenescout.scout import scout
from .commands.vocals.vocals import vocals
from .commands.characters.characters import characters

app = typer.Typer(
    name="amverge",
    help="AMVerge CLI - scene detection and clip management.",
    no_args_is_help=False,
    pretty_exceptions_show_locals=False,
)

# workflow
app.command()(detect)
app.command()(export)
app.command()(merge)
app.command()(info)
app.command()(probe)
app.command()(gpu)
app.command()(doctor)
app.command()(version)
app.command()(bench)
app.command()(cache)
app.command()(keyframes)
app.command()(scenes)

# app backend replacement (hidden - called by rust sidecar)
app.command(hidden=True)(backend)
app.command(name="materialize-clips", hidden=True)(materialize_clips)
app.command(name="rpc-server", hidden=True)(rpc_server)

# upscale
app.command()(upscale)
app.command()(models)

# interpolation
app.command()(interpolate)
app.command(name="flowframes")(flowframes)
app.command(name="flowframes-path")(flowframes_path_cmd)

# depth
app.command(name="depth-map")(depth_map)

# deadframes
app.command()(deadframes)

# pipeline
app.command(name="preview-proxy")(preview_proxy)
app.command()(pipeline)

# scene scout: a sub-app rather than a command, since its verbs share one
# storage root and are namespaced under `amverge scout ...`
app.add_typer(scout)

# vocals: AI vocal / voiceline isolation
app.add_typer(vocals)
# anime character recognition for scenepacks (`amverge characters ...`)
app.add_typer(characters)

# info
app.command()(usage)
app.command()(about)
app.command()(credits)
app.command()(changelog)
app.command(name="whatsnew")(whatsnew)


@app.callback(invoke_without_command=True)
def _default(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        from .wizard import run_wizard
        run_wizard()


def main() -> None:
    """run the cli app with a structured top-level error boundary."""
    import sys
    from .core.infra.errors import log_exception, user_error_message

    exit_errors: tuple[type[BaseException], ...] = (typer.Exit, SystemExit)
    try:
        import click
    except ImportError:
        pass
    else:
        click_exit = getattr(getattr(click, "exceptions", None), "Exit", None)
        if isinstance(click_exit, type) and issubclass(click_exit, BaseException):
            exit_errors = (*exit_errors, click_exit)

    try:
        app()
    except exit_errors:
        raise
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except Exception as exc:
        log_exception("cli:main", exc, include_traceback=True, level="FATAL")
        print(
            user_error_message(
                "AMVerge failed",
                exc,
                "Check the traced error origin above for details.",
            ),
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
