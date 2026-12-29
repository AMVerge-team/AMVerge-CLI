from __future__ import annotations

from rich.markup import escape as rich_escape
from rich.panel import Panel

from ...ui import banner, console


_CLI_ENTRIES = [
    ("v1.6.5", [
        "Anime character recognition (amverge characters): detect and group characters across episodes with portrait framing, Camie Tagger v2 auto-naming, fast head-only mode, GPU decoding when available, live --ipc progress, and amverge characters delete",
        "AI vocal and voiceline isolation (amverge vocals extract): isolate speech and vocals via MDX-Net ONNX with MP3/WAV export, [start, end] range slicing, and live IPC progress",
        "AMD & Intel GPU support: hardware-accelerated exporting with AMD AMF (h264_amf, hevc_amf, av1_amf) and Intel QSV (h264_qsv, hevc_qsv, av1_qsv), ROCm/HIP reporting in amverge gpu, and DirectML GPU support for ArtCNN upscaling on Windows",
        "Scene Scout: search stays live while episodes are still indexing, finding newly finished scenes right away and accounting for merged/split clips in your library",
        "Scene Scout: search using a reference image alongside text prompts in both the CLI and daemon",
        "Scene Scout: standby prewarm mode, offline-first local model checks before contacting Hugging Face, and model-download progress shown only when weights are not cached",
        "Export: --exact-name preserves exact output filenames on single-file exports",
        "Models & stability: added --vocals and --characters to amverge models, clearer error logging, and fixed startup pipe stalls and legacy database status handling",
    ]),
    ("v1.5.5", [
        "Scene Scout: improved indexing queue cleanup reliability and only show the model-download stage when weights actually need downloading",
    ]),
    ("v1.5.0", [
        "Scene Scout: sharper multi-frame search scoring and --quality instant|fast|balanced|thorough indexing presets (balanced by default), with faster indexing and thumbnails",
        "scout search --hide-similar filters repeated and near-duplicate scenes from results and backfills up to top-k",
        "scout search --flow-from with --flow-start-ms / --flow-end-ms finds scenes that flow cleanly out of a clip's ending frame",
        "AMVERGE_AI_DEVICE device override, ranked GPU listing across NVIDIA, AMD, Intel, Apple Silicon, and CPU (gpu --json), and automatic per-system hardware tuning",
        "Fixed variable-frame-rate timestamp drift in AI scene detection, stopped smart-cut frame bleed past cuts, prevented queue/VRAM hangs, and added FFmpeg stall recovery",
    ]),
    ("v1.4.0", [
        "Scene Scout collection upgrade (schema v4): faster, smaller databases with automatic .v3.bak backups on upgrade, portable media roots, and file relinking",
        "Faster TransNetV2 scene detection and smart frame sampling",
        "Improved exact stream-copy clip cut timing and clearer error messages when model downloads or searches fail",
    ]),
    ("v1.3.4", [
        "Interpolation backward warping now uses the canonical hzwer/Practical-RIFE implementation, with SHA-256 verification hashes for all 19 interpolation models",
        "Removed the unpublished adore.pth from the upscale registry and made shufflecugan the default upscale model",
        "Standalone launches follow the desktop app's paths.json and legacy ai_storage_path.txt for moved config, model weights, FFmpeg, Scene Scout databases, and Hugging Face cache",
        "Explicit AMVERGE_CONFIG_DIR, HF_HOME, HF_HUB_CACHE, and AMVERGE_SCENE_SCOUT_DIR environment variables still take precedence over app-discovered paths",
        "Scene Scout loads complete SigLIP 2 snapshots offline and repairs incomplete caches with a targeted download before model loading",
        "Failed snapshot repairs now print cache recovery steps instead of only a missing weights exception",
        "Updated attributions and streamlined model registries",
    ]),
    ("v1.3.3", [
        "Fixed Scene Scout daemon import races: lazy torch/transformers imports now happen under the load lock, so prewarm and background embedding can no longer crash with 'cannot import name AutoModel'",
        "AMVERGE_CONFIG_DIR lets desktop installs place depth/upscale weights outside %APPDATA%, with unit tests covering the override",
    ]),
    ("v1.3.2", [
        "FFmpeg, FFprobe, and nvidia-smi subprocess pipes now decode UTF-8 with replacement, so non-ASCII filenames and source metadata no longer crash Windows cp1252 readers during WebP/source exports",
    ]),
    ("v1.3.1", [
        "Exact-copy merge improvements, windowed keyframe scanning, batched Scene Scout links, and two-phase keyframe stream-copy split detection",
    ]),
    ("v1.3.0", [
        "TransNetV2 GPU scene detection is ~43% faster via batched window inference and chunked FFmpeg frame reads",
        "Keyframe detection starts immediately without loading PyTorch or CUDA libraries",
        "Scene Scout daemon pre-warms SigLIP 2 on startup and loads cached weights offline-first without Hugging Face network round-trips",
        "Single-pass keyframe and open-GOP packet scanning with parallel, disk-cached scans during export --exact-copy",
        "Cached PyAV video metadata probing eliminates repeated ffprobe subprocess spawns per import",
        "Faster, lighter JPEG poster thumbnails (640w, 4:2:0 subsampling) and live per-segment progress during detect --ipc",
        "Unified Hugging Face weight loader across upscaling, interpolation, depth maps, and deadframes with bounded RAM/VRAM caches",
    ]),
    ("v1.2.0", [
        "Scene Scout indexing is several times faster: it decodes only the frames it needs instead of the whole episode",
        "Each scene is now indexed by its first frame, or its midpoint when the first frame is blank",
        "scout add no longer measures motion tags, and --no-motion is gone; run scout motion to add them",
        "Fixed Scene Scout decodes hanging when they stopped before the end of a video",
        "export --exact-copy: separate copy exports re-encode scenes a copy cannot cut exactly, so neighbouring scenes no longer export the same frames",
        "Fixed re-encoded exports with copied audio keeping audio from before the clip",
        "scout search --skip-edges-ms leaves out scenes near a video's start and end, where openings and endings usually sit",
        "upscale --ipc and upscale models in models --json, so the app can run upscaling as a post-export pass",
        "Fixed upscaling garbling the output when a model's native scale differs from --scale",
        "Upscales no longer encode with -tune animation, which broke bright, smooth frames into blocks",
    ]),
    ("v1.1.0", [
        "Merging clips of different sizes keeps each one's aspect ratio: the largest size becomes the frame, the rest get black bars",
    ]),
    ("v0.9.6", [
        "Fixed WEBP imports",
    ]),
    ("v0.9.5", [
        "Fixed GPU decoding",
    ]),
    ("v0.8.3", [
        "Fixed thumbnail generation for scene scout",
    ]),
    ("v0.8.2", [
        "Added stream copying where possible in materialize_clips if the user resumes video processing",
    ]),
    ("v0.8.1", [
        "Fixed broken imports",
    ]),
    ("v0.8.0", [
        "Added scenescout",
    ]),
    ("v0.5.0", [
        "Fixed deadframes lagging near the end of clips and freezing the video",
    ]),
    ("v0.4.0", [
        "Improved scene detection accuracy by a large margin",
    ]),
    ("v0.3.1", [
        "Windows: no more console windows flashing during import, probing and detection",
        "Windows: CREATE_NO_WINDOW added to the remaining ffmpeg/ffprobe subprocess calls",
    ]),
    ("v0.3.0", [
        "Interpolation: RIFE PyTorch CUDA/CPU inference (interpolate command)",
        "Interpolation: 18 RIFE models (4.6 through 4.25-heavy, RIFE 4.7, PerVFI)",
        "Interpolation: SystemMonitor live display (GPU util/temp/VRAM, CPU/RAM, ETA)",
        "Interpolation: --no-monitor flag, --yes auto-confirm, FFmpeg bootstrap",
        "Flowframes: Flowframes 1.42.0 integration (flowframes command)",
        "Flowframes: SystemMonitor live display, --no-monitor flag, GPU info banner",
        "Flowframes: 9 models in FLOWFRAMES_MODELS registry (RIFE NCNN/CUDA/VS, DAIN, FLAVR, XVFI)",
        "Models: show upscale + interpolation + Flowframes tables by default",
        "Models: --upscale / --interpolation / --flowframes flags (replaces --type)",
        "Models: --delete and --download search all registries automatically",
        "CLI: interpolate, flowframes, models added to usage reference page",
        "Flowframes: support for free Flowframes 1.36.0 version planned (differs from Patreon 1.42.0)",
        "Examples: 02_rife_interpolate.py added, 03_manage_models shows interpolation too",
    ]),
    ("v0.2.1", [
        "Anime4K: real GLSL shaders via FFmpeg libplacebo (was lanczos approximation)",
        "Anime4K: auto-detect libplacebo, lanczos+unsharp fallback when unavailable",
        "Anime4K: shader chains per mode (light/medium/strong), 2 passes for 4x",
        "Anime4K: strong mode adds Clamp_Highlights (official Mode A chain)",
        "ArtCNN: fixed ONNX path bug (download dir now matches read dir)",
        "ArtCNN: fixed HD out-of-memory (disable onnx arena, free per frame)",
        "ArtCNN: new models R16F96, C4F16_DN, C4F16_DS, C4F32_DN",
        "ArtCNN: chroma reconstruction models R8F64_Chroma, R8F64_Chroma_DN (CNN U/V)",
        "Encode: auto x264 level (was hardcoded 5.1, broke 4x of HD)",
        "Encode: preserve source color metadata (BT.709/range passthrough)",
        "Audio: copy source stream untouched, re-encode to AAC only as fallback",
        "Upscaling: split engine.py into anime4k.py / artcnn.py / ffmpeg_helpers.py",
    ]),
    ("v0.2.0", [
        "AI upscaling: ML models via spandrel (RealCUGAN, Real-ESRGAN)",
        "Anime4K: FFmpeg filter pipeline (lanczos + unsharp + smartblur)",
        "ArtCNN: ONNX Runtime inference (luma-only, 1-channel)",
        "Registry system: registry.json defines all models, CLI auto-discovers",
        "New commands: upscale, models",
        "System monitor: live GPU/CPU/RAM/ETA during upscale",
        "Portable FFmpeg auto-download to %APPDATA%/com.amverge.cli/",
        "8 upscale models: shufflecugan, fallin_soft, fallin_strong, anime4k, C4F16, C4F32, R8F64, realesrgan-x2/x4/anime",
        "Library API: upscale_model(), SystemMonitor",
        "pyproject.toml: [upscale] extra (torch, opencv, spandrel, onnxruntime)",
    ]),
    ("v0.1.0", [
        "Initial release: keyframe and edge detection methods",
        "amverge detect, export, merge, info commands",
        "Interactive wizard (no-args mode)",
        "IPC mode for Tauri sidecar replacement",
        "Streaming thumbnails",
        "Discord RPC (optional)",
        "amverge backend hidden command",
        "Python library: from amverge import detect_scenes",
    ]),
]


def _render_version(version, changes):
    lines = [f"[bold #22c55e]{version}[/]"]
    lines.append("[dim]----------------------------------------[/]")
    for i, c in enumerate(changes, 1):
        lines.append(f"  [muted]{i:2d}.[/] {rich_escape(c)}")
    return Panel("\n".join(lines), border_style="#22c55e", padding=(1, 2), safe_box=True)


def changelog() -> None:
    """Show AMVerge CLI version history."""
    banner("changelog")
    console.print()
    for version, changes in _CLI_ENTRIES:
        console.print(_render_version(version, changes))
        console.print()


def whatsnew() -> None:
    """Show what's new in the latest version."""
    version, changes = _CLI_ENTRIES[0]
    banner(f"what's new in {version}")
    console.print()
    console.print(_render_version(version, changes))
    console.print()
