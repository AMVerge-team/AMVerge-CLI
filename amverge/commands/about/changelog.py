from __future__ import annotations

from rich.markup import escape as rich_escape
from rich.panel import Panel

from ...ui import banner, console


_CLI_ENTRIES = [
    ("v1.6.0", [
        "Anime character recognition (amverge characters): detect and group characters across episodes, with Camie Tagger v2 auto-naming",
        "Character matching uses k-reciprocal reranking, frontal-face gating, DINOv2 embeddings, and head-and-shoulders portrait framing",
        "Character scans: sequential PyAV decode with GPU decoding when available, batched inference, capped CPU threads, head-only fast mode, and live per-scene progress over --ipc",
        "AI vocal and voiceline isolation (amverge vocals extract): UVR-MDX-NET-Voc_FT ONNX with MP3/WAV export, [start, end] range slicing, and live IPC progress",
        "Scene Scout: the daemon serves searches concurrently while a queue indexes, flushing incremental scene embeddings so new scenes are findable before the video finishes",
        "Scene Scout: hybrid reference-image search wired into the CLI and daemon with reference image caching",
        "Scene Scout: standby prewarm mode, local-first model loading that checks for files before contacting Hugging Face, and downloading_model progress only when the snapshot is not cached",
        "Scene Scout: fixed stdin pipe reads stalling background DLL imports, and blank or whitespace status rows now count as completed",
        "Export: --exact-name for single-file exports",
        "Traceable error-origin logging across the CLI with silent catches removed",
        "amverge models: --vocals and --characters support, modularized shared model helpers, and polished amverge[characters] PyPI docs and examples",
    ]),
    ("v1.5.5", [
        "Scene Scout: synced v4 index_queue schema (ensure_queue_columns, status/position index) and atomic completion cleanup",
        "Scene Scout: emit distinct downloading_model progress stage only when the SigLIP 2 snapshot is not cached locally",
    ]),
    ("v1.5.0", [
        "Scene Scout: FP16 multi-vector embeddings with adaptive per-frame pooling and quality scoring, plus MaxSim late-interaction search over the packed embedding matrices",
        "Scene Scout: --quality instant|fast|balanced|thorough indexing presets, balanced by default",
        "Scene Scout indexing is faster: single-pass fused TransNetV2 decode with adaptive frame sampling, batched GPU SigLIP 2 preprocessing, FP16 TransNetV2, exact NaFlex frame sizing, NVDEC hardware resize in Pass 2, and async thumbnails",
        "scout search --hide-similar (and the daemon's hide_similar) hides repeated and near-duplicate scenes by embedding with a lazy 32x18 edge/local-difference frame check, backfilling up to top-k",
        "scout search --flow-from with --flow-start-ms / --flow-end-ms finds the scenes that flow out of a clip's last frame",
        "AMVERGE_AI_DEVICE picks the AI device; compute devices are ranked across CUDA/ROCm, XPU, MPS, and CPU with integrated-GPU detection, and gpu --json emits them as JSON",
        "Vendor-agnostic hardware profiles tune CPU threads, fast bf16, and RAM/VRAM budgets on NVIDIA, AMD, Intel, Apple Silicon, and CPU-only machines",
        "Fixed VRAM overspill from multi-thread activation spikes, WDDM stalls, queue and FFmpeg deadlocks, and the dropped EOF sentinel deadlock; FFmpeg streams that stall for 60s are detected and recovered",
        "Fixed TransNetV2 timestamp drift on variable-frame-rate sources (real packet PTS probing, cached) and smart-cut frame bleed past cut boundaries",
    ]),
    ("v1.4.0", [
        "Scene Scout database schema v4: packed per-video embedding matrices, normalized scenes and scene_thumbnails tables, media roots, content-fingerprint relinking, read-only schema inspection, automatic .v3.bak backups on upgrade, and WAL-aware in-memory embedding caching",
        "Faster TransNetV2 detection and scene sampling: accelerated AI scene detection and keyframe-aware frame sampling",
        "Stream-copy export seeks include seek_origin and a 10ms epsilon so clip cuts land exactly",
        "Scene Scout diagnostics surface underlying model download failures and log daemon/CLI search errors cleanly",
        "Codebase modularization: the Scene Scout database, indexing, and export engine are split into isolated submodules",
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
