# Changelog

## v1.6.0

- **Anime Character Recognition (`amverge characters`)**: Detect and group anime characters across episodes with clean portrait framing, auto-naming via Camie Tagger v2, fast head-only scanning, GPU-accelerated video decoding when available, live per-scene progress over `--ipc`, and `amverge characters delete` to remove unwanted characters
- **AI Vocal & Voiceline Isolation (`amverge vocals extract`)**: Isolate vocals and voicelines using MDX-Net ONNX with `MP3`/`WAV` export, `[start, end]` range slicing, and live progress updates
- **AMD & Intel GPU Acceleration**: Added hardware-accelerated video exporting via AMD AMF (`h264_amf`, `hevc_amf`, `av1_amf`) and Intel Quick Sync (`h264_qsv`, `hevc_qsv`, `av1_qsv`), ROCm/HIP reporting in `amverge gpu`, and DirectML GPU support for ArtCNN AI upscaling on Windows
- **Scene Scout: Search While Indexing**: Search stays live while episodes are still being indexed, making newly finished scenes findable right away and accounting for merged/split clips in your library
- **Scene Scout: Reference Image & Hybrid Search**: Search using a reference image alongside text prompts in both the CLI and daemon
- **Scene Scout: Faster Startup & Offline Loading**: Added standby prewarm mode so the model is ready before your first search, checks local files before contacting Hugging Face, and only shows the model-download stage when weights are not already cached
- **Export: `--exact-name`**: Single-file exports can now preserve an exact output filename
- **Models & Stability**: Added `--vocals` and `--characters` to `amverge models`, clearer error logging across commands, and fixed startup pipe stalls and older database status compatibility

## v1.5.5

- **Scene Scout Queue & Download Polish**: Improved indexing queue reliability with clean completion cleanup, and made the model-download progress stage appear only when weights actually need to be downloaded

## v1.5.0

- **Sharper Scene Scout Search & Presets**: Upgraded Scene Scout with higher-accuracy multi-frame scoring and `--quality instant|fast|balanced|thorough` indexing presets (`balanced` by default), plus much faster indexing and thumbnail generation
- **Hide Duplicate Scenes (`--hide-similar`)**: Automatically filters repeated and near-duplicate scenes from search results and backfills up to your requested limit
- **Opening Beat Flow Search (`--flow-from`)**: Find scenes that flow cleanly out of a clip's ending frame using `--flow-from` with `--flow-start-ms`/`--flow-end-ms`
- **Multi-GPU & Cross-Vendor Support**: Added `AMVERGE_AI_DEVICE` device selection, ranked GPU listing across NVIDIA, AMD, Intel, Apple Silicon, and CPU (`amverge gpu --json`), and automatic tuning across GPU and CPU-only systems
- **Stability & Timing Fixes**: Fixed variable-frame-rate timestamp drift in AI scene detection, stopped smart-cut frame bleed past cut points, prevented memory spikes and queue hangs, and added automatic recovery if an FFmpeg stream stalls

## v1.4.0

- **Scene Scout Collection Upgrade (Schema v4)**: Faster, more compact collections with automatic `.v3.bak` backups on upgrade, portable media roots, and relinking when files move
- **Faster AI Scene Detection & Frame Sampling**: Accelerated TransNetV2 scene detection and smart frame sampling
- **Export & Diagnostics**: Improved exact stream-copy clip cut timing and clearer error messages when downloads or searches fail

## v1.3.4

- **Interpolation architecture & verification**: Swapped backward warping to canonical `hzwer/Practical-RIFE` implementation and added SHA-256 verification hashes for all 19 interpolation models.
- **Model registries cleanup**: Removed unpublished adore.pth model from upscale registry and updated default upscale model to shufflecugan.
- **Storage & attribution updates**: Updated attributions and streamlined model registries.
- **Desktop storage discovery**: Standalone CLI launches now follow the desktop app's `paths.json` and legacy `ai_storage_path.txt` for moved config, model weights, FFmpeg, Scene Scout databases, and Hugging Face cache. Explicit `AMVERGE_CONFIG_DIR`, `HF_HOME`, `HF_HUB_CACHE`, and `AMVERGE_SCENE_SCOUT_DIR` still take precedence.
- **Scene Scout snapshot recovery**: Complete SigLIP 2 snapshots load offline, while incomplete caches trigger a targeted repair download before model loading. Failed repairs now include cache recovery steps instead of only a missing weights exception.

## v1.3.3

- **Scene Scout thread-safety fix**: Moved lazy `torch` and `transformers` (`AutoModel`, `AutoProcessor`) imports inside `_LOAD_LOCK` in `amverge/core/scenescout/embedding.py` so the daemon's `_prewarm` thread and `_BackgroundEmbedder` cannot race on `transformers`' lazy importer (`ImportError: cannot import name 'AutoModel' from 'transformers'`).
- **Configurable CLI config/models directory**: Added `AMVERGE_CONFIG_DIR` support to `get_amverge_config_dir()` in `amverge/core/infra/config.py` (with unit tests in `tests/test_config_paths.py`) so desktop installs can place depth/upscale weights outside `%APPDATA%`.

## v1.3.2

- **UTF-8 subprocess pipe decoding**: Added `encoding="utf-8", errors="replace"` across FFmpeg/FFprobe/nvidia-smi subprocess pipes (`engine.py`, `smart_cut.py`, `segmenter.py`, `proxy.py`, `probe_utils.py`) so non-ASCII filenames or source metadata no longer crash Windows `cp1252` readers during WebP/source exports.

## v1.3.1

- **Exact-copy & Scene Scout performance**: Exact-copy merge improvements, windowed keyframe scan, batched Scene Scout links, and two-phase keyframe stream-copy split detection.
