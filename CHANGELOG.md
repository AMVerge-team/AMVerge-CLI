# Changelog

## v1.6.0

- **Anime Character Recognition (`amverge characters`)**: Detect and group anime characters across episodes with head-and-shoulders portrait framing, centroid-ranked cover selection, k-reciprocal reranking, frontal-face gating, DINOv2 embeddings, and Camie Tagger v2 auto-naming. Scans use sequential PyAV decode with GPU decoding (Nelux/NVDEC) when available, batched inference, capped CPU threads, live per-scene progress and head previews over `--ipc`, a head-only fast mode, and `amverge characters delete` to prune irrelevant characters
- **AI Vocal & Voiceline Isolation (`amverge vocals extract`)**: Lightweight UVR-MDX-NET-Voc_FT ONNX vocal and voiceline isolation with `MP3`/`WAV` export, `[start, end]` range slicing, and live IPC progress updates
- **Scene Scout: Search While Indexing**: The daemon now serves searches concurrently while a queue is indexing, flushing incremental scene embeddings so new scenes are findable before the video finishes. Conflicts with merge and split operations in the Library are accounted for
- **Scene Scout: Hybrid Image Search**: Reference-image search wired into the CLI and daemon alongside text search, with reference image caching in the core
- **Scene Scout: Standby Prewarm**: The daemon supports a standby prewarm mode so the model is ready before the first search, and only emits the `downloading_model` progress stage when the SigLIP 2 snapshot is not already cached locally
- **Scene Scout: Local-First Model Loading**: Checks for local files before connecting to Hugging Face, so offline installs load without a network round-trip
- **Scene Scout: Stability Fixes**: Stopped the stdin pipe read from stalling background DLL imports, and treated blank or whitespace `status` rows as `completed` so older databases keep working
- **Export: `--exact-name`**: Single-file exports can keep an exact output name
- **Error Logging**: Traceable error-origin logging across the CLI with silent catches removed
- **Models CLI**: Added `--vocals` and `--characters` support to `amverge models`, modularized shared model helpers, and polished the `amverge[characters]` PyPI package surface, exports, docs, and examples

## v1.5.5

- **Scene Scout queue schema & cleanup**: Synced the v4 `index_queue` schema (`ensure_queue_columns`, `idx_index_queue_status_pos`) with atomic completion cleanup.
- **Model download progress stage**: Emit a distinct `downloading_model` progress stage only when the SigLIP 2 snapshot is not cached locally, keeping `loading_model` for cached loads.

## v1.5.0

- **Multi-vector embeddings & MaxSim search**: FP16 multi-vector embeddings in the Scene Scout schema v4, adaptive multi-vector pooling with per-frame quality scoring, and MaxSim late-interaction search over the packed per-video embedding matrices.
- **Indexing quality presets**: `--quality instant|fast|balanced|thorough` on indexing, from single-frame instant indexing to adaptive multi-frame sampling with batched pooling (balanced by default).
- **Faster indexing pipeline**: Single-pass fused TransNetV2 decode with adaptive frame sampling, batched GPU SigLIP 2 preprocessing, FP16 TransNetV2 inference, exact NaFlex frame sizing, NVDEC hardware resize in sparse Pass 2 sampling, optimized luma frame scoring with exact GPU batching, and asynchronous thumbnails.
- **Hide similar scenes**: `--hide-similar` (and the daemon's `hide_similar`) drops repeated and near-duplicate scenes by embedding, verifies candidates with a lazy 32x18 edge and local-difference frame check, and backfills results up to top-k.
- **Opening beat flow search**: `--flow-from` with `--flow-start-ms`/`--flow-end-ms` finds the scenes that flow out of a clip by matching its last frame.
- **Multi-GPU selection**: `AMVERGE_AI_DEVICE` override, ranked compute device listing across CUDA/ROCm, XPU, MPS, and CPU with integrated-GPU detection, and `--json` output on the `gpu` command.
- **Vendor-agnostic hardware profiles**: A hardware profile abstraction (CPU thread tuning, fast bf16 detection, RAM and VRAM budgets) so processing optimizations apply on NVIDIA, AMD, Intel, Apple Silicon, and CPU-only machines.
- **Stability fixes**: Prevented VRAM overspill from multi-thread activation spikes, WDDM stalls, queue and FFmpeg deadlocks, and the dropped EOF sentinel deadlock, and added 60s FFmpeg stream stall detection with recovery.
- **VFR & smart-cut fix**: Corrected TransNetV2 timestamp drift on variable-frame-rate sources by probing real packet presentation timestamps (cached), and stopped smart-cut frame bleed past cut boundaries.

## v1.4.0

- **Scene Scout database schema v4**: Packed per-video embedding matrices (`video_embeddings`), normalized `scenes` and `scene_thumbnails` tables, media roots, content-fingerprint relinking, read-only schema inspection, automatic `.v3.bak` backups on upgrade, and WAL-aware in-memory embedding caching.
- **Faster TransNetV2 detection & scene sampling**: Accelerated AI scene detection and keyframe-aware frame sampling.
- **Stream-copy export seek fix**: Included `seek_origin` and 10ms epsilon when seeking stream-copy clip cuts.
- **Scene Scout diagnostics & error logging**: Surface underlying model download failures and log daemon/CLI search errors cleanly to diagnostics.
- **Codebase modularization**: Split monolithic Scene Scout database, indexing, and export engine modules into isolated submodules and simplified comments.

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
