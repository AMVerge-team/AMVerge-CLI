# Changelog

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
