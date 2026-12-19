# CLI Reference

Run `amverge` with no arguments to open the interactive wizard.
Run `amverge --help` to see all commands.

---

## Workflow Commands

### `amverge detect`

Split a video into scenes at cut boundaries.

```bash
amverge detect episode.mp4                              # keyframe (fast, default)
amverge detect episode.mp4 --method edge                 # edge detection (accurate, needs opencv)
amverge detect episode.mp4 --method transnetv2           # ML detection (best accuracy, needs torch)
amverge detect episode.mp4 --method transnetv2 --decode-method nelux  # GPU decode (Windows, faster)
amverge detect episode.mp4 --output ./scenes
amverge detect episode.mp4 --format json > scenes.json
amverge detect episode.mp4 --no-thumbnails --no-similarity
amverge detect episode.mp4 --min-duration 0.5 --workers 8
```

| Flag | Default | Description |
|------|---------|-------------|
| `--output / -o` | `<name>_scenes/` | Output directory |
| `--method / -m` | `keyframe` | `keyframe`, `edge`, or `transnetv2` |
| `--decode-method` | `ffmpeg` | transnetv2 decode backend: `ffmpeg` (parallel, cross-platform) or `nelux` (GPU, Windows; auto-falls back to ffmpeg if unavailable) |
| `--format / -f` | `table` | `table`, `json`, or `paths` |
| `--json-output` | - | Also save JSON to a file |
| `--no-thumbnails` | false | Skip thumbnail generation |
| `--no-similarity` | false | Skip similarity check |
| `--min-duration` | `0.25` | Merge scenes shorter than N seconds |
| `--workers` | `4` | Thumbnail thread count |
| `--similarity-threshold` | `0.10` | Similarity cutoff (lower = stricter) |
| `--edge-threshold` | `0.15` | Edge detection sensitivity |
| `--edge-radius` | `0.6` | Keyframe window radius (edge method) |
| `--no-rpc` | false | Disable Discord RPC |

**Output:** scene clips (`.mp4`), thumbnails (`.jpg`), and a `scenes.json` index. Keyframe detection uses stream copy; TransNetV2 scene previews are re-encoded at the detected boundaries.

**Detection methods:**

| method | speed | accuracy | requires |
|--------|-------|----------|----------|
| `keyframe` | fast | good | nothing extra |
| `transnetv2` | medium | best | `pip install amverge[ml]` |
| `edge` | slow | excellent | `pip install amverge[edge]` |

See [detection-methods.md](detection-methods.md) for details.

---

### `amverge export`

Export selected scenes from a previous detect run.

```bash
amverge export episode.mp4 --scenes episode_scenes/scenes.json
amverge export episode.mp4 --scenes scenes.json --output ./export
amverge export episode.mp4 --scenes scenes.json --select 0,2,5-8
amverge export episode.mp4 --scenes scenes.json --select 0-10 --merge
amverge export episode.mp4 --scenes scenes.json --codec h264 --audio aac_320
amverge export episode.mp4 --scenes scenes.json --codec h265_main --hardware gpu
amverge export episode.mp4 --scenes scenes.json --codec prores_422 --container mov
```

| Flag | Default | Description |
|------|---------|-------------|
| `--scenes / -s` | required | `scenes.json` from `detect` |
| `--output / -o` | `./export` | Output directory |
| `--select` | all | Index range: `0,2,5-8` |
| `--merge` | false | Merge selection into one file |
| `--codec` | `copy` | Codec profile (see below) |
| `--audio` | `copy` | Audio codec (see below) |
| `--container` | `mp4` | Output container: `mp4`, `mov`, `avi` (`avi` only with `--codec copy`) |
| `--hardware` | `auto` | GPU encode: `auto`, `gpu`, `cpu` |
| `--no-rpc` | false | Disable Discord RPC |

**Codec profiles:**

| codec | description | GPU encoder |
|-------|-------------|-------------|
| `copy` | stream copy, no quality loss | - |
| `h264` | alias for `h264_main` | - |
| `h264_main` | H.264 main profile | h264_nvenc |
| `h264_high` | H.264 high profile | h264_nvenc |
| `h264_high10` | H.264 high 10-bit | CPU only |
| `h264_high422` | H.264 high 4:2:2 | CPU only |
| `hevc` / `h265` | alias for `h265_main` | - |
| `h265_main` | HEVC main profile | hevc_nvenc |
| `h265_main10` | HEVC main 10-bit | hevc_nvenc |
| `h265_main12` | HEVC main 12-bit | CPU only |
| `h265_main422_10` | HEVC main 4:2:2 10-bit | CPU only |
| `av1_main` | AV1 main profile | av1_nvenc |
| `prores_422_lt` | ProRes 422 LT | CPU only |
| `prores_422` | ProRes 422 | CPU only |
| `prores_422_hq` | ProRes 422 HQ | CPU only |
| `prores_4444` | ProRes 4444 | CPU only |
| `prores_4444_xq` | ProRes 4444 XQ | CPU only |

ProRes codecs require `--container mov`.

**Audio codecs:**

| audio | ffmpeg flags |
|-------|-------------|
| `copy` | `-c:a copy` |
| `aac` | `-c:a aac` |
| `aac_320` | `-c:a aac -b:a 320k` |
| `pcm16` | `-c:a pcm_s16le` |
| `pcm24` | `-c:a pcm_s24le` |
| `flac` | `-c:a flac` |
| `alac` | `-c:a alac` |
| `opus` | `-c:a libopus` |
| `mp3` | `-c:a libmp3lame` |
| `none` | `-an` |

---

### `amverge merge`

Merge multiple clips into a single file using FFmpeg concat.

```bash
amverge merge clip1.mp4 clip2.mp4 clip3.mp4 --output merged.mp4
```

| Flag | Default | Description |
|------|---------|-------------|
| `--output / -o` | required | Output file path |

---

### `amverge info`

Show video and audio stream metadata.

```bash
amverge info episode.mp4
```

Displays codec, resolution, FPS, bitrate, sample rate, and channel count.

---

## Diagnostic Commands

### `amverge probe`

V2 pipeline diagnostics: codec, HEVC check, keyframe stats, scene cache status.

```bash
amverge probe episode.mp4
amverge probe episode.mp4 --no-keyframes
amverge probe episode.mp4 --cache-dir ./scenes
```

### `amverge gpu`

PyTorch version, CUDA availability, GPU name and VRAM, optional deps status.

```bash
amverge gpu
```

### `amverge doctor`

Full environment health check: FFmpeg, all deps, temp dir write access. Pass/fail per check.

```bash
amverge doctor
```

### `amverge version`

CLI version, Python version, and all dependency versions.

```bash
amverge version
amverge version --json    # machine-readable for bug reports
```

### `amverge bench`

Benchmark keyframe scan and TransNetV2 decode/inference timing.

```bash
amverge bench episode.mp4
amverge bench episode.mp4 --skip-ml
```

---

## Utility Commands

### `amverge upscale`

Upscale video using AI super-resolution or GPU-accelerated filters.
Method is auto-detected from the model key in registry.json.

```bash
amverge upscale episode.mp4 -m shufflecugan -s 2               # ML model (GPU recommended)
amverge upscale episode.mp4 -m anime4k --mode medium    # shader (fast, no ML)
amverge upscale episode.mp4 -m C4F32 -s 2               # ONNX (lightweight)
amverge upscale episode.mp4 -m realesrgan-x2            # Real-ESRGAN x2
amverge upscale episode.mp4 -m shufflecugan -s 4 -p archival   # archive quality 4x
amverge upscale --list-models                           # browse all models
amverge upscale --credits                               # show credits
amverge upscale episode.mp4 -m shufflecugan -y                 # auto-confirm downloads
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model / -m` | `shufflecugan` | Model key from registry (see --list-models) |
| `--output / -o` | `upscaled.mp4` | Output video file |
| `--scale / -s` | `2` | Scale factor (model-specific, 2 or 4) |
| `--preset / -p` | `high` | Quality: archival, high, balanced, fast, draft |
| `--mode` | `medium` | Shader intensity: light, medium, strong |
| `--fit-w` | `0` | Max output width (0 = no limit) |
| `--fit-h` | `0` | Max output height (0 = no limit) |
| `--list-models` | false | Show all available models and descriptions |
| `--credits` | false | Show credits for all upscaling technologies |
| `--yes / -y` | false | Auto-confirm all download prompts |
| `--no-monitor` | false | Disable live GPU/CPU/RAM/ETA display |

**Method dispatch** (automatic from registry.json):

| method | speed | deps | description |
|--------|-------|------|-------------|
| `shader` | fastest | FFmpeg only | Lanczos + unsharp + smartblur filters |
| `onnx` | fast | `[upscale]` | ONNX Runtime inference (ArtCNN) |
| `ml` | medium | `[upscale]` | Spandrel auto-arch detection (RealCUGAN, ESRGAN, etc.) |

**System monitor:** During ml, onnx upscaling and RIFE interpolation, a live panel shows GPU utilization, VRAM, CPU%, RAM, ETA, and fps. Use `--no-monitor` to disable.

**Adding models:** Edit `amverge/core/upscaling/registry.json`. One JSON entry per model. See `docs/registry.md` for format.

Models and FFmpeg are auto-downloaded to `%APPDATA%/com.amverge.cli/`. On first run, prompts ask before downloading (skip with `--yes`).

---

### `amverge models`

Manage upscaling and interpolation model files. Shows both registries by default.

```bash
amverge models                             # list all models (upscale + interpolation)
amverge models --interpolation             # interpolation models only
amverge models --upscale                   # upscale models only
amverge models --download shufflecugan            # download a model
amverge models --download anime4k          # download Anime4K shaders
amverge models --download C4F32            # download ArtCNN model
amverge models --download rife4.25         # download RIFE interpolation model
amverge models --delete shufflecugan       # delete a model from disk
amverge models --delete rife4.25           # delete interpolation model from disk
amverge models --delete anime4k            # delete all Anime4K shaders
amverge models --storage                   # show cache directories
amverge models --verbose                   # show file paths and hashes
```

| Flag | Default | Description |
|------|---------|-------------|
| `--upscale / -u` | false | Show only upscale models |
| `--interpolation / -i` | false | Show only interpolation models |
| `--download` | - | Download a model by key |
| `--delete` | - | Delete a model by key |
| `--storage` | false | Show storage directories |
| `--verbose / -v` | false | Show file paths and hashes |

**Model keys:** Use `amverge upscale --list-models` or `amverge interpolate --list-models` for full lists.
Storage: `%APPDATA%/com.amverge.cli/models/upscale/{key}/` and `.../interpolation/{key}/`. If AMVerge Desktop moved AI storage, the CLI reads `paths.json` or `ai_storage_path.txt` from the desktop app data folder and uses its `config` and `hf-cache` folders. `AMVERGE_CONFIG_DIR`, `HF_HOME`, and `HF_HUB_CACHE` override app discovery.

---

### `amverge keyframes`

Dump keyframe timestamps from a video.

```bash
amverge keyframes episode.mp4
amverge keyframes episode.mp4 --json
amverge keyframes episode.mp4 --count    # keyframe count only
```

### `amverge scenes`

Show scene list from a `.npy` scene cache (created by TransNetV2 detect).

```bash
amverge scenes episode.mp4
amverge scenes episode.mp4 --json
amverge scenes episode.mp4 --min-duration 0.5
amverge scenes episode.mp4 --cache-dir ./scenes
```

### `amverge cache`

List or clear TransNetV2 `.npy` scene caches.

```bash
amverge cache ./scenes                    # list caches in directory
amverge cache ./scenes --clear episode.mp4 # clear cache for specific video
amverge cache ./scenes --clear-all         # clear all caches in directory
```

---

### `amverge interpolate`

AI frame interpolation using RIFE (PyTorch CUDA/CPU). Python-based, no external .exe needed.

```bash
amverge interpolate episode.mp4
amverge interpolate episode.mp4 -f 4 -m rife4.25-heavy
amverge interpolate episode.mp4 -p archival -m rife4.25-heavy
amverge interpolate --list-models
amverge interpolate --credits
amverge interpolate episode.mp4 -f 2 -y     # auto-download weights
```

| Flag | Default | Description |
|------|---------|-------------|
| `INPUT` (arg) | required | Input video file |
| `--output / -o` | `interpolated.mp4` | Output video file |
| `--model / -m` | `rife4.25` | Model key: rife4.25, rife4.25-heavy |
| `--factor / -f` | `2` | Frame rate multiplier (2-64) |
| `--preset / -p` | `high` | Quality: archival, high, balanced, fast, draft |
| `--target-size-mb` | `0` | Target file size in MB (two-pass x264) |
| `--fit-w` | `0` | Max output width (0 = no limit) |
| `--fit-h` | `0` | Max output height (0 = no limit) |
| `--list-models` | false | List available models |
| `--credits` | false | Show credits |
| `--yes / -y` | false | Auto-confirm downloads |
| `--download` | false | Download weights without running |
| `--no-monitor` | false | Disable live GPU/CPU/RAM/ETA display |

Requires `pip install amverge[interpolation]`. CUDA auto-detected, CPU fallback.
Weights auto-downloaded on first run to `%APPDATA%/com.amverge.cli/models/interpolation/`.

### `amverge flowframes`

Run Flowframes 1.42.0 frame interpolation. Requires Flowframes 1.42.0 Patreon installed.

> Support for the free Flowframes version (1.36.0) is planned and will take some time since it differs from the Patreon version (1.42.0).

```bash
amverge flowframes episode.mp4
amverge flowframes episode.mp4 -f 4 --ai RifeCuda --model "RIFE 4.13.2"
amverge flowframes episode.mp4 -f 2 --encoder H264 --quality 20
amverge flowframes episode.mp4 --scene-change --scene-sensitivity 0.2
amverge flowframes episode.mp4 -f 2 --max-height 720 --timeout 3600
```

| Flag | Default | Description |
|------|---------|-------------|
| `INPUT` (arg) | required | Input video file |
| `--output / -o` | `interpolated.mp4` | Output video file |
| `--factor / -f` | `2` | Frame rate multiplier (2-16) |
| `--ai` | `RifeNcnn` | AI: RifeCuda, RifeNcnn, RifeNcnnVs, FlavrCuda, DainNcnn, XvfiCuda |
| `--model / -m` | `RIFE 4.26` | Model name (varies by AI) |
| `--format` | `Mp4` | Output container |
| `--encoder / -e` | `X264` | Video encoder |
| `--pix-fmt` | `Yuv420P` | Pixel format |
| `--quality / -q` | - | Quality setting (integer) |
| `--max-fps` | - | Output FPS cap |
| `--max-height` | - | Output height cap |
| `--scene-change` | false | Enable scene change detection |
| `--scene-sensitivity` | - | Scene change sensitivity |
| `--ff-path` | auto | Path to Flowframes.exe |
| `--timeout` | `36000` | Max runtime in seconds |

Auto-detects Flowframes.exe at `%LOCALAPPDATA%\Flowframes\`. Use `--ff-path` to set (persisted). Support for free Flowframes 1.36.0 planned.

### `amverge flowframes-path`

Show or set the Flowframes.exe path.

```bash
amverge flowframes-path                           # show current path
amverge flowframes-path "C:\Flowframes\Flowframes.exe"   # set and persist
```

---

### `amverge deadframes`

Remove dead (static subject) frames from video using optical flow and feature matching.
Output is CFR-compacted: kept frames packed back-to-back, duration shortens.

```bash
amverge deadframes episode.mp4
amverge deadframes episode.mp4 -o cleaned.mp4
amverge deadframes episode.mp4 --auto                # auto-calibrate thresholds
amverge deadframes episode.mp4 --safe                # keep-talking + keep-camera
amverge deadframes episode.mp4 --keep-talking        # keep subtle mouth motion
amverge deadframes episode.mp4 --keep-camera         # keep camera pan/zoom
amverge deadframes episode.mp4 --cadence 5           # tighter cadence smoothing
amverge deadframes episode.mp4 --prores --no-audio   # ProRes, no audio
amverge deadframes episode.mp4 --parallax            # invert camera motion rule
amverge deadframes --list-methods
amverge deadframes --credits
```

| Flag | Default | Description |
|------|---------|-------------|
| `INPUT` (arg) | required | Input video file |
| `--output / -o` | `deadframes_output.mp4` | Output video file |
| `--method / -m` | `heuristic` | Detection method key from registry |
| `--auto` | false | Auto-calibrate thresholds from frame-pair distribution |
| `--keep-talking` | false | Keep subtle dialogue/mouth motion |
| `--keep-camera` | false | Keep camera pan/zoom/shake |
| `--safe` | false | Only drop completely static frames |
| `--cadence` | `3` | Min consecutive dead frames to drop |
| `--detect-scale` | `1.0` | Detection resolution scale (0.5 = half size) |
| `--small-movements` | - | Custom flow threshold (0=keep all) |
| `--prores` | false | Export Apple ProRes instead of H.264 |
| `--parallax` | false | Invert camera motion rule for parallax shots |
| `--no-audio` | false | Drop audio track |
| `--list-methods` | false | List available detection methods |
| `--credits` | false | Show credits |
| `--yes / -y` | false | Auto-confirm download prompts |
| `--download` | false | Download model weights without running |
| `--no-monitor` | false | Disable live GPU/CPU/RAM/ETA display |

Requires `pip install amverge[deadframes]`. Uses OpenCV Farneback optical flow,
ORB feature matching with RANSAC homography, and motion-area analysis.
Audio is trimmed to match kept video segments; use `--no-audio` to drop.

---

### `amverge vocals extract`

Isolate vocals and anime voicelines from a video or audio file using UVR-MDX-NET-Voc_FT (ONNX Runtime).

```bash
amverge vocals extract --input episode.mp4 --output vocals.mp3
amverge vocals extract -i episode.mp4 -o line.wav --start 12.5 --end 20.0 --format wav
amverge vocals extract -i episode.mp4 -o vocals.mp3 --model uvr_mdx_voc_ft --ipc
```

| Flag | Default | Description |
|------|---------|-------------|
| `--input / -i` | required | Input video or audio file |
| `--output / -o` | required | Output audio file path |
| `--start` | - | Optional start time in seconds |
| `--end` | - | Optional end time in seconds |
| `--format / -f` | `mp3` | Output format: `mp3` or `wav` |
| `--model / -m` | `uvr_mdx_voc_ft` | Vocal isolation model key |
| `--ipc` | false | Emit newline-delimited IPC events (`STAGE`, `PROGRESS`, `RESULT`, `ERROR`) to stdout |

Requires `pip install "amverge[vocals]"` and `ffmpeg` on PATH. Model weights are downloaded automatically on first run.

---

### `amverge pipeline`

Chain deadframe removal, AI upscaling, and frame interpolation into a single run.
Interactive prompts with arrow-key navigation. Save presets with --save <name>.

```bash
amverge pipeline                          # interactive mode
amverge pipeline input.mp4                # with input specified
amverge pipeline --load my-preset          # load saved preset
amverge pipeline --save my-preset          # save current settings
amverge pipeline --list                    # list saved presets
amverge pipeline --delete my-preset        # delete a preset
```

| Flag | Default | Description |
|------|---------|-------------|
| `INPUT` (arg) | prompted | Input video file |
| `--load / -l` | - | Load a saved pipeline preset by name |
| `--save / -s` | - | Save current settings as a named preset |
| `--list` | false | List saved pipeline presets |
| `--delete` | - | Delete a saved pipeline preset |
| `--yes / -y` | false | Auto-confirm download prompts |

Runs operations in sequence (deadframes `->` upscale `->` interpolate). After each step,
choose whether to chain the output or revert to the original input. Requires at least
2 of the deadframes, upscale, interpolation extras installed. Presets stored as JSON
in `%APPDATA%/com.amverge.cli/pipelines/`.

---

### `amverge characters`

Detect, track, cluster, and name anime characters across scenes. Requires `pip install "amverge[characters]"`.

```bash
amverge characters scan --input-json scenes.json --db chars.db --thumbs-dir ./thumbs
amverge characters scan --input-json scenes.json --db chars.db --thumbs-dir ./thumbs --mode full --embedder ccip --json
amverge characters list --db chars.db
amverge characters list --db chars.db --json
amverge characters rename --db chars.db --id char_001 --name "Frieren"
amverge characters merge --db chars.db --target char_001 --sources char_002,char_003
amverge characters delete --db chars.db --ids char_009,char_010
amverge characters auto-name --db chars.db --min-confidence 0.35
amverge characters suggest-names --db chars.db --anime "Frieren" --min-cos 0.60
```

| Subcommand | Description |
|---|---|
| `scan` | Detect, track, and cluster characters from an episodes/scenes JSON file (`--input-json`, `--db`, `--thumbs-dir`, `--mode fast\|full`, `--embedder ccip\|dinov2`, `--ipc`, `--json`) |
| `list` | List recognized character clusters and their ranked scenes (`--db`, `--json`) |
| `rename` | Rename a character cluster (`--db`, `--id`, `--name`, `--json`) |
| `merge` | Merge one or more source clusters into a target cluster (`--db`, `--target`, `--sources`, `--json`) |
| `delete` | Delete one or more character clusters (`--db`, `--ids`, `--json`) |
| `auto-name` | Auto-name characters using Camie Tagger v2 ONNX character tags (`--db`, `--min-confidence`, `--json`) |
| `suggest-names` | Match character clusters against AniList cast portraits (`--db`, `--anime`, `--min-cos`, `--json`) |

---

## Info Commands

```bash
amverge usage      # command reference and examples
amverge about      # what AMVerge CLI is
amverge credits    # contributors
amverge changelog  # version history
```

---

## Interactive Wizard

Running `amverge` with no arguments opens a full interactive session.
Each command walks through its options step by step with a summary before running.

```bash
amverge
```

---

## Piping / Automation

All wizard output goes to stderr. Command results go to stdout.
This keeps stdout clean for piping:

```bash
amverge detect episode.mp4 --format json | python process.py
amverge keyframes episode.mp4 --json | jq '.[]'
amverge version --json > bug-report.json
```
