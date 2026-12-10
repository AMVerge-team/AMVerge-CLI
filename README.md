<p align="center">
  <img src="assets/AMVerge-CLI.gif" alt="AMVerge CLI" width="1440"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11+-blue?style=flat-square" alt="Python"/>
  <a href="https://pypi.org/project/amverge/"><img src="https://img.shields.io/badge/pypi-amverge-22c55e?style=flat-square" alt="PyPI"/></a>
  <img src="https://img.shields.io/badge/license-GPL--3.0-22c55e?style=flat-square" alt="License"/>
</p>

# AMVerge CLI

**AMVerge Features as a CLI Tool and Python Library.**
Port of the AMVerge desktop app backend by [Crptk](https://github.com/crptk). Split videos into scenes, export clips, merge fragments, and build your own tools on top of it.

---

## Features

- **TransNetV2 ML detection** - deep learning scene boundary detection (GPU/CPU)
- **Keyframe detection** - fast I-frame based splitting, no re-encode
- **Edge detection** - Canny edges + cosine similarity for difficult encodes
- **AI Upscaling** - ShuffleCUGAN (ML), Anime4K (shaders), ArtCNN (ONNX) super-resolution
- **Frame Interpolation** - Python RIFE (PyTorch CUDA/CPU) + Flowframes 1.42.0 integration (free 1.36.0 planned)
- **Depth Maps** - per-frame monocular depth estimation via Depth-Anything-V2 (GPU/CPU)
- **Vocal Isolation** - AI vocal and anime voiceline extraction via UVR-MDX-NET-Voc_FT (ONNX Runtime)
- **Deadframe Removal** - optical flow + ORB homography + motion-area analysis (OpenCV)
- **Character Recognition** - anime head detection, tracking, CCIP clustering, Camie Tagger v2 auto-naming, and AniList cast matching (ONNX)
- **Pipeline** - chain deadframes + upscale + interpolate, save/load presets, interactive or TUI
- **Smart cut** - copy (stream copy, snapped to keyframes) or full re-encode, your choice
- **15 codec profiles** - H.264, HEVC, AV1, ProRes with hardware (NVENC) support
- **10 audio codecs** - AAC, FLAC, Opus, PCM, MP3, pass-through
- **3 container formats** - MP4, MOV (ProRes auto-enforces MOV), AVI for stream copies (HuffYUV, Ut Video, MagicYUV, Lagarith)
- Auto-generated scene thumbnails (progressive JPEG)
- Duplicate / similar scene detection (cosine similarity)
- Scene export with full codec + audio + hardware selection
- Clip merging via FFmpeg concat
- Video metadata inspection and diagnostics
- TransNetV2 scene cache (.npy) - skip re-detection on re-open
- Discord Rich Presence (same app ID as AMVerge desktop)
- Interactive wizard mode (`amverge` with no args)
- Fully usable as a Python library - 129 names from `import amverge`

---

## Install

```bash
pip install amverge
```

Optional extras:

| Extra | Install | What It Adds |
|---|---|---|
| `ml` | `pip install "amverge[ml]"` | TransNetV2 ML scene detection (PyTorch) |
| `edge` | `pip install "amverge[edge]"` | Canny edge scene detection (OpenCV) |
| `upscale` | `pip install "amverge[upscale]"` | ShuffleCUGAN & ArtCNN AI upscaling |
| `interpolation` | `pip install "amverge[interpolation]"` | RIFE PyTorch frame interpolation |
| `depth` | `pip install "amverge[depth]"` | Depth-Anything-V2 monocular depth maps |
| `deadframes` | `pip install "amverge[deadframes]"` | Optical flow deadframe removal |
| `scout` | `pip install "amverge[scout]"` | Scene Scout SigLIP 2 semantic search |
| `characters` | `pip install "amverge[characters]"` | Anime character recognition & auto-naming (ONNX) |
| `discord` | `pip install "amverge[discord]"` | Discord Rich Presence |
| `all` | `pip install "amverge[all]"` | All optional features |

See [docs/installation.md](docs/installation.md) for FFmpeg setup, optional dependencies, and dev install.

---

## Quick Start

```bash
# Interactive wizard
amverge

# Direct commands
amverge detect episode.mp4
amverge export episode.mp4 --scenes episode_scenes/scenes.json --select 0,2,5-8
amverge merge clip1.mp4 clip2.mp4 --output out.mp4
amverge info episode.mp4
amverge upscale episode.mp4 --method ml --model shufflecugan -s 2
amverge upscale episode.mp4 --method anime4k --anime4k-mode medium
amverge models                           # manage upscale & interpolation model files
amverge interpolate episode.mp4 -f 2     # AI frame interpolation (RIFE, PyTorch)
amverge flowframes episode.mp4 -f 2      # frame interpolation via Flowframes 1.42.0 (free 1.36.0 planned)
amverge flowframes-path PATH             # configure Flowframes.exe location
amverge depth-map episode.mp4            # side-by-side depth visualization
amverge depth-map episode.mp4 --pred-only --grayscale  # grayscale depth map only
amverge vocals extract -i episode.mp4 -o vocals.mp3    # isolate vocals / voicelines (ONNX)
amverge vocals extract -i episode.mp4 -o line.wav --start 12.5 --end 20.0 --format wav
amverge deadframes episode.mp4            # remove static dead frames (CFR compaction)
amverge deadframes episode.mp4 --auto --safe  # auto-calibrate, only drop truly static
amverge pipeline                      # chain deadframes + upscale + interpolate
amverge pipeline --load my-preset     # load saved pipeline preset
amverge pipeline --list               # list saved presets
amverge characters scan --input-json scenes.json --db chars.db --thumbs-dir ./thumbs
amverge characters auto-name --db chars.db
amverge characters suggest-names --db chars.db --anime "Frieren"
amverge characters list --db chars.db
amverge characters rename --db chars.db --id char_001 --name "Frieren"
amverge characters merge --db chars.db --target char_001 --sources char_002
amverge characters delete --db chars.db --ids char_009
```

```python
from amverge import detect_scenes, scan_episodes, auto_name_characters, CharacterStore

result = detect_scenes("episode.mp4")
for scene in result.scenes:
    print(scene.index, scene.start, scene.end, scene.path)

# Character recognition (requires pip install "amverge[characters]")
input_data = {
    "episodes": [{
        "episodeId": "ep01",
        "episodePath": "episode.mp4",
        "scenes": [{"id": f"s_{s.index}", "start": s.start, "end": s.end} for s in result.scenes],
    }]
}
scan_episodes(input_data, db_path="chars.db", thumbs_dir="./thumbs")
auto_name_characters("chars.db")
with CharacterStore("chars.db") as store:
    for c in store.build_character_clusters():
        print(c["name"], c["sceneCount"])
```

---

<details open>
<summary><b>How It Works</b></summary>

```txt
amverge CLI  /  Python library
          ↓
    amverge package
           ↓
    PyAV  +  FFmpeg  +  PyTorch (optional)  +  ONNX (optional)
```

**Detection:** Keyframe mode extracts I-frame timestamps via PyAV packet demux.
Edge mode decodes frames and compares Canny edge maps.
TransNetV2 runs a deep CNN on 48x27 RGB frames (GPU auto-detected, CPU fallback).

**Cutting:** One mode for the whole batch. `copy` is a true stream copy, widened
outward to the nearest keyframe on each side - a clip can carry a little of the
neighboring scene at its edges, but every frame is a real, unmodified copy of the
source. `reencode` cuts the exact boundary at the cost of a real encode. Same path
for H.264 and HEVC.

**Upscaling:** Three methods. ML mode runs ShuffleCUGAN U-Net via PyTorch/spandrel. Anime4K applies GLSL shaders via FFmpeg libplacebo (no ML deps). ArtCNN infers ONNX models via onnxruntime. All cache weights to `%APPDATA%/amverge/`.

**Thumbnails:** Decoded via PyAV, resized to 960px, saved as progressive JPEG in parallel.
**Similarity:** Adjacent thumbnails compared via cosine similarity on 8x8 pooled pixels.

**Interpolation:** RIFE PyTorch inference (CUDA/CPU) with mod-32 padded frames, encoded feature caching, and FFmpeg rawvideo pipe. Flowframes 1.42.0 external process integration with session log tailing and output discovery. Support for free Flowframes 1.36.0 is planned (delivery TBD - differs from 1.42.0 Patreon version).

**Depth Maps:** Depth-Anything-V2 per-frame monocular depth estimation. Small (24.8M), Base (97.5M), or Large (335.3M) model. Color or grayscale output, side-by-side or depth-only. Models auto-downloaded from AniSmooth-Models GitHub Releases. H.264 output via FFmpeg pipe with source audio mux.

**Vocal Isolation:** UVR-MDX-NET-Voc_FT ONNX vocal separation with 50% Hann overlap-add chunking and automatic hardware provider selection (CUDA, DirectML, CoreML, CPU fallback). Extracts vocals from full clips or `[start, end]` timestamp ranges into MP3 or WAV. Model weights are auto-downloaded on first run.

**Deadframe Removal:** Detects and removes frames where the main subject does not move (static/dead frames). Uses Farneback dense optical flow, ORB feature matching with RANSAC homography to distinguish subject motion from camera motion, and motion-area analysis to reject transient foreground passers. Output is CFR-compacted: kept frames packed back-to-back, duration shortens. Safe to feed into frame interpolation. Auto-calibration mode, keep-talking/keep-camera/safe flags, and cadence smoothing for native animation holds.

**Pipeline:** Chains deadframe removal, AI upscaling, and frame interpolation into a single run. Interactive arrow-key prompts or full-screen Textual TUI. Save configurations as named presets for reuse. Detects installed extras and only shows available operations. After each step, choose whether to chain the output into the next operation or revert to the original input.

</details>

---

<details>
<summary><b>Repository Structure</b></summary>

```txt
AMVerge-CLI/
├── amverge/
│   ├── __init__.py              public exports: detect_scenes, DetectResult, Scene, DetectionMethod
│   ├── __version__.py           version string
│   ├── cli.py                   Typer app, registers commands, no-args -> wizard
│   ├── pipeline.py              high-level detect_scenes() API
│   ├── wizard.py                interactive session (no-args mode)
│   ├── ui.py                    shared Rich theme, console, banner, progress, table helpers
│   │
│   ├── commands/
│   │   ├── about/               about, credits, changelog, usage
│   │   ├── detection/           detect, bench, cache, scenes, keyframes
│   │   ├── export/              export, merge
│   │   ├── upscaling/           upscale, models
│   │   ├── interpolation/       interpolate, flowframes, flowframes-path
│   │   ├── depth/                depth-map
│   │   ├── vocals/               vocals extract
│   │   ├── deadframes/           deadframes
│   │   ├── characters/           characters (scan, list, merge, rename, delete, suggest-names, auto-name)
│   │   ├── pipeline/              pipeline
│   │   ├── info/                info, probe
│   │   ├── sidecar/             backend, rpc_server (hidden)
│   │   └── system/              doctor, gpu, version
│   │
│   └── core/                    pure logic, no CLI/Rich deps
│       ├── codec/               codec profiles, HEVC detection (codec_utils)
│       ├── cutting/             segmenter (V1), smart_cut (V2)
│       ├── detection/           keyframe, edge (V1), scene_detection, nelux_runtime (V2)
│       ├── discord/             Discord RPC integration
│       ├── image/               image cropping
│       ├── infra/               binaries, IPC, diagnostics
│       ├── keyframes/           keyframe extraction + alignment
│       ├── similarity/          cosine similarity pair detection
│       ├── thumbnails/          thumbnail generation + streaming
│       ├── transnet/            TransNetV2 constants
│       ├── upscaling/           ml, anime4k, artcnn, registry
│       ├── interpolation/       RIFE PyTorch inference, Flowframes 1.42.0 integration
│       ├── depth/                Depth-Anything-V2 monocular depth estimation
│       ├── vocals/               UVR-MDX-NET-Voc_FT vocal isolation (ONNX)
│       ├── deadframes/           deadframe removal via optical flow + ORB homography
│       ├── characters/           anime head detection, tracking, CCIP clustering, auto-naming
│       ├── pipeline/              operation-chaining presets (JSON save/load)
│       ├── video/               probe_utils, scene_utils, video metadata
│       └── wrappers/            public class wrappers (AmvergeVideo, SceneDetector, etc.)
│
├── examples/                runnable Python scripts
│   ├── custom-pipeline/     full end-to-end pipeline
│   ├── cutting/             smart cut, ffmpeg segment
│   ├── depth/                  depth map examples
│   ├── detect/              keyframe, edge, TransNetV2 detection
│   ├── diagnostics/         GPU, CUDA, dependency versions
│   ├── discord-rpc/         Discord Rich Presence
│   ├── export/              copy, re-encode with profiles, merge
│   ├── info-probe/          stream metadata, diagnostics, HEVC check
│   ├── keyframes/           extraction + classification for cutting
│   ├── similarity/          adjacent scene similarity detection
│   ├── thumbnails/          JPEG thumbnail generation
│   └── vocals/              AI vocal / voiceline isolation
│
├── docs/                    markdown documentation
├── assets/                  GIF and image assets
├── pyproject.toml
├── README.md
└── AGENTS.md
```

</details>

---

<details>
<summary><b>Examples</b></summary>

Runnable Python scripts for every feature. Each with its own README:

| Directory | Description |
|---|---|
| [detect/](examples/detect/) | keyframe, edge, TransNetV2 detection |
| [export/](examples/export/) | copy, re-encode with profiles, merge |
| [info-probe/](examples/info-probe/) | stream metadata, probe diagnostics, HEVC check |
| [keyframes/](examples/keyframes/) | extract timestamps, classify for cutting |
| [cutting/](examples/cutting/) | smart cut, ffmpeg segment, single scene |
| [thumbnails/](examples/thumbnails/) | JPEG thumbnail generation |
| [similarity/](examples/similarity/) | adjacent scene similarity detection |
| [diagnostics/](examples/diagnostics/) | GPU, CUDA, dependency versions |
| [discord-rpc/](examples/discord-rpc/) | Discord Rich Presence |
| [custom-pipeline/](examples/custom-pipeline/) | full end-to-end custom pipeline |
| [upscale/](examples/upscale/) | ML / Anime4K / ArtCNN super-resolution |
| [interpolation/](examples/interpolation/) | RIFE PyTorch + Flowframes 1.42.0 (free 1.36.0 planned) |
| [depth/](examples/depth/) | Depth-Anything-V2 monocular depth estimation |
| [vocals/](examples/vocals/) | UVR-MDX-NET-Voc_FT vocal / voiceline isolation |
| [characters/](examples/characters/) | Anime character recognition, clustering, and auto-naming |

```bash
pip install amverge[ml,edge,discord]
python examples/detect/01_basic_detect.py episode.mp4
python examples/custom-pipeline/full_pipeline.py episode.mp4
```

See the [examples README](examples/README.md) for the full directory map.

</details>

---

<details>
<summary><b>Documentation</b></summary>

| | |
|---|---|
| [Installation](docs/installation.md) | Requirements, FFmpeg setup, optional deps, dev install |
| [CLI Reference](docs/cli-reference.md) | All commands, flags, and usage examples |
| [Python Library](docs/library.md) | API reference, return types, low-level modules |
| [Detection Methods](docs/detection-methods.md) | Keyframe vs edge vs TransNetV2, preview behavior, tuning |
| [Examples](examples/) | 20 runnable Python scripts in 10 categories |
| [Contributing](docs/contributing.md) | Project structure, guidelines, links |
| [AI Setup](docs/ai-setup.md) | How to train AI tools to work like you, not generically |

</details>

---

<details>
<summary><b>AI Agents</b></summary>

An [AGENTS.md](AGENTS.md) file is included for AI coding assistants (OpenCode, Claude Code, Cursor, etc.).

Using AI without understanding the codebase is not recommended. Read the code, understand the architecture, then use the agents file if it saves you time.

The best approach is not to use a generic AI assistant - it is to train it to work like you. Teach it your conventions, your decisions, your style. Done right, the output looks like yours, not like a generic answer. See [docs/ai-setup.md](docs/ai-setup.md) for a practical guide on how to do this.

</details>

---

<details>
<summary><b>Credits</b></summary>

Built by [Moongetsu](https://github.com/Moongetsu) as a standalone port of the [AMVerge](https://github.com/AMVerge-team/AMVerge) backend.

AMVerge was created by [Crptk](https://github.com/crptk). All core scene detection and clip management logic originates from the original AMVerge project.

Scene search (`amverge scout`) is built on [Scene Scout](https://github.com/Mark-Shun/scene-scout) by [Mark-Shun](https://github.com/Mark-Shun) (Sonicfreak1111). The SigLIP 2 embedding path is ported from that project, and the database format stays compatible with it. Scene Scout is licensed under GPL-3.0. It began as a fork of [Gabrjiele's SigLIP 2 NaFlex search](https://github.com/Gabrjiele/siglip2-naflex-search), using [Google's SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-naflex).

The RIFE warp helper (`_warp` in `rife_arch.py`, and `warp` in `pervfi_arch.py`) uses the canonical backward-warp implementation from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) by [hzwer](https://github.com/hzwer).

GPU video decoding (`--decode-method nelux`) uses [NeLux](https://github.com/NevermindNilas/NeLux) by [NevermindNilas](https://github.com/NevermindNilas), originally created by [Trentonom0r3](https://github.com/Trentonom0r3). NeLux is licensed under AGPL-3.0 and is installed separately as an optional dependency.

Depth maps use [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). The model code is vendored under Apache-2.0 in `amverge/vendor/depth_anything_v2`, including DINOv2 (Copyright Meta Platforms, Inc.). The Small weights are Apache-2.0. The Base and Large weights are CC-BY-NC-4.0.

</details>

---

<details>
<summary><b>License</b></summary>

AMVerge CLI is licensed under the GNU GPL v3.0.

Any derivative work must also be open-source under the same license.

</details>

---

## Links

- **Website**: [amverge.app](https://amverge.app/)
- **Desktop App**: [AMVerge-team/AMVerge](https://github.com/AMVerge-team/AMVerge)
- **After Effects Extension**: [AMVerge-team/AMVerge-Extension](https://github.com/AMVerge-team/AMVerge-Extension)
- **Website Repo**: [AMVerge-team/AMVerge-Website](https://github.com/AMVerge-team/AMVerge-Website)
- **Homebrew Tap (macOS)**: [AMVerge-team/homebrew-tap](https://github.com/AMVerge-team/homebrew-tap)
- **Discord**: [Join the AMVerge Discord](https://discord.gg/bmXjTgsAaN)
