"""Isolate anime voicelines / vocals from a video or audio clip.

Usage:
    python examples/vocals/01_extract_voicelines.py [input_file] [start_sec] [end_sec] [mp3|wav]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from amverge import (
    VOCAL_REGISTRY,
    ensure_vocal_model,
    extract_vocals,
    is_vocal_model_downloaded,
)

video = sys.argv[1] if len(sys.argv) > 1 else "episode.mp4"
start = float(sys.argv[2]) if len(sys.argv) > 2 else None
end = float(sys.argv[3]) if len(sys.argv) > 3 else None
fmt = sys.argv[4].lower().lstrip(".") if len(sys.argv) > 4 else "mp3"

model_key = "uvr_mdx_voc_ft"
info = VOCAL_REGISTRY[model_key]
print(f"Model: {info['name']} ({model_key})")
print(f"Input: {video}")
if start is not None or end is not None:
    print(f"Range: {start or 0.0:.2f}s -> {end if end is not None else 'end'}")

if not is_vocal_model_downloaded(model_key):
    print(f"Downloading {info['file']}...")
    ensure_vocal_model(
        model_key,
        progress_cb=lambda p, m: print(f"  [{p:3d}%] {m}", end="\r"),
    )
    print()

output = f"{Path(video).stem}_vocals.{fmt}"
print(f"Output: {output}")

result = extract_vocals(
    input_path=video,
    output_path=output,
    start=start,
    end=end,
    fmt=fmt,
    model_key=model_key,
    stage_cb=lambda stage, msg: print(f"\n[{stage}] {msg}"),
    progress_cb=lambda p, m: print(f"  [{p:3d}%] {m}", end="\r"),
)
print(f"\nSaved: {result['outputPath']} ({result['durationSec']:.2f}s)")
