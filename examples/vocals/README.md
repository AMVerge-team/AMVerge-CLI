# Vocal Isolation Examples

Isolate anime voicelines and vocals from video or audio clips using UVR-MDX-NET-Voc_FT (ONNX Runtime).

Requirements:

- `pip install "amverge[vocals]"` (ONNX Runtime + NumPy)
- `ffmpeg` on PATH
- Model weights (`UVR-MDX-NET-Voc_FT.onnx`) are auto-downloaded on first run

## Examples

| File | What It Does |
|------|-------------|
| `01_extract_voicelines.py` | Isolate vocals from a clip (full file or `[start, end]` range) into MP3 or WAV |

### Extract Voicelines

```bash
# Full clip to MP3
python examples/vocals/01_extract_voicelines.py episode.mp4

# Specific timestamp range (12.5s to 20.0s) to WAV
python examples/vocals/01_extract_voicelines.py episode.mp4 12.5 20.0 wav
```

## CLI Equivalent

```bash
amverge vocals extract --input episode.mp4 --output vocals.mp3
amverge vocals extract --input episode.mp4 --output line.wav --start 12.5 --end 20.0 --format wav
```
