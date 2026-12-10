# Character Recognition Examples

Detect, track, cluster, and auto-name anime characters across scenes using ONNX models.

Requirements:

- `pip install "amverge[characters]"` (onnxruntime + Pillow + NumPy + OpenCV)
- Models auto-download on first run

## Examples

| File | What It Does |
|------|-------------|
| `01_scan_and_auto_name.py` | Detect scenes, scan characters, auto-name with Camie Tagger v2, list clusters, and export a sample clip |

### Scan and Auto-Name

```bash
python 01_scan_and_auto_name.py my_episode.mp4
```

Creates `my_episode_characters/characters.db`, saves character thumbnails, auto-names recognized clusters, and exports a sample clip for the top character.

## CLI Equivalent

```bash
amverge characters scan --input-json scenes.json --db characters.db --thumbs-dir ./thumbs
amverge characters auto-name --db characters.db
amverge characters suggest-names --db characters.db --anime "Frieren"
amverge characters list --db characters.db
amverge characters rename --db characters.db --id char_001 --name "Frieren"
amverge characters merge --db characters.db --target char_001 --sources char_002,char_003
amverge characters delete --db characters.db --ids char_009
```
