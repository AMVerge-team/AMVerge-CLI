import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import amverge

video = Path(sys.argv[1] if len(sys.argv) > 1 else "episode.mp4")

if amverge.scan_episodes is None:
    print("Character recognition extras not installed. Run: pip install \"amverge[characters]\"")
    sys.exit(1)

print(f"Detecting scenes in {video}...")
detect_result = amverge.detect_scenes(str(video), thumbnails=False, similarity=False)
scenes = [
    {"id": f"scene_{s.index:04d}", "start": s.start, "end": s.end}
    for s in detect_result.scenes
]
print(f"Found {len(scenes)} scenes.")

work_dir = Path(f"{video.stem}_characters")
db_path = work_dir / "characters.db"
thumbs_dir = work_dir / "thumbs"

input_data = {
    "episodes": [
        {
            "episodeId": video.stem,
            "episodePath": str(video.resolve()),
            "scenes": scenes,
        }
    ]
}

print("Scanning for anime characters...")
scan_result = amverge.scan_episodes(
    input_data,
    db_path=db_path,
    thumbs_dir=thumbs_dir,
    mode="fast",
    progress_cb=lambda cur, total, pct, msg: print(f"  [{pct:3d}%] {msg}", end="\r"),
)
print()
print(
    f"Found {len(scan_result['characters'])} characters "
    f"({scan_result['totalTracks']} tracks across {scan_result['totalScenes']} scenes)."
)

print("Auto-naming characters with Camie Tagger v2...")
suggestions = amverge.auto_name_characters(str(db_path), min_confidence=0.35)
with amverge.CharacterStore(db_path) as store:
    for s in suggestions:
        print(f"  {s['characterId']} -> {s['suggestedName']} ({s['confidence']:.2f})")
        store.rename_character(s["characterId"], s["suggestedName"])
    clusters = store.build_character_clusters()

print("\nRecognized characters:")
for c in clusters:
    print(f"  {c['name']} ({c['id']}): {c['sceneCount']} scenes, {c['totalDurationSec']:.1f}s")
    for scene in c["scenes"][:3]:
        print(f"    - {scene['sceneId']}: {scene['start']:.2f}s - {scene['end']:.2f}s")

if clusters:
    top_char = clusters[0]
    export_dir = work_dir / "export" / top_char["id"]
    export_dir.mkdir(parents=True, exist_ok=True)
    first_scene = top_char["scenes"][0]
    out_clip = export_dir / f"{first_scene['sceneId']}.mp4"
    amverge.cut_scene(
        str(video),
        first_scene["start"],
        first_scene["end"],
        str(out_clip),
        mode="copy",
    )
    print(f"\nExported sample clip for {top_char['name']} to {out_clip}")
