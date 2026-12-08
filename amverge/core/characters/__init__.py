from __future__ import annotations

from .anilist import fetch_anilist_cast, match_cast_embeddings, suggest_names
from .cluster import ClusterParams, ClusterResult, TrackInput, ahc_cluster, build_prototypes, cluster_tracks
from .detector import AnimeDetector, Det, DetectorParams, YoloDetector, box_iou, one_head, person_head, sits_on, union_heads
from .embedder import CROP_SCALE, CROP_SIZE, EMBED_DIM, CcipEmbedder, compute_clarity, crop_head, preprocess_crops, unit_normalize
from .registry import (
    CHARACTER_REGISTRY,
    REQUIRED_CHARACTER_MODELS,
    delete_model,
    download_model,
    ensure_models,
    get_character_models_dir,
    get_model_entry,
    get_model_path,
    is_model_downloaded,
)
from .scanner import sample_scene_timestamps, scan_episodes
from .store import CharacterStore, compute_duration_score, compute_edit_score
from .tracker import Observation, Track, TrackerParams, track_scene

__all__ = [
    "CHARACTER_REGISTRY",
    "REQUIRED_CHARACTER_MODELS",
    "CROP_SCALE",
    "CROP_SIZE",
    "EMBED_DIM",
    "AnimeDetector",
    "CcipEmbedder",
    "CharacterStore",
    "ClusterParams",
    "ClusterResult",
    "Det",
    "DetectorParams",
    "Observation",
    "Track",
    "TrackInput",
    "TrackerParams",
    "YoloDetector",
    "ahc_cluster",
    "box_iou",
    "build_prototypes",
    "cluster_tracks",
    "compute_clarity",
    "compute_duration_score",
    "compute_edit_score",
    "crop_head",
    "delete_model",
    "download_model",
    "ensure_models",
    "fetch_anilist_cast",
    "get_character_models_dir",
    "get_model_entry",
    "get_model_path",
    "is_model_downloaded",
    "match_cast_embeddings",
    "one_head",
    "person_head",
    "preprocess_crops",
    "sample_scene_timestamps",
    "scan_episodes",
    "sits_on",
    "suggest_names",
    "track_scene",
    "union_heads",
    "unit_normalize",
]
