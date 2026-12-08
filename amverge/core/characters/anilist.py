from __future__ import annotations

import io
import json
import ssl
import urllib.error
import urllib.request
from typing import Any, Optional

import numpy as np
from PIL import Image

from .embedder import CROP_SIZE, CcipEmbedder
from .registry import download_model
from .store import CharacterStore

ANILIST_URL = "https://graphql.anilist.co"
DEFAULT_MIN_COS = 0.60

ANILIST_QUERY = """
query ($search: String) {
  Media(search: $search, type: ANIME) {
    title {
      romaji
      english
    }
    characters(sort: [ROLE, RELEVANCE], perPage: 25) {
      nodes {
        name {
          full
        }
        image {
          large
        }
      }
    }
  }
}
"""


def fetch_anilist_cast(anime_title: str, timeout: int = 15) -> list[dict[str, str]]:
    """Fetch cast character names and portrait URLs from AniList GraphQL.

    Returns an empty list on network, HTTP, or parse errors.
    """
    payload = json.dumps({"query": ANILIST_QUERY, "variables": {"search": anime_title}}).encode("utf-8")
    req = urllib.request.Request(
        ANILIST_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "amverge/1.0",
        },
        method="POST",
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError):
        return []

    media = (data.get("data") or {}).get("Media")
    if not media:
        return []
    nodes = ((media.get("characters") or {}).get("nodes")) or []
    cast: list[dict[str, str]] = []
    for node in nodes:
        name = ((node.get("name") or {}).get("full") or "").strip()
        portrait = ((node.get("image") or {}).get("large") or "").strip()
        if name and portrait:
            cast.append({"name": name, "portraitUrl": portrait})
    return cast


def _download_portrait_crop(url: str, timeout: int = 15) -> Optional[np.ndarray]:
    req = urllib.request.Request(url, headers={"User-Agent": "amverge/1.0"})
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return None

    # Square center/top crop (anime character portraits are usually upper-body/head).
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = 0 if h > w else (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    resized = cropped.resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def match_cast_embeddings(
    characters: list[dict[str, Any]],
    cast_entries: list[dict[str, Any]],
    min_cos: float = DEFAULT_MIN_COS,
) -> list[dict[str, Any]]:
    """Greedy 1-to-1 cosine matching between character centroids and cast portrait embeddings."""
    pairs: list[tuple[float, str, str, str]] = []
    for ch in characters:
        centroid = ch.get("centroid")
        if centroid is None or centroid.size == 0:
            continue
        for entry in cast_entries:
            emb = entry.get("embedding")
            if emb is None or emb.shape != centroid.shape:
                continue
            cos = float(np.dot(centroid, emb))
            if cos >= min_cos:
                pairs.append((cos, str(ch["id"]), str(entry["name"]), str(entry["portraitUrl"])))

    pairs.sort(key=lambda item: item[0], reverse=True)
    used_chars: set[str] = set()
    used_names: set[str] = set()
    suggestions: list[dict[str, Any]] = []
    for cos, cid, name, url in pairs:
        if cid in used_chars or name in used_names:
            continue
        used_chars.add(cid)
        used_names.add(name)
        suggestions.append(
            {
                "characterId": cid,
                "suggestedName": name,
                "confidence": round(cos, 4),
                "portraitUrl": url,
            }
        )
    return suggestions


def suggest_names(
    db_path: str,
    anime_title: str,
    *,
    min_cos: float = DEFAULT_MIN_COS,
    embedder: Optional[CcipEmbedder] = None,
    cast_fetcher: Any = None,
    portrait_loader: Any = None,
) -> list[dict[str, Any]]:
    """Suggest AniList character names for clusters stored in `db_path`."""
    with CharacterStore(db_path) as store:
        characters = store.get_characters_with_centroids()
    if not characters:
        return []

    fetcher = cast_fetcher or fetch_anilist_cast
    cast = fetcher(anime_title)
    if not cast:
        return []

    loader = portrait_loader or _download_portrait_crop
    crops: list[np.ndarray] = []
    valid_cast: list[dict[str, str]] = []
    for entry in cast:
        crop = loader(entry["portraitUrl"])
        if crop is not None:
            crops.append(crop)
            valid_cast.append(entry)

    if not crops:
        return []

    if embedder is None:
        ccip_path = download_model("anime-ccip-b36")
        embedder = CcipEmbedder(ccip_path)

    embedded = embedder.embed_crops(crops)
    cast_with_emb: list[dict[str, Any]] = []
    for entry, (vec, raw_norm) in zip(valid_cast, embedded):
        if raw_norm > 0.0:
            cast_with_emb.append({**entry, "embedding": vec})

    return match_cast_embeddings(characters, cast_with_emb, min_cos=min_cos)
