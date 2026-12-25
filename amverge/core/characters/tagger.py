from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from ..infra.model_store import download_with_resume
from .detector import create_ort_session, select_providers
from .registry import get_character_models_dir
from .store import CharacterStore

CAMIE_MODEL_URL = "https://huggingface.co/Camais03/camie-tagger-v2/resolve/main/camie-tagger-v2.onnx"
CAMIE_METADATA_URL = "https://huggingface.co/Camais03/camie-tagger-v2/resolve/main/camie-tagger-v2-metadata.json"
CAMIE_MODEL_FILE = "camie-tagger-v2.onnx"
CAMIE_METADATA_FILE = "camie-tagger-v2-metadata.json"
CAMIE_MODEL_SHA256 = "ab0aaf253e3d546090001bec9bebc776c354ab6800f442ab9167af87b4a953ac"

DEFAULT_MIN_CONFIDENCE = 0.35
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_COLOR = (124, 116, 104)


def format_danbooru_character_tag(tag: str) -> str:
    """Format a Danbooru character tag into a clean display name.

    Examples:
    - `kurapika` -> `Kurapika`
    - `gon_freecss` -> `Gon Freecss`
    - `killua_zoldyck_(hunter_x_hunter)` -> `Killua Zoldyck`
    """
    cleaned = tag.strip()
    if not cleaned:
        return ""
    # Strip trailing parenthetical series disambiguator, e.g. `_(series_name)`
    cleaned = re.sub(r"_?\([^)]*\)\s*$", "", cleaned).strip()
    words = [w for w in cleaned.replace("_", " ").split() if w]
    return " ".join(w[0].upper() + w[1:] if len(w) > 1 else w.upper() for w in words)


def preprocess_tagger_image(image_path: str | Path, image_size: int = 512) -> np.ndarray:
    """Aspect-preserving resize + ImageNet-mean pad + ImageNet normalize to NCHW float32 [1, 3, S, S]."""
    with Image.open(image_path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        width, height = img.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for {image_path}")
        aspect = width / float(height)
        if aspect > 1.0:
            new_w = image_size
            new_h = max(1, int(new_w / aspect))
        else:
            new_h = image_size
            new_w = max(1, int(new_h * aspect))

        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (image_size, image_size), PAD_COLOR)
        canvas.paste(resized, ((image_size - new_w) // 2, (image_size - new_h) // 2))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
        tensor = arr.transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(tensor, dtype=np.float32)


def ensure_camie_tagger_files(
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[str, str]:
    """Ensure `camie-tagger-v2.onnx` and `camie-tagger-v2-metadata.json` are downloaded."""
    models_dir = get_character_models_dir()
    model_path = os.path.join(models_dir, CAMIE_MODEL_FILE)
    meta_path = os.path.join(models_dir, CAMIE_METADATA_FILE)

    if not (os.path.isfile(meta_path) and os.path.getsize(meta_path) > 0):
        download_with_resume(
            CAMIE_METADATA_URL,
            meta_path,
            progress_cb=progress_cb,
            progress_formatter=lambda pct, dl, tot: f"Downloading Camie Tagger metadata... {pct}%",
            done_message="Downloaded Camie Tagger metadata",
        )
    if not (os.path.isfile(model_path) and os.path.getsize(model_path) > 0):
        download_with_resume(
            CAMIE_MODEL_URL,
            model_path,
            expected_hash=CAMIE_MODEL_SHA256,
            progress_cb=progress_cb,
            progress_formatter=lambda pct, dl, tot: f"Downloading Camie Tagger v2... {pct}%",
            done_message="Downloaded Camie Tagger v2",
            remove_dest_on_hash_mismatch=True,
        )
    return model_path, meta_path


class CamieTagger:
    """ONNX Runtime wrapper for `Camais03/camie-tagger-v2` character tag prediction."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        *,
        session: Any = None,
        metadata: Optional[dict[str, Any]] = None,
        providers: Optional[list[str]] = None,
    ) -> None:
        if metadata is None:
            if not metadata_path:
                raise ValueError("Either metadata_path or metadata must be provided")
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        dataset_info = metadata.get("dataset_info") or {}
        tag_mapping = dataset_info.get("tag_mapping") or {}
        self.idx_to_tag: dict[str, str] = tag_mapping.get("idx_to_tag") or {}
        self.tag_to_category: dict[str, str] = tag_mapping.get("tag_to_category") or {}
        self.img_size: int = int((metadata.get("model_info") or {}).get("img_size", 512))

        if session is None:
            if not model_path:
                raise ValueError("Either model_path or session must be provided")
            import onnxruntime as ort

            eps = providers if providers is not None else select_providers()
            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3
            session = create_ort_session(model_path, eps, sess_opts)

        self.session = session
        self.input_name: str = self.session.get_inputs()[0].name

    def predict_character(
        self,
        image_path: str | Path,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ) -> Optional[tuple[str, float]]:
        """Return `(formatted_character_name, confidence)` for the top Danbooru character tag."""
        tensor = preprocess_tagger_image(image_path, image_size=self.img_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        logits = outputs[1] if len(outputs) >= 2 else outputs[0]
        logits_arr = np.asarray(logits, dtype=np.float32)
        if logits_arr.ndim == 2:
            logits_arr = logits_arr[0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -50.0, 50.0)))

        best_name: Optional[str] = None
        best_prob = float(min_confidence)
        for idx, prob_val in enumerate(probs.tolist()):
            if prob_val < best_prob:
                continue
            tag = self.idx_to_tag.get(str(idx))
            if not tag:
                continue
            if self.tag_to_category.get(tag) != "character":
                continue
            formatted = format_danbooru_character_tag(tag)
            if formatted:
                best_name = formatted
                best_prob = float(prob_val)

        if best_name is None:
            return None
        return best_name, best_prob


def auto_name_characters(
    db_path: str,
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    tagger: Optional[CamieTagger] = None,
) -> list[dict[str, Any]]:
    """Auto-name character clusters in `db_path` using `Camais03/camie-tagger-v2`."""
    with CharacterStore(db_path) as store:
        characters = store.get_characters_with_centroids()
    if not characters:
        return []

    if tagger is None:
        model_path, meta_path = ensure_camie_tagger_files()
        tagger = CamieTagger(model_path=model_path, metadata_path=meta_path)

    suggestions: list[dict[str, Any]] = []
    for ch in characters:
        thumb = ch.get("thumbnailPath")
        if not thumb or not os.path.isfile(str(thumb)):
            continue
        try:
            pred = tagger.predict_character(str(thumb), min_confidence=min_confidence)
        except (OSError, ValueError):
            continue
        if pred is None:
            continue
        name, conf = pred
        suggestions.append(
            {
                "characterId": str(ch["id"]),
                "suggestedName": name,
                "confidence": round(float(conf), 4),
                "portraitUrl": None,
            }
        )

    suggestions.sort(key=lambda item: item["confidence"], reverse=True)
    return suggestions
