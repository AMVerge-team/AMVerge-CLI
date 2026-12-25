from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image

from .detector import create_ort_session, select_providers

CROP_SIZE = 384
EMBED_DIM = 768
CROP_SCALE = 1.9

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821072], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.2613026, 0.2757771], dtype=np.float32)

NORM_FLOOR = 200.0
NORM_FULL = 400.0
FULL_HEIGHT = 0.12


def crop_portrait(
    rgb: np.ndarray,
    bbox: Sequence[float],
    context: float = 2.0,
    face_y: float = 0.4,
    out_size: int = 224,
) -> np.ndarray:
    """Frame a head-and-shoulders square portrait strictly inside the frame (zero black bars).

    Ported from AutoScene's `portrait_region`: places the head centre at `face_y` (40% down)
    with `context`x width around the head, clamped inside `[0, W] x [0, H]`.
    """
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    side = max(x2 - x1, y2 - y1)
    if side <= 0.0 or w <= 0 or h <= 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    r = side * float(context)
    fit = min(w / r, h / r, 1.0)
    r = max(1.0, r * fit)
    x0 = max(0.0, min(cx - r / 2.0, float(w) - r))
    y0 = max(0.0, min(cy - r * float(face_y), float(h) - r))
    left = int(round(x0))
    top = int(round(y0))
    right = min(w, max(left + 1, int(round(x0 + r))))
    bottom = min(h, max(top + 1, int(round(y0 + r))))
    cropped = Image.fromarray(rgb, mode="RGB").crop((left, top, right, bottom))
    resized = cropped.resize((out_size, out_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def crop_head(
    rgb: np.ndarray,
    bbox: Sequence[float],
    scale: float = CROP_SCALE,
    out_size: int = CROP_SIZE,
) -> np.ndarray:
    """Extract a `scale`x square crop centred on `bbox`, resized to `out_size`x`out_size`.

    Out-of-bounds pixels are filled with black (0, 0, 0). Uses PIL bilinear
    resampling (which widens its filter when downscaling for antialiasing,
    matching AutoScene's `ccip::crop`).
    """
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    side = max(x2 - x1, y2 - y1) * float(scale)
    if side <= 0.0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    left = int(math.floor(cx - side / 2.0))
    top = int(math.floor(cy - side / 2.0))
    span = max(1, int(math.ceil(side)))
    right = left + span
    bottom = top + span

    img = Image.fromarray(rgb, mode="RGB")
    # PIL Image.crop fills out-of-bounds areas with black (0, 0, 0)
    cropped = img.crop((left, top, right, bottom))
    resized = cropped.resize((out_size, out_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def preprocess_crops(crops: Sequence[np.ndarray]) -> np.ndarray:
    """Convert RGB uint8 crops (384, 384, 3) to CLIP-normalized NCHW float32 tensor."""
    if not crops:
        return np.zeros((0, 3, CROP_SIZE, CROP_SIZE), dtype=np.float32)
    batch = np.stack(crops, axis=0).astype(np.float32) / 255.0
    batch = (batch - CLIP_MEAN[None, None, None, :]) / CLIP_STD[None, None, None, :]
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2), dtype=np.float32)


def unit_normalize(vec: np.ndarray) -> tuple[np.ndarray, float]:
    """L2-normalize a raw embedding vector, returning `(unit_vec, raw_norm)`.

    Returns `(zeros, 0.0)` if any element is non-finite or norm is zero.
    """
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(arr)):
        return np.zeros_like(arr, dtype=np.float32), 0.0
    raw_norm = float(np.linalg.norm(arr))
    if not math.isfinite(raw_norm) or raw_norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32), 0.0
    return (arr / raw_norm).astype(np.float32), raw_norm


def compute_sharpness(crop: np.ndarray, full_var: float = 400.0) -> float:
    """Compute a normalized [0.0, 1.0] sharpness score via 3x3 Laplacian variance."""
    arr = np.asarray(crop)
    if arr.ndim < 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = (
            0.299 * arr[:, :, 0].astype(np.float32)
            + 0.587 * arr[:, :, 1].astype(np.float32)
            + 0.114 * arr[:, :, 2].astype(np.float32)
        )
    else:
        gray = arr.astype(np.float32)
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    var = float(np.var(lap))
    if not math.isfinite(var) or var <= 0.0:
        return 0.0
    return float(min(1.0, math.sqrt(var / max(full_var, 1e-6))))


def compute_clarity(
    raw_norm: float,
    rel_height: float,
    norm_floor: float = NORM_FLOOR,
    norm_full: float = NORM_FULL,
    full_height: float = FULL_HEIGHT,
    *,
    crop: Optional[np.ndarray] = None,
    det_score: Optional[float] = None,
    has_face: Optional[bool] = None,
    use_norm: bool = True,
) -> float:
    """Compute shot clarity/quality score in [0.0, 1.0].

    Base formula: `clamp((norm - 200) / (400 - 200), 0, 1) * sqrt(clamp(h / 0.12, 0, 1))`.
    When `crop`, `det_score`, or `has_face` are provided, modulates by Laplacian-variance
    sharpness, detector confidence, and frontal face presence. When `use_norm=False`
    (e.g. for DINOv2 embeddings whose raw norm is not a clarity signal), skips norm clamping.
    """
    if not (math.isfinite(raw_norm) and math.isfinite(rel_height)):
        return 0.0
    if use_norm:
        n = (raw_norm - norm_floor) / max(norm_full - norm_floor, 1e-6)
        n = max(0.0, min(1.0, n))
    else:
        n = 1.0
    s = math.sqrt(max(0.0, min(1.0, rel_height / max(full_height, 1e-6))))
    score = n * s

    if crop is not None:
        sharp = compute_sharpness(crop)
        score *= 0.55 + 0.45 * sharp
    if det_score is not None and math.isfinite(det_score):
        conf = max(0.0, min(1.0, float(det_score)))
        score *= 0.50 + 0.50 * conf
    if has_face is not None:
        score *= 1.0 if has_face else 0.75

    return float(max(0.0, min(1.0, score)))


class CcipEmbedder:
    """ONNX Runtime wrapper for `anime-ccip-b36` (768-d character embeddings)."""

    use_norm_for_clarity: bool = True

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        session: Any = None,
        batch_size: int = 8,
        providers: Optional[list[str]] = None,
    ) -> None:
        if session is None:
            if not model_path:
                raise ValueError("Either model_path or session must be provided")
            import onnxruntime as ort

            # CAFormer-B36 splits into ~173 tiny CoreML partitions on macOS (2.7x slower than CPU),
            # while CUDA/DirectML accelerate it cleanly.
            eps = (
                providers
                if providers is not None
                else [p for p in select_providers() if p != "CoreMLExecutionProvider"] or ["CPUExecutionProvider"]
            )
            import os
            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3
            sess_opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = create_ort_session(model_path, eps, sess_opts)
        self.session = session
        self.input_name: str = self.session.get_inputs()[0].name
        self.batch_size = max(1, int(batch_size))

    def embed_crops(self, crops: Sequence[np.ndarray]) -> list[tuple[np.ndarray, float]]:
        """Embed a sequence of (384, 384, 3) uint8 RGB crops.

        Returns list of `(unit_768d_embedding, raw_l2_norm)`.
        """
        if not crops:
            return []
        results: list[tuple[np.ndarray, float]] = []
        for start in range(0, len(crops), self.batch_size):
            chunk = crops[start : start + self.batch_size]
            tensor = preprocess_crops(chunk)
            out = self.session.run(None, {self.input_name: tensor})[0]
            out_arr = np.asarray(out, dtype=np.float32)
            if out_arr.ndim == 1:
                out_arr = out_arr[None, :]
            for i in range(len(chunk)):
                results.append(unit_normalize(out_arr[i]))
        return results

    def embed_head(
        self,
        rgb: np.ndarray,
        bbox: Sequence[float],
        scale: float = CROP_SCALE,
    ) -> tuple[np.ndarray, float]:
        crop = crop_head(rgb, bbox, scale=scale, out_size=CROP_SIZE)
        return self.embed_crops([crop])[0]


DINO_REID_MODEL_ID = "AARecords/AAR-AnimeReID"


def _load_dino_reid_pretrained(
    model_id: str,
    processor_cls: Any,
    model_cls: Any,
) -> tuple[Any, Any]:
    """Load DINOv2 processor and model offline-first, checking ``backbone`` then root."""
    attempts = (
        {"local_files_only": True, "subfolder": "backbone"},
        {"local_files_only": True},
        {"local_files_only": False, "subfolder": "backbone"},
        {"local_files_only": False},
    )
    for i, kwargs in enumerate(attempts):
        try:
            processor = processor_cls.from_pretrained(model_id, **kwargs)
            model = model_cls.from_pretrained(model_id, **kwargs)
            return processor, model
        except Exception:
            if i == len(attempts) - 1:
                raise
    raise AssertionError("unreachable")


class DinoReIdEmbedder:
    """Optional DINOv2 character ReID embedder (`AARecords/AAR-AnimeReID`, Apache 2.0).

    Runs in FP16 on CUDA/MPS or FP32 on CPU, returning unit-normalized CLS embeddings.
    Requires `torch` and `transformers` (installed via the `scout` or `all` AI pack).
    """

    norm_floor: float = 0.0
    norm_full: float = 1.0
    use_norm_for_clarity: bool = False

    def __init__(
        self,
        model_id: str = DINO_REID_MODEL_ID,
        *,
        batch_size: int = 8,
        device: Optional[str] = None,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.model_id = model_id

        if model is not None and processor is not None:
            self.model = model
            self.processor = processor
            self.device = device or "cpu"
            self._dtype = None
            return

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "DINOv2 embedder requires PyTorch and transformers. "
                "Install the 'scout' or 'all' AI pack in Settings -> Dependencies."
            ) from exc

        from ..infra.hardware import (
            detect_hardware_profile,
            resolve_torch_dtype,
            set_active_torch_device,
        )

        profile = detect_hardware_profile(preferred=device)
        self.device = profile.torch_device
        if profile.backend == "cpu":
            import os
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
            self._dtype = torch.float32
        else:
            set_active_torch_device(self.device)
            self._dtype = resolve_torch_dtype(profile.embed_dtype_name) or torch.float32

        # AAR-AnimeReID stores the DINOv2 backbone under the `backbone` subfolder on HuggingFace.
        self.processor, self.model = _load_dino_reid_pretrained(
            model_id, AutoImageProcessor, AutoModel
        )

        self.model.to(device=self.device, dtype=self._dtype).eval()

    def embed_crops(self, crops: Sequence[np.ndarray]) -> list[tuple[np.ndarray, float]]:
        """Embed a sequence of uint8 RGB crops into unit-normalized CLS vectors."""
        if not crops:
            return []

        import torch

        results: list[tuple[np.ndarray, float]] = []
        with torch.inference_mode():
            for start in range(0, len(crops), self.batch_size):
                chunk = crops[start : start + self.batch_size]
                pil_images = [Image.fromarray(c, mode="RGB") for c in chunk]
                inputs = self.processor(images=pil_images, return_tensors="pt")
                pixel_values = inputs["pixel_values"]
                if self._dtype is not None:
                    pixel_values = pixel_values.to(device=self.device, dtype=self._dtype)
                else:
                    pixel_values = pixel_values.to(device=self.device)
                outputs = self.model(pixel_values=pixel_values)
                cls_tokens = outputs.last_hidden_state[:, 0].float().cpu().numpy()
                for i in range(len(chunk)):
                    results.append(unit_normalize(cls_tokens[i]))
        return results

    def embed_head(
        self,
        rgb: np.ndarray,
        bbox: Sequence[float],
        scale: float = CROP_SCALE,
    ) -> tuple[np.ndarray, float]:
        crop = crop_head(rgb, bbox, scale=scale, out_size=CROP_SIZE)
        return self.embed_crops([crop])[0]
