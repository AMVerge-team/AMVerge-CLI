from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image

PREFERRED_PROVIDERS: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)

LETTERBOX_GREY = 114


def select_providers(preferred_device: Optional[str] = None) -> list[str]:
    """Return available ONNX Runtime execution providers honoring AMVERGE_AI_DEVICE."""
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    raw = preferred_device if preferred_device is not None else os.environ.get("AMVERGE_AI_DEVICE", "")
    base = raw.strip().lower().split(":", 1)[0]

    if base == "cpu":
        return ["CPUExecutionProvider"]

    explicit_map = {
        "cuda": ("CUDAExecutionProvider",),
        "rocm": ("ROCMExecutionProvider", "DmlExecutionProvider"),
        "dml": ("DmlExecutionProvider",),
        "mps": ("CoreMLExecutionProvider",),
    }
    if base in explicit_map:
        selected = [p for p in explicit_map[base] if p in available]
        if "CPUExecutionProvider" not in selected:
            selected.append("CPUExecutionProvider")
        return selected

    selected = [p for p in PREFERRED_PROVIDERS if p in available]
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return selected


def create_ort_session(
    model_path: str,
    providers: Sequence[str],
    sess_opts: Any,
) -> Any:
    """Create an ONNX Runtime session, falling back to CPU if a GPU provider fails."""
    import onnxruntime as ort

    provider_list = list(providers) if providers else ["CPUExecutionProvider"]
    try:
        return ort.InferenceSession(model_path, sess_options=sess_opts, providers=provider_list)
    except Exception:
        if provider_list == ["CPUExecutionProvider"]:
            raise
        return ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )


@dataclass(frozen=True)
class Det:
    """Single detection in pixel coordinates (x1, y1, x2, y2)."""

    bbox: tuple[float, float, float, float]
    score: float
    is_implied: bool = False

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


@dataclass(frozen=True)
class DetectorParams:
    """Parameters matching AutoScene's anime detector pipeline."""

    det_threshold: float = 0.5
    person_threshold: float = 0.5
    min_height: float = 0.04
    person_head: float = 0.35
    union_iou: float = 0.3
    union_cover: float = 0.5
    union_reach: float = 1.0
    nms_iou: float = 0.5


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def face_overlaps_head(
    face_bbox: Sequence[float],
    head_bbox: Sequence[float],
    threshold: float = 0.3,
) -> bool:
    """Return True if a detected face box overlaps a head box with IoU or containment >= threshold."""
    if box_iou(face_bbox, head_bbox) >= threshold:
        return True
    x1 = max(face_bbox[0], head_bbox[0])
    y1 = max(face_bbox[1], head_bbox[1])
    x2 = min(face_bbox[2], head_bbox[2])
    y2 = min(face_bbox[3], head_bbox[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return False
    face_area = max(0.0, face_bbox[2] - face_bbox[0]) * max(0.0, face_bbox[3] - face_bbox[1])
    return face_area > 0.0 and (inter / face_area) >= threshold


def person_head(bbox: Sequence[float], share: float = 0.35) -> tuple[float, float, float, float]:
    """Top `share` of a person bounding box, representing the implied head."""
    return (
        float(bbox[0]),
        float(bbox[1]),
        float(bbox[2]),
        float(bbox[1] + (bbox[3] - bbox[1]) * share),
    )


def sits_on(
    head: Sequence[float],
    person: Sequence[float],
    union_reach: float = 1.0,
) -> bool:
    """Return True if `head` is positioned as `person`'s own head.

    Exact port of AutoScene's `sits_on` ("one figure, one head"):
    - head centre lies inside the person box
    - head top is within `union_reach` head-heights below the person box top
    - head width is at most 1.25x person width (hair may spill past body box)
    """
    cx = (head[0] + head[2]) / 2.0
    cy = (head[1] + head[3]) / 2.0
    if not (person[0] <= cx <= person[2] and person[1] <= cy <= person[3]):
        return False
    head_h = head[3] - head[1]
    if head[1] - person[1] > union_reach * head_h:
        return False
    head_w = head[2] - head[0]
    person_w = person[2] - person[0]
    return head_w <= 1.25 * person_w


def one_head(a: Sequence[float], b: Sequence[float], share: float = 0.5) -> bool:
    """Return True if two boxes cover the same head.

    At least `share` of the smaller box's area lies inside the larger box,
    and the smaller box's horizontal centre lies in the middle half of the larger box.
    """
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    if area_a <= area_b:
        small, big, small_area = a, b, area_a
    else:
        small, big, small_area = b, a, area_b
    if small_area <= 0.0:
        return False
    iw = max(0.0, min(small[2], big[2]) - max(small[0], big[0]))
    ih = max(0.0, min(small[3], big[3]) - max(small[1], big[1]))
    if iw * ih < share * small_area:
        return False
    quarter = (big[2] - big[0]) / 4.0
    centre = (small[0] + small[2]) / 2.0
    return (big[0] + quarter) <= centre <= (big[2] - quarter)


def union_heads(
    heads: Sequence[Det],
    persons: Sequence[Det],
    frame_height: int,
    params: DetectorParams = DetectorParams(),
) -> list[Det]:
    """Merge head detections with implied heads from person detections.

    Exact port of AutoScene's `union_heads`:
    - A person whose own head was already detected (`sits_on` a kept-size head)
      adds no second box, but its implied head region is marked `taken`.
    - Otherwise, the implied head is added only if it does not overlap any kept
      or taken head by `union_iou` or `one_head(..., union_cover)`.
    - Finally, drop detections shorter than `min_height * frame_height`.
    """
    least = params.min_height * float(frame_height)

    def tall(d: Det) -> bool:
        return (d.bbox[3] - d.bbox[1]) >= least

    result: list[Det] = list(heads)
    found = len(result)
    taken: list[tuple[float, float, float, float]] = []

    for person in persons:
        head = person_head(person.bbox, params.person_head)
        if (head[2] - head[0]) < 1.0 or (head[3] - head[1]) < 1.0:
            continue
        if any(tall(h) and sits_on(h.bbox, person.bbox, params.union_reach) for h in result[:found]):
            taken.append(head)
            continue

        def covers(b: Sequence[float]) -> bool:
            return box_iou(b, head) >= params.union_iou or one_head(b, head, params.union_cover)

        if not any(covers(h.bbox) for h in result) and not any(covers(t) for t in taken):
            result.append(Det(bbox=head, score=person.score, is_implied=True))

    return [d for d in result if tall(d)]


def nms(dets: Sequence[Det], iou_threshold: float = 0.5) -> list[Det]:
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    keep: list[Det] = []
    for d in ordered:
        if all(box_iou(k.bbox, d.bbox) <= iou_threshold for k in keep):
            keep.append(d)
    return keep


@dataclass(frozen=True)
class _Letterbox:
    scale: float
    ox: float
    oy: float
    nw: int
    nh: int
    px: int
    py: int

    @classmethod
    def compute(cls, frame_w: int, frame_h: int, input_w: int, input_h: int) -> "_Letterbox":
        scale = min(input_w / float(frame_w), input_h / float(frame_h))
        nw = max(1, min(input_w, int(round(frame_w * scale))))
        nh = max(1, min(input_h, int(round(frame_h * scale))))
        ox = (input_w - frame_w * scale) / 2.0
        oy = (input_h - frame_h * scale) / 2.0
        px = (input_w - nw) // 2
        py = (input_h - nh) // 2
        return cls(scale=scale, ox=ox, oy=oy, nw=nw, nh=nh, px=px, py=py)


def letterbox_rgb(rgb: np.ndarray, input_w: int, input_h: int) -> tuple[np.ndarray, _Letterbox]:
    """Letterbox an (H, W, 3) uint8 RGB frame to NCHW float32 [1, 3, input_h, input_w]."""
    frame_h, frame_w = rgb.shape[:2]
    lb = _Letterbox.compute(frame_w, frame_h, input_w, input_h)
    try:
        import cv2

        resized = cv2.resize(rgb, (lb.nw, lb.nh), interpolation=cv2.INTER_LINEAR)
        top = lb.py
        bottom = input_h - lb.nh - top
        left = lb.px
        right = input_w - lb.nw - left
        canvas = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(LETTERBOX_GREY, LETTERBOX_GREY, LETTERBOX_GREY),
        )
    except Exception:
        resized = np.asarray(
            Image.fromarray(rgb, mode="RGB").resize((lb.nw, lb.nh), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        canvas = np.full((input_h, input_w, 3), LETTERBOX_GREY, dtype=np.uint8)
        canvas[lb.py : lb.py + lb.nh, lb.px : lb.px + lb.nw] = resized
    tensor = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32), lb


def decode_yolo_output(
    raw: np.ndarray,
    frame_w: int,
    frame_h: int,
    lb: _Letterbox,
    conf: float = 0.5,
    nms_iou: float = 0.5,
) -> list[Det]:
    """Decode single-class YOLOv8 ONNX output ([1, 5, N] or [1, N, 5]) to Det list."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected YOLO output shape: {raw.shape}")
    if arr.shape[0] == 5 and arr.shape[1] != 5:
        rows = arr.T
    elif arr.shape[1] == 5:
        rows = arr
    else:
        raise ValueError(f"Expected 5 columns/rows in YOLO output, got shape {raw.shape}")

    scores = rows[:, 4]
    valid = np.isfinite(scores) & (scores >= conf)
    if not np.any(valid):
        return []
    rows = rows[valid]

    dets: list[Det] = []
    fw = float(frame_w)
    fh = float(frame_h)
    for row in rows:
        cx, cy, bw, bh, score = (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(bw) and math.isfinite(bh)):
            continue
        x1 = max(0.0, min(fw, (cx - bw / 2.0 - lb.ox) / lb.scale))
        y1 = max(0.0, min(fh, (cy - bh / 2.0 - lb.oy) / lb.scale))
        x2 = max(0.0, min(fw, (cx + bw / 2.0 - lb.ox) / lb.scale))
        y2 = max(0.0, min(fh, (cy + bh / 2.0 - lb.oy) / lb.scale))
        if x2 > x1 and y2 > y1:
            dets.append(Det(bbox=(x1, y1, x2, y2), score=score))

    return nms(dets, iou_threshold=nms_iou)


class YoloDetector:
    """ONNX Runtime wrapper for deepghs single-class anime YOLOv8 models."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        session: Any = None,
        input_size: Optional[tuple[int, int]] = None,
        providers: Optional[list[str]] = None,
    ) -> None:
        if session is None:
            if not model_path:
                raise ValueError("Either model_path or session must be provided")
            import os
            import onnxruntime as ort

            eps = providers if providers is not None else select_providers()
            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3
            sess_opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = create_ort_session(model_path, eps, sess_opts)
        self.session = session
        inp = self.session.get_inputs()[0]
        self.input_name: str = inp.name
        shape = getattr(inp, "shape", None) or []
        batch_dim = shape[0] if len(shape) >= 1 else 1
        self.supports_dynamic_batch: bool = not (isinstance(batch_dim, int) and batch_dim == 1)
        if input_size is not None:
            self.input_w, self.input_h = input_size
        else:
            ih = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 640
            iw = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 640
            self.input_w, self.input_h = int(iw), int(ih)

    def detect(
        self,
        rgb: np.ndarray,
        conf: float = 0.5,
        nms_iou: float = 0.5,
    ) -> list[Det]:
        frame_h, frame_w = rgb.shape[:2]
        tensor, lb = letterbox_rgb(rgb, self.input_w, self.input_h)
        outputs = self.session.run(None, {self.input_name: tensor})
        return decode_yolo_output(outputs[0], frame_w, frame_h, lb, conf=conf, nms_iou=nms_iou)

    def detect_batch(
        self,
        rgbs: Sequence[np.ndarray],
        conf: float = 0.5,
        nms_iou: float = 0.5,
        batch_size: int = 8,
    ) -> list[list[Det]]:
        if not rgbs:
            return []
        if not self.supports_dynamic_batch or batch_size <= 1 or len(rgbs) == 1:
            return [self.detect(rgb, conf=conf, nms_iou=nms_iou) for rgb in rgbs]

        all_dets: list[list[Det]] = []
        step = max(1, int(batch_size))
        for start in range(0, len(rgbs), step):
            chunk = rgbs[start : start + step]
            tensors: list[np.ndarray] = []
            metas: list[tuple[int, int, _Letterbox]] = []
            for rgb in chunk:
                fh, fw = rgb.shape[:2]
                t, lb = letterbox_rgb(rgb, self.input_w, self.input_h)
                tensors.append(t[0])
                metas.append((fw, fh, lb))
            batch_tensor = np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)
            outputs = self.session.run(None, {self.input_name: batch_tensor})[0]
            out_arr = np.asarray(outputs)
            for idx, (fw, fh, lb) in enumerate(metas):
                all_dets.append(
                    decode_yolo_output(out_arr[idx], fw, fh, lb, conf=conf, nms_iou=nms_iou)
                )
        return all_dets


class AnimeDetector:
    """Combined anime head + person (+ optional frontal face) detector using `union_heads`."""

    def __init__(
        self,
        head_detector: YoloDetector,
        person_detector: Optional[YoloDetector] = None,
        params: DetectorParams = DetectorParams(),
        face_detector: Optional[YoloDetector] = None,
    ) -> None:
        self.head_detector = head_detector
        self.person_detector = person_detector
        self.face_detector = face_detector
        self.params = params

    @classmethod
    def from_paths(
        cls,
        head_model_path: str,
        person_model_path: Optional[str] = None,
        params: DetectorParams = DetectorParams(),
        providers: Optional[list[str]] = None,
        face_model_path: Optional[str] = None,
    ) -> "AnimeDetector":
        heads = YoloDetector(head_model_path, providers=providers)
        persons = YoloDetector(person_model_path, providers=providers) if person_model_path else None
        faces = YoloDetector(face_model_path, providers=providers) if face_model_path else None
        return cls(heads, persons, params=params, face_detector=faces)

    def detect_faces(self, rgb: np.ndarray) -> list[Det]:
        """Run optional frontal face detector on an RGB frame."""
        if self.face_detector is None:
            return []
        return self.face_detector.detect(
            rgb,
            conf=self.params.det_threshold,
            nms_iou=self.params.nms_iou,
        )

    def detect(self, rgb: np.ndarray) -> list[Det]:
        frame_h = int(rgb.shape[0])
        heads = self.head_detector.detect(
            rgb,
            conf=self.params.det_threshold,
            nms_iou=self.params.nms_iou,
        )
        persons: list[Det] = []
        if self.person_detector is not None:
            persons = self.person_detector.detect(
                rgb,
                conf=self.params.person_threshold,
                nms_iou=self.params.nms_iou,
            )
        return union_heads(heads, persons, frame_h, self.params)

    def detect_batch(self, rgbs: Sequence[np.ndarray], batch_size: int = 8) -> list[list[Det]]:
        if not rgbs:
            return []
        heads_list = self.head_detector.detect_batch(
            rgbs,
            conf=self.params.det_threshold,
            nms_iou=self.params.nms_iou,
            batch_size=batch_size,
        )
        if self.person_detector is not None:
            persons_list = self.person_detector.detect_batch(
                rgbs,
                conf=self.params.person_threshold,
                nms_iou=self.params.nms_iou,
                batch_size=batch_size,
            )
        else:
            persons_list = [[] for _ in rgbs]
        return [
            union_heads(heads, persons, int(rgb.shape[0]), self.params)
            for rgb, heads, persons in zip(rgbs, heads_list, persons_list)
        ]
