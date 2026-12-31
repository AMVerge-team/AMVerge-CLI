"""SigLIP 2 model loading and embedding.

Two rules the rest of the package depends on:

* **Import torch and transformers lazily, inside functions.** Listing databases,
  reporting status and every ``--help`` must work with no AI extra installed.
  A module-level ``import torch`` makes the whole CLI unusable without it.
* **Embeddings are L2-normalised float32.** :func:`search` compares them with a
  plain dot product and treats the result as cosine similarity. An unnormalised
  vector silently produces nonsense rankings rather than an error.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import importlib.util
import os
from pathlib import Path
import threading
import time
from typing import Callable

import numpy as np

from .types import EMBEDDING_MODEL_VERSION

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"})
SUPPORTED_IMAGE_LABEL = "PNG, JPG, JPEG, WebP, BMP, GIF"
_QUERY_IMAGE_CACHE_MAX = 32
_QUERY_IMAGE_CACHE_LOCK = threading.Lock()
_QUERY_IMAGE_CACHE: OrderedDict[tuple[str, int, int, int, str], np.ndarray] = OrderedDict()

_MODEL = None
_PROCESSOR = None
_DEVICE: str | None = None
_LOAD_LOCK = threading.RLock()
# serialize model forward passes across threads while keeping lock order infer -> load
_INFER_LOCK = threading.RLock()
_RUNTIME_IMPORTS_LOCK = threading.Lock()
_RUNTIME_IMPORTS_READY = False
_PROGRESS_LOCK = threading.Lock()
_PROGRESS_LISTENERS: list[Callable[[str, int, int], None]] = []
_ACTIVE_LOAD = False
_LAST_PROGRESS: tuple[str, int, int] = ("loading_model", 0, 100)


def subscribe_load_progress(cb: Callable[[str, int, int], None]) -> Callable[[], None]:
    """Subscribe to ``(stage, done, total)`` updates while the SigLIP 2 model loads/downloads."""
    snapshot: tuple[str, int, int] | None = None
    with _PROGRESS_LOCK:
        _PROGRESS_LISTENERS.append(cb)
        if _ACTIVE_LOAD:
            snapshot = _LAST_PROGRESS
    if snapshot is not None:
        try:
            cb(*snapshot)
        except Exception:
            pass

    def _unsubscribe() -> None:
        with _PROGRESS_LOCK:
            try:
                _PROGRESS_LISTENERS.remove(cb)
            except ValueError:
                pass

    return _unsubscribe


def _emit_load_progress(pct: int, *, stage: str = "loading_model", force: bool = False) -> None:
    global _LAST_PROGRESS
    clamped = max(0, min(100, int(pct)))
    with _PROGRESS_LOCK:
        prev_stage, prev_pct, _ = _LAST_PROGRESS
        if not force and stage == prev_stage and clamped <= prev_pct:
            return
        _LAST_PROGRESS = (stage, clamped, 100)
        listeners = list(_PROGRESS_LISTENERS)
    for cb in listeners:
        try:
            cb(stage, clamped, 100)
        except Exception:
            pass


class SceneScoutModelUnavailable(RuntimeError):
    """The AI extra is not installed, or no usable device was found."""


def is_available() -> bool:
    """True when the model *could* be loaded. Does not load it.

    Called on the status path, so it must stay cheap and must not raise.
    """
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def resolve_device(preferred: str | None = None) -> str:
    """Pick a device, honouring an explicit choice when it is actually usable."""
    try:
        from ..infra.hardware import detect_hardware_profile

        return detect_hardware_profile(preferred).torch_device
    except ImportError as exc:
        raise SceneScoutModelUnavailable(
            "Scene Scout needs the AI extra. Install it with: pip install amverge[scout]"
        ) from exc


def _tune_cpu_threads() -> int:
    from ..infra.hardware import tune_cpu_threads

    return tune_cpu_threads(reserve_for_io=1)


def is_model_loaded() -> bool:
    global _MODEL
    return _MODEL is not None


def standby_model() -> bool:
    global _MODEL, _DEVICE
    from ..infra.hardware import empty_device_cache, supports_discrete_standby
    from .cache import clear_embedding_cache

    clear_embedding_cache()
    with _QUERY_IMAGE_CACHE_LOCK:
        _QUERY_IMAGE_CACHE.clear()
    with _INFER_LOCK, _LOAD_LOCK:
        if _MODEL is None:
            return False
        from ..infra.ipc import log

        if supports_discrete_standby(_DEVICE):
            _MODEL = _MODEL.to("cpu")
            empty_device_cache(_DEVICE)
            log(f"[diag] scene scout model moved from {_DEVICE} to CPU standby")
            return True
        if _DEVICE == "mps":
            empty_device_cache("mps")
            log("[diag] scene scout cleared MPS cache for standby")
            return True
        return False


def activate_model() -> bool:
    global _MODEL, _DEVICE
    from ..infra.hardware import detect_hardware_profile, supports_discrete_standby

    with _INFER_LOCK, _LOAD_LOCK:
        if _MODEL is None or not supports_discrete_standby(_DEVICE):
            return False
        from ..infra.ipc import log

        prof = detect_hardware_profile(_DEVICE)
        if prof.torch_device == _DEVICE and _DEVICE != "cpu":
            _MODEL = _MODEL.to(_DEVICE)
            log(f"[diag] scene scout model resumed on {prof.backend} ({_DEVICE})")
            return True
        return False


def unload_model() -> bool:
    global _MODEL, _PROCESSOR, _DEVICE
    from ..infra.hardware import empty_device_cache
    from .cache import clear_embedding_cache

    clear_embedding_cache()
    with _QUERY_IMAGE_CACHE_LOCK:
        _QUERY_IMAGE_CACHE.clear()
    with _INFER_LOCK, _LOAD_LOCK:
        if _MODEL is None and _PROCESSOR is None:
            return False
        import gc
        from ..infra.ipc import log

        prev_device = _DEVICE
        _MODEL = None
        _PROCESSOR = None
        _DEVICE = None
        empty_device_cache(prev_device)
        gc.collect()
        log("[diag] scene scout model unloaded")
        return True


def ensure_runtime_imports() -> None:
    """resolve lazy ml/scipy c-extension imports before pyav decoding runs concurrently

    on windows, ``transformers`` lazily pulls in ``scipy.linalg.blas`` (loading
    ``_fblas.pyd`` / openblas under the dll loader + python import locks). if a
    background ``_prewarm`` or embedder thread triggers that import while pyav is
    inside ``frame.reformat(...).to_ndarray()``, the gil, import lock, and loader
    lock can deadlock. resolving these imports ahead of video decode (and inside
    ``_load``) keeps ``torch``/``transformers`` lazy for non-ai cli commands while
    preventing concurrent import/decode overlap.
    """
    global _RUNTIME_IMPORTS_READY
    if _RUNTIME_IMPORTS_READY:
        return
    with _RUNTIME_IMPORTS_LOCK:
        if _RUNTIME_IMPORTS_READY:
            return
        import warnings

        warnings.filterwarnings("ignore")

        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        os.environ["TRANSFORMERS_VERBOSITY"] = "error"

        import torch  # noqa: F401
        try:
            import scipy.linalg.blas  # noqa: F401
        except ImportError:
            pass
        from transformers import AutoModel, AutoProcessor  # noqa: F401
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        _RUNTIME_IMPORTS_READY = True


def ensure_loaded(device: str | None = None, *, standby: bool = False):
    return _load(device, standby=standby)


def _make_snapshot_tqdm_class(on_bytes: Callable[[float, float | None], None]):
    from tqdm.std import tqdm as base_tqdm

    state_lock = threading.Lock()
    active_bar: list[object | None] = [None]

    class _SnapshotProgressTqdm(base_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            desc = str(kwargs.get("desc") or "")
            unit = kwargs.get("unit")
            super().__init__(*args, **kwargs)
            self._is_byte_bar = unit == "B" and "Downloading bytes" not in desc
            self._tracked_n = float(kwargs.get("initial") or 0)
            if self._is_byte_bar:
                with state_lock:
                    active_bar[0] = self

        def update(self, n=1):
            if n:
                with state_lock:
                    self._tracked_n += float(n)
                    tracked = self._tracked_n
                    total = self.total
                    is_byte = self._is_byte_bar and active_bar[0] is self
                if is_byte:
                    on_bytes(tracked, total)
            return None

        def refresh(self, *args, **kwargs):
            with state_lock:
                tracked = self._tracked_n
                total = self.total
                is_byte = self._is_byte_bar and active_bar[0] is self
            if is_byte:
                on_bytes(tracked, total)
            return None

    return _SnapshotProgressTqdm


def _model_snapshot(
    token: str | None,
    on_download_progress: Callable[[int], None] | None = None,
    on_download_start: Callable[[], None] | None = None,
) -> tuple[str, bool] | str:
    """Return ``(snapshot_path, downloaded_online)``; two-arg helper when progress callbacks are passed."""
    from huggingface_hub import snapshot_download

    has_callbacks = on_download_progress is not None or on_download_start is not None
    kwargs = {
        "repo_id": EMBEDDING_MODEL_VERSION,
        "token": token,
        "allow_patterns": ["*.json", "*.safetensors", "*.model", "*.jinja"],
    }
    try:
        path = snapshot_download(**kwargs, local_files_only=True)
        return (path, False) if has_callbacks else path
    except Exception:
        try:
            online_kwargs = dict(kwargs)
            if on_download_start is not None:
                on_download_start()
            if on_download_progress is not None:
                def _on_bytes(done_bytes: float, total_bytes: float | None) -> None:
                    if not total_bytes or total_bytes <= 0:
                        return
                    frac = max(0.0, min(1.0, done_bytes / float(total_bytes)))
                    on_download_progress(int(frac * 100))

                online_kwargs["tqdm_class"] = _make_snapshot_tqdm_class(_on_bytes)
            path = snapshot_download(**online_kwargs, local_files_only=False)
            return (path, True) if has_callbacks else path
        except Exception as exc:
            from ..infra.ipc import log
            detail = f"{type(exc).__name__}: {exc}"
            log(f"[error] SigLIP 2 snapshot_download failed: {detail}")
            raise SceneScoutModelUnavailable(
                f"Failed to download Scene Scout's SigLIP 2 model ({detail}). "
                "Check your internet connection and folder permissions, then retry. "
                "If it keeps failing, delete the models--google--siglip2-so400m-patch16-naflex "
                "folder inside your Hugging Face cache and retry."
            ) from exc


@contextlib.contextmanager
def _load_heartbeat(
    start_pct: int,
    ceiling_pct: int,
    interval_s: float = 0.25,
    *,
    stage: str = "loading_model",
):
    """Gently advance progress up to ``ceiling_pct`` while blocking native C++/PyTorch loads run."""
    stop = threading.Event()

    def _tick() -> None:
        pct = start_pct
        while not stop.wait(interval_s) and pct < ceiling_pct:
            pct += 1
            _emit_load_progress(pct, stage=stage)

    t = threading.Thread(target=_tick, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=0.5)


def _is_model_on_cpu(model) -> bool:
    param = next(model.parameters(), None)
    return param is not None and param.device.type == "cpu"


def _load(device: str | None = None, *, standby: bool = False):
    """Load and cache the model, processor and resolved device.

    The first call downloads the SigLIP 2 checkpoint through the Hugging Face
    hub if it is not already cached. A token from ``HF_TOKEN`` is forwarded so
    gated checkpoints load.
    """
    from ..infra.ipc import log
    from ..infra.config import configure_app_storage

    configure_app_storage()

    global _MODEL, _PROCESSOR, _DEVICE, _ACTIVE_LOAD, _LAST_PROGRESS

    # always acquire infer before load to match standby/activate/unload and avoid ab-ba deadlocks
    with _INFER_LOCK, _LOAD_LOCK:
        if _MODEL is not None and (device is None or device == _DEVICE or resolve_device(device) == _DEVICE):
            from ..infra.hardware import supports_discrete_standby

            if not standby and supports_discrete_standby(_DEVICE) and _is_model_on_cpu(_MODEL):
                activate_model()
            return _MODEL, _PROCESSOR, _DEVICE

        with _PROGRESS_LOCK:
            _ACTIVE_LOAD = True
            _LAST_PROGRESS = ("loading_model", 0, 100)

        try:
            _emit_load_progress(2, force=True)

            # transformers' lazy __getattr__ is not thread-safe on first import; keep it inside _LOAD_LOCK
            # and resolve c-extension imports before any concurrent pyav decode runs
            with _load_heartbeat(2, 27, interval_s=0.35):
                ensure_runtime_imports()
                import torch
                from transformers import AutoModel, AutoProcessor
            _emit_load_progress(28)

            from ..infra.hardware import (
                detect_hardware_profile,
                resolve_torch_dtype,
                set_active_torch_device,
                supports_discrete_standby,
            )

            profile = detect_hardware_profile(device)
            device_str = profile.torch_device
            set_active_torch_device(device_str)

            if _MODEL is not None and device_str == _DEVICE:
                if not standby and supports_discrete_standby(_DEVICE) and _is_model_on_cpu(_MODEL):
                    activate_model()
                _emit_load_progress(100)
                return _MODEL, _PROCESSOR, _DEVICE

            dtype = resolve_torch_dtype(profile.embed_dtype_name) or torch.float32
            if profile.is_nvidia and profile.compute_capability and profile.compute_capability[0] >= 7:
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.benchmark = True
                except Exception:
                    pass

            if profile.backend == "cpu":
                _tune_cpu_threads()

            log(
                f"[diag] loading scene scout model on {profile.backend} "
                f"({profile.device_name}, device={device_str}, dtype={dtype})..."
            )

            token = os.environ.get("HF_TOKEN") or None
            attn_impl = (
                "sdpa"
                if hasattr(torch.nn.functional, "scaled_dot_product_attention")
                else "eager"
            )

            snapshot_path, downloaded_online = _model_snapshot(
                token,
                on_download_start=lambda: _emit_load_progress(0, stage="downloading_model", force=True),
                on_download_progress=lambda p: _emit_load_progress(p, stage="downloading_model"),
            )
            if downloaded_online:
                _emit_load_progress(100, stage="downloading_model")
            _emit_load_progress(32, stage="loading_model", force=downloaded_online)
            processor = AutoProcessor.from_pretrained(snapshot_path, local_files_only=True)
            _emit_load_progress(38)

            base_kwargs: dict = {
                "pretrained_model_name_or_path": snapshot_path,
                "token": token,
                "dtype": dtype,
                "attn_implementation": attn_impl,
                "low_cpu_mem_usage": True,
            }
            with _load_heartbeat(38, 88, interval_s=0.2):
                model = AutoModel.from_pretrained(**base_kwargs, local_files_only=True)
            _emit_load_progress(90)

            stay_standby = standby and supports_discrete_standby(device_str)
            if device_str != "cpu" and not stay_standby:
                with _load_heartbeat(90, 96, interval_s=0.2):
                    model = model.to(device_str)
            _emit_load_progress(99)

            model.requires_grad_(False)
            model.eval()

            _MODEL, _PROCESSOR, _DEVICE = model, processor, device_str
            _emit_load_progress(100)
            log(f"[diag] scene scout model ready on {device_str} ({dtype})")
            return model, processor, device_str
        finally:
            with _PROGRESS_LOCK:
                _ACTIVE_LOAD = False
                _LAST_PROGRESS = ("loading_model", 0, 100)


def _normalize(features):
    import torch.nn.functional as F

    return F.normalize(features.float(), p=2, dim=1)


def _extract_features(output):
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[0]


def _batch_preprocess_fast(
    frames: list[np.ndarray],
    processor,
    max_num_patches: int | None,
    device: str,
    model_dtype,
) -> dict | None:
    """Vectorized batched preprocessing bypassing per-image PIL + CPU resize loops.

    Returns ``None`` when inputs have mixed resolutions or a mocked/custom
    processor does not expose SigLIP2 image-processor metadata.
    """
    if not frames:
        return None
    first = frames[0]
    if not isinstance(first, np.ndarray) or first.ndim != 3 or first.shape[2] != 3:
        return None
    h, w, _c = first.shape
    if any(not isinstance(f, np.ndarray) or f.shape != (h, w, 3) for f in frames[1:]):
        return None

    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return None
    patch_size = getattr(ip, "patch_size", None)
    if not isinstance(patch_size, int) or patch_size <= 0:
        return None
    rescale_factor = float(getattr(ip, "rescale_factor", 1.0 / 255.0))
    mean = getattr(ip, "image_mean", (0.5, 0.5, 0.5))
    std = getattr(ip, "image_std", (0.5, 0.5, 0.5))
    do_rescale = bool(getattr(ip, "do_rescale", True))
    do_normalize = bool(getattr(ip, "do_normalize", True))
    do_resize = bool(getattr(ip, "do_resize", True))
    mp = int(max_num_patches) if max_num_patches is not None else int(getattr(ip, "max_num_patches", 256))

    import torch
    import torch.nn.functional as F

    from .pooling import compute_naflex_target_size

    arr = np.stack(frames, axis=0)
    t = torch.from_numpy(arr).to(device)

    # (B, H, W, 3) uint8 -> (B, 3, H, W) float32
    x = t.permute(0, 3, 1, 2).contiguous().to(torch.float32)

    if do_resize:
        tw, th = compute_naflex_target_size(w, h, max_patches=mp, patch_size=patch_size)
        if (h, w) != (th, tw):
            x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False, antialias=True)
    else:
        tw, th = w, h

    if th % patch_size != 0 or tw % patch_size != 0:
        return None

    if do_rescale:
        x = x * rescale_factor
    if do_normalize:
        mean_t = torch.tensor(mean, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
        x = (x - mean_t) / std_t

    ph = th // patch_size
    pw = tw // patch_size
    n_patches = ph * pw
    if n_patches > mp:
        return None

    b = x.shape[0]
    patches = (
        x.reshape(b, 3, ph, patch_size, pw, patch_size)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(b, n_patches, patch_size * patch_size * 3)
    ).to(model_dtype)

    mask = torch.ones((b, mp), dtype=torch.long, device=x.device)
    if n_patches < mp:
        patches = F.pad(patches, (0, 0, 0, mp - n_patches))
        mask[:, n_patches:] = 0

    spatial = torch.tensor([[ph, pw]] * b, dtype=torch.long, device=x.device)
    return {
        "pixel_values": patches,
        "pixel_attention_mask": mask,
        "spatial_shapes": spatial,
    }


def _encode_images(images, model, processor, device, max_num_patches=None):
    """Preprocess and encode one batch of images. Rows are NOT normalised yet."""
    import torch

    kwargs = {"images": images, "return_tensors": "pt"}
    if max_num_patches is not None:
        kwargs["max_num_patches"] = max_num_patches

    inputs = processor(**kwargs).to(device)

    if "pixel_values" in inputs and inputs["pixel_values"].is_floating_point():
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)

    with torch.inference_mode():
        return _extract_features(model.get_image_features(**inputs))


def embed_text(query: str, *, device: str | None = None, max_patches: int = 256) -> np.ndarray:
    """Embed a search query into the shared image/text space.

    In:  the raw string the user typed, e.g. "a girl standing in the rain".
    Out: ``np.ndarray``, shape ``(D,)``, dtype ``float32``, L2-normalised.

    ``D`` must be the same value :func:`embed_frames` produces. If the two
    disagree, `search.py` skips every row as a version mismatch and searches
    silently return nothing at all, with no error anywhere.
    """
    import torch

    from ..infra.cuda_lock import cuda_forward_guard

    with _INFER_LOCK:
        model, processor, device_str = _load(device)
        with cuda_forward_guard(device_str):
            inputs = processor(
                text=[query.lower()],
                return_tensors="pt",
                padding="max_length",
                max_length=64,
                truncation=True,
            ).to(device_str)

            with torch.inference_mode():
                features = _extract_features(model.get_text_features(**inputs))

            return (
                _normalize(features)
                .float()
                .cpu()
                .numpy()
                .astype(np.float32)[0]
            )


def _validate_image_path(image_path: str | Path) -> Path:
    p = Path(image_path)
    if not p.is_file():
        raise ValueError(f"Reference image not found: {image_path}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        shown = ext or "(no extension)"
        raise ValueError(f"Unsupported image format '{shown}'. Supported formats: {SUPPORTED_IMAGE_LABEL}.")
    return p


def _load_rgb_image(image_path: str | Path):
    """Validate, EXIF-orient, alpha-composite, and convert a reference image to RGB."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    p = _validate_image_path(image_path)
    try:
        with Image.open(p) as raw:
            img = ImageOps.exif_transpose(raw)
            has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
            if has_alpha:
                rgba = img.convert("RGBA")
                # Composite transparent cutouts onto a dark neutral canvas instead of exposing unpremultiplied RGB garbage
                bg = Image.new("RGBA", rgba.size, (18, 18, 20, 255))
                return Image.alpha_composite(bg, rgba).convert("RGB")
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Could not read reference image '{p.name}': {exc}") from exc


def _image_cache_key(image_path: str | Path, max_patches: int, device_str: str) -> tuple[str, int, int, int, str]:
    p = Path(image_path)
    try:
        resolved = str(p.resolve()).replace("\\", "/").lower()
    except OSError:
        resolved = str(p).replace("\\", "/").lower()
    try:
        st = p.stat()
        mtime_ns, size = int(st.st_mtime_ns), int(st.st_size)
    except OSError:
        mtime_ns, size = 0, 0
    return (resolved, mtime_ns, size, int(max_patches), device_str)


def embed_image(image_path: str, *, device: str | None = None, max_patches: int = 256) -> np.ndarray:
    """Embed a reference image, for image-to-scene search.

    In:  a path to an image file on disk.
    Out: identical to :func:`embed_text`, shape ``(D,)`` float32 L2-normalised,
         because `search.search()` takes either one without caring which.
    """
    from ..infra.cuda_lock import cuda_forward_guard

    p = _validate_image_path(image_path)
    model, processor, device_str = _load(device)

    key = _image_cache_key(p, max_patches, device_str)
    with _QUERY_IMAGE_CACHE_LOCK:
        cached = _QUERY_IMAGE_CACHE.get(key)
        if cached is not None:
            _QUERY_IMAGE_CACHE.move_to_end(key)
            return cached.copy()

    pil_image = _load_rgb_image(p)
    with _INFER_LOCK:
        model, processor, device_str = _load(device)
        with cuda_forward_guard(device_str):
            features = _encode_images(
                [pil_image], model, processor, device_str, max_num_patches=max_patches
            )

            vec = (
                _normalize(features)
                .float()
                .cpu()
                .numpy()
                .astype(np.float32)[0]
            )

    with _QUERY_IMAGE_CACHE_LOCK:
        _QUERY_IMAGE_CACHE[key] = vec.copy()
        _QUERY_IMAGE_CACHE.move_to_end(key)
        while len(_QUERY_IMAGE_CACHE) > _QUERY_IMAGE_CACHE_MAX:
            _QUERY_IMAGE_CACHE.popitem(last=False)

    return vec


def _encode_frame_chunk(batch: list[np.ndarray], model, processor, device_str: str, max_patches: int) -> np.ndarray:
    """Encode one chunk of RGB ndarrays using GPU preprocessing when uniform, else PIL fallback."""
    import torch

    from ..infra.cuda_lock import cuda_forward_guard

    with _INFER_LOCK:
        model, processor, device_str = _load(device_str)
        with cuda_forward_guard(device_str):
            fast_inputs = _batch_preprocess_fast(batch, processor, max_patches, device_str, model.dtype)
            if fast_inputs is not None:
                with torch.inference_mode():
                    features = _extract_features(model.get_image_features(**fast_inputs))
                return _normalize(features).float().cpu().numpy().astype(np.float32)

        from PIL import Image

        images = [Image.fromarray(f) for f in batch]
        with cuda_forward_guard(device_str):
            features = _encode_images(images, model, processor, device_str, max_num_patches=max_patches)
            return _normalize(features).float().cpu().numpy().astype(np.float32)


def _encode_with_oom_retry(batch: list[np.ndarray], model, processor, device_str: str, max_patches: int) -> np.ndarray:
    import torch

    from ..infra.hardware import empty_device_cache

    try:
        return _encode_frame_chunk(batch, model, processor, device_str, max_patches)
    except RuntimeError as exc:
        is_oom = "out of memory" in str(exc).lower() or isinstance(exc, getattr(torch, "OutOfMemoryError", ()))
        if not is_oom or len(batch) <= 1:
            raise
        empty_device_cache(device_str)
        mid = len(batch) // 2
        return np.vstack([
            _encode_with_oom_retry(batch[:mid], model, processor, device_str, max_patches),
            _encode_with_oom_retry(batch[mid:], model, processor, device_str, max_patches),
        ])


def embed_frames(frames: list[np.ndarray], *, device: str | None = None,
                 max_patches: int = 256, batch_size: int = 16,
                 on_progress=None) -> np.ndarray:
    """Embed sampled video frames, one row per frame.

    In:  a list of ``N`` frames, each ``np.uint8`` of shape ``(H, W, 3)`` in
         **RGB** order. Frames come from :func:`indexing.sample_frames` and are
         not resized first; whatever the processor wants is up to this function.
    Out: ``np.ndarray``, shape ``(N, D)``, dtype ``float32``, every row
         L2-normalised, in the same order as the input.

    Two easy mistakes here, both of which produce a working-looking system that
    returns nonsense rather than an error:

    * **BGR instead of RGB.** OpenCV hands back BGR, PyAV and PIL hand back RGB.
      Embedding BGR frames still yields vectors and still ranks them, just
      against the wrong colours.
    * **Skipping normalisation.** `search.py` scores with a plain dot product and
      treats the result as cosine similarity, which is only true for unit
      vectors.

    ``batch_size`` is what to tune first if VRAM runs out: this runs over every
    scene in the video and is where indexing spends its time.
    """
    import gc

    model, processor, device_str = _load(device)

    if not frames:
        return np.empty((0, 0), dtype=np.float32)

    rows = []
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        batch_vecs = _encode_with_oom_retry(batch, model, processor, device_str, max_patches)
        rows.append(batch_vecs)

        done = min(start + len(batch), len(frames))
        if on_progress:
            on_progress(done, len(frames))

        if device_str == "cpu":
            del batch_vecs
            gc.collect()

    return np.vstack(rows)


def pack_embedding(vector: np.ndarray) -> bytes:
    """Serialise for the ``embedding`` BLOB column.

    Raw float32 bytes, matching upstream: a database has to stay readable by the
    standalone tool.
    """
    return np.asarray(vector, dtype=np.float32).tobytes()


def unpack_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def model_version() -> str:
    return EMBEDDING_MODEL_VERSION