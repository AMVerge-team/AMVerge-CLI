from __future__ import annotations

import math
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..infra.binaries import get_ffmpeg
from .registry import (
    DEFAULT_VOCAL_MODEL,
    download_vocal_model,
    get_vocal_model,
    get_vocal_model_path,
    is_vocal_model_downloaded,
)

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

PREFERRED_PROVIDERS = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)

StageCallback = Callable[[str, str], None]
ProgressCallback = Callable[[int, str], None]


def select_execution_providers(
    available: Optional[list[str]] = None,
    preferred_device: Optional[str] = None,
) -> list[str]:
    """Select ONNX Runtime execution providers honoring AMVERGE_AI_DEVICE."""
    if available is None:
        import onnxruntime

        available = list(onnxruntime.get_available_providers())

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
        selected = [ep for ep in explicit_map[base] if ep in available]
        if "CPUExecutionProvider" not in selected:
            selected.append("CPUExecutionProvider")
        return selected

    selected = [ep for ep in PREFERRED_PROVIDERS if ep in available]
    if not selected:
        selected = ["CPUExecutionProvider"]
    return selected


def _hann_window(length: int) -> np.ndarray:
    """Periodic Hann window matching torch.hann_window(length, periodic=True)."""
    n = np.arange(length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)).astype(np.float32)


def mdx_stft(
    audio: np.ndarray,
    n_fft: int = 7680,
    hop_length: int = 1024,
    dim_f: int = 3072,
    dim_t: int = 256,
) -> np.ndarray:
    """Compute MDX-Net 4-channel real/imag spectrogram tensor from stereo audio.

    Args:
        audio: Stereo float32 array of shape ``(2, samples)``.
        n_fft: FFT size (7680 for UVR-MDX-NET-Voc_FT).
        hop_length: Hop length in samples (1024).
        dim_f: Number of frequency bins kept by the model (3072).
        dim_t: Number of time frames expected by the model (256).

    Returns:
        Float32 tensor of shape ``(1, 4, dim_f, dim_t)`` with channels
        ``[L_real, L_imag, R_real, R_imag]``.
    """
    if audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError(f"Expected stereo audio of shape (2, N), got {audio.shape}")

    window = _hann_window(n_fft)
    pad = n_fft // 2

    specs = []
    for ch in range(2):
        sig = np.pad(audio[ch].astype(np.float32), (pad, pad), mode="reflect" if audio.shape[1] > pad else "constant")
        n_frames = 1 + max(0, (len(sig) - n_fft) // hop_length)
        strides = (sig.strides[0] * hop_length, sig.strides[0])
        frames = np.lib.stride_tricks.as_strided(sig, shape=(n_frames, n_fft), strides=strides)
        zxx = np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=1).T
        zxx = zxx[:dim_f, :]
        t_frames = zxx.shape[1]
        if t_frames < dim_t:
            zxx = np.pad(zxx, ((0, 0), (0, dim_t - t_frames)), mode="constant")
        elif t_frames > dim_t:
            zxx = zxx[:, :dim_t]
        specs.append(zxx)

    tensor = np.stack(
        [specs[0].real, specs[0].imag, specs[1].real, specs[1].imag],
        axis=0,
    ).astype(np.float32)
    return tensor[np.newaxis, ...]


def mdx_istft(
    tensor: np.ndarray,
    n_fft: int = 7680,
    hop_length: int = 1024,
    target_samples: Optional[int] = None,
) -> np.ndarray:
    """Invert MDX-Net 4-channel spectrogram tensor back to stereo float32 audio.

    Args:
        tensor: Float32 tensor of shape ``(1, 4, dim_f, dim_t)`` or ``(4, dim_f, dim_t)``.
        n_fft: FFT size (7680).
        hop_length: Hop length in samples (1024).
        target_samples: Optional output sample length to trim or pad to.

    Returns:
        Stereo float32 array of shape ``(2, samples)``.
    """
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3 or tensor.shape[0] != 4:
        raise ValueError(f"Expected tensor of shape (4, dim_f, dim_t), got {tensor.shape}")

    n_bins = n_fft // 2 + 1
    dim_f, dim_t = tensor.shape[1], tensor.shape[2]
    window = _hann_window(n_fft)
    win_sq = window * window
    pad = n_fft // 2
    out_len = n_fft + hop_length * (dim_t - 1)

    channels = []
    for ch in range(2):
        real = tensor[ch * 2]
        imag = tensor[ch * 2 + 1]
        zxx = (real + 1j * imag).astype(np.complex64)
        if dim_f < n_bins:
            zxx = np.pad(zxx, ((0, n_bins - dim_f), (0, 0)), mode="constant")
        elif dim_f > n_bins:
            zxx = zxx[:n_bins, :]

        frames = np.fft.irfft(zxx, n=n_fft, axis=0).T.astype(np.float32) * window[np.newaxis, :]
        wave = np.zeros(out_len, dtype=np.float32)
        norm = np.zeros(out_len, dtype=np.float32)
        for i in range(dim_t):
            pos = i * hop_length
            wave[pos : pos + n_fft] += frames[i]
            norm[pos : pos + n_fft] += win_sq

        wave = wave / np.maximum(norm, 1e-8)
        wave = wave[pad : out_len - pad]
        if target_samples is not None:
            if len(wave) >= target_samples:
                wave = wave[:target_samples]
            else:
                wave = np.pad(wave, (0, target_samples - len(wave)), mode="constant")
        channels.append(wave)

    return np.stack(channels, axis=0)


def decode_audio_pcm(
    input_path: str | Path,
    sample_rate: int = 44100,
    start: Optional[float] = None,
    end: Optional[float] = None,
) -> np.ndarray:
    """Decode audio from a media file to stereo float32 PCM via ffmpeg."""
    if start is not None:
        if not math.isfinite(start) or start < 0.0:
            raise ValueError(f"Invalid start time: {start!r}")
    if end is not None:
        if not math.isfinite(end) or end <= 0.0:
            raise ValueError(f"Invalid end time: {end!r} (must be > 0)")
    eff_start = float(start) if start is not None else 0.0
    if end is not None and end <= eff_start:
        raise ValueError(f"Invalid audio range: end ({end}) must be greater than start ({eff_start})")

    ffmpeg = get_ffmpeg()
    cmd = [ffmpeg, "-v", "error"]
    if eff_start > 0.0:
        cmd.extend(["-ss", f"{eff_start:.6f}"])
    cmd.extend(["-i", str(input_path)])
    if end is not None:
        # pass -t after -i so duration is exact relative to the seek target without keyframe/pts drift
        cmd.extend(["-t", f"{end - eff_start:.6f}"])
    cmd.extend([
        "-vn",
        "-map", "0:a:0",
        "-ac", "2",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=600,
        creationflags=CREATE_NO_WINDOW,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed: {err or f'exit code {proc.returncode}'}")

    raw = proc.stdout
    if not raw:
        raise RuntimeError("No audio stream decoded from input")

    # ensure length is a multiple of 8 bytes (2 channels * 4 bytes float32)
    usable = (len(raw) // 8) * 8
    audio = np.frombuffer(raw[:usable], dtype=np.float32).reshape(-1, 2).T.copy()
    return audio


def encode_audio_pcm(
    audio: np.ndarray,
    output_path: str | Path,
    fmt: str = "mp3",
    sample_rate: int = 44100,
) -> None:
    """Encode stereo float32 PCM audio to 320k MP3 or 16-bit WAV atomically via ffmpeg."""
    fmt_norm = fmt.lower().lstrip(".")
    if fmt_norm not in ("mp3", "wav"):
        raise ValueError(f"Unsupported output format: {fmt} (expected 'mp3' or 'wav')")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_suffix = out_path.suffix or f".{fmt_norm}"
    tmp_path = out_path.parent / f".{out_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp{tmp_suffix}"

    ffmpeg = get_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "f32le",
        "-ac", "2",
        "-ar", str(sample_rate),
        "-i", "pipe:0",
    ]
    if fmt_norm == "mp3":
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "320k"])
    else:
        cmd.extend(["-c:a", "pcm_s16le"])
    cmd.append(str(tmp_path))

    pcm_bytes = np.clip(audio, -1.0, 1.0).T.astype(np.float32).tobytes()
    try:
        proc = subprocess.run(
            cmd,
            input=pcm_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=600,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg encode failed: {err or f'exit code {proc.returncode}'}")
        os.replace(str(tmp_path), str(out_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class VocalSeparator:
    """MDX-Net ONNX vocal separator using chunked 50% Hann overlap-add."""

    def __init__(
        self,
        model_key: str = DEFAULT_VOCAL_MODEL,
        session: Optional[Any] = None,
    ) -> None:
        entry = get_vocal_model(model_key)
        if entry is None:
            raise ValueError(f"Unknown vocal model: {model_key}")
        self.model_key = model_key
        self.entry = entry
        self.n_fft = int(entry.get("n_fft", 7680))
        self.hop_length = int(entry.get("hop_length", 1024))
        self.dim_f = int(entry.get("dim_f", 3072))
        self.dim_t = int(entry.get("dim_t", 256))
        self.compensate = float(entry.get("compensate", 1.021))
        self.sample_rate = int(entry.get("sample_rate", 44100))
        self.chunk_samples = self.hop_length * (self.dim_t - 1)
        self._session = session
        self._input_name: Optional[str] = None

    def _ensure_session(self, progress_cb: Optional[ProgressCallback] = None) -> Any:
        if self._session is None:
            import onnxruntime

            if not is_vocal_model_downloaded(self.model_key):
                download_vocal_model(self.model_key, progress_cb=progress_cb)
            providers = select_execution_providers()
            so = onnxruntime.SessionOptions()
            so.enable_cpu_mem_arena = False
            so.enable_mem_pattern = False
            if "DmlExecutionProvider" in providers:
                so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
            model_path = get_vocal_model_path(self.model_key)
            try:
                self._session = onnxruntime.InferenceSession(
                    model_path,
                    sess_options=so,
                    providers=providers,
                )
            except Exception:
                if providers == ["CPUExecutionProvider"]:
                    raise
                self._session = onnxruntime.InferenceSession(
                    model_path,
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )
        if self._input_name is None:
            self._input_name = self._session.get_inputs()[0].name
        return self._session

    def separate(
        self,
        audio: np.ndarray,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> np.ndarray:
        """Separate vocals from stereo float32 audio of shape ``(2, N)``."""
        if audio.ndim != 2 or audio.shape[0] != 2:
            raise ValueError(f"Expected stereo audio of shape (2, N), got {audio.shape}")

        total_samples = audio.shape[1]
        if total_samples == 0:
            return np.zeros((2, 0), dtype=np.float32)

        session = self._ensure_session(progress_cb=progress_cb)
        chunk_len = self.chunk_samples
        step = chunk_len // 2

        # pad start and end by `step` so 50% hann overlap-add has uniform weight = 1.0
        pad_left = step
        padded_len = pad_left + total_samples + step
        if padded_len < chunk_len:
            pad_right = chunk_len - pad_left - total_samples
        else:
            rem = (padded_len - chunk_len) % step
            pad_right = step + ((step - rem) % step)

        padded = np.pad(audio, ((0, 0), (pad_left, pad_right)), mode="constant")
        out_acc = np.zeros_like(padded, dtype=np.float32)
        weight_acc = np.zeros(padded.shape[1], dtype=np.float32)
        ola_win = _hann_window(chunk_len)

        starts = list(range(0, padded.shape[1] - chunk_len + 1, step))
        total_chunks = max(1, len(starts))

        for idx, start_idx in enumerate(starts):
            chunk = padded[:, start_idx : start_idx + chunk_len]
            spec_in = mdx_stft(
                chunk,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                dim_f=self.dim_f,
                dim_t=self.dim_t,
            )
            spec_out = session.run(None, {self._input_name: spec_in})[0]
            chunk_out = mdx_istft(
                spec_out,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                target_samples=chunk_len,
            )
            out_acc[:, start_idx : start_idx + chunk_len] += chunk_out * ola_win[np.newaxis, :]
            weight_acc[start_idx : start_idx + chunk_len] += ola_win

            if progress_cb is not None:
                pct = min(99, int(((idx + 1) / total_chunks) * 100))
                progress_cb(pct, f"Separating vocals... {idx + 1}/{total_chunks}")

        weight_acc = np.maximum(weight_acc, 1e-8)
        separated = (out_acc / weight_acc[np.newaxis, :])[:, pad_left : pad_left + total_samples]
        separated = (separated * self.compensate).astype(np.float32)
        return np.clip(separated, -1.0, 1.0)


def extract_vocals(
    input_path: str | Path,
    output_path: str | Path,
    *,
    start: Optional[float] = None,
    end: Optional[float] = None,
    fmt: str = "mp3",
    model_key: str = DEFAULT_VOCAL_MODEL,
    stage_cb: Optional[StageCallback] = None,
    progress_cb: Optional[ProgressCallback] = None,
    separator: Optional[VocalSeparator] = None,
) -> dict[str, Any]:
    """End-to-end vocal isolation from a media file to MP3 or WAV."""
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    sep = separator or VocalSeparator(model_key=model_key)

    if sep._session is None and not is_vocal_model_downloaded(model_key):
        if stage_cb:
            stage_cb("download", f"Downloading {sep.entry['name']}...")
        download_vocal_model(model_key, progress_cb=progress_cb)

    if stage_cb:
        stage_cb("decode", "Decoding audio stream...")
    audio = decode_audio_pcm(in_path, sample_rate=sep.sample_rate, start=start, end=end)
    duration_sec = round(audio.shape[1] / float(sep.sample_rate), 4)

    if stage_cb:
        stage_cb("separate", "Isolating vocals...")
    vocals = sep.separate(audio, progress_cb=progress_cb)

    if stage_cb:
        stage_cb("encode", f"Encoding {fmt.upper()} output...")
    if progress_cb:
        progress_cb(99, f"Encoding {fmt.upper()} output...")
    encode_audio_pcm(vocals, output_path, fmt=fmt, sample_rate=sep.sample_rate)

    if progress_cb:
        progress_cb(100, "Done")

    return {
        "outputPath": str(Path(output_path)),
        "durationSec": duration_sec,
    }
