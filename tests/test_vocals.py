from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from amverge.cli import app
from amverge.core.vocals.registry import (
    DEFAULT_VOCAL_MODEL,
    VOCALS_REGISTRY,
    get_vocal_model,
    get_vocal_model_path,
)
from amverge.core.vocals.separator import (
    VocalSeparator,
    mdx_istft,
    mdx_stft,
    select_execution_providers,
)


class _IdentityOnnxSession:
    """Mock ONNX Runtime session that returns the input spectrogram unchanged."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _output_names, feed_dict):
        tensor = feed_dict["input"]
        self.calls.append(tuple(tensor.shape))
        return [tensor.copy()]


def test_registry_contains_uvr_mdx_voc_ft():
    assert DEFAULT_VOCAL_MODEL in VOCALS_REGISTRY
    entry = get_vocal_model(DEFAULT_VOCAL_MODEL)
    assert entry is not None
    assert entry["file"] == "UVR-MDX-NET-Voc_FT.onnx"
    assert entry["size_bytes"] == 66762490
    assert entry["url"] == (
        "https://github.com/TRvlvr/model_repo/releases/download/"
        "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"
    )
    assert entry["n_fft"] == 7680
    assert entry["dim_f"] == 3072
    assert entry["dim_t"] == 256
    assert entry["hop_length"] == 1024
    assert entry["compensate"] == pytest.approx(1.021)
    assert get_vocal_model_path().endswith("UVR-MDX-NET-Voc_FT.onnx")


def test_models_json_includes_vocals():
    runner = CliRunner()
    result = runner.invoke(app, ["models", "--vocals", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert "vocals" in payload
    keys = [item["key"] for item in payload["vocals"]]
    assert DEFAULT_VOCAL_MODEL in keys
    entry = next(item for item in payload["vocals"] if item["key"] == DEFAULT_VOCAL_MODEL)
    assert entry["file"] == "UVR-MDX-NET-Voc_FT.onnx"
    assert entry["sizeBytes"] >= 66762490


def test_select_execution_providers_priority():
    assert select_execution_providers(
        ["CPUExecutionProvider", "CoreMLExecutionProvider"]
    ) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    assert select_execution_providers(
        ["CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"]
    ) == ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]

    assert select_execution_providers([]) == ["CPUExecutionProvider"]


def test_mdx_stft_istft_roundtrip_shape_and_math():
    sr = 44100
    n_fft = 7680
    hop_length = 1024
    dim_f = 3072
    dim_t = 256
    n_samples = hop_length * (dim_t - 1)

    t = np.arange(n_samples, dtype=np.float32) / sr
    # Band-limited stereo sine waves well below dim_f cutoff (~17.6 kHz)
    left = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.3 * np.sin(2.0 * np.pi * 880.0 * t + 0.5)
    audio = np.stack([left, right], axis=0).astype(np.float32)

    spec = mdx_stft(audio, n_fft=n_fft, hop_length=hop_length, dim_f=dim_f, dim_t=dim_t)
    assert spec.shape == (1, 4, dim_f, dim_t)
    assert spec.dtype == np.float32

    reconstructed = mdx_istft(
        spec, n_fft=n_fft, hop_length=hop_length, target_samples=n_samples
    )
    assert reconstructed.shape == audio.shape
    assert reconstructed.dtype == np.float32

    # Check interior reconstruction accuracy (excluding boundary edge; dim_f truncates >17.6 kHz sidelobes)
    margin = n_fft
    max_err = np.max(np.abs(reconstructed[:, margin:-margin] - audio[:, margin:-margin]))
    assert max_err < 1e-3


def test_chunked_overlap_add_with_mocked_session():
    session = _IdentityOnnxSession()
    sep = VocalSeparator(model_key=DEFAULT_VOCAL_MODEL, session=session)

    # Create ~1.5x chunk_samples of stereo audio so multiple overlapping chunks run
    sr = sep.sample_rate
    n_samples = int(sep.chunk_samples * 1.5)
    t = np.arange(n_samples, dtype=np.float32) / sr
    audio = np.stack(
        [
            0.3 * np.sin(2.0 * np.pi * 330.0 * t),
            0.25 * np.cos(2.0 * np.pi * 660.0 * t),
        ],
        axis=0,
    ).astype(np.float32)

    progress_events: list[tuple[int, str]] = []
    out = sep.separate(audio, progress_cb=lambda pct, msg: progress_events.append((pct, msg)))

    assert out.shape == audio.shape
    assert out.dtype == np.float32
    assert len(session.calls) >= 3
    for shape in session.calls:
        assert shape == (1, 4, sep.dim_f, sep.dim_t)
    assert len(progress_events) == len(session.calls)

    # Identity session should reproduce audio * compensate accurately in the interior
    expected = audio * sep.compensate
    margin = sep.n_fft
    max_err = np.max(np.abs(out[:, margin:-margin] - expected[:, margin:-margin]))
    assert max_err < 1e-3


def test_separate_empty_audio():
    sep = VocalSeparator(model_key=DEFAULT_VOCAL_MODEL, session=_IdentityOnnxSession())
    empty = np.zeros((2, 0), dtype=np.float32)
    out = sep.separate(empty)
    assert out.shape == (2, 0)


def test_cli_vocals_extract_ipc(tmp_path: Path):
    in_file = tmp_path / "clip.mp4"
    in_file.write_bytes(b"fake")
    out_file = tmp_path / "vocals.mp3"

    def _fake_extract(**kwargs):
        kwargs["stage_cb"]("decode", "Decoding audio stream...")
        kwargs["stage_cb"]("separate", "Isolating vocals...")
        kwargs["progress_cb"](50, "Separating vocals... 1/2")
        kwargs["stage_cb"]("encode", "Encoding MP3 output...")
        kwargs["progress_cb"](100, "Done")
        return {"outputPath": str(kwargs["output_path"]), "durationSec": 4.25}

    runner = CliRunner()
    with patch("amverge.commands.vocals.vocals.extract_vocals", side_effect=_fake_extract):
        res = runner.invoke(
            app,
            [
                "vocals",
                "extract",
                "--input",
                str(in_file),
                "--output",
                str(out_file),
                "--start",
                "1.5",
                "--end",
                "5.75",
                "--format",
                "mp3",
                "--ipc",
            ],
        )

    assert res.exit_code == 0, res.output
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    assert "STAGE|decode|Decoding audio stream..." in lines
    assert "STAGE|separate|Isolating vocals..." in lines
    assert "PROGRESS|50|Separating vocals... 1/2" in lines
    assert "STAGE|encode|Encoding MP3 output..." in lines
    assert "PROGRESS|100|Done" in lines

    result_lines = [line for line in lines if line.startswith("RESULT|")]
    assert len(result_lines) == 1
    payload = json.loads(result_lines[0].split("|", 1)[1])
    assert payload == {"outputPath": str(out_file), "durationSec": 4.25}


def test_cli_vocals_extract_invalid_format_ipc(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "vocals",
            "extract",
            "--input",
            str(tmp_path / "in.mp4"),
            "--output",
            str(tmp_path / "out.ogg"),
            "--format",
            "ogg",
            "--ipc",
        ],
    )
    assert res.exit_code == 1
    assert any(line.startswith("ERROR|") for line in res.stdout.splitlines())
