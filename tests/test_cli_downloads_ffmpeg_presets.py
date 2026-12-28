from __future__ import annotations

import hashlib
import io
import json
import os
import ssl
import sys
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from amverge.cli import app
from amverge.core.infra import ffmpeg_bootstrap, model_store
from amverge.core.pipeline import presets

runner = CliRunner()


class _FakeResponse:
    def __init__(self, data: bytes, code: int = 200, headers: dict[str, str] | None = None):
        self._buf = io.BytesIO(data)
        self._code = code
        self.headers = headers if headers is not None else {"Content-Length": str(len(data))}
        self.closed = False

    def getcode(self) -> int:
        return self._code

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 1. TLS verification & download_with_resume hardening (VC-P0-15)
# ---------------------------------------------------------------------------


def test_no_unverified_ssl_context_in_cli_codebase():
    root = Path(__file__).resolve().parent.parent / "amverge"
    offenders = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if "_create_unverified_context" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert offenders == []


def test_create_ssl_context_enforces_certificate_verification():
    ctx = model_store.create_ssl_context()
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def test_download_with_resume_rejects_non_http_schemes(tmp_path: Path):
    dest = tmp_path / "weights.bin"
    with pytest.raises(ValueError, match="Unsupported download URL"):
        model_store.download_with_resume("file:///etc/passwd", str(dest))
    assert not dest.exists()


def test_download_with_resume_verifies_sha256_before_replace(tmp_path: Path):
    dest = tmp_path / "model.pth"
    part = tmp_path / "model.pth.part"
    dest.write_bytes(b"original-good-content")

    bad_payload = b"corrupted-or-tampered-bytes"
    expected_hash = hashlib.sha256(b"expected-good-bytes").hexdigest()
    seen_contexts: list[ssl.SSLContext] = []

    def _fake_urlopen(req, timeout=0, context=None):
        seen_contexts.append(context)
        return _FakeResponse(bad_payload)

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        with pytest.raises(RuntimeError, match="Hash mismatch"):
            model_store.download_with_resume(
                "https://example.com/model.pth",
                str(dest),
                expected_hash=expected_hash,
                retries=2,
                remove_dest_on_hash_mismatch=False,
            )

    assert len(seen_contexts) == 2
    assert all(ctx.verify_mode == ssl.CERT_REQUIRED for ctx in seen_contexts)
    # destination was never overwritten by the unverified payload and .part was cleaned up
    assert dest.read_bytes() == b"original-good-content"
    assert not part.exists()


def test_download_with_resume_recovers_from_http_416_range_error(tmp_path: Path):
    dest = tmp_path / "resume.bin"
    payload = b"hello-world-full-payload"
    expected_hash = hashlib.sha256(payload).hexdigest()
    requests_seen: list[dict[str, str]] = []
    call_count = 0

    def _fake_urlopen(req, timeout=0, context=None):
        nonlocal call_count
        call_count += 1
        requests_seen.append(dict(req.header_items()))
        if call_count == 1:
            # simulate truncated first attempt leaving a stale .part file
            return _FakeResponse(payload[:10], code=200, headers={"Content-Length": str(len(payload))})
        if call_count == 2:
            assert "Range" in dict(req.header_items())
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)
        assert "Range" not in dict(req.header_items())
        return _FakeResponse(payload, code=200)

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        ok = model_store.download_with_resume(
            "https://example.com/resume.bin",
            str(dest),
            expected_hash=expected_hash,
            retries=2,
        )

    assert ok is True
    assert dest.read_bytes() == payload
    assert call_count == 3
    assert not (tmp_path / "resume.bin.part").exists()


def test_download_with_resume_handles_bare_filename_and_empty_body(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    payload = b"abc123"
    with patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
        assert model_store.download_with_resume("https://example.com/f.bin", "f.bin") is True
    assert (tmp_path / "f.bin").read_bytes() == payload

    with patch("urllib.request.urlopen", return_value=_FakeResponse(b"")):
        with pytest.raises(ConnectionError, match="empty"):
            model_store.download_with_resume("https://example.com/empty.bin", "empty.bin", retries=1)
    assert not (tmp_path / "empty.bin").exists()


def test_interpolation_load_verifies_hash_before_torch_load(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from amverge.core.interpolation import weight_loader as interp_wl

    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    weight_path = Path(interp_wl.get_weight_path("rife4.25"))
    weight_path.parent.mkdir(parents=True, exist_ok=True)
    weight_path.write_bytes(b"tampered-checkpoint-data")

    called = False

    def _forbid_load(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("torch.load must not be called on hash mismatch")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=_forbid_load))
    with pytest.raises(RuntimeError, match="integrity verification failed"):
        interp_wl.load_weights_if_available("rife4.25", device="cpu")
    assert called is False


def test_anime4k_download_verifies_hash_and_replaces_corrupt_zip(tmp_path: Path, monkeypatch):
    from amverge.core.upscaling import anime4k

    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    shader_dir = Path(anime4k.get_shader_dir())
    shader_dir.mkdir(parents=True, exist_ok=True)

    # create a valid in-memory zip containing a shader
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("GLSL/Anime4K_Upscale_CNN_x2_M.glsl", b"// shader")
    valid_zip = buf.getvalue()
    valid_hash = hashlib.sha256(valid_zip).hexdigest()

    # pre-seed a corrupt zip so download_anime4k_shaders must discard and re-fetch it
    (shader_dir / "Anime4K_v4.0.zip").write_bytes(b"not-a-valid-zip")

    fake_entry = {"download_url": "https://example.com/Anime4K.zip", "hash": valid_hash}
    with patch.object(anime4k, "get_model", return_value=fake_entry), patch(
        "urllib.request.urlopen", return_value=_FakeResponse(valid_zip)
    ):
        shaders = anime4k.download_anime4k_shaders()

    assert shaders == ["Anime4K_Upscale_CNN_x2_M.glsl"]
    assert (shader_dir / "Anime4K_Upscale_CNN_x2_M.glsl").read_bytes() == b"// shader"


def test_vocals_and_deadframes_zero_byte_weight_checks(tmp_path: Path, monkeypatch):
    from amverge.core.deadframes import weight_loader as df_wl
    from amverge.core.vocals import registry as voc_reg

    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    vpath = Path(voc_reg.get_vocal_model_path())
    vpath.parent.mkdir(parents=True, exist_ok=True)
    vpath.write_bytes(b"")
    assert voc_reg.is_vocal_model_downloaded() is False

    vpath.write_bytes(b"onnx-bytes")
    assert voc_reg.is_vocal_model_downloaded() is True

    # heuristic deadframes method has no external weights file and must not raise
    assert df_wl.is_weight_downloaded("heuristic") is True


# ---------------------------------------------------------------------------
# 2. FFmpeg bootstrap platform safety & IPC cleanliness (VC-P0-16)
# ---------------------------------------------------------------------------


def test_posix_ignores_windows_ffmpeg_exe(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    bin_dir = tmp_path / "ffmpeg" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "ffmpeg.exe").write_bytes(b"MZ")
    (bin_dir / "ffprobe.exe").write_bytes(b"MZ")

    monkeypatch.setattr(ffmpeg_bootstrap.sys, "platform", "darwin")
    assert ffmpeg_bootstrap.is_portable_ffmpeg_installed() is False
    assert ffmpeg_bootstrap.get_portable_ffmpeg_path() is None
    assert ffmpeg_bootstrap.get_portable_ffprobe_path() is None

    (bin_dir / "ffmpeg").write_bytes(b"#!/bin/sh\n")
    (bin_dir / "ffprobe").write_bytes(b"#!/bin/sh\n")
    assert ffmpeg_bootstrap.is_portable_ffmpeg_installed() is True
    assert ffmpeg_bootstrap.get_portable_ffmpeg_path() == str(bin_dir / "ffmpeg")
    assert ffmpeg_bootstrap.get_portable_ffprobe_path() == str(bin_dir / "ffprobe")


def test_ensure_ffmpeg_honors_get_ffmpeg_and_never_downloads_win64_on_posix(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    fake_sys_ffmpeg = tmp_path / "sys_bin" / "ffmpeg"
    fake_sys_ffmpeg.parent.mkdir(parents=True)
    fake_sys_ffmpeg.write_bytes(b"#!/bin/sh\n")

    with patch("amverge.core.infra.binaries.get_ffmpeg", return_value=str(fake_sys_ffmpeg)), patch(
        "urllib.request.urlopen", side_effect=AssertionError("must not download when system ffmpeg exists")
    ):
        assert ffmpeg_bootstrap.is_ffmpeg_available() is True
        assert ffmpeg_bootstrap.ensure_ffmpeg() is True

    # when missing on macOS/Linux, fail cleanly instead of downloading win64 zip
    monkeypatch.setattr(ffmpeg_bootstrap.sys, "platform", "darwin")
    with patch("amverge.core.infra.binaries.get_ffmpeg", return_value=str(tmp_path / "missing" / "ffmpeg")), patch(
        "urllib.request.urlopen", side_effect=AssertionError("must not download win64 zip on POSIX")
    ):
        with pytest.raises(RuntimeError, match="brew install ffmpeg"):
            ffmpeg_bootstrap.ensure_ffmpeg()


def test_ensure_ffmpeg_win32_verifies_sha256_and_blocks_zip_slip(tmp_path: Path, monkeypatch):
    real_ctx = model_store.create_ssl_context()
    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(ffmpeg_bootstrap.sys, "platform", "win32")
    monkeypatch.setattr(ffmpeg_bootstrap, "create_ssl_context", lambda: real_ctx)
    monkeypatch.setattr(model_store, "create_ssl_context", lambda: real_ctx)

    # 1. Valid win32 zip with matching checksums.sha256 succeeds
    good_buf = io.BytesIO()
    with zipfile.ZipFile(good_buf, "w") as zf:
        zf.writestr("ffmpeg-n8.1/bin/ffmpeg.exe", b"MZ-ffmpeg")
        zf.writestr("ffmpeg-n8.1/bin/ffprobe.exe", b"MZ-ffprobe")
    good_zip = good_buf.getvalue()
    good_sha = hashlib.sha256(good_zip).hexdigest()
    checksum_body = f"{good_sha}  {ffmpeg_bootstrap.FFMPEG_ARCHIVE_NAME}\n".encode("utf-8")

    def _urlopen_good(req, timeout=0, context=None):
        assert context.verify_mode == ssl.CERT_REQUIRED
        if req.full_url.endswith("checksums.sha256"):
            return _FakeResponse(checksum_body)
        return _FakeResponse(good_zip)

    with patch("amverge.core.infra.binaries.get_ffmpeg", return_value=str(tmp_path / "absent" / "ffmpeg.exe")), patch(
        "urllib.request.urlopen", side_effect=_urlopen_good
    ):
        assert ffmpeg_bootstrap.ensure_ffmpeg() is True
    assert (tmp_path / "ffmpeg" / "bin" / "ffmpeg.exe").is_file()

    # 2. Zip-slip member path is rejected even if checksum matches
    slip_dir = tmp_path / "slip_cfg"
    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(slip_dir))
    slip_buf = io.BytesIO()
    with zipfile.ZipFile(slip_buf, "w") as zf:
        zf.writestr("../../escaped.exe", b"evil")
    slip_zip = slip_buf.getvalue()
    slip_sha = hashlib.sha256(slip_zip).hexdigest()
    slip_checksum = f"{slip_sha}  {ffmpeg_bootstrap.FFMPEG_ARCHIVE_NAME}\n".encode("utf-8")

    def _urlopen_slip(req, timeout=0, context=None):
        if req.full_url.endswith("checksums.sha256"):
            return _FakeResponse(slip_checksum)
        return _FakeResponse(slip_zip)

    with patch("amverge.core.infra.binaries.get_ffmpeg", return_value=str(slip_dir / "absent" / "ffmpeg.exe")), patch(
        "urllib.request.urlopen", side_effect=_urlopen_slip
    ):
        with pytest.raises(RuntimeError, match="Unsafe archive member path"):
            ffmpeg_bootstrap.ensure_ffmpeg()
    assert not (tmp_path / "escaped.exe").exists()


def test_ipc_commands_suppress_rich_output_on_missing_ffmpeg(tmp_path: Path, monkeypatch):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"fake")
    out = tmp_path / "out.mp4"

    monkeypatch.setattr(ffmpeg_bootstrap.sys, "platform", "darwin")
    with patch("amverge.core.infra.binaries.get_ffmpeg", return_value=str(tmp_path / "nope")), patch(
        "amverge.core.deadframes.engine.DEADFRAMES_AVAILABLE", True
    ):
        res = runner.invoke(app, ["deadframes", str(src), "-o", str(out), "--ipc"])
    assert res.exit_code == 1
    assert "Download portable FFmpeg" not in res.output
    assert "PROGRESS|100|Error:" in res.output


# ---------------------------------------------------------------------------
# 3. Pipeline preset path traversal protection (VC-P0-27)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    [
        "../app_config",
        "../../etc/passwd",
        "sub/preset",
        "sub\\preset",
        ".hidden",
        "..",
        "",
        "a..b",
        "trailing.",
        "trailing ",
        " leading",
        "bad:name",
        "bad*name",
        "bad<name>",
        "bad|name",
        'bad"name',
        "bad?name",
        "bad\x00name",
        "bad\nname",
        "bad\n",
        "a\n",
        "My Anime\n",
    ],
)
def test_presets_reject_path_traversal_and_invalid_names(tmp_path: Path, monkeypatch, bad_name: str):
    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    sentinel = tmp_path / "app_config.json"
    sentinel.write_text('{"keep": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid preset name"):
        presets.load_preset(bad_name)
    with pytest.raises(ValueError, match="Invalid preset name"):
        presets.save_preset(bad_name, {"operations": ["upscale"]})
    with pytest.raises(ValueError, match="Invalid preset name"):
        presets.delete_preset(bad_name)

    assert json.loads(sentinel.read_text(encoding="utf-8")) == {"keep": True}


def test_presets_roundtrip_spaces_unicode_and_pipeline_list_skips_invalid(tmp_path: Path, monkeypatch):
    from amverge.commands.pipeline import pipeline as pipeline_cmd

    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    for name in ("anime-hq_1.0", "My Anime", "アニメ 4K", "Frieren (1080p)"):
        original = {"operations": ["upscale", "interpolate"]}
        presets.save_preset(name, original)
        assert "name" not in original
        loaded = presets.load_preset(name)
        assert loaded == {"operations": ["upscale", "interpolate"], "name": name}

    # Drop an invalid preset file on disk and verify `pipeline --list` never crashes
    pipelines_dir = tmp_path / "pipelines"
    (pipelines_dir / ".hidden.json").write_text('{"operations": ["upscale"]}', encoding="utf-8")
    (pipelines_dir / "a..b.json").write_text('{"operations": ["upscale"]}', encoding="utf-8")

    with patch.object(
        pipeline_cmd, "available_ops", return_value={"deadframes": True, "upscale": True, "interpolate": False}
    ):
        res = runner.invoke(app, ["pipeline", "--list"])
    assert res.exit_code == 0, res.output
    assert "My Anime" in res.output
    assert "アニメ 4K" in res.output

    assert presets.delete_preset("My Anime") is True
    assert presets.load_preset("My Anime") is None


# ---------------------------------------------------------------------------
# 4. Model manager & weight_loader fixes (CLI-P1-17)
# ---------------------------------------------------------------------------


def test_upscaling_weight_loader_dynamic_dir_zero_byte_and_errors(tmp_path: Path, monkeypatch):
    from amverge.core.upscaling import weight_loader as up_wl

    cfg_a = tmp_path / "cfg_a"
    cfg_b = tmp_path / "cfg_b"
    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(cfg_a))
    path_a = Path(up_wl.get_weight_path("shufflecugan"))
    assert str(cfg_a) in str(path_a)

    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(cfg_b))
    path_b = Path(up_wl.get_weight_path("shufflecugan"))
    assert str(cfg_b) in str(path_b)
    assert path_a != path_b

    # 0-byte weight must not be considered downloaded
    path_b.parent.mkdir(parents=True, exist_ok=True)
    path_b.write_bytes(b"")
    assert up_wl.is_weight_downloaded("shufflecugan") is False

    # download failure must raise instead of silently returning False
    with patch("amverge.core.upscaling.weight_loader.download_with_resume", side_effect=OSError("net down")):
        with pytest.raises(RuntimeError, match="Download failed for shufflecugan"):
            up_wl.download_weights("shufflecugan")


def test_models_flowframes_table_calls_flowframes_available():
    from amverge.commands.upscaling import models as models_cmd

    with patch.object(models_cmd, "flowframes_available", return_value=False) as mock_avail, patch.object(
        models_cmd, "console"
    ) as mock_console:
        models_cmd._show_flowframes_table(verbose=False)
        mock_avail.assert_called_once()
        mock_console.print.assert_not_called()


def test_models_storage_uses_dynamic_paths_and_correct_interpolation_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))
    res = runner.invoke(app, ["models", "--storage"])
    assert res.exit_code == 0, res.output
    unwrapped = "".join(line.strip() for line in res.stdout.splitlines())
    expected_interp = os.path.join(str(tmp_path), "models", "interpolation")
    expected_ffmpeg = os.path.join(str(tmp_path), "ffmpeg", "bin")
    assert expected_interp in unwrapped
    assert os.path.join("models", "upscale", "interpolation") not in unwrapped
    assert expected_ffmpeg in unwrapped


def test_models_delete_artcnn_chroma_preserves_shared_base_and_cleans_anime4k_and_pervfi(
    tmp_path: Path, monkeypatch
):
    from amverge.core.interpolation.weight_loader import (
        _get_flow_weights_path,
        get_weight_path as interp_weight_path,
    )
    from amverge.core.upscaling.anime4k import get_shader_dir
    from amverge.core.upscaling.artcnn import get_artcnn_chroma_path, get_artcnn_path

    monkeypatch.setenv("AMVERGE_CONFIG_DIR", str(tmp_path))

    # 1. ArtCNN shared-base lifecycle (R8F64 + R8F64_Chroma + R8F64_Chroma_DN)
    base_onnx = Path(get_artcnn_path("R8F64"))
    chroma_onnx = Path(get_artcnn_chroma_path("R8F64_Chroma"))
    chroma_dn_onnx = Path(get_artcnn_chroma_path("R8F64_Chroma_DN"))
    base_onnx.parent.mkdir(parents=True, exist_ok=True)
    base_onnx.write_bytes(b"base-luma")
    chroma_onnx.write_bytes(b"chroma-net")
    chroma_dn_onnx.write_bytes(b"chroma-dn-net")

    # Deleting base R8F64 while chroma variants are installed must fail and keep base intact
    res_del_base_blocked = runner.invoke(app, ["models", "--json", "--delete", "R8F64"])
    assert res_del_base_blocked.exit_code == 0, res_del_base_blocked.output
    payload_blocked = json.loads(res_del_base_blocked.stdout)["result"]
    assert payload_blocked["ok"] is False
    assert "R8F64_Chroma" in payload_blocked["message"]
    assert base_onnx.exists()

    res_del_base_cli = runner.invoke(app, ["models", "--delete", "R8F64"])
    assert res_del_base_cli.exit_code == 1
    assert base_onnx.exists()

    # Deleting R8F64_Chroma removes only its chroma file while R8F64_Chroma_DN still depends on base
    res_del_chroma = runner.invoke(app, ["models", "--json", "--delete", "R8F64_Chroma"])
    assert res_del_chroma.exit_code == 0, res_del_chroma.output
    assert json.loads(res_del_chroma.stdout)["result"]["ok"] is True
    assert not chroma_onnx.exists()
    assert base_onnx.exists()

    # Deleting the last chroma variant cleans up the shared base file too (no orphan left)
    res_del_chroma_dn = runner.invoke(app, ["models", "--json", "--delete", "R8F64_Chroma_DN"])
    assert res_del_chroma_dn.exit_code == 0, res_del_chroma_dn.output
    assert json.loads(res_del_chroma_dn.stdout)["result"]["ok"] is True
    assert not chroma_dn_onnx.exists()
    assert not base_onnx.exists()

    # Standalone R8F64: deleting uninstalled R8F64_Chroma must NOT touch standalone base; deleting R8F64 removes it
    base_onnx.write_bytes(b"standalone-luma")
    res_del_missing_chroma = runner.invoke(app, ["models", "--json", "--delete", "R8F64_Chroma"])
    assert json.loads(res_del_missing_chroma.stdout)["result"]["ok"] is False
    assert base_onnx.exists()

    res_del_base_ok = runner.invoke(app, ["models", "--json", "--delete", "R8F64"])
    assert json.loads(res_del_base_ok.stdout)["result"]["ok"] is True
    assert not base_onnx.exists()

    # 2. Anime4K --json delete removes both .glsl and zip
    shader_dir = Path(get_shader_dir())
    shader_dir.mkdir(parents=True, exist_ok=True)
    (shader_dir / "Anime4K_Upscale_CNN_x2_M.glsl").write_text("// glsl", encoding="utf-8")
    (shader_dir / "Anime4K_v4.0.zip").write_bytes(b"zip")

    res_del_a4k = runner.invoke(app, ["models", "--json", "--delete", "anime4k"])
    assert res_del_a4k.exit_code == 0, res_del_a4k.output
    assert json.loads(res_del_a4k.stdout)["result"]["ok"] is True
    assert not (shader_dir / "Anime4K_Upscale_CNN_x2_M.glsl").exists()
    assert not (shader_dir / "Anime4K_v4.0.zip").exists()

    # 3. PerVFI delete keeps GMFlow while pervfi-vb is installed, removes GMFlow when last PerVFI is deleted
    p1 = Path(interp_weight_path("pervfi"))
    p2 = Path(interp_weight_path("pervfi-vb"))
    gmflow = Path(_get_flow_weights_path("gmflow-scale1-mixdata-train320x576-4c3a6e9a.pth"))
    p1.parent.mkdir(parents=True, exist_ok=True)
    gmflow.parent.mkdir(parents=True, exist_ok=True)
    p1.write_bytes(b"gen1")
    p2.write_bytes(b"gen2")
    gmflow.write_bytes(b"gmflow-weights")

    res1 = runner.invoke(app, ["models", "--json", "--delete", "pervfi"])
    assert json.loads(res1.stdout)["result"]["ok"] is True
    assert not p1.exists()
    assert gmflow.exists()

    res2 = runner.invoke(app, ["models", "--json", "--delete", "pervfi-vb"])
    assert json.loads(res2.stdout)["result"]["ok"] is True
    assert not p2.exists()
    assert not gmflow.exists()


def test_models_json_download_non_depth_does_not_import_depth_map():
    from amverge.commands.upscaling import models as models_cmd

    prev = sys.modules.pop("amverge.core.depth.depth_map", None)
    try:
        with patch.object(models_cmd, "_vocal_download", return_value=True):
            res = models_cmd._json_download("uvr_mdx_voc_ft")
        assert res["ok"] is True
        assert "amverge.core.depth.depth_map" not in sys.modules
    finally:
        if prev is not None:
            sys.modules["amverge.core.depth.depth_map"] = prev


def test_pyproject_declares_certifi_and_wizard_catches_download_runtime_error(tmp_path: Path):
    import tomllib
    from amverge import wizard

    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert any(d.startswith("certifi") for d in deps), f"certifi missing from dependencies: {deps}"

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"video")
    errors: list[str] = []

    with patch("os.system"), patch.object(wizard, "_ask", return_value=str(vid)), patch.object(
        wizard, "_ask_choice", return_value="shufflecugan"
    ), patch("amverge.core.upscaling.UPSCALE_AVAILABLE", True), patch(
        "amverge.core.upscaling.is_weight_downloaded", return_value=False
    ), patch(
        "amverge.core.upscaling.download_weights", side_effect=RuntimeError("Download failed for shufflecugan")
    ), patch("amverge.ui.fail", side_effect=lambda msg: errors.append(str(msg))):
        wizard._wizard_upscale()

    assert errors == ["Download failed for shufflecugan"]
