import os
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .config import get_ffmpeg_dir
from .model_store import create_ssl_context, download_with_resume

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

FFMPEG_ARCHIVE_NAME = "ffmpeg-n8.1-latest-win64-gpl-8.1.zip"
FFMPEG_DOWNLOAD_URL = (
    f"https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/{FFMPEG_ARCHIVE_NAME}"
)
FFMPEG_CHECKSUMS_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/checksums.sha256"
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _binary_names(stem: str) -> tuple[str, ...]:
    if sys.platform == "win32":
        return (f"{stem}.exe", stem)
    return (stem,)


def _find_binary_in_dir(base_dir: str, stem: str):
    for fname in _binary_names(stem):
        candidate = os.path.join(base_dir, "bin", fname)
        if os.path.isfile(candidate):
            return candidate
        candidate = os.path.join(base_dir, fname)
        if os.path.isfile(candidate):
            return candidate
    return None


def _find_ffmpeg_in_dir(base_dir):
    return _find_binary_in_dir(base_dir, "ffmpeg")


def is_portable_ffmpeg_installed():
    ffmpeg_dir = get_ffmpeg_dir()
    return _find_ffmpeg_in_dir(ffmpeg_dir) is not None


def get_portable_ffmpeg_path():
    return _find_ffmpeg_in_dir(get_ffmpeg_dir())


def get_portable_ffprobe_path():
    return _find_binary_in_dir(get_ffmpeg_dir(), "ffprobe")


def is_ffmpeg_available() -> bool:
    """Return True if a usable ffmpeg exists via bundled, PATH, or portable lookup."""
    from .binaries import get_ffmpeg

    candidate = get_ffmpeg()
    return bool(candidate) and os.path.isfile(candidate)


def _parse_checksum_for_asset(text: str, asset_name: str) -> str:
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].lower(), parts[1].strip().lstrip("*")
        if os.path.basename(fname) == asset_name and _SHA256_RE.match(digest):
            return digest
    raise RuntimeError(f"Missing SHA-256 checksum for {asset_name}")


def _fetch_expected_ffmpeg_sha256() -> str:
    ctx = create_ssl_context()
    req = urllib.request.Request(
        FFMPEG_CHECKSUMS_URL,
        headers={"User-Agent": "amverge/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
        body = resp.read(1024 * 1024).decode("utf-8", errors="replace")
    return _parse_checksum_for_asset(body, FFMPEG_ARCHIVE_NAME)


def _safe_extract_zip(zip_path: str, dest_dir: str) -> None:
    root = Path(dest_dir).resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe archive member path: {info.filename}")
        zf.extractall(dest_dir)


def ensure_ffmpeg(progress_cb=None):
    if is_ffmpeg_available():
        return True

    if sys.platform != "win32":
        install_hint = (
            "brew install ffmpeg" if sys.platform == "darwin" else "your system package manager"
        )
        raise RuntimeError(
            f"FFmpeg not found on PATH. Install FFmpeg via {install_hint} "
            "(portable auto-download is only supported on Windows)."
        )

    ffmpeg_dir = get_ffmpeg_dir()
    os.makedirs(ffmpeg_dir, exist_ok=True)
    zip_path = os.path.join(ffmpeg_dir, "ffmpeg-temp.zip")

    if progress_cb:
        progress_cb(0, "Downloading portable FFmpeg...")

    try:
        expected_sha256 = _fetch_expected_ffmpeg_sha256()
        download_with_resume(
            FFMPEG_DOWNLOAD_URL,
            zip_path,
            expected_hash=expected_sha256,
            timeout=600,
            progress_cb=progress_cb,
            progress_formatter=lambda pct, _dl, _tot: f"Downloading FFmpeg... {pct}%",
            remove_dest_on_hash_mismatch=True,
        )
    except Exception as e:
        if os.path.exists(zip_path):
            os.unlink(zip_path)
        raise RuntimeError(f"Failed to download FFmpeg: {e}") from e

    if progress_cb:
        progress_cb(100, "Extracting FFmpeg...")

    try:
        _safe_extract_zip(zip_path, ffmpeg_dir)
        os.unlink(zip_path)
    except Exception as e:
        if os.path.exists(zip_path):
            os.unlink(zip_path)
        raise RuntimeError(f"Failed to extract FFmpeg: {e}") from e

    extracted_dir = None
    for item in os.listdir(ffmpeg_dir):
        item_path = os.path.join(ffmpeg_dir, item)
        if os.path.isdir(item_path) and _find_ffmpeg_in_dir(item_path):
            extracted_dir = item_path
            break

    if extracted_dir:
        bin_src = os.path.join(extracted_dir, "bin")
        target_bin = os.path.join(ffmpeg_dir, "bin")
        if os.path.exists(bin_src):
            if os.path.exists(target_bin):
                shutil.rmtree(target_bin)
            os.rename(bin_src, target_bin)
        for item in os.listdir(extracted_dir):
            item_path = os.path.join(extracted_dir, item)
            if os.path.isfile(item_path):
                dest = os.path.join(ffmpeg_dir, item)
                if not os.path.exists(dest):
                    shutil.move(item_path, dest)
        shutil.rmtree(extracted_dir, ignore_errors=True)

    return is_portable_ffmpeg_installed()
