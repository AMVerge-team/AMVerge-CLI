from __future__ import annotations

import hashlib
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from http.client import IncompleteRead
from pathlib import Path
from typing import Any, Callable, Optional

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "archival": {"crf": 14, "x264": "slow"},
    "high": {"crf": 17, "x264": "slow"},
    "balanced": {"crf": 20, "x264": "medium"},
    "fast": {"crf": 22, "x264": "veryfast"},
    "draft": {"crf": 26, "x264": "ultrafast"},
}


def create_ssl_context() -> ssl.SSLContext:
    """Return a verified TLS context using system roots, falling back to certifi if empty."""
    ctx = ssl.create_default_context()
    try:
        ca_count = int(ctx.cert_store_stats().get("x509_ca", 0))
    except Exception:
        ca_count = 1
    if ca_count == 0:
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            pass
    return ctx


def _validate_download_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Unsupported download URL: {url!r}")


def load_registry_json(module_file: str | Path) -> dict[str, Any]:
    json_path = Path(module_file).parent / "registry.json"
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_sha256(file_path: str) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest().lower()


def verify_sha256(
    file_path: str,
    expected_hash: Optional[str],
    *,
    require_hash: bool = False,
) -> bool:
    if not expected_hash:
        return not require_hash
    if not os.path.isfile(file_path) or os.path.getsize(file_path) <= 0:
        return False
    return compute_sha256(file_path) == expected_hash.strip().lower()


def _unlink_quietly(path: str) -> None:
    if os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def download_with_resume(
    url: str,
    dest: str,
    *,
    temp_path: Optional[str] = None,
    expected_hash: Optional[str] = None,
    retries: int = 3,
    timeout: int = 120,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    progress_formatter: Optional[Callable[[int, int, int], str]] = None,
    done_message: Optional[str] = None,
    cleanup_temp_dir: Optional[str] = None,
    remove_dest_on_hash_mismatch: bool = False,
) -> bool:
    _validate_download_url(url)
    dest_dir = os.path.dirname(os.path.abspath(dest))
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)
    part_path = temp_path or f"{dest}.part"
    part_dir = os.path.dirname(os.path.abspath(part_path))
    if part_dir:
        os.makedirs(part_dir, exist_ok=True)
    ctx = create_ssl_context()
    attempts = max(1, int(retries))

    for attempt in range(attempts):
        try:
            existing = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            headers = {"User-Agent": "amverge/1.0"}
            sent_range = False
            if existing > 0 and attempt > 0:
                headers["Range"] = f"bytes={existing}-"
                sent_range = True
            elif existing > 0:
                _unlink_quietly(part_path)
                existing = 0

            req = urllib.request.Request(url, headers=headers)
            try:
                resp_cm = urllib.request.urlopen(req, timeout=timeout, context=ctx)
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and sent_range:
                    # server rejected stale range offset; restart cleanly from byte 0
                    try:
                        exc.close()
                    except Exception:
                        pass
                    _unlink_quietly(part_path)
                    existing = 0
                    headers.pop("Range", None)
                    req = urllib.request.Request(url, headers=headers)
                    resp_cm = urllib.request.urlopen(req, timeout=timeout, context=ctx)
                else:
                    raise

            with resp_cm as resp:
                code = resp.getcode()
                if code not in (200, 206):
                    raise urllib.error.HTTPError(url, code, "", None, None)

                raw_length = resp.headers.get("Content-Length") if resp.headers else None
                try:
                    total = int(raw_length) if raw_length else 0
                except ValueError:
                    total = 0
                file_mode = "ab" if code == 206 else "wb"
                downloaded = existing if code == 206 else 0
                if code == 206 and total > 0:
                    total = existing + total

                chunk_size = 65536
                last_pct = -1
                with open(part_path, file_mode) as f:
                    while chunk := resp.read(chunk_size):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb and total > 0:
                            pct = min(99, int(downloaded * 100 / total))
                            if pct != last_pct:
                                last_pct = pct
                                msg = (
                                    progress_formatter(pct, downloaded, total)
                                    if progress_formatter
                                    else f"Downloading... {pct}%"
                                )
                                progress_cb(pct, msg)

            if total > 0 and downloaded != total:
                raise ConnectionError(f"Incomplete: {downloaded}/{total} bytes")
            if downloaded <= 0 or not os.path.isfile(part_path) or os.path.getsize(part_path) <= 0:
                _unlink_quietly(part_path)
                raise ConnectionError("Downloaded file is empty")

            # verify digest on staged file before replacing destination
            if expected_hash and not verify_sha256(part_path, expected_hash):
                _unlink_quietly(part_path)
                if remove_dest_on_hash_mismatch:
                    _unlink_quietly(dest)
                raise RuntimeError("Hash mismatch")

            os.replace(part_path, dest)

            if cleanup_temp_dir:
                try:
                    os.rmdir(cleanup_temp_dir)
                except OSError:
                    pass

            if progress_cb and done_message:
                progress_cb(100, done_message)
            return True

        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            IncompleteRead,
            ConnectionError,
            TimeoutError,
            OSError,
            RuntimeError,
        ):
            if attempt == attempts - 1:
                _unlink_quietly(part_path)
                if cleanup_temp_dir:
                    try:
                        os.rmdir(cleanup_temp_dir)
                    except OSError:
                        pass
                raise

    return False
