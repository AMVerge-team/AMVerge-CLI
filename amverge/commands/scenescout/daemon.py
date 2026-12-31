from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from ...core.infra.errors import log_exception
from ...core.infra.ipc import log
from ...core.scenescout import embedding
from ...core.scenescout import indexing
from ...core.scenescout import search as scoutsearch
from ...core.scenescout.paths import db_path, list_db_paths
from ...core.scenescout.types import SearchOptions


_REPLY_LOCK = threading.Lock()
_IDLE_POLL_SECONDS = 2.0


def _reply(data: dict) -> None:
    line = json.dumps(data, separators=(",", ":")) + "\n"
    with _REPLY_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def _read_stdin_line() -> str:
    """read one line from stdin without blocking windows pipe threads during dll loads

    on windows, sitting inside a synchronous ``readfile`` on an anonymous stdin pipe
    stalls background threads importing ``torch`` / ``scipy.linalg._fblas`` until the
    pipe receives another write or closes. polling ``peeknamedpipe`` first keeps the
    main loop idle-friendly while letting ``_prewarm`` and ``_run_add`` load freely.
    """
    if sys.platform == "win32":
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
            fd = -1
        if fd >= 0 and not os.isatty(fd):
            try:
                import ctypes
                import msvcrt

                handle = msvcrt.get_osfhandle(fd)
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                FILE_TYPE_PIPE = 0x0003
                if k32.GetFileType(ctypes.c_void_p(handle)) == FILE_TYPE_PIPE:
                    avail = ctypes.c_ulong(0)
                    while True:
                        ok = k32.PeekNamedPipe(
                            ctypes.c_void_p(handle),
                            None,
                            0,
                            None,
                            ctypes.byref(avail),
                            None,
                        )
                        if not ok or avail.value > 0:
                            break
                        time.sleep(0.02)
            except Exception:
                pass
    return sys.stdin.readline()


def _as_list(value) -> list:
    if not value:
        return []
    return [value] if isinstance(value, str) else list(value)


def _search(req: dict, root: Optional[Path], device: Optional[str]) -> dict:
    raw_dbs = _as_list(req.get("databases") or req.get("database"))
    targets = [str(db_path(name, root)) for name in raw_dbs] if raw_dbs else [str(p) for p in list_db_paths(root)]
    if not targets:
        return {"status": "error", "error": "No databases found"}

    unsub_progress = None
    if not embedding.is_model_loaded():
        req_id = req.get("id")
        _reply({"id": req_id, "status": "progress", "stage": "loading_model", "done": 0, "total": 100})
        unsub_progress = embedding.subscribe_load_progress(
            lambda stage, done, total: _reply(
                {"id": req_id, "status": "progress", "stage": stage, "done": done, "total": total}
            )
        )

    options = SearchOptions(
        top_k=int(req.get("top_k", 24)),
        similarity_threshold=float(req.get("threshold", -1.0)),
        include_thumbnails=bool(req.get("include_thumbnails", True)),
        max_patches=int(req.get("max_patches", 256)),
        device=req.get("device") or embedding.resolve_device(device),
        databases=targets,
        video_paths=_as_list(req.get("videos") or req.get("video")),
        exclude_video_paths=_as_list(req.get("exclude_videos") or req.get("exclude_video")),
        start_subjects=list(req.get("start_subjects") or []),
        include_unclear=bool(req.get("include_unclear", False)),
        skip_edges_ms=int(req.get("skip_edges_ms", 0)),
        hide_similar=bool(req.get("hide_similar", False)),
        similar_threshold=float(req.get("similar_threshold", 0.90)),
    )

    clean_query = str(req.get("query") or "").strip()
    image = req.get("image")
    flow = req.get("flow_from")
    raw_weight = req.get("text_weight")
    text_weight = float(raw_weight) if raw_weight is not None else 0.5
    if not clean_query and not image and not flow:
        return {"status": "error", "error": "Provide a text query, reference image, or flow clip"}

    if image and clean_query:
        focus = f"{clean_query} + image={Path(str(image)).name} (text_weight={text_weight:.2f})"
    elif clean_query:
        focus = clean_query
    elif image:
        focus = f"image={Path(str(image)).name}"
    else:
        focus = ""
    if flow:
        focus = f"{focus} flow-from={Path(str(flow['path'])).name}".strip()
    log(
        f"[diag] daemon search start | {focus} databases={len(targets)} "
        f"top_k={options.top_k} threshold={options.similarity_threshold}"
    )
    started = time.perf_counter()
    reply: dict = {"status": "ok"}
    try:
        if flow:
            hits, reply["flow"] = scoutsearch.search_flow(
                str(flow["path"]),
                options,
                text=clean_query or None,
                start_ms=flow.get("start_ms"),
                end_ms=flow.get("end_ms"),
            )
        elif image and clean_query:
            hits = scoutsearch.search_hybrid(clean_query, str(image), options, text_weight=text_weight)
        elif image:
            hits = scoutsearch.search_image(str(image), options)
        else:
            hits = scoutsearch.search_text(clean_query, options)
    finally:
        if unsub_progress is not None:
            unsub_progress()
    log(f"[diag] daemon search: {len(hits)} results in {time.perf_counter() - started:.3f}s")
    reply["results"] = [h.to_json() for h in hits]
    return reply


def _add(req: dict, root: Optional[Path], device: Optional[str], on_progress: Callable[[str, int, int], None]) -> dict:
    video = req.get("video")
    path = db_path(req.get("database"), root)
    if not path.is_file():
        return {"status": "error", "error": f"Database not found at {path}"}

    detected_ranges: list[tuple[int, int]] = []
    req_batch = req.get("batch_size")
    raw_qid = req.get("queue_item_id")
    queue_item_id = int(raw_qid) if raw_qid is not None else None
    count = indexing.index_video(
        path,
        video,
        device=req.get("device") or embedding.resolve_device(device),
        max_patches=int(req.get("max_patches", 256)),
        batch_size=int(req_batch) if req_batch is not None else None,
        accurate=bool(req.get("accurate", False)),
        method=req.get("detector", "keyframe_detection"),
        generate_thumbnails=not bool(req.get("no_thumbnails", False)),
        scenes=indexing.precut_scenes(req.get("scenes")) or None,
        on_progress=on_progress,
        merge_short=bool(req.get("merge_short", False)),
        scene_cache_dir=req.get("scene_cache_dir"),
        out_scenes=detected_ranges,
        indexing_quality=str(req.get("indexing_quality") or "balanced"),
        queue_item_id=queue_item_id,
        source_folder=req.get("source_folder"),
        append=bool(req.get("append", False)),
    )
    return {
        "status": "ok",
        "done": True,
        "scenes": count,
        "video": video,
        "scenes_ranges": [[s, e] for s, e in detected_ranges],
    }


def run_daemon(
    root: Optional[Path] = None,
    device: Optional[str] = None,
    idle_seconds: float = 300,
    prewarm_standby: bool = False,
) -> None:
    from ...core.infra.hardware import detect_hardware_profile, set_background_priority
    from ...core.infra.hw_decode import probe_decode_capabilities

    set_background_priority()
    resolved_device: Optional[str] = device
    log(f"[diag] scene scout daemon starting | device={resolved_device or 'auto'} idle_seconds={idle_seconds}")

    last_active = time.time()
    idle_checked_for = -1.0
    in_standby = False
    active_jobs = 0
    lock = threading.Lock()
    add_lock = threading.Lock()
    stop_event = threading.Event()

    def _idle_checker() -> None:
        nonlocal in_standby, idle_checked_for
        while not stop_event.wait(_IDLE_POLL_SECONDS):
            if idle_seconds <= 0:
                continue
            with lock:
                if active_jobs > 0 or not embedding.is_model_loaded():
                    continue
                idle_for = time.time() - last_active
                if not in_standby and last_active != idle_checked_for and idle_for >= idle_seconds:
                    idle_checked_for = last_active
                    if embedding.standby_model():
                        in_standby = True

    threading.Thread(target=_idle_checker, daemon=True).start()

    def _prewarm() -> None:
        nonlocal last_active, resolved_device, in_standby
        try:
            _, _, active_dev = embedding.ensure_loaded(resolved_device, standby=prewarm_standby)
            resolved_device = active_dev
            with lock:
                last_active = time.time()
                if prewarm_standby and active_jobs == 0 and active_dev not in (None, "cpu", "mps"):
                    in_standby = True
        except Exception as exc:
            log(f"[diag] scene scout prewarm skipped: {exc}")

    threading.Thread(target=_prewarm, daemon=True).start()

    def _run_search(req_obj: dict, rid) -> None:
        nonlocal active_jobs, last_active
        try:
            reply = _search(req_obj, root, resolved_device)
        except Exception as exc:
            log(f"[diag] daemon search error: {type(exc).__name__}: {exc}")
            reply = {"status": "error", "error": str(exc)}
        finally:
            with lock:
                active_jobs = max(0, active_jobs - 1)
                last_active = time.time()
        _reply({"id": rid, **reply})

    def _run_add(req_obj: dict, rid) -> None:
        nonlocal active_jobs, last_active
        try:
            with add_lock:
                reply = _add(
                    req_obj,
                    root,
                    resolved_device,
                    lambda stage, done, total, target_id=rid: _reply(
                        {"id": target_id, "status": "progress", "stage": stage, "done": done, "total": total}
                    ),
                )
        except Exception as exc:
            log(f"[diag] daemon add error: {type(exc).__name__}: {exc}")
            reply = {"status": "error", "error": str(exc)}
        finally:
            with lock:
                active_jobs = max(0, active_jobs - 1)
                last_active = time.time()
        _reply({"id": rid, **reply})

    while True:
        line = _read_stdin_line()
        if not line:
            break
        line = line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except Exception as exc:
            _reply({"status": "error", "error": f"Invalid JSON: {exc}"})
            continue

        req_id = req.get("id")
        action = req.get("action", "")

        if action == "shutdown":
            _reply({"id": req_id, "status": "ok", "state": "shutdown"})
            stop_event.set()
            break

        if action in ("search", "add", "activate"):
            with lock:
                last_active = time.time()
                if in_standby:
                    embedding.activate_model()
                    in_standby = False
                if action in ("search", "add"):
                    active_jobs += 1

        if action == "search":
            threading.Thread(target=_run_search, args=(req, req_id), daemon=True).start()
            continue

        if action == "add":
            threading.Thread(target=_run_add, args=(req, req_id), daemon=True).start()
            continue

        try:
            if action == "ping":
                reply = {"status": "ok", "action": "pong"}
            elif action == "standby":
                with lock:
                    if active_jobs > 0:
                        reply = {"status": "ok", "state": "busy"}
                    else:
                        in_standby = bool(embedding.standby_model())
                        state = "standby" if in_standby else ("active" if embedding.is_model_loaded() else "unloaded")
                        reply = {"status": "ok", "state": state}
            elif action == "activate":
                reply = {"status": "ok", "state": "active"}
            elif action == "unload":
                with lock:
                    if active_jobs > 0:
                        reply = {"status": "error", "error": "Model is busy with an active job"}
                    else:
                        embedding.unload_model()
                        from ...core.detection.ai_scene_detection import unload_transnet_model
                        unload_transnet_model()
                        in_standby = False
                        reply = {"status": "ok", "state": "unloaded"}
            elif action == "status":
                backend_name = None
                device_name = None
                decode_backends: list[str] = []
                try:
                    prof = detect_hardware_profile(resolved_device)
                    backend_name = prof.backend
                    device_name = prof.device_name
                except Exception as exc:
                    log_exception(
                        "commands/scenescout/daemon.py:status:hardware",
                        exc,
                        include_traceback=False,
                        level="WARN",
                    )
                try:
                    decode_backends = probe_decode_capabilities().available_labels()
                except Exception as exc:
                    log_exception(
                        "commands/scenescout/daemon.py:status:decode_caps",
                        exc,
                        include_traceback=False,
                        level="WARN",
                    )
                reply = {
                    "status": "ok",
                    "loaded": embedding.is_model_loaded(),
                    "standby": in_standby,
                    "device": resolved_device or "auto",
                    "backend": backend_name,
                    "device_name": device_name,
                    "decode_backends": decode_backends,
                }
            else:
                reply = {"status": "error", "error": f"Unknown action: {action}"}
        except Exception as exc:
            log(f"[diag] daemon {action or 'request'} error: {type(exc).__name__}: {exc}")
            reply = {"status": "error", "error": str(exc)}

        _reply({"id": req_id, **reply})

    stop_event.set()
    embedding.unload_model()
    from ...core.detection.ai_scene_detection import unload_transnet_model
    unload_transnet_model()
    log("[diag] scene scout daemon exited cleanly")
