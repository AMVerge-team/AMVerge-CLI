from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

from amverge.commands.scenescout import daemon as daemon_mod


def test_daemon_search_does_not_wait_for_active_add(tmp_path: Path, monkeypatch):
    add_started = threading.Event()
    release_add = threading.Event()
    replies: list[dict] = []
    replies_lock = threading.Lock()
    search_replied = threading.Event()

    def fake_reply(data: dict) -> None:
        with replies_lock:
            replies.append(data)
            if data.get("id") == 2 and data.get("status") == "ok":
                search_replied.set()

    def fake_add(req, root, device, on_progress):
        on_progress("embedding", 1, 2)
        add_started.set()
        assert release_add.wait(timeout=3.0)
        return {"status": "ok", "done": True, "scenes": 2, "video": req.get("video"), "scenes_ranges": []}

    def fake_search(req, root, device):
        return {"status": "ok", "results": [{"sceneIndex": 0, "score": 0.9}]}

    monkeypatch.setattr(daemon_mod, "_reply", fake_reply)
    monkeypatch.setattr(daemon_mod, "_add", fake_add)
    monkeypatch.setattr(daemon_mod, "_search", fake_search)
    monkeypatch.setattr(daemon_mod.embedding, "ensure_loaded", lambda dev=None: (None, None, "cpu"))
    monkeypatch.setattr(daemon_mod.embedding, "unload_model", lambda: False)
    monkeypatch.setattr(daemon_mod.embedding, "is_model_loaded", lambda: True)

    req_lines = [
        json.dumps({"id": 1, "action": "add", "video": "ep1.mkv", "database": "db.scoutdb"}) + "\n",
        json.dumps({"id": 2, "action": "search", "query": "sword", "databases": ["db.scoutdb"]}) + "\n",
        json.dumps({"id": 3, "action": "ping"}) + "\n",
        json.dumps({"id": 4, "action": "shutdown"}) + "\n",
    ]

    class _StreamStdin:
        def __init__(self):
            self._idx = 0

        def readline(self) -> str:
            if self._idx == 1:
                assert add_started.wait(timeout=3.0)
            elif self._idx == 2:
                assert search_replied.wait(timeout=3.0)
            elif self._idx == 3:
                release_add.set()
                time.sleep(0.05)
            if self._idx >= len(req_lines):
                return ""
            line = req_lines[self._idx]
            self._idx += 1
            return line

    monkeypatch.setattr(daemon_mod.sys, "stdin", _StreamStdin())
    daemon_mod.run_daemon(root=tmp_path, device="cpu", idle_seconds=0)

    final_ids = [r.get("id") for r in replies if r.get("status") != "progress"]
    assert 2 in final_ids and 3 in final_ids and 1 in final_ids
    assert final_ids.index(2) < final_ids.index(1)
    assert final_ids.index(3) < final_ids.index(1)


def test_daemon_prewarm_standby_records_standby_state(tmp_path: Path, monkeypatch):
    seen_standby: list[bool] = []
    prewarm_done = threading.Event()
    replies: list[dict] = []

    def fake_ensure_loaded(dev=None, *, standby=False):
        seen_standby.append(bool(standby))
        prewarm_done.set()
        return (None, None, "cuda")

    monkeypatch.setattr(daemon_mod, "_reply", replies.append)
    monkeypatch.setattr(daemon_mod.embedding, "ensure_loaded", fake_ensure_loaded)
    monkeypatch.setattr(daemon_mod.embedding, "unload_model", lambda: False)
    monkeypatch.setattr(daemon_mod.embedding, "is_model_loaded", lambda: True)

    req_lines = [
        json.dumps({"id": 1, "action": "status"}) + "\n",
        json.dumps({"id": 2, "action": "shutdown"}) + "\n",
    ]

    class _StatusStdin:
        def __init__(self):
            self._idx = 0

        def readline(self) -> str:
            if self._idx == 0:
                assert prewarm_done.wait(timeout=3.0)
                time.sleep(0.02)
            if self._idx >= len(req_lines):
                return ""
            line = req_lines[self._idx]
            self._idx += 1
            return line

    monkeypatch.setattr(daemon_mod.sys, "stdin", _StatusStdin())
    daemon_mod.run_daemon(root=tmp_path, device="cuda", idle_seconds=0, prewarm_standby=True)

    assert seen_standby == [True]
    status_reply = next(r for r in replies if r.get("id") == 1)
    assert status_reply["standby"] is True


def _hooked_stdin(reqs: list[dict], before_read=None):
    lines = [json.dumps(r) + "\n" for r in reqs]
    idx = 0

    def readline() -> str:
        nonlocal idx
        if before_read:
            before_read(idx)
        if idx >= len(lines):
            return ""
        line = lines[idx]
        idx += 1
        return line

    return type("_Stdin", (), {"readline": staticmethod(readline)})()


def test_daemon_standby_rejects_while_search_in_flight(tmp_path: Path, monkeypatch):
    search_started, release_search, search_done = threading.Event(), threading.Event(), threading.Event()
    standby_calls, replies, replies_lock = 0, [], threading.Lock()

    def fake_reply(data: dict) -> None:
        with replies_lock:
            replies.append(data)
            if data.get("id") == 1 and data.get("status") == "ok":
                search_done.set()

    def fake_search(_req, _root, _device):
        search_started.set()
        assert release_search.wait(timeout=3.0)
        return {"status": "ok", "results": []}

    def fake_standby() -> bool:
        nonlocal standby_calls
        standby_calls += 1
        return True

    monkeypatch.setattr(daemon_mod, "_reply", fake_reply)
    monkeypatch.setattr(daemon_mod, "_search", fake_search)
    monkeypatch.setattr(daemon_mod.embedding, "ensure_loaded", lambda dev=None, *, standby=False: (None, None, "cuda"))
    monkeypatch.setattr(daemon_mod.embedding, "standby_model", fake_standby)
    monkeypatch.setattr(daemon_mod.embedding, "unload_model", lambda: False)
    monkeypatch.setattr(daemon_mod.embedding, "is_model_loaded", lambda: True)

    def before_read(i: int) -> None:
        if i == 1:
            assert search_started.wait(timeout=3.0)
        elif i == 2:
            release_search.set()
            assert search_done.wait(timeout=3.0)

    reqs = [
        {"id": 1, "action": "search", "query": "rain", "databases": ["db.scoutdb"]},
        {"id": 2, "action": "standby"},
        {"id": 3, "action": "standby"},
        {"id": 4, "action": "status"},
        {"id": 5, "action": "shutdown"},
    ]
    monkeypatch.setattr(daemon_mod.sys, "stdin", _hooked_stdin(reqs, before_read))
    daemon_mod.run_daemon(root=tmp_path, device="cuda", idle_seconds=0)

    by_id = {r["id"]: r for r in replies if "id" in r and r.get("status") != "progress"}
    assert by_id[2]["state"] == "busy"
    assert by_id[3]["state"] == "standby"
    assert by_id[4]["standby"] is True and standby_calls == 1


def test_daemon_standby_false_does_not_mark_in_standby_or_loop_idle(tmp_path: Path, monkeypatch):
    replies, calls, calls_at_idle, idle_fired = [], 0, 0, threading.Event()

    def fake_standby() -> bool:
        nonlocal calls
        calls += 1
        if calls >= 2:
            idle_fired.set()
        return False

    monkeypatch.setattr(daemon_mod, "_IDLE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(daemon_mod, "_reply", replies.append)
    monkeypatch.setattr(daemon_mod.embedding, "ensure_loaded", lambda dev=None, *, standby=False: (None, None, "cpu"))
    monkeypatch.setattr(daemon_mod.embedding, "standby_model", fake_standby)
    monkeypatch.setattr(daemon_mod.embedding, "unload_model", lambda: False)
    monkeypatch.setattr(daemon_mod.embedding, "is_model_loaded", lambda: True)

    def before_read(i: int) -> None:
        nonlocal calls_at_idle
        if i == 2:
            assert idle_fired.wait(timeout=1.0)
            calls_at_idle = calls
            time.sleep(0.05)

    reqs = [{"id": 1, "action": "standby"}, {"id": 2, "action": "status"}, {"id": 3, "action": "shutdown"}]
    monkeypatch.setattr(daemon_mod.sys, "stdin", _hooked_stdin(reqs, before_read))
    daemon_mod.run_daemon(root=tmp_path, device="cpu", idle_seconds=0.01)

    by_id = {r["id"]: r for r in replies if "id" in r}
    assert by_id[1]["state"] == "active" and by_id[2]["standby"] is False
    # idle checker must not keep calling standby_model() on subsequent poll ticks
    assert calls == calls_at_idle
