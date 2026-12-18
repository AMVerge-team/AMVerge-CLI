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
