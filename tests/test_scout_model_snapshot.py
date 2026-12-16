import pytest

from amverge.core.scenescout import embedding
from amverge.core.scenescout.embedding import (
    SceneScoutModelUnavailable,
    _emit_load_progress,
    _model_snapshot,
    subscribe_load_progress,
)


def test_complete_snapshot_loads_offline(monkeypatch, tmp_path):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert _model_snapshot(None) == str(tmp_path)
    assert calls[0]["local_files_only"] is True
    assert calls[0]["allow_patterns"] == ["*.json", "*.safetensors", "*.model", "*.jinja"]

    started = []
    assert _model_snapshot(None, on_download_progress=lambda _p: None, on_download_start=lambda: started.append(True)) == (
        str(tmp_path),
        False,
    )
    assert started == []


def test_incomplete_snapshot_is_repaired_online(monkeypatch, tmp_path):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise OSError("missing weights")
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert _model_snapshot("token") == str(tmp_path)
    assert len(calls) == 2
    assert calls[1]["local_files_only"] is False

    started = []
    assert _model_snapshot(
        "token",
        on_download_progress=lambda _p: None,
        on_download_start=lambda: started.append(True),
    ) == (str(tmp_path), True)
    assert started == [True]


def test_unavailable_snapshot_has_recovery_message(monkeypatch):
    def download(**kwargs):
        raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    with pytest.raises(SceneScoutModelUnavailable, match="Failed to download Scene Scout's SigLIP 2 model"):
        _model_snapshot(None)


def test_subscribe_load_progress_distinguishes_download_and_load_stages():
    events: list[tuple[str, int, int]] = []
    unsub = subscribe_load_progress(lambda stage, done, total: events.append((stage, done, total)))
    try:
        embedding._LAST_PROGRESS = ("loading_model", 0, 100)
        _emit_load_progress(0, stage="downloading_model", force=True)
        _emit_load_progress(45, stage="downloading_model")
        _emit_load_progress(100, stage="downloading_model")
        # Switching back to loading_model from 100 -> 32 must still emit
        _emit_load_progress(32, stage="loading_model", force=True)
        _emit_load_progress(90, stage="loading_model")
    finally:
        unsub()
        embedding._LAST_PROGRESS = ("loading_model", 0, 100)

    assert events == [
        ("downloading_model", 0, 100),
        ("downloading_model", 45, 100),
        ("downloading_model", 100, 100),
        ("loading_model", 32, 100),
        ("loading_model", 90, 100),
    ]
