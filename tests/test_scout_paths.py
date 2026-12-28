import json
from pathlib import Path
import tempfile
import pytest
from typer.testing import CliRunner

from amverge.commands.scenescout.scout import scout
from amverge.core.scenescout.paths import looks_like_path, db_path, resolve_db_path
from amverge.core.scenescout import db as scoutdb
from amverge.core.scenescout.indexing import generate_missing_thumbnails


def test_looks_like_path_handles_path_and_str():
    assert looks_like_path("test.scoutdb")
    assert looks_like_path(Path("test.scoutdb"))
    assert looks_like_path("folder/my_db.scoutdb")
    assert looks_like_path(Path("folder/my_db.scoutdb"))
    assert looks_like_path("/abs/path/my_db.sqlite")
    assert looks_like_path("~/dbs/my_db.db")
    assert looks_like_path("./local.scoutdb")
    assert not looks_like_path("simple_name")
    assert not looks_like_path(Path("simple_name"))
    assert not looks_like_path("Fate/stay night")
    assert not looks_like_path("../escape")
    assert not looks_like_path("../escape.scoutdb")
    assert not looks_like_path("./../escape.scoutdb")


def test_resolve_db_path_resolution():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        created = scoutdb.create_database("sample", root=root)
        assert created.is_file()

        assert scoutdb.resolve_db_path(created) == created
        assert scoutdb.resolve_db_path(str(created)) == created
        assert scoutdb.resolve_db_path("sample", root=root) == created
        assert resolve_db_path(created) == created


def test_generate_missing_thumbnails_empty_db():
    with tempfile.TemporaryDirectory() as td:
        created = scoutdb.create_database("sample", root=Path(td))
        count = generate_missing_thumbnails(created)
        assert count == 0


def test_remove_video_by_id_and_filepath():
    with tempfile.TemporaryDirectory() as td:
        created = scoutdb.create_database("sample", root=Path(td))
        vid1 = scoutdb.upsert_video(created, "C:/videos/vid1.mp4", 123456.0, "completed")
        scoutdb.insert_scenes(
            created,
            vid1,
            [
                (0, 0, 1000, b"emb0", b"thumb0"),
                (1, 1000, 2000, b"emb1", b"thumb1"),
            ],
        )

        vid2 = scoutdb.upsert_video(created, "C:/videos/vid2.mp4", 123457.0, "completed")
        scoutdb.insert_scenes(
            created,
            vid2,
            [
                (0, 0, 1500, b"emb2", b"thumb2"),
            ],
        )

        info = scoutdb.database_info(created)
        assert info.video_count == 2
        assert info.scene_count == 3

        removed1 = scoutdb.remove_video(created, video_id=vid1)
        assert removed1 is True

        info = scoutdb.database_info(created)
        assert info.video_count == 1
        assert info.scene_count == 1

        with scoutdb.connect(created) as conn:
            scenes = conn.execute("SELECT COUNT(*) FROM scenes WHERE video_id = ?", (vid1,)).fetchone()[0]
            assert scenes == 0

        removed2 = scoutdb.remove_video(created, filepath="C:/videos/vid2.mp4")
        assert removed2 is True

        info = scoutdb.database_info(created)
        assert info.video_count == 0
        assert info.scene_count == 0

        assert scoutdb.remove_video(created, video_id=9999) is False


def test_db_path_rejects_arbitrary_non_db_files(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("do not delete", encoding="utf-8")
    symlink_db = tmp_path / "evil.scoutdb"
    symlink_db.symlink_to(secret)

    for fn, bad in (
        (db_path, str(secret)),
        (db_path, secret),
        (resolve_db_path, str(secret)),
        (db_path, "./notes.txt"),
        (db_path, str(symlink_db)),
    ):
        with pytest.raises(ValueError):
            fn(bad)

    for ext in (".scoutdb", ".db", ".scdb", ".sqlite", ".sqlite3"):
        ext_path = tmp_path / f"external{ext}"
        assert db_path(str(ext_path)) == ext_path.resolve()


def test_db_path_blocks_traversal_and_sanitizes_slash_names(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    outside_db = scoutdb.create_database(tmp_path / "escape.scoutdb")
    outside_txt = tmp_path / "escape"
    outside_txt.write_text("outside", encoding="utf-8")

    for bad in (
        "../escape",
        "..\\escape",
        "../escape.scoutdb",
        "..\\escape.scoutdb",
        "./../escape.scoutdb",
        "../shared/anime.scoutdb",
        "sub/../other.scoutdb",
    ):
        with pytest.raises(ValueError, match="Parent directory traversal"):
            db_path(bad, root=root)
        with pytest.raises(ValueError, match="Parent directory traversal"):
            resolve_db_path(bad, root=root)
        with pytest.raises(ValueError, match="Parent directory traversal"):
            scoutdb.create_database(bad, root=root)
        with pytest.raises(ValueError, match="Parent directory traversal"):
            scoutdb.delete_database(bad, root=root)

    # no silently mangled double-suffix files created under root, and outside files untouched
    assert list(root.iterdir()) == []
    assert outside_db.is_file() and outside_txt.is_file()

    # CLI commands reject relative '..' traversal with non-zero exit & JSON error
    runner = CliRunner()
    for subcmd in ("create", "open", "delete"):
        res = runner.invoke(scout, [subcmd, "../shared/anime.scoutdb", "--root", str(root), "--json"])
        assert res.exit_code != 0
        payload = json.loads(res.output.strip())
        assert "Parent directory traversal" in payload["error"]
    assert list(root.iterdir()) == []

    # regular names with slashes or in-component double dots still sanitize cleanly
    slash_db = scoutdb.create_database("Fate/stay night", root=root)
    assert slash_db.parent == root.resolve() and slash_db.name == "Fate_stay_night.scoutdb"
    assert scoutdb.delete_database("Fate/stay night", root=root) is True
    assert not slash_db.exists()

    dots_db = scoutdb.create_database("Re..Zero", root=root)
    assert dots_db.parent == root.resolve() and dots_db.name == "Re..Zero.scoutdb"
    assert scoutdb.delete_database("Re..Zero", root=root) is True
    assert not dots_db.exists()


def test_scout_delete_refuses_non_db_and_non_sqlite_files(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    runner = CliRunner()

    secret = tmp_path / "important.txt"
    secret.write_text("keep me", encoding="utf-8")
    fake_db = tmp_path / "fake.scoutdb"
    fake_db.write_text("definitely not sqlite bytes", encoding="utf-8")

    for target, extra_args in ((secret, ["--json"]), (fake_db, [])):
        with pytest.raises(ValueError):
            scoutdb.delete_database(str(target), root=root)
        res = runner.invoke(scout, ["delete", str(target), "--root", str(root), *extra_args])
        assert res.exit_code != 0 and target.is_file()
        if extra_args:
            payload = json.loads(res.output.strip())
            assert payload["deleted"] is False and payload["error"]

    empty_db = tmp_path / "empty.scoutdb"
    empty_db.touch()
    assert scoutdb.delete_database(str(empty_db), root=root) is True and not empty_db.exists()

    real_ext = scoutdb.create_database(tmp_path / "real_ext.scoutdb")
    wal = real_ext.with_suffix(real_ext.suffix + "-wal")
    wal.write_bytes(b"wal")
    assert scoutdb.delete_database(str(real_ext), root=root) is True
    assert not real_ext.exists() and not wal.exists()
