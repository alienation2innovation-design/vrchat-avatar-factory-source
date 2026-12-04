import os
import time

from tools import retain


def test_ensure_floor_is_a_no_op_above_the_floor(tmp_path):
    assert retain.ensure_floor(tmp_path, free_bytes=50 * retain.GB) == {"ran": False, "free_gb": 50.0}


def test_apply_removes_only_unreferenced_view_copies_and_never_records(tmp_path):
    d = tmp_path / "builds" / "_preview" / "lord-z"
    d.mkdir(parents=True)
    (d / "pv-aaaaaaaaaaaa.view.blend").write_bytes(b"x")
    (d / "pv-aaaaaaaaaaaa.identity.json").write_text("{}")
    (d / "ledger.jsonl").write_text("")
    out = retain.apply(tmp_path)
    assert out["removed"] == 1
    assert not (d / "pv-aaaaaaaaaaaa.view.blend").exists()
    assert (d / "pv-aaaaaaaaaaaa.identity.json").exists() and (d / "ledger.jsonl").exists()


def test_scratch_dirs_only_when_older_than_a_day(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    new.mkdir()
    old.mkdir()
    t = time.time() - 3 * 86400
    os.utime(old, (t, t))
    assert [p.name for p in retain.scratch_dirs(time.time(), tmp_path)] == ["old"]
