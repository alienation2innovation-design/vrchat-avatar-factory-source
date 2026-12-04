"""Review of b7ac9fa9, R2: a snapshot and a measurement result are written ONCE.  Neither writer may replace a destination, also not one that appears between its
existence check and its publication, and neither may touch another writer's temporary file.  Disposable files only; no Blender, no avatar.

The late-arrival tests place a file at the destination at the publication boundary itself (immediately before the writer's own rename / link call), which is what a
second writer finishing first looks like.  They fail on the writers as they were at b7ac9fa9 (existence check, then os.replace) and pass on the repaired ones."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

from factory.avatar import diagnostic_envelope as DE
from factory.avatar import pose_snapshot as PS
from tools import diag_batch as DB
from tools import diag_measure as DM
from tools import diag_session_profile as PROFILE

SENTINEL = b"another writer's finished file: it must survive byte for byte"


def arrive_late(monkeypatch, dest, calls=None):
    """make `dest` appear at the publication boundary: just before the first rename / replace / link / exclusive-open that targets it"""
    dest = Path(dest)
    real = {n: getattr(os, n) for n in ("replace", "rename", "link")}
    state = {"done": False}

    def place():
        if not state["done"]:
            state["done"] = True
            dest.write_bytes(SENTINEL)

    def wrap(name):
        def f(src, dst, *a, **k):
            if Path(dst) == dest:
                if calls is not None:
                    calls.append(name)
                place()
            return real[name](src, dst, *a, **k)
        return f
    for n in real:
        monkeypatch.setattr(os, n, wrap(n))
    return state


def arrays():
    return PS.synthetic_arrays(2000, 1500)


def snapshot(tmp_path, name="a.npz", session="S1"):
    a = arrays()
    p = tmp_path / name
    return p, PS.write_snapshot(p, a, PS.synthetic_meta(a, session)), a


def leftovers(folder, dest):
    return sorted(p.name for p in Path(folder).iterdir() if p.name.startswith(Path(dest).name + ".") and p.name != Path(dest).name)


# ------------------------------------------------------------------------------------------------------------------------------------------------ the snapshot writer
def test_snapshot_normal_publication_leaves_exactly_the_destination(tmp_path):
    p, sha, a = snapshot(tmp_path)
    assert p.is_file() and PS.load_snapshot(p)[1]["session"] == "S1" and leftovers(tmp_path, p) == []
    assert sha == PS._sha_file(p)


def test_snapshot_a_destination_present_before_the_operation_is_refused_and_untouched(tmp_path):
    p = tmp_path / "a.npz"
    p.write_bytes(SENTINEL)
    a = arrays()
    with pytest.raises(FileExistsError):
        PS.write_snapshot(p, a, PS.synthetic_meta(a))
    assert p.read_bytes() == SENTINEL and leftovers(tmp_path, p) == []


def test_snapshot_a_destination_appearing_immediately_before_publication_survives_and_the_write_fails(tmp_path, monkeypatch):
    p = tmp_path / "a.npz"
    a = arrays()
    seen = []
    arrive_late(monkeypatch, p, seen)
    with pytest.raises(FileExistsError):
        PS.write_snapshot(p, a, PS.synthetic_meta(a))
    assert seen, "the writer never reached its publication call"
    assert p.read_bytes() == SENTINEL                                      # the late file is intact, byte for byte
    assert leftovers(tmp_path, p) == []                                    # the writer removed its own temporary file and nothing else


def test_snapshot_another_writers_staging_file_is_never_used_or_removed(tmp_path):
    p = tmp_path / "a.npz"
    others = [tmp_path / "a.npz.writing", tmp_path / "a.npz.staging", tmp_path / "a.npz.other-writer.staging"]
    for o in others:
        o.write_bytes(SENTINEL)
    a = arrays()
    PS.write_snapshot(p, a, PS.synthetic_meta(a))
    assert PS.load_snapshot(p)[1]["schema"] == PS.SNAPSHOT_SCHEMA
    assert all(o.read_bytes() == SENTINEL for o in others)


def test_snapshot_through_the_queue_a_late_destination_fails_the_request_and_survives(tmp_path, monkeypatch):
    w = PROFILE.build(tmp_path, 20, 2, 2)
    d, s = w["d"], dict(w["session"], opened=None)
    (d / "SESSION.json").write_text(json.dumps(s), "utf-8")
    (d / "selftest").mkdir()
    out = d / "selftest" / "run_a.npz"
    (d / "cmd" / "1799000000001.json").write_text(json.dumps({"op": "selftest", "session": s["session"], "queued_epoch": time.time(), "test": "pose_snapshot", "vertices": 2000,
                                                              "garment_vertices": 1500, "out": str(out)}), "utf-8")

    def app(c):
        a = PS.synthetic_arrays(c["vertices"], c["garment_vertices"])
        arrive_late(monkeypatch, out)
        PS.write_snapshot(c["out"], a, PS.synthetic_meta(a, c["session"]))
    text = DE.process_next(d, s, w["repo"], app)
    assert text.startswith("ERROR") and "FileExistsError" in text
    assert out.read_bytes() == SENTINEL


# ------------------------------------------------------------------------------------------------------------------------------------------------ the result writer
def test_result_normal_publication_leaves_exactly_the_destination(tmp_path):
    p, sha, _ = snapshot(tmp_path)
    r = tmp_path / "r.json"
    assert DM.measure("hands", p, r, "S1", say=lambda s: None) == 0
    assert json.loads(r.read_text())["snapshot"]["sha256"] == sha and leftovers(tmp_path, r) == [] and DM.result_problems(r, p) == []


def test_result_a_destination_present_before_the_operation_is_refused_and_untouched(tmp_path):
    p, _, _ = snapshot(tmp_path)
    r = tmp_path / "r.json"
    r.write_bytes(SENTINEL)
    assert DM.measure("hands", p, r, "S1", say=lambda s: None) == DM.RESULT_EXISTS
    assert r.read_bytes() == SENTINEL and leftovers(tmp_path, r) == []


def test_result_a_destination_appearing_immediately_before_publication_survives_and_the_measurement_fails(tmp_path, monkeypatch):
    p, _, _ = snapshot(tmp_path)
    r = tmp_path / "r.json"
    seen, said = [], []
    arrive_late(monkeypatch, r, seen)
    status = DM.measure("hands", p, r, "S1", say=said.append)
    assert seen, "the writer never reached its publication call"
    assert status == DM.RESULT_EXISTS, said
    assert r.read_bytes() == SENTINEL and leftovers(tmp_path, r) == []
    assert any("exists" in x or "appeared" in x for x in said)


def test_result_another_writers_staging_file_is_never_used_or_removed(tmp_path):
    p, _, _ = snapshot(tmp_path)
    r = tmp_path / "r.json"
    others = [tmp_path / "r.json.calculating", tmp_path / "r.json.staging"]
    for o in others:
        o.write_bytes(SENTINEL)
    assert DM.measure("hands", p, r, "S1", say=lambda s: None) == 0
    assert all(o.read_bytes() == SENTINEL for o in others) and DM.result_problems(r, p) == []


# ------------------------------------------------------------------------------------------------------------------------------------------------ the batch stops
TOY_CTL = '''import json, sys
from pathlib import Path
D = Path(__file__).resolve().parent
with open(D / "calls.jsonl", "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
print("%s -> ok" % sys.argv[1])
'''


def test_a_result_that_arrives_late_ends_the_batch_before_the_next_step_is_dispatched(tmp_path, monkeypatch):
    d = tmp_path / "session"
    (d / "steps").mkdir(parents=True)
    (d / "candidate").mkdir()
    (d / "steps" / "pose.py").write_text("x = 1\n", "utf-8")
    (d / "candidate" / "env_pose.json").write_text("{}", "utf-8")
    (d / "ctl.py").write_text(TOY_CTL, "utf-8")
    (d / "SESSION.json").write_text(json.dumps({"session": "S1", "pid": os.getpid()}), "utf-8")
    a = arrays()
    PS.write_snapshot(d / "candidate" / "snap.npz", a, PS.synthetic_meta(a, "S1"))
    ex = {"op": "exec", "step": "steps/pose.py", "args": ["a=1"], "envelope": "candidate/env_pose.json"}
    plan = {"schema": DB.PLAN_SCHEMA, "steps": [ex, {"op": "compute", "kind": "hands", "snapshot": "candidate/snap.npz", "out": "candidate/result.json", "timeout_s": 120}, dict(ex, args=["b=2"])]}
    out = d / "candidate" / "result.json"

    def computer(session_dir, step, sid):                                  # the real measuring function, in this process, with the late arrival at its publication
        arrive_late(monkeypatch, out)
        said = []
        return DM.measure(step["kind"], Path(session_dir) / step["snapshot"], Path(session_dir) / step["out"], sid, say=said.append), " ".join(said)
    got, rep = DB.run_batch(d, plan, window=lambda p: "ok", out=lambda s: None, computer=computer)
    assert got == DM.RESULT_EXISTS and rep["stopped"]["at_step"] == 1 and rep["stopped"]["steps_not_run"] == 1 and not rep["completed"]
    assert out.read_bytes() == SENTINEL
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 1 and calls[0][2] == "a=1"                        # the pose after the measurement was never requested


# ------------------------------------------------------------------------------------------------------------------------------------------------ the helper itself
def test_helper_where_hard_links_are_unavailable_the_exclusive_copy_publishes_and_still_never_replaces(tmp_path, monkeypatch):
    from factory.avatar import publish_once as PO

    def no_links(src, dst, *a, **k):
        raise OSError("hard links are not supported here")
    monkeypatch.setattr(os, "link", no_links)
    dest = tmp_path / "out.bin"
    with PO.staged(dest) as tmp:
        tmp.write_bytes(b"complete content")
    assert dest.read_bytes() == b"complete content" and leftovers(tmp_path, dest) == []
    late = tmp_path / "late.bin"
    with pytest.raises(PO.DestinationExists):
        with PO.staged(late) as tmp:
            tmp.write_bytes(b"new content")
            late.write_bytes(SENTINEL)                                     # it appears while the writer is still writing
    assert late.read_bytes() == SENTINEL and leftovers(tmp_path, late) == []


def test_helper_a_writer_that_fails_leaves_no_destination_and_only_removes_its_own_file(tmp_path):
    from factory.avatar import publish_once as PO
    dest = tmp_path / "out.bin"
    other = tmp_path / "out.bin.someone-else.staging"
    other.write_bytes(SENTINEL)
    with pytest.raises(RuntimeError):
        with PO.staged(dest) as tmp:
            tmp.write_bytes(b"half")
            raise RuntimeError("the writer broke")
    assert not dest.exists() and other.read_bytes() == SENTINEL and leftovers(tmp_path, dest) == [other.name]


def test_helper_two_reservations_for_one_destination_never_share_a_file(tmp_path):
    from factory.avatar import publish_once as PO
    a, b = PO.reserve(tmp_path / "x.npz"), PO.reserve(tmp_path / "x.npz")
    assert a != b and a.is_file() and b.is_file()
