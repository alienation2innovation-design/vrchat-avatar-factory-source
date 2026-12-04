"""Every save through the sanctioned blend writer records what the saved file reads from outside itself, bound to the saved bytes; and the retention job finds the
test temp trees the test configuration actually creates.  No Blender: a stand-in for the `bpy` data the functions read."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from factory.avatar import candidate_dependencies as CD
from factory.supervisor import blendwriter as BW


def _bpy(images=(), libraries=()):
    return SimpleNamespace(data=SimpleNamespace(images=list(images), libraries=list(libraries)), path=SimpleNamespace(abspath=lambda p: p))


def _img(name, path, packed=False, source="FILE"):
    return SimpleNamespace(name=name, filepath=str(path), packed_file=object() if packed else None, source=source)


def test_references_list_files_and_libraries_and_mark_packed(tmp_path):
    a, b, lib = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "lib.blend"
    for p in (a, b, lib):
        p.write_bytes(b"x")
    rows = BW.saved_file_references(_bpy([_img("A", a), _img("B", b, packed=True), _img("Render Result", "", source="VIEWER"), _img("Gen", "", source="GENERATED")],
                                         [SimpleNamespace(name="L", filepath=str(lib))]))
    assert rows == [["A", str(a.resolve()), False], ["B", str(b.resolve()), True], ["L", str(lib.resolve()), False]]


def test_inventory_binds_every_external_file_to_the_saved_bytes(tmp_path):
    out = tmp_path / "stage" / "cand i006.blend"; out.parent.mkdir(); out.write_bytes(b"BLENDER saved")
    tex = tmp_path / "shared" / "albedo.png"; tex.parent.mkdir(); tex.write_bytes(b"albedo")
    rec = BW.file_inventory(out, [["albedo", str(tex), False]])
    assert rec["state"] == "WRITTEN" and rec["self_contained"] is False and rec["external_references"] == 1
    man = json.loads(Path(rec["manifest"]["path"]).read_text())
    assert man["candidate_sha256"] == CD.sha256_file(out) and CD.verify(man) == []
    assert [CD.kind_of(e) for e in man["dependencies"]] == [CD.SHARED]
    assert rec["declaration"]["candidate_sha256"] == CD.sha256_file(out)
    tex.write_bytes(b"changed afterwards")                              # the bound texture changes: the manifest no longer verifies
    assert any("no longer matches" in p for p in CD.verify(man))


def test_a_file_with_no_external_reference_gets_the_explicit_self_contained_form(tmp_path):
    out = tmp_path / "cand.blend"; out.write_bytes(b"BLENDER saved")
    rec = BW.file_inventory(out, [["packed", str(tmp_path / "gone.png"), True]])
    assert rec["state"] == "WRITTEN" and rec["self_contained"] is True and rec["external_references"] == 0
    refs = json.loads(Path(rec["saved_file_references"]["path"]).read_text())
    assert refs["candidate_sha256"] == CD.sha256_file(out)


def test_an_inventory_that_cannot_be_made_is_reported_failed_never_assumed_empty(tmp_path):
    out = tmp_path / "cand.blend"; out.write_bytes(b"BLENDER saved")
    rec = BW.file_inventory(out, [["missing", str(tmp_path / "not-there.png"), False]])
    assert rec["state"] == "FAILED" and "self_contained" not in rec
    assert not (tmp_path / "dependencies" / "cand" / "MANIFEST.json").exists()


def test_retention_finds_the_test_temp_trees_the_configuration_creates(tmp_path, monkeypatch):
    from tools import retain
    monkeypatch.setattr(retain.tempfile, "gettempdir", lambda: str(tmp_path))
    old, fresh, other = tmp_path / "pytest-af-old", tmp_path / "pytest-af-fresh", tmp_path / "pytest-of-user"
    for d in (old, fresh, other):
        d.mkdir(); (d / "f").write_bytes(b"x")
    now = time.time()
    for d in (old, other):
        os.utime(d, (now - 3 * 86400, now - 3 * 86400))
    got = {p.name for p in retain.scratch_dirs(now, scratch_root=tmp_path / "none")}
    assert got == {"pytest-af-old", "pytest-of-user"}                    # the fresh tree of a running session is never listed
