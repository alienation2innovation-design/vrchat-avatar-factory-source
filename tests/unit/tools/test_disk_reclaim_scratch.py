"""The narrow reclaim deletes ONLY validated scratch exports and old pytest temp, re-validated at deletion time.  Temporary fixtures only: nothing real is deleted."""
import io
import json
import os
import subprocess
import tarfile
import time

import pytest

from tools import disk_reclaim_scratch as R

OLD = time.time() - 3 * 86400


def _age(root, when=OLD):
    for d, _, fs in os.walk(root):
        for f in fs:
            os.utime(os.path.join(d, f), (when, when))
        os.utime(d, (when, when))


def _pytest_dir(temp, name, age=OLD):
    d = temp / name; (d / "sub").mkdir(parents=True); (d / "sub" / "f.txt").write_bytes(b"temp data")
    if age:
        _age(d, age)
    return d


@pytest.fixture
def world(tmp_path):
    temp = tmp_path / "Temp"; temp.mkdir()
    files = {"a.txt": b"alpha\n", "dir/b.bin": b"\x00\x01beta"}
    tree = {k: R.blob_sha(v) for k, v in files.items()}
    export = temp / "export_dir"
    for k, v in files.items():
        (export / k).parent.mkdir(parents=True, exist_ok=True); (export / k).write_bytes(v)
    tar = temp / "export.tar"
    with tarfile.open(tar, "w") as tf:
        for k, v in files.items():
            ti = tarfile.TarInfo(k); ti.size = len(v); tf.addfile(ti, io.BytesIO(v))
    return {"temp": temp, "tree": tree, "export": export, "tar": tar, "exports": {str(export): "c0ffee", str(tar): "c0ffee"}}


def _plan(w, **kw):
    orig = R.commit_tree
    R.commit_tree = lambda repo, commit: w["tree"]
    try:
        return R.plan(temp_root=w["temp"], exports=kw.pop("exports", w["exports"]), repo="unused", processes=kw.pop("processes", []), **kw)
    finally:
        R.commit_tree = orig


def _apply(w, man, yes, **kw):
    orig = R.commit_tree
    R.commit_tree = lambda repo, commit: w["tree"]
    try:
        return R.apply(man, yes=yes, processes=kw.pop("processes", []), repo="unused", **kw)
    finally:
        R.commit_tree = orig


def test_scope_is_exports_and_old_pytest_temp_only(world):
    t = world["temp"]
    old = _pytest_dir(t, "pytest-af-oldone")
    _pytest_dir(t, "pytest-af-fresh", age=None)                          # written just now: possibly a running session
    (t / "z4m_COPY_DIAGNOSTIC_19144_autosave.blend").write_bytes(b"autosave"); _age(t / "z4m_COPY_DIAGNOSTIC_19144_autosave.blend")
    (t / "pv-1234.view.blend").write_bytes(b"preview"); (t / "lordz-scratch").mkdir(); (t / "lordz-scratch" / "x").write_bytes(b"x"); _age(t / "lordz-scratch")
    man = _plan(world)
    listed = {os.path.basename(e["path"]) for e in man["entries"]}
    assert listed == {"export_dir", "export.tar", "pytest-af-oldone"}
    assert {e["class"] for e in man["entries"]} == {R.CLASS_A, R.CLASS_B}
    assert any("24 hours" in r["why_not_listed"] for r in man["considered_and_not_listed"])
    res = _apply(world, man, yes=False)
    assert res["would_delete"] == 3 and old.exists() and world["export"].exists()          # a dry run deletes nothing
    res = _apply(world, man, yes=True)
    assert res["deleted"] == 3 and not old.exists() and not world["export"].exists() and not world["tar"].exists()
    for keep in ("pytest-af-fresh", "z4m_COPY_DIAGNOSTIC_19144_autosave.blend", "pv-1234.view.blend", "lordz-scratch"):
        assert (t / keep).exists()                                       # autosaves, previews and anything else are never touched


def test_an_export_with_one_file_the_commit_does_not_have_is_not_listed(world):
    (world["export"] / "notes-i-wrote.txt").write_bytes(b"unique work")
    man = _plan(world)
    assert str(world["export"]) not in {e["path"] for e in man["entries"]}
    assert any("not in the commit" in r["why_not_listed"] for r in man["considered_and_not_listed"])


def test_an_export_whose_file_differs_from_the_commit_is_not_listed(world):
    (world["export"] / "a.txt").write_bytes(b"edited\n")
    assert any("differs from the commit" in r["why_not_listed"] for r in _plan(world)["considered_and_not_listed"])


def test_content_changed_after_the_list_was_made_is_skipped(world):
    old = _pytest_dir(world["temp"], "pytest-af-oldone")
    man = _plan(world)
    (old / "sub" / "new.txt").write_bytes(b"appeared later"); _age(old)
    (world["export"] / "a.txt").write_bytes(b"alpha\n")                   # same bytes, new time: the fingerprint still changes
    res = _apply(world, man, yes=True)
    skipped = {os.path.basename(s["path"]): s["why"] for s in res["skipped"]}
    assert "pytest-af-oldone" in skipped and "export_dir" in skipped and old.exists() and world["export"].exists()
    assert not world["tar"].exists()                                      # the untouched entry is still handled


def test_an_entry_that_became_active_is_skipped(world):
    old = _pytest_dir(world["temp"], "pytest-af-oldone")
    man = _plan(world)
    res = _apply(world, man, yes=True, processes=["python -m pytest --basetemp C:\\\\Temp\\\\pytest-af-oldone"], now=time.time())
    assert old.exists() and any("running process" in s["why"] for s in res["skipped"])
    older = _pytest_dir(world["temp"], "pytest-af-second")
    man2 = _plan(world)
    (older / "sub" / "f.txt").write_bytes(b"temp data"); os.utime(older / "sub" / "f.txt", None)       # touched now
    res2 = _apply(world, man2, yes=True)
    assert older.exists() and any("pytest-af-second" in s["path"] for s in res2["skipped"])


def test_unknown_entries_and_other_classes_in_a_manifest_are_refused(world):
    t = world["temp"]
    auto = t / "x_123_autosave.blend"; auto.write_bytes(b"a"); _age(auto)
    man = _plan(world)
    man["entries"] += [{"class": "C_blender_autosave_of_ended_sessions", "path": str(auto), "fingerprint": "x", "resolved": str(auto)},
                       {"class": R.CLASS_B, "path": str(t / "not-pytest"), "fingerprint": "x", "resolved": "x"},
                       {"class": R.CLASS_A, "path": str(auto), "fingerprint": "x", "resolved": str(auto)}]
    (t / "not-pytest").mkdir()
    res = _apply(world, man, yes=True)
    assert auto.exists() and (t / "not-pytest").exists() and len(res["skipped"]) == 3


def test_a_path_that_escapes_through_a_junction_or_link_is_refused(world, tmp_path):
    t = world["temp"]
    precious = tmp_path / "precious"; precious.mkdir(); (precious / "candidate.blend").write_bytes(b"do not delete"); _age(precious)
    linked = _pytest_dir(t, "pytest-af-haslink")
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(linked / "sub" / "jump"), str(precious)], capture_output=True).returncode == 0
    top = t / "pytest-af-islink"
    made_top = subprocess.run(["cmd", "/c", "mklink", "/J", str(top), str(precious)], capture_output=True).returncode == 0
    if not (made and made_top):
        pytest.skip("junctions cannot be created on this host")
    _age(linked)
    man = _plan(world)
    listed = {os.path.basename(e["path"]) for e in man["entries"]}
    assert "pytest-af-haslink" not in listed and "pytest-af-islink" not in listed
    forged = dict(man, entries=man["entries"] + [{"class": R.CLASS_B, "path": str(linked), "fingerprint": "x", "resolved": str(linked)}, {"class": R.CLASS_B, "path": str(top), "fingerprint": "x", "resolved": str(top)}])
    _apply(world, forged, yes=True)
    assert (precious / "candidate.blend").read_bytes() == b"do not delete" and linked.exists()
    with pytest.raises(R.Refused):
        R.remove_tree(linked)                                             # even the deletion routine itself stops at the junction
    assert (precious / "candidate.blend").exists()


def test_the_command_line_refuses_a_manifest_that_is_not_the_approved_one(world, tmp_path, capsys):
    man = _plan(world); mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(man))
    assert R.main(["apply", "--manifest", str(mp), "--manifest-sha256", "0" * 64, "--yes"]) == 2
    assert world["export"].exists() and "not the approved manifest" in capsys.readouterr().out


def test_an_export_that_a_process_names_is_skipped_and_the_inactive_control_passes(world):
    man = _plan(world)
    busy = _apply(world, man, yes=True, processes=["python analyse.py \"%s\"" % (world["export"] / "dir" / "b.bin")])      # a FILE INSIDE the export
    assert world["export"].exists() and any("export_dir" in s["path"] and "running process" in s["why"] for s in busy["skipped"])
    assert not world["tar"].exists()                                      # the export nobody names is the passing control in the same run
    man2 = _plan(world)
    assert _apply(world, man2, yes=True)["deleted"] == 1 and not world["export"].exists()           # inactive now: removed


def test_activity_that_begins_during_validation_is_seen_before_removal(world, monkeypatch):
    old = _pytest_dir(world["temp"], "pytest-af-oldone")
    control = _pytest_dir(world["temp"], "pytest-af-control")
    man = _plan(world)
    state = {"validated_exports": 0, "looks": 0}
    real = R.validate

    def slow_validate(entry, **kw):                                       # stands for the minutes a large export takes to hash
        rec = real(entry, **kw)
        if entry["class"] == R.CLASS_A:
            state["validated_exports"] += 1
        return rec

    def rows():                                                           # a test run starts in the old folder once the exports have been validated
        state["looks"] += 1
        return ["python -m pytest --basetemp %s" % old] if state["validated_exports"] else []

    monkeypatch.setattr(R, "validate", slow_validate)
    res = _apply(world, man, yes=True, processes=rows)
    assert old.exists() and any("pytest-af-oldone" in s["path"] and "running process" in s["why"] for s in res["skipped"])
    assert not control.exists()                                           # the folder nobody started using is still removed
    assert state["looks"] >= len(man["entries"])                          # a fresh look for every entry, not one snapshot for the run


def test_activity_that_cannot_be_established_skips_the_entry(world):
    old = _pytest_dir(world["temp"], "pytest-af-oldone")
    man = _plan(world)

    def unreadable():
        raise R.Refused("the process list could not be read")

    res = _apply(world, man, yes=True, processes=unreadable)
    assert res["deleted"] == 0 and len(res["skipped"]) == len(man["entries"]) and all("cannot be established" in s["why"] for s in res["skipped"])
    assert old.exists() and world["export"].exists() and world["tar"].exists()
    assert _plan(world, processes=unreadable)["entries"] == []            # and nothing is LISTED while activity is unknown


def test_the_tool_does_not_mistake_its_own_invocation_for_activity(world):
    me = os.getpid()
    rows = [(me, 4242, "python -m tools.disk_reclaim_scratch plan --export %s=c0ffee" % world["export"]), (4242, 1, "bash -c \"python -m tools.disk_reclaim_scratch plan --export %s=c0ffee\"" % world["export"]),
            (777, 1, "notepad unrelated.txt")]
    assert R.activity_problem(world["export"], rows) is None              # its own command line and the shell that started it
    rows.append((888, 1, "python other.py %s" % (world["export"] / "a.txt")))
    assert "process 888" in R.activity_problem(world["export"], rows)     # anybody else naming it counts
