"""A capture is bound to the tool bytes copied into Unity, not to the repository source as it is later (review 2026-11-07)."""
import hashlib
import json
from pathlib import Path

import pytest

from tools.phase import capture_tools as CT
from tools.phase import motion_suite as MS


def _sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    repo = tmp_path / "repo"; src = repo / "unity/review/AFCapture"; src.mkdir(parents=True)
    for n in MS.TOOLS:
        (src / n).write_bytes(("// v1 " + n + "\n").encode())
    builds = tmp_path / "builds"; proj = builds / "_unity/p"; (proj / "Assets/AFCapture/Editor").mkdir(parents=True)
    (proj / "Assets/AFCapture/Editor/AFOther.cs").write_bytes(b"// other\n")
    (proj / "Assets/LordZ/Model").mkdir(parents=True); (proj / "Assets/LordZ/Model/lord-z.fbx").write_bytes(b"fbx")
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"schema": "af-motion-suite/1", "out": "s", "views": ["front"], "poses": ["rest"], "transition_keys": ["rest"], "frames_per_segment": 1,
                                 "solve": {"zero_leg_twist": True, "signed_knee": False, "knee_floor_deg": 5}}))
    from factory.avatar import capture_chain as CC
    monkeypatch.setattr(CC, "assembly_identity", lambda p: {"classes": {}, "assembly_sha256": "a"})
    return repo, builds, proj, suite


def _runner(proj, during=None, loaded=None, compiled=None):
    def run(p, method, logp, args, env, candidate=None, outputs=None):
        if during:
            during()
        d = Path(args[1]); ident = loaded() if loaded else CT.installed(proj)
        disk = CT.stamp_digest(ident)
        comp = compiled(disk) if compiled else {"stamp_compiled": disk, "stamp_disk": disk, "script_compilation_failed": False}
        (d / "garment.json").write_text(json.dumps({"capture_tools_loaded": ident}))
        (d / "DONE.json").write_text(json.dumps({"status": "COMPLETED", "capture_tools_loaded": ident, **({"compiled_tools": comp} if comp is not None else {})}))
        return {"ok": True, "status": "COMPLETED"}
    return run


def test_a_source_edit_during_the_run_is_not_recorded_as_the_tool(world):
    repo, builds, proj, suite = world
    v1 = (repo / "unity/review/AFCapture/AFGarment.cs").read_bytes()
    edit = lambda: (repo / "unity/review/AFCapture/AFGarment.cs").write_bytes(b"// v2 edited while Unity ran\n")
    doc = MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, during=edit), repo=repo, log=lambda *a: None)
    assert doc["capture_tools"]["copied"]["AFGarment.cs"] == _sha(v1)
    assert doc["capture_tools"]["installed"]["AFOther.cs"] == _sha(b"// other\n")   # every compiled script is in the identity, not only the copied ones


def test_an_installed_tool_changed_during_a_job_refuses(world):
    repo, builds, proj, suite = world
    edit = lambda: (proj / "Assets/AFCapture/Editor/AFGarment.cs").write_bytes(b"// swapped\n")
    with pytest.raises(SystemExit, match="changed during job"):
        MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, during=edit), repo=repo, log=lambda *a: None)


def test_a_new_script_appearing_refuses(world):
    repo, builds, proj, suite = world
    add = lambda: (proj / "Assets/AFCapture/Editor/AFNew.cs").write_bytes(b"// new\n")
    with pytest.raises(SystemExit, match="appeared"):
        MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, during=add), repo=repo, log=lambda *a: None)


def test_a_job_that_loaded_other_bytes_refuses(world):
    repo, builds, proj, suite = world
    stale = lambda: {**CT.installed(proj), "AFGarment.cs": "0" * 64}
    with pytest.raises(SystemExit, match="loaded other tool bytes"):
        MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, loaded=stale), repo=repo, log=lambda *a: None)


def test_a_job_that_records_no_identity_refuses(world):
    repo, builds, proj, suite = world
    with pytest.raises(SystemExit, match="no capture_tools_loaded"):
        MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, loaded=lambda: {}), repo=repo, log=lambda *a: None)


def test_the_suite_is_recorded_as_read_not_as_edited_during_the_run(world):
    repo, builds, proj, suite = world
    first = suite.read_bytes()
    edit = lambda: suite.write_text(suite.read_text().replace('"out": "s"', '"out": "s", "edited": 1'))
    doc = MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, during=edit), repo=repo, log=lambda *a: None)
    assert doc["suite"]["sha256"] == _sha(first) and doc["inputs"]["driver"]


# ------------------------------------------------------------------------------------- compiled code (review 2026-11-08)
def test_install_writes_a_stamp_of_every_other_installed_script(world):
    repo, builds, proj, suite = world
    doc = MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj), repo=repo, log=lambda *a: None)
    stamp = (proj / "Assets/AFCapture/Editor" / CT.STAMP).read_text()
    assert doc["capture_tools"]["stamp"] in stamp and doc["capture_tools"]["stamp"] == CT.stamp_digest(doc["capture_tools"]["installed"])
    assert CT.STAMP in doc["capture_tools"]["installed"] and doc["compiled_tools"]["front"]["stamp_compiled"] == doc["capture_tools"]["stamp"]


def test_a_stale_assembly_that_still_reads_the_new_files_refuses(world):
    """The failed-compile case: the job hashes the new files on disk (so capture_tools_loaded matches) but runs code compiled from older bytes."""
    repo, builds, proj, suite = world
    stale = lambda disk: {"stamp_compiled": "0" * 64, "stamp_disk": disk, "script_compilation_failed": False}
    with pytest.raises(SystemExit, match="compiled from other bytes"):
        MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, compiled=stale), repo=repo, log=lambda *a: None)


def test_a_job_with_no_compiled_record_or_a_failed_compile_refuses(world):
    repo, builds, proj, suite = world
    with pytest.raises(SystemExit, match="no compiled_tools"):
        MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, compiled=lambda disk: None), repo=repo, log=lambda *a: None)
    failed = lambda disk: {"stamp_compiled": disk, "stamp_disk": disk, "script_compilation_failed": True}
    with pytest.raises(SystemExit, match="failed script compilation"):
        MS.run(suite, "p", "x.prefab", builds=builds, runner=_runner(proj, compiled=failed), repo=repo, log=lambda *a: None)
