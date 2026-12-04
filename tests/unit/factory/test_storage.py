"""Shared space accounting (factory/storage.py): concurrent reservations, restart, external writers, growth, project-aware retention and reclaim verification.
Small fixtures only: every measurement is injected; nothing here touches the real disk budget, an application or a build artifact."""
import json
import threading

import pytest

from factory import storage as S

GBf = S.GB
BUD = {"schema": "af-storage-budget/1", "volume": "C:/", "floor_gb": 20.0, "critical_gb": 5.0,
       "external": [{"id": "vrchat_cache", "path": "X:/none", "process": "VRChat", "allowance_gb": 30.0, "overshoot_gb": 5.0},
                    {"id": "windows_pagefile", "path": "X:/pagefile.sys", "growth_margin_gb": 8.0}]}


def _m(free_gb, cache_gb=0.0, vrchat=False, page_gb=36.0):
    return {"free_bytes": int(free_gb * GBf), "items": {"vrchat_cache": {"bytes": int(cache_gb * GBf), "running": vrchat}, "windows_pagefile": {"bytes": int(page_gb * GBf), "running": False}}}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "root", lambda _repo: tmp_path / "_locks" / "storage")
    return tmp_path


def test_the_floor_counts_what_other_running_jobs_reserved():
    a = S.assess(27.0, 2.5, BUD, _m(27.0, cache_gb=35.0)["items"], reserved_gb=0.0)
    assert a["ok"] and a["level"] == "EXPOSED"                                   # 27 GB free passes one job; the page file margin alone (8 GB) would put it under the floor
    b = S.assess(27.0, 2.5, BUD, _m(27.0, cache_gb=35.0)["items"], reserved_gb=8.0)
    assert not b["ok"] and "reserved by other running jobs" in b["why"]          # the same reading with 8 GB already promised to other jobs does not


def test_an_active_external_writer_refuses_a_launch_the_floor_alone_would_allow():
    idle = S.assess(40.0, 2.5, BUD, _m(40.0, cache_gb=0.0, vrchat=False)["items"])
    assert idle["ok"] and idle["level"] == "EXPOSED" and idle["numbers"]["external_total_gb"] == 43.0    # 35 GB of cache allowance + 8 GB page file margin are still to come
    live = S.assess(40.0, 2.5, BUD, _m(40.0, cache_gb=0.0, vrchat=True)["items"])
    assert not live["ok"] and "vrchat_cache is running and may still write 35.0 GB" in live["why"] and "does not protect against external writers" in live["why"]
    full = S.assess(40.0, 2.5, BUD, _m(40.0, cache_gb=35.0, vrchat=True)["items"])
    assert full["ok"]                                                            # a cache already at its allowance has nothing more to write
    assert S.assess(3.0, 0.0, BUD, _m(3.0)["items"])["level"] == "CRITICAL" and S.assess(12.0, 0.0, BUD, _m(12.0)["items"])["level"] == "LOW"
    assert S.assess(90.0, 2.5, BUD, _m(90.0)["items"])["level"] == "OK"


def test_concurrent_reservations_never_promise_the_same_space_twice(repo):
    """Eight jobs ask for 3 GB each with room for exactly two above the floor: exactly two get it, whatever the interleaving."""
    got, refused = [], []
    alive = lambda pid, started: True

    def job(i):
        try:
            got.append(S.reserve(repo, "job-%d" % i, 3.0, bud=BUD, measured=_m(26.5, cache_gb=35.0), alive=alive))
        except S.StorageRefused as e:
            refused.append(str(e))
    ts = [threading.Thread(target=job, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(got) == 2 and len(refused) == 6 and all("reserved by other running jobs" in r or "floor" in r for r in refused)
    got[0].release()
    again = S.reserve(repo, "job-late", 3.0, bud=BUD, measured=_m(26.5, cache_gb=35.0), alive=alive)     # released space is available again
    assert len(S.reservations(repo, alive=alive)["live"]) == 2
    again.release()
    got[1].release()
    assert S.reservations(repo, alive=alive)["live"] == []


def test_a_job_that_died_reserves_nothing_and_is_reported(repo):
    """Restart: the record of a dead process is STALE: it does not hold space against the next job, it is listed, and the next reservation clears it."""
    dead = S.reserve(repo, "died-mid-run", 6.0, bud=BUD, measured=_m(40.0, cache_gb=35.0), alive=lambda p, s: True, pid=111, pid_started=1.0)
    assert dead.path.is_file()
    gone = lambda pid, started: pid != 111                                       # process 111 is gone; every other owner is alive
    st = S.status(repo, measured=_m(27.0, cache_gb=35.0), alive=gone, bud=BUD)
    assert st["reservations"]["live"] == [] and [r["owner"] for r in st["reservations"]["stale"]] == ["died-mid-run"] and st["reserved_by_other_jobs_gb"] == 0.0
    nxt = S.reserve(repo, "next", 6.0, bud=BUD, measured=_m(27.0, cache_gb=35.0), alive=gone, pid=222, pid_started=1.0)        # 27 - 6 would fail if the dead job still held its 6 GB
    assert not dead.path.is_file() and nxt.path.is_file()
    with pytest.raises(S.StorageRefused, match="floor"):
        S.reserve(repo, "too-much", 9.0, bud=BUD, measured=_m(27.0, cache_gb=35.0), alive=gone)
    assert nxt.path.is_file()                                                    # a refusal changes nothing that was already reserved


def test_growth_names_what_grew_and_when_the_floor_is_reached(repo):
    S.observe(repo, _m(50.0, cache_gb=0.0, page_gb=28.0), now=1000.0)
    S.observe(repo, _m(38.0, cache_gb=8.0, page_gb=30.0), now=1000.0 + 3600)
    S.observe(repo, _m(26.0, cache_gb=16.0, page_gb=32.0), now=1000.0 + 7200)
    g = S.growth(S.history(repo), floor_gb=20.0)
    assert g["samples"] == 3 and g["free_change_gb"] == -24.0 and g["rate_gb_per_h"] == 12.0 and g["hours_to_floor"] == 0.5
    assert g["grew"] == {"vrchat_cache": 16.0, "windows_pagefile": 4.0} and g["unattributed_gb"] == 4.0          # 4 GB went somewhere no tracked item explains: said, not hidden
    assert S.growth([])["hours_to_floor"] is None
    for i in range(S.OBS_TRIM_AT + 30):                                           # the history is bounded: it cannot itself become the growth
        S.observe(repo, _m(26.0), now=9000.0 + i)
    assert len(S.history(repo)) <= S.OBS_TRIM_AT


def test_status_is_what_the_interfaces_show(repo):
    st = S.status(repo, measured=_m(24.0, cache_gb=0.0), need_gb=2.5, alive=lambda p, s: True, bud=BUD)
    assert st["schema"] == S.SCHEMA and st["level"] == "EXPOSED" and st["launch_ok_for_need"] is True and st["external"]["vrchat_cache"]["gb"] == 35.0
    assert "can still fill the disk" in st["note"] and st["growth"]["samples"] == 0
    low = S.status(repo, measured=_m(21.0), need_gb=2.5, alive=lambda p, s: True, bud=BUD)
    assert low["launch_ok_for_need"] is False and "reclaim through the retention manifest" in low["why"]


def _project(root, name, lib_files=2, held=False, rebuildable=True):
    p = root / name
    (p / "Library" / "Artifacts").mkdir(parents=True)
    for i in range(lib_files):
        (p / "Library" / "Artifacts" / ("a%d.bin" % i)).write_bytes(b"x" * 1000)
    (p / "Library" / "note.json").write_text("{}", "utf-8")
    for r in (("Assets", "Packages", "ProjectSettings") if rebuildable else ("Assets",)):
        (p / r).mkdir()
    return p


def test_retention_lists_only_superseded_and_rejected_caches_and_keeps_what_is_protected(tmp_path, monkeypatch):
    """Project-aware retention: the newest retained successor, its rollback parent and the open plan's candidate are kept; a rejected successor's cache is listed;
    a project an Editor holds, one that could not be rebuilt and one with a link are refused with their reasons; records (.json) are never listed."""
    from tools import disk_reclaim_unity_library as RL
    ship = tmp_path / "avatar-projects/p/ship"
    ship.mkdir(parents=True)
    chain = [("a1", "1" * 64, None, {}), ("a2", "2" * 64, "a1", {}), ("a3", "3" * 64, "a2", {}), ("r1", "4" * 64, "a3", {"lead_disposition": {"state": "REJECTED_NOT_RETAINED"}}),
             ("a4", "5" * 64, "a3", {}), ("old", "6" * 64, None, {}), ("broken", "7" * 64, None, {}), ("held", "8" * 64, None, {})]
    for tag, sha, prev, extra in chain:
        (ship / ("SHIP-CANDIDATE-%s.json" % tag)).write_text(json.dumps({"current_sha256": sha, "succeeds": {"tag": prev} if prev else None, **extra}), "utf-8")
    from factory.recipes import learning as L
    monkeypatch.setattr(L, "current_candidate", lambda repo, product: {"tag": "a4", "sha256": "5" * 64})
    uroot = tmp_path / "_unity"
    for tag, *_ in chain:
        _project(uroot, "p-ship-" + tag, rebuildable=(tag != "broken"))
    monkeypatch.setattr(RL, "_unity_command_lines", lambda: str(uroot / "p-ship-held").lower())
    m = S.retention_plan(tmp_path, "p", unity_root=uroot)
    assert set(m["kept"]) >= {"p-ship-a4", "p-ship-a3"} and m["rejected_successors"] == ["p-ship-r1"]
    listed = set(m["per_project"])
    assert listed == {"p-ship-a1", "p-ship-a2", "p-ship-r1", "p-ship-old"}                                          # superseded and rejected caches only
    why = {r["project"]: r["reason"] for r in m["refused"]}
    assert "kept" in why["p-ship-a4"] and "kept" in why["p-ship-a3"] and "could not be rebuilt" in why["p-ship-broken"] and "Unity Editor may hold" in why["p-ship-held"]
    assert all(e["path"].endswith(".bin") for e in m["delete"]) and m["totals"]["delete_files"] == 8                # the small .json record stays behind
    assert "PERSON runs" in m["run"]
    for e in m["delete"]:                                                                                          # nothing was deleted by planning
        assert (tmp_path / e["path"]).exists() or __import__("os").path.exists(e["path"])


def test_a_unity_process_query_that_fails_refuses_every_project_instead_of_reading_as_no_editor(tmp_path, monkeypatch):
    """C1 revalidation 2026-11-13: a failed process query (non-zero exit, or an exception) is UNKNOWN, and unknown ownership refuses; a query that answers with no Editor lists."""
    import subprocess
    from types import SimpleNamespace
    from tools import disk_reclaim_unity_library as RL
    uroot = tmp_path / "_unity"
    _project(uroot, "p-ship-old")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="access denied"))
    m = RL.plan(["p-ship-old"], set(), uroot)
    assert m["delete"] == [] and "process list was unreadable" in m["refused"][0]["reason"]

    def boom(*a, **k):
        raise OSError("powershell is not available")
    monkeypatch.setattr(subprocess, "run", boom)
    assert RL.plan(["p-ship-old"], set(), uroot)["delete"] == []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=RL.QUERY_OK + "\n", stderr=""))   # control: the enumeration completed, no Editor
    assert RL.plan(["p-ship-old"], set(), uroot)["totals"]["delete_files"] == 2


@pytest.mark.parametrize("rc, out, err, expected", [
    (0, "", "", None),                                                                       # C1-R1: exit 0 with empty output is NOT an answer (it used to mean "no Editor")
    (0, "", "Get-CimInstance : Access denied", None),                                        # C1-R1: a non-terminating error, exit 0
    (0, "AF-PROCESS-QUERY-OK\n", "Get-CimInstance : Access denied", None),                   # the marker beside an error (the revalidation script's gap) is still unknown
    (0, "4242|Unity.exe|C:\\u\\Unity.exe -projectPath C:\\x\n", "", None),                   # rows without the success marker
    (0, "AF-PROCESS-QUERY-OK\n4242|Unity.exe|x\n", "", None),                                # the marker is not the last line
    (0, "garbage\nAF-PROCESS-QUERY-OK\n", "", None),                                         # a row that is not pid|name|command line
    (3, "", "AF-PROCESS-QUERY-FAILED: boom", None),                                          # the script's own explicit failure
    (1, "AF-PROCESS-QUERY-OK\n", "", None),                                                  # non-zero exit, whatever was printed
    (0, "AF-PROCESS-QUERY-OK\n", "", []),                                                    # control: completed, nothing matched
    (0, "\r\nAF-PROCESS-QUERY-OK\r\n\r\n", "  \n", []),                                     # control: blank lines and whitespace only
    (0, "4242|Unity.exe|C:\\u\\Unity.exe -projectPath C:\\x\nAF-PROCESS-QUERY-OK\n", "", [(4242, "Unity.exe", "C:\\u\\Unity.exe -projectPath C:\\x")]),   # control: occupied
    (0, "7|Unity.exe|\nAF-PROCESS-QUERY-OK\n", "", [(7, "Unity.exe", "")]),                  # a process whose command line cannot be read is reported as such
], ids=["empty-exit-0", "error-exit-0", "marker-with-error", "no-marker", "marker-not-last", "malformed-row", "explicit-failure", "nonzero-exit", "ok-empty", "ok-blank-lines",
        "ok-occupied", "ok-unreadable-command-line"])
def test_c1r1_a_process_query_is_an_answer_only_with_its_success_marker_and_a_clean_error_stream(rc, out, err, expected):
    from tools import disk_reclaim_unity_library as RL
    assert RL.read_process_query(rc, out, err) == expected


def _plan_with(monkeypatch, tmp_path, rc, out, err):
    import subprocess
    from types import SimpleNamespace
    from tools import disk_reclaim_unity_library as RL
    uroot = tmp_path / "_unity"
    if not (uroot / "p-ship-old").exists():
        _project(uroot, "p-ship-old")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=rc, stdout=out.replace("<P>", str(uroot / "p-ship-old")), stderr=err))
    return RL.plan(["p-ship-old"], set(), uroot)


def test_c1r1_the_planner_refuses_on_an_error_that_exits_zero_and_lists_only_on_a_completed_enumeration(tmp_path, monkeypatch):
    for rc, out, err in [(0, "", ""), (0, "", "Get-CimInstance : Access denied"), (0, "AF-PROCESS-QUERY-OK\n", "Get-CimInstance : Access denied"),
                         (0, "9|Unity.exe|\nAF-PROCESS-QUERY-OK\n", "")]:                                           # the last: an Editor runs, which project it holds is unknown
        m = _plan_with(monkeypatch, tmp_path, rc, out, err)
        assert m["delete"] == [] and "process list was unreadable" in m["refused"][0]["reason"], (rc, out, err)
    m = _plan_with(monkeypatch, tmp_path, 0, "9|Unity.exe|C:\\u\\Unity.exe -projectPath <P>\nAF-PROCESS-QUERY-OK\n", "")      # control: occupied by this project
    assert m["delete"] == [] and "Unity Editor may hold" in m["refused"][0]["reason"]
    m = _plan_with(monkeypatch, tmp_path, 0, "9|Unity.exe|C:\\u\\Unity.exe -projectPath C:\\another\nAF-PROCESS-QUERY-OK\n", "")   # control: an Editor on another project
    assert m["totals"]["delete_files"] == 2
    m = _plan_with(monkeypatch, tmp_path, 0, "AF-PROCESS-QUERY-OK\n", "")                                             # control: completed and empty
    assert m["totals"]["delete_files"] == 2 and m["refused"] == []


TOY_ERROR = "function Get-CimInstance { Write-Error 'toy: access denied' }; "                                         # what Codex reproduced: a NON-terminating error
TOY_ERROR_ADVANCED = "function Get-CimInstance { [CmdletBinding()] param([Parameter(Position=0)]$ClassName) Write-Error 'toy: access denied' }; "
TOY_THROW = "function Get-CimInstance { throw 'toy: provider failure' }; "
TOY_EMPTY = "function Get-CimInstance { }; "
TOY_OCCUPIED = ("function Get-CimInstance { [pscustomobject]@{ProcessId=4242; Name='Unity.exe'; CommandLine='C:\\u\\Unity.exe -projectPath C:\\toy\\p-ship-old'}; "
                "[pscustomobject]@{ProcessId=7; Name='notepad.exe'; CommandLine='notepad'} }; ")


@pytest.mark.skipif(__import__("os").name != "nt" or __import__("shutil").which("powershell") is None, reason="needs Windows PowerShell")
@pytest.mark.parametrize("prelude, expected", [(TOY_ERROR, None), (TOY_ERROR_ADVANCED, None), (TOY_THROW, None), (TOY_EMPTY, []),
                                               (TOY_OCCUPIED, [(4242, "Unity.exe", "C:\\u\\Unity.exe -projectPath C:\\toy\\p-ship-old")])],
                         ids=["nonterminating-error", "nonterminating-error-advanced-function", "terminating-error", "completed-empty", "completed-occupied"])
def test_c1r1_actual_powershell_a_failed_enumeration_is_an_explicit_failure_never_an_empty_answer(prelude, expected):
    """the real query text in real Windows PowerShell, with a TOY Get-CimInstance defined in front of it (no real process query, no application)"""
    import subprocess
    from tools import disk_reclaim_unity_library as RL
    assert RL.query_processes("^Unity", prelude=prelude) == expected
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", prelude + RL.process_query_script("^Unity")], capture_output=True, text=True, timeout=120)
    if expected is None:
        assert r.returncode == 3 and RL.QUERY_FAILED in r.stderr and RL.QUERY_OK not in r.stdout                      # explicit failure; the success marker was never written
    else:
        assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == RL.QUERY_OK and not r.stderr.strip()


@pytest.mark.skipif(__import__("os").name != "nt" or __import__("shutil").which("powershell") is None, reason="needs Windows PowerShell")
def test_c1r1_actual_powershell_through_the_planner(tmp_path, monkeypatch):
    """the real planner, the real PowerShell, a toy enumeration and a disposable cache: the error refuses, the completed empty enumeration lists"""
    from tools import disk_reclaim_unity_library as RL
    uroot = tmp_path / "_unity"
    _project(uroot, "p-ship-old")
    real = RL.query_processes
    for prelude, listed in [(TOY_ERROR, 0), (TOY_THROW, 0), (TOY_EMPTY, 2)]:
        monkeypatch.setattr(RL, "query_processes", lambda rx, _p=prelude, **k: real(rx, prelude=_p))
        m = RL.plan(["p-ship-old"], set(), uroot)
        assert m["totals"]["delete_files"] == listed and bool(m["refused"]) == (listed == 0), prelude


def test_an_interrupted_reclaim_is_measured_as_incomplete_and_can_be_finished(tmp_path):
    files = []
    for i in range(5):
        f = tmp_path / ("f%d.bin" % i)
        f.write_bytes(b"x" * 100)
        files.append({"path": str(f), "bytes": 100})
    man = {"delete": files}
    assert S.verify_reclaim(man, free_bytes=10 * GBf)["gone"] == 0
    for f in files[:3]:                                                          # the cleanup was interrupted after three files
        __import__("os").remove(f["path"])
    rec = S.verify_reclaim(man, free_bytes=10 * GBf)
    assert rec["complete"] is False and rec["gone"] == 3 and rec["remaining"] == 2 and len(rec["first_remaining"]) == 2 and rec["free_gb_now"] == 10.0
    for f in files[3:]:
        __import__("os").remove(f["path"])
    assert S.verify_reclaim(man, free_bytes=10 * GBf)["complete"] is True


def test_whole_project_reclaim_keeps_the_live_succession_and_lists_only_what_is_recoverable(tmp_path, monkeypatch):
    """The whole-folder planner used to take "current" from the stopped mission ledger and keep nothing else.  Now: kept = newest retained successor, its
    rollback parent, the plan's source, frozen/base projects, the current preview and anything an Editor holds; listed = superseded or rejected AND recoverable."""
    import hashlib
    from factory.recipes import learning as L
    from tools import unity_project_reclaim as UR
    ship = tmp_path / "avatar-projects/p/ship"
    ship.mkdir(parents=True)
    uroot = tmp_path / "_unity"
    fbxdir = tmp_path / "exports"
    fbxdir.mkdir()
    chain = [("b1", None, {}), ("b2", "b1", {}), ("b3", "b2", {}), ("rej", "b3", {"lead_disposition": {"state": "REJECTED_NOT_RETAINED"}}), ("b4", "b3", {}),
             ("noexport", None, {}), ("changed", None, {}), ("unarchived", None, {}), ("open", None, {}), ("previewed", None, {})]
    arc = {}
    for i, (tag, prev, extra) in enumerate(chain):
        (ship / ("SHIP-CANDIDATE-%s.json" % tag)).write_text(json.dumps({"current_sha256": ("%x" % (i + 1)) * 64, "succeeds": {"tag": prev} if prev else None, **extra}), "utf-8")
        (uroot / ("p-ship-" + tag) / "Assets").mkdir(parents=True)
        (uroot / ("p-ship-" + tag) / "Assets" / "a.bin").write_bytes(b"x" * 500)
        f = fbxdir / (tag + ".fbx")
        f.write_bytes(tag.encode())
        if tag != "noexport":
            (ship / ("export-%s.json" % tag)).write_text(json.dumps({"schema": "af-ship-export-record/1", "export": {"path": str(f), "sha256": hashlib.sha256(tag.encode()).hexdigest()}}), "utf-8")
        if tag not in ("unarchived", "rej"):
            arc[tag] = {"bundle": "p-ship-%s.vrca" % tag, "sha256": "0" * 64}
    (fbxdir / "changed.fbx").write_bytes(b"something else")
    (ship / "vrchat-test-bundle-archive.json").write_text(json.dumps({"entries": arc}), "utf-8")
    monkeypatch.setattr(L, "current_candidate", lambda repo, product: {"tag": "b4", "sha256": "5" * 64})
    m = UR.plan(tmp_path, "p", unity_root=uroot, held=str(uroot / "p-ship-open").lower(), preview_projects={"p-ship-previewed"})
    assert m["current_candidate_kept"] == "p-ship-b4" and {"p-ship-b4", "p-ship-b3", "p-ship-previewed"} <= set(m["kept"])
    assert sorted(r["tag"] for r in m["delete"]) == ["b1", "b2", "rej"] and [r["rejected_successor"] for r in m["delete"] if r["tag"] == "rej"] == [True]
    why = {r["project"]: r["reason"] for r in m["refused"]}
    assert "current candidate (not yet judged)" in why["p-ship-b4"] and "rollback" in why["p-ship-b3"]          # b4 carries no disposition: it is kept as the candidate, and no longer mislabelled retained and "live preview" in why["p-ship-previewed"]
    assert "Unity Editor may hold" in why["p-ship-open"] and "no export record" in why["p-ship-noexport"] and "no longer matches" in why["p-ship-changed"] and "not in the tracked archive" in why["p-ship-unarchived"]
    unknown = UR.plan(tmp_path, "p", unity_root=uroot, held="unknown", preview_projects=set())
    assert unknown["delete"] == []                                                # an unreadable process list lists nothing
    assert all((uroot / ("p-ship-" + t)).is_dir() for t, *_ in chain)             # planning deleted nothing
    rec = UR.verify(m, free_bytes=10 * GBf)
    assert rec["complete"] is False and rec["remaining"] == 3
    import shutil
    shutil.rmtree(uroot / "p-ship-b1")                                            # an interrupted run: one of three folders removed
    rec = UR.verify(m, free_bytes=10 * GBf)
    assert rec["gone"] == 1 and rec["remaining"] == 2 and rec["complete"] is False


def test_the_chain_step_prepares_a_retention_manifest_and_deletes_nothing(tmp_path, monkeypatch):
    from tools.phase import ship_finish_chain as SC
    lib = tmp_path / "lib.bin"
    lib.write_bytes(b"x" * 100)
    monkeypatch.setattr(S, "retention_plan", lambda repo, product, extra_keep=(): {"totals": {"delete_gb": 1.5, "delete_files": 1}, "per_project": {"p-ship-old": {}}, "refused": [], "delete": [{"path": str(lib), "bytes": 100}], "kept": {n: "named by the caller" for n in extra_keep}})
    monkeypatch.setattr(SC, "CANONICAL", tmp_path)
    logs = []
    got = SC.retire_grandparent_library("b4", "b3", log=logs.append, product="p", repo=tmp_path)
    assert got["reclaimable_gb"] == 1.5 and got["projects"] == ["p-ship-old"] and lib.is_file()                    # reported and written; the file is still there
    man = json.loads((tmp_path / "builds/_preserve/reclaim/retention-p-current.json").read_text("utf-8"))
    assert set(man["kept"]) == {"p-ship-b4", "p-ship-b3"} and "can be reclaimed by a person" in logs[0]
    monkeypatch.setattr(S, "retention_plan", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert SC.retire_grandparent_library("b4", "b3", log=logs.append, product="p", repo=tmp_path)["manifest"] is None  # a failure is logged, never raised


# ----------------------------------------------------------------------------- one reservation for a whole job (Blender writer -> Unity import), observed
def _life(repo, key="op-1", need=3.0, free=26.0, **kw):
    return S.open_lifecycle(repo, key, "finish-repair p collar", need, phase="blender-writer", bud=BUD, measured=_m(free, cache_gb=35.0), sample_s=0, **kw)


def test_one_lifecycle_reservation_covers_every_phase_and_is_never_counted_twice(repo):
    alive = lambda pid, started: True
    blender = _life(repo, alive=alive)
    total = lambda: sum(r["need_gb"] for r in S.reservations(repo, alive=alive)["live"])
    assert total() == 3.0
    unity = S.reserve(repo, "unity-import", 2.5, bud=BUD, measured=_m(26.0, cache_gb=35.0), alive=alive, key="op-1", sample_s=0)        # a phase of the SAME job
    assert total() == 3.0 and len(S.reservations(repo, alive=alive)["live"]) == 1                                                 # joined: nothing added
    assert S.preflight(repo, 2.5, bud=BUD, measured=_m(23.0, cache_gb=35.0), alive=alive, key="op-1")["ok"]                         # 23 free: the job's own 3 GB is not held against its phase
    assert not S.preflight(repo, 2.5, bud=BUD, measured=_m(23.0, cache_gb=35.0), alive=alive)["ok"]                                 # another job sees the 3 GB as taken
    with pytest.raises(S.StorageRefused):
        S.reserve(repo, "another job", 3.5, bud=BUD, measured=_m(26.0, cache_gb=35.0), alive=alive)                                 # 26 - 3 < 20 + 3.5
    other = S.reserve(repo, "another job", 2.9, bud=BUD, measured=_m(26.0, cache_gb=35.0), alive=alive)
    with pytest.raises(S.StorageRefused, match="needs 4.0 GB and the disk no longer has it"):
        S.reserve(repo, "bigger phase", 4.0, bud=BUD, measured=_m(26.0, cache_gb=35.0), alive=alive, key="op-1", sample_s=0)        # 26 - 2.9 (the other job) < 20 + 4: its own 3 GB is not held against it, the other job's is
    assert total() == 5.9
    other.release()
    grown = S.reserve(repo, "bigger phase", 4.0, bud=BUD, measured=_m(26.0, cache_gb=35.0), alive=alive, key="op-1", sample_s=0)   # now it fits: the job's amount grows to its largest phase
    assert total() == 4.0
    for ph in (blender, unity, grown):
        ph.release(measured=_m(25.0))
    assert total() == 4.0 and S.reservations(repo, alive=alive)["live"][0]["holders"] == []                                         # phases ended; the job still holds its space
    plain = S.reserve(repo, "no such lifecycle", 1.0, bud=BUD, measured=_m(30.0, cache_gb=35.0), alive=alive, key="op-unknown")     # a key with no lifecycle is an ordinary reservation
    assert not isinstance(plain, S.Phase) and total() == 5.0


def test_a_lifecycle_keeps_its_space_between_phases_and_processes_and_only_for_a_bounded_time(repo):
    gone = lambda pid, started: False
    ph = _life(repo, alive=gone, pid=111, pid_started=1.0, now=1000.0, hold_s=600.0)
    ph.release(measured=_m(25.5), now=1100.0)                                                                                       # the writer's process ended; nothing else runs yet
    held = S.reservations(repo, alive=gone, now=1200.0)
    assert [r["need_gb"] for r in held["live"]] == [3.0] and held["stale"] == []                                                    # the gap before the Unity phase keeps the space
    with pytest.raises(S.StorageRefused):
        S.reserve(repo, "another job", 3.5, bud=BUD, measured=_m(26.0, cache_gb=35.0), alive=gone, now=1200.0, pid=333, pid_started=1.0)
    nxt = S.reserve(repo, "unity-import", 2.5, bud=BUD, measured=_m(25.5, cache_gb=35.0), alive=gone, key="op-1", now=1300.0, pid=222, pid_started=1.0, sample_s=0, hold_s=600.0)
    assert isinstance(nxt, S.Phase) and sum(r["need_gb"] for r in S.reservations(repo, alive=gone, now=1300.0)["live"]) == 3.0      # another process joined; still 3 GB
    nxt.release(measured=_m(25.0), now=1400.0)
    assert S.reservations(repo, alive=gone, now=1999.0)["live"] and not S.reservations(repo, alive=gone, now=2001.0)["live"]        # 600 s after the last phase ended it reserves nothing
    assert S.reservations(repo, alive=gone, now=2001.0)["stale"][0]["key"] == "op-1"                                                # and is reported, so the unfinished job can be found


def test_closing_a_lifecycle_reports_what_was_observed_before_lowest_and_after(repo):
    alive = lambda pid, started: True
    ph = S.open_lifecycle(repo, "op-9", "finish-repair p collar", 3.0, phase="blender-writer", bud=BUD, measured=_m(30.0, cache_gb=20.0), alive=alive, sample_s=0, now=10.0)
    for free in (29.0, 27.5, 28.0):
        ph.sample(int(free * GBf))
    ph.release(measured=_m(28.2), now=70.0)
    un = S.reserve(repo, "unity-import", 2.5, bud=BUD, measured=_m(28.2, cache_gb=20.0), alive=alive, key="op-9", sample_s=0, now=80.0)
    un.sample(int(26.9 * GBf))
    un.release(measured=_m(27.4), now=200.0)
    rep = S.close_lifecycle(repo, "op-9", "retained", bud=BUD, measured=_m(28.5, cache_gb=21.0), now=210.0)
    assert (rep["before_free_gb"], rep["lowest_free_gb_observed"], rep["after_free_gb"]) == (30.0, 26.9, 28.5)
    assert rep["peak_use_gb_observed"] == 3.1 and rep["net_change_gb"] == -1.5 and rep["outcome"] == "retained" and rep["reserved_gb"] == 3.0
    assert [(p["phase"], p["seconds"], p["free_low_gb"], p["ended"]) for p in rep["phases"]] == [("blender-writer", 60.0, 27.5, True), ("unity-import", 120.0, 26.9, True)]
    assert rep["external_before_gb"]["vrchat_cache"] == 20.0 and rep["external_after_gb"]["vrchat_cache"] == 21.0 and "UNCERTAIN" in rep["note"] and "not a bound" in rep["note"]
    assert not S.reservations(repo, alive=alive)["live"] and S.lifecycle_report(repo, "op-9") == rep                               # the space is free again; the report is kept
    assert S.close_lifecycle(repo, "op-9", "retained", bud=BUD, measured=_m(28.5)) is None and S.lifecycle_report(repo, "never") is None
    assert len(S.history(repo)) >= 2                                                                                                # before and after are in the growth history too


def test_a_refused_lifecycle_writes_nothing_and_a_repeated_open_is_the_same_job(repo):
    alive = lambda pid, started: True
    with pytest.raises(S.StorageRefused):
        _life(repo, need=7.0, alive=alive)                                                                                          # 26 < 20 + 7
    assert not list((repo / "_locks" / "storage").glob("res-*.json"))
    a = _life(repo, alive=alive)
    b = _life(repo, alive=alive)                                                                                                    # the same key again (a repeated request)
    assert sum(r["need_gb"] for r in S.reservations(repo, alive=alive)["live"]) == 3.0 and a.path == b.path


# ----------------------------------------------------------------------------- retirement advances only after a recorded RETAINED disposition
def _pointer(repo, tag, succeeds, sha):
    d = repo / "avatar-projects" / "p" / "ship"
    d.mkdir(parents=True, exist_ok=True)
    (d / ("SHIP-CANDIDATE-%s.json" % tag)).write_text(json.dumps({"schema": "af-pc-master-pointer/2", "current_sha256": sha, "succeeds": {"tag": succeeds} if succeeds else None}, indent=1) + "\n", encoding="utf-8", newline="\n")


def test_cache_retirement_advances_only_for_a_successor_recorded_retained(tmp_path, monkeypatch):
    from factory.recipes import learning as LN
    from tools.phase import ship_finish_chain as SC
    lib = tmp_path / "old-library.bin"
    lib.write_bytes(b"x" * 100)
    plans = []
    monkeypatch.setattr(S, "retention_plan", lambda repo, product, extra_keep=(): plans.append(list(extra_keep)) or {"totals": {"delete_gb": 1.5, "delete_files": 1}, "per_project": {"p-ship-b2": {}}, "refused": [],
                                                                                                                       "delete": [{"path": str(lib), "bytes": 100}], "kept": list(extra_keep), "rejected_successors": []})
    monkeypatch.setattr(SC, "CANONICAL", tmp_path)
    manifest = tmp_path / "builds/_preserve/reclaim/retention-p-current.json"
    for tag, parent, sha in (("b2", None, "2" * 64), ("b3", "b2", "3" * 64), ("b4", "b3", "4" * 64), ("b5", "b3", "5" * 64)):
        _pointer(tmp_path, tag, parent, sha)
    # imported and not yet judged: nothing advances
    got = SC.retire_after_disposition("p", "b4", repo=tmp_path, log=lambda m: None)
    assert got["advanced"] is False and "not yet judged" in got["why"] and plans == [] and not manifest.exists()
    # a candidate that failed before it had a pointer: nothing advances, and no disposition can be recorded for it
    assert SC.retire_after_disposition("p", "b9", repo=tmp_path, log=lambda m: None)["advanced"] is False
    assert LN.record_disposition(tmp_path, "p", "b9", LN.RETAINED, by="lead", reason="r")["ok"] is False
    # rejected: recorded, never retired on, never flipped
    assert LN.record_disposition(tmp_path, "p", "b4", LN.NOT_RETAINED, by="lead", reason="a new visible defect", retained_instead={"tag": "b3"})["ok"] is True
    got = SC.retire_after_disposition("p", "b4", repo=tmp_path, log=lambda m: None)
    # 2026-11-20: a rejection advances nothing and keeps nothing more, but it REFRESHES the manifest (the rejected project's own cache becomes listable); nothing is deleted
    assert got["advanced"] is False and "REJECTED_NOT_RETAINED" in got["why"] and plans == [[]] and manifest.exists() and lib.is_file()
    flip = LN.record_disposition(tmp_path, "p", "b4", LN.RETAINED, by="lead", reason="changed my mind")
    assert flip["ok"] is False and "never flipped" in flip["why"]
    assert LN.newest_successor(tmp_path, "p", "b3")[0] == "b5"                                                  # the rejected sibling is history; the succession goes through b5
    # retained: the manifest is prepared, current and rollback stay kept, nothing is deleted
    assert LN.record_disposition(tmp_path, "p", "b5", "KEPT", by="lead", reason="r")["ok"] is False             # only the two named states exist
    first = LN.record_disposition(tmp_path, "p", "b5", LN.RETAINED, by="lead (technical disposition)", reason="matched Unity views against b3: improved, no new defect")
    assert first["ok"] and not first["already"] and LN.record_disposition(tmp_path, "p", "b5", LN.RETAINED, by="lead", reason="again")["already"] is True
    assert b"\r\n" not in (tmp_path / "avatar-projects/p/ship/SHIP-CANDIDATE-b5.json").read_bytes()
    got = SC.retire_after_disposition("p", "b5", repo=tmp_path, log=lambda m: None)
    assert got["advanced"] is True and got["reclaimable_gb"] == 1.5 and plans == [[], ["p-ship-b5", "p-ship-b3"]]
    assert set(json.loads(manifest.read_text("utf-8"))["kept"]) == {"p-ship-b5", "p-ship-b3"} and lib.is_file()   # prepared for a person; the cache is still there


def test_the_disposition_command_records_retires_and_closes_the_jobs_reservation(tmp_path, monkeypatch, capsys):
    from tools.af import recipes as CLI
    from tools.phase import ship_finish_chain as SC
    monkeypatch.setattr(S, "root", lambda _repo: tmp_path / "_locks" / "storage")
    monkeypatch.setattr(S, "retention_plan", lambda repo, product, extra_keep=(): {"totals": {"delete_gb": 0.0, "delete_files": 0}, "per_project": {}, "refused": [], "delete": [], "kept": list(extra_keep), "rejected_successors": []})
    monkeypatch.setattr(S, "measure", lambda repo, bud=None, **k: _m(30.0))
    monkeypatch.setattr(SC, "CANONICAL", tmp_path)
    _pointer(tmp_path, "b3", None, "3" * 64)
    _pointer(tmp_path, "b4", "b3", "4" * 64)
    S.open_lifecycle(tmp_path, "op-77", "finish-repair p elbow", 2.5, phase="blender-writer", bud=BUD, measured=_m(30.0), alive=lambda p, s: True, sample_s=0).release(measured=_m(29.5))
    rc = CLI.main(["--repo", str(tmp_path), "disposition", "--product", "p", "--tag", "b4", "--state", "rejected", "--by", "lead", "--reason", "pinch at the elbow got worse", "--retained-instead", "b3", "--storage-key", "op-77"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["disposition"]["disposition"]["retained_instead"] == {"tag": "b3", "sha256": "3" * 64} and out["retirement"]["advanced"] is False
    assert out["storage"]["outcome"] == "rejected" and out["storage"]["before_free_gb"] == 30.0 and not S.reservations(tmp_path, alive=lambda p, s: True)["live"]
    assert CLI.main(["--repo", str(tmp_path), "disposition", "--product", "p", "--tag", "b4", "--state", "retained", "--by", "lead", "--reason", "x"]) == 1      # never flipped


def test_a_lifecycle_reservation_does_not_prove_the_space_is_still_there_and_never_counts_used_space_twice(repo):
    """Codex review, 2026-11-06.  (1) A joining phase was assessed only for what it needed BEYOND the job's reserved amount, so it launched even when another application
    had filled the disk in the gap.  (2) After a phase ended the full amount stayed reserved although that phase's output was already on disk and in the free reading:
    the same space counted once as used and once as promised."""
    alive = lambda pid, started: True
    writer = S.open_lifecycle(repo, "op-2", "finish-repair p elbow", 3.0, phase="blender-writer", bud=BUD, measured=_m(26.0, cache_gb=35.0), alive=alive, sample_s=0)
    with pytest.raises(S.StorageRefused, match="the disk no longer has it"):
        S.reserve(repo, "unity-import", 2.5, bud=BUD, measured=_m(21.0, cache_gb=35.0), alive=alive, key="op-2", sample_s=0)       # 21 GB free now: 2.5 GB above the floor is not there, reserved or not
    assert not S.preflight(repo, 2.5, bud=BUD, measured=_m(21.0, cache_gb=35.0), alive=alive, key="op-2")["ok"]
    assert S.preflight(repo, 2.5, bud=BUD, measured=_m(22.6, cache_gb=35.0), alive=alive, key="op-2")["ok"]                       # with the space actually there it passes; its own reservation is not held against it
    total = lambda: sum(r["need_gb"] for r in S.reservations(repo, alive=alive)["live"])
    assert total() == 3.0
    writer.release(measured=_m(25.5), next_need_gb=2.5)                                                                             # the writer's 0.5 GB of output is on disk: only the Unity phase's 2.5 GB stays promised
    assert total() == 2.5
    assert S.reserve(repo, "another job", 2.9, bud=BUD, measured=_m(25.5, cache_gb=35.0), alive=alive).record["need_gb"] == 2.9      # 25.5 - 2.5 >= 20 + 2.9: possible only because the used space is not also reserved
    unity = S.reserve(repo, "unity-import", 2.5, bud=BUD, measured=_m(25.5, cache_gb=35.0), alive=alive, key="op-2", sample_s=0)
    unity.release(measured=_m(24.0), next_need_gb=0.0)
    assert total() == 2.9 and [r["need_gb"] for r in S.reservations(repo, alive=alive)["live"] if r.get("kind") == "lifecycle"] == [0.0]   # still open for its closing report, reserving nothing


def test_a_lifecycle_that_expires_unclosed_keeps_its_readings_in_a_report(repo):
    gone = lambda pid, started: False
    ph = S.open_lifecycle(repo, "op-3", "finish-repair p collar", 3.0, phase="blender-writer", bud=BUD, measured=_m(30.0), alive=gone, pid=111, pid_started=1.0, now=1000.0, hold_s=600.0, sample_s=0)
    ph.sample(int(28.0 * GBf))
    ph.release(measured=_m(29.0), now=1100.0)
    S.reserve(repo, "a later job", 1.0, bud=BUD, measured=_m(29.0), alive=gone, now=5000.0, pid=222, pid_started=1.0)              # taking a reservation clears what expired
    rep_ = S.lifecycle_report(repo, "op-3")
    assert rep_["outcome"] == "EXPIRED_UNCLOSED" and rep_["before_free_gb"] == 30.0 and rep_["lowest_free_gb_observed"] == 28.0 and rep_["after_free_gb"] is None
    assert "none is invented" in rep_["note"] and not [r for r in S.reservations(repo, alive=gone, now=5000.0)["stale"] if r.get("key") == "op-3"]


def test_reclaim_verification_counts_a_path_once_across_duplicates_nested_entries_and_manifests(tmp_path):
    lib = tmp_path / "proj" / "Library"
    (lib / "a").mkdir(parents=True)
    f1, f2 = lib / "a" / "x.bin", tmp_path / "other.bin"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")
    gb = int(S.GB)
    m1 = {"delete": [{"path": str(lib), "bytes": 3 * gb}, {"path": str(f1), "bytes": 1 * gb}, {"path": str(lib), "bytes": 3 * gb}]}      # the folder, a file inside it, and the folder again
    m2 = {"delete": [{"path": str(lib).upper(), "bytes": 3 * gb}, {"path": str(f2), "bytes": 2 * gb}]}                                   # another manifest listing the same folder (other case) plus one more file
    before = S.verify_reclaim([m1, m2], free_bytes=10 * gb)
    assert before["listed"] == 2 and before["remaining_gb"] == 5.0 and before["duplicates_ignored"] == 3 and before["manifests"] == 2 and not before["complete"]
    import shutil as _sh
    _sh.rmtree(lib)                                                         # fixture folder under tmp_path
    after = S.verify_reclaim([m1, m2], free_bytes=13 * gb)
    assert after["gone"] == 1 and after["gone_gb"] == 3.0 and after["remaining_gb"] == 2.0 and "not a free-space measurement" in after["note"]     # 3 GB, not 3 + 1 + 3 + 3
    assert S.verify_reclaim(m1, free_bytes=1)["gone_gb"] == 3.0


# ----------------------------------------------------------------------------- RAM admission: measured needs, never an assumed figure
STACK = {"gb": 2.0, "processes": [{"pid": 1, "name": "node.exe", "gb": 2.0}]}


def test_ram_admission_refuses_unknown_readings_and_unmeasured_jobs(repo, monkeypatch):
    monkeypatch.setattr(S, "budget", lambda r: BUD)
    monkeypatch.setattr(S, "available_ram_gb", lambda: None)
    assert "cannot be read" in S.ram_admission(repo, "AFFx.Build", False, stack=STACK)["why"]
    monkeypatch.setattr(S, "studio_stack", lambda: None)
    got = S.ram_admission(repo, "AFFx.Build", False, available=30.0)
    assert not got["ok"] and "Studio stack is unknown" in got["why"]
    got = S.ram_admission(repo, "AFFx.Build", False, available=30.0, stack=STACK, calibrating=False)
    assert not got["ok"] and "no windowed Unity run has been measured" in got["why"]                   # 30 GB free proves nothing about a need nobody measured
    assert S.ram_admission(repo, "AFFx.Build", False, available=30.0, stack=STACK, calibrating=True)["ok"]   # the calibration run, explicitly
    assert not S.ram_admission(repo, "AFFx.Build", False, available=2.2, stack=STACK, calibrating=True)["ok"]  # ...which still has to clear the stack growth and the reserve


def test_ram_admission_uses_the_measured_peak_plus_the_running_stack(repo, monkeypatch):
    monkeypatch.setattr(S, "budget", lambda r: BUD)
    S.record_unity_peak(repo, "AFGarment.Run", False, int(4.0 * GBf))
    S.record_unity_peak(repo, "AFGarment.Run", False, int(6.0 * GBf))
    S.record_unity_peak(repo, "LordZShip.Build", True, int(1.0 * GBf))
    # 6.0 * 1.25 + 2.0 * 0.25 + 2.0 = 10.0 GB
    ok = S.ram_admission(repo, "AFGarment.Run", False, available=10.5, stack=STACK)
    assert ok["ok"] and ok["numbers"]["required_gb"] == 10.0 and "admission only" in ok["why"]
    no = S.ram_admission(repo, "AFGarment.Run", False, available=9.5, stack=STACK)
    assert not no["ok"] and "10.0 GB required" in no["why"]                                            # 4 GB free would have passed the old fixed check; 9.5 does not pass this one
    other = S.ram_admission(repo, "AFFx.Build", False, available=10.5, stack=STACK)
    assert other["ok"] and "never measured" in other["numbers"]["basis"] and other["numbers"]["unity_peak_gb"] == 6.0   # the highest in its mode, and it says so
    batch = S.ram_admission(repo, "LordZShip.Build", True, available=4.0, stack={"gb": 0.0, "processes": []})
    assert batch["ok"] and batch["numbers"]["required_gb"] == 3.25                                     # a batch job is judged on batch measurements


def test_the_studio_stack_counts_the_bridge_the_server_and_its_browser_only():
    rows = [{"pid": 1, "name": "python.exe", "ws": int(GBf), "cmd": "python -m factory.ops.service --port 4318"}, {"pid": 2, "name": "node.exe", "ws": int(GBf), "cmd": r"node C:\x\apps\studio\node_modules\vite"},
            {"pid": 3, "name": "chrome.exe", "ws": int(GBf), "cmd": "chrome --user-data-dir=ms-playwright"}, {"pid": 4, "name": "chrome.exe", "ws": int(GBf), "cmd": "chrome --profile=Default"},
            {"pid": 5, "name": "python.exe", "ws": int(GBf), "cmd": "python other.py"}]
    assert S.studio_stack(rows)["gb"] == 3.0 and [p["pid"] for p in S.studio_stack(rows)["processes"]] == [1, 2, 3]


def test_a_process_tree_can_be_measured():
    import os
    assert S.tree_working_set_bytes(os.getpid()) > 0 and S.available_ram_gb() > 0


def test_the_hub_and_the_licensing_client_are_not_editors_but_everything_else_named_unity_still_is():
    """2026-11-22: Unity Hub.exe, started long ago with -projectPath …z4o in its arguments, was read as an Editor holding z4o; no Editor was running."""
    from tools import disk_reclaim_unity_library as RL
    hub = (29704, "Unity Hub.exe", r'"C:\Program Files\Unity Hub\Unity Hub.exe" -projectPath C:\b\_unity\p-ship-z4o')
    lic = (60880, "Unity.Licensing.Client.exe", "")                                  # no readable command line: irrelevant for a non-editor
    assert RL._unity_command_lines([hub, lic]) == ""
    editor = (111, "Unity.exe", r"Unity.exe -projectPath C:\b\_unity\p-ship-held")
    assert "p-ship-held" in RL._unity_command_lines([hub, editor]) and "z4o" not in RL._unity_command_lines([hub, editor])
    assert RL._unity_command_lines([(112, "Unity.exe", "")]) == "unknown"            # an Editor whose project cannot be read: fail closed
    assert RL._unity_command_lines([(113, "UnityShaderCompiler.exe", "")]) == "unknown"   # any other Unity-named process still counts
    assert RL._unity_command_lines([(114, "", "x")]) == "unknown" and RL._unity_command_lines(None) == "unknown"
    assert RL._unity_command_lines([]) == ""


def test_a_built_games_crash_handler_is_not_an_open_editor_but_the_editors_own_is():
    from tools import disk_reclaim_unity_library as RL
    game = (201, "UnityCrashHandler64.exe", '"C:\\Program Files (x86)\\Steam\\steamapps\\common\\VRChat\\UnityCrashHandler64.exe" --attach 43440 1552844787712')
    editors = (202, "UnityCrashHandler64.exe", '"C:\\Program Files\\Unity\\Hub\\Editor\\2022.3.22f1\\Editor\\Data\\Tools\\UnityCrashHandler64.exe" --attach 500 1')
    assert RL._unity_command_lines([game]) == ""                                   # VRChat running does not hold a project
    assert "unitycrashhandler64" in RL._unity_command_lines([editors])               # the Editor's own handler still counts
    assert RL._unity_command_lines([(203, "UnityCrashHandler64.exe", "")]) == "unknown"     # unreadable: fail closed
    assert "p-ship" in RL._unity_command_lines([game, (204, "Unity.exe", "unity.exe -projectpath c:/x/p-ship-a")])
