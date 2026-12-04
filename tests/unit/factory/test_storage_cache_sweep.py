"""The automatic cache sweep (2026-11-23), on temporary fixture projects only.  Every case states what must still be on disk afterwards, and the first case is the
control that an eligible cache really is removed (so a refusal elsewhere is the guard, not a sweep that removes nothing).  Cases 'review_N' are the reviewer's
reproduced failures of the first draft (builds/_audit/codex-storage-cause-20261123/CACHE-SWEEP-REVIEW.md)."""
import contextlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from factory import storage as S
from factory import storage_sweep as SW
from tools import disk_reclaim_unity_library as RL

CACHE = (("a.bin", 5), ("sub/b.bin", 7), ("keep.json", 3), ("PackageCache/com.x@1.0/p.dll", 9))


def _project(root, name, *, cache=CACHE):
    p = root / name
    for d in ("Assets", "Packages", "ProjectSettings"):
        (p / d).mkdir(parents=True)
    (p / "Assets" / "model.fbx").write_bytes(b"authored")
    (p / "ship-report.json").write_text("{}", encoding="utf-8")
    for rel, n in cache:
        f = p / "Library" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * n)
    return p


ALL = 6                                                          # files of a fixture project
LEFT = ["Assets/model.fbx", "Library/PackageCache/com.x@1.0/p.dll", "Library/keep.json", "ship-report.json"]   # after a full sweep


def _policy(cold, warm=(), enabled=True, product="p", derived=False):
    return {"enabled": enabled, "problem": None if enabled else "the policy is not enabled", "products": {product: {"warm": list(warm), "cold": list(cold), "derived_superseded": derived}}}


@contextlib.contextmanager
def _free_lease():
    yield


@pytest.fixture
def env(tmp_path, monkeypatch):
    unity = tmp_path / "_unity"
    unity.mkdir()
    monkeypatch.setattr(RL, "_unity_command_lines", lambda rows="query": "")
    monkeypatch.setattr(RL, "ALWAYS_KEEP", set())
    monkeypatch.setattr(S, "root", lambda _repo: tmp_path / "_locks" / "storage")

    def run(pol, **kw):
        kw.setdefault("active", lambda _r, _p: set())
        kw.setdefault("lease", lambda _repo: _free_lease())
        return SW.sweep(tmp_path, reason="test", unity_root=unity, policy=pol if callable(pol) else (lambda: pol), free_bytes=lambda: 1, **kw)
    return unity, run


def _files(p):
    return sorted(str(f.relative_to(p)).replace("\\", "/") for f in p.rglob("*") if f.is_file())


def _bound(path, unity, project, n):
    return SW.bind({"path": str(path), "bytes": n}, unity, project)


def test_control_an_eligible_cache_is_removed_and_everything_authored_stays(env, tmp_path):
    unity, run = env
    p = _project(unity, "p-ship-a1")
    r = run(_policy(["p-ship-a1"]))
    assert r["state"] == "SWEPT" and r["deleted_files"] == 2 and r["deleted_bytes"] == 12 and r["preserved_package_files"] == 1
    assert _files(p) == LEFT                                      # records, authored assets and downloaded package content stay
    assert (p / "Library" / "sub").is_dir()                       # no directory is removed
    assert Path(r["receipt"]).is_file() and Path(r["manifest"]).is_file()
    assert SW.last_receipt(tmp_path)["state"] == "SWEPT" and SW.last_receipt(tmp_path)["deleted_files"] == 2
    again = run(_policy(["p-ship-a1"]))
    assert again["state"] == "NOTHING_ELIGIBLE" and again["deleted_files"] == 0             # idempotent


def test_disabled_missing_or_malformed_policy_removes_nothing(env, tmp_path):
    unity, run = env
    p = _project(unity, "p-ship-a1")
    assert run(_policy(["p-ship-a1"], enabled=False))["state"] == "DISABLED"
    assert SW.load_policy(tmp_path)["enabled"] is False                                      # no file
    f = tmp_path / SW.POLICY
    f.parent.mkdir(parents=True)
    good = {"schema": SW.POLICY_SCHEMA, "enabled": True, "products": {"p": {"cold": ["p-ship-a1"]}}}
    f.write_text(json.dumps(good), encoding="utf-8")
    assert SW.load_policy(tmp_path)["enabled"] is True                                       # the control: this shape IS accepted
    for bad in ("{not json", json.dumps({**good, "schema": "other"}), json.dumps({**good, "enabled": "yes"}), json.dumps({**good, "products": {"p": {"cold": [1]}}}),
                json.dumps({**good, "products": {"p": {"cold": ["..\\\\elsewhere"]}}}), json.dumps({**good, "products": {"p": {"cold": ["C:/abs/p-ship-a1"]}}}),
                json.dumps({**good, "products": {"p": {"cold": ["sub/p-ship-a1"]}}})):
        f.write_text(bad, encoding="utf-8")
        assert SW.load_policy(tmp_path)["enabled"] is False
        assert SW.sweep(tmp_path, reason="t", unity_root=unity, free_bytes=lambda: 1, lease=lambda _r: _free_lease())["state"] == "DISABLED"
    assert len(_files(p)) == ALL


def test_a_warm_or_current_project_is_never_cooled_whatever_the_policy_says(env):
    unity, run = env
    warm, cur, cold = _project(unity, "p-ship-w"), _project(unity, "p-ship-cur"), _project(unity, "p-ship-c")
    r = run(_policy(["p-ship-w", "p-ship-cur", "p-ship-c", "q-ship-x"], warm=["p-ship-w"]), active=lambda _r, _p: {"p-ship-cur"})
    assert len(_files(warm)) == ALL and len(_files(cur)) == ALL and _files(cold) == LEFT
    why = {x["project"]: x["reason"] for x in r["refused"]}
    assert "warm" in why["p-ship-w"] and "in use" in why["p-ship-cur"] and "not a project of p" in why["q-ship-x"]


def test_review_7_an_unreadable_succession_mission_or_process_list_refuses(env, tmp_path, monkeypatch):
    unity, run = env
    p = _project(unity, "p-ship-a1")

    def boom(_r, _p):
        raise RuntimeError("pointers unreadable")
    r = run(_policy(["p-ship-a1"]), active=boom)
    assert r["deleted_files"] == 0 and "cannot be derived" in r["refused"][0]["reason"]
    # the real reader: a pointer that does not parse, and a mission that cannot be derived, both RAISE (the first draft swallowed them)
    ship = tmp_path / "avatar-projects" / "p" / "ship"
    ship.mkdir(parents=True)
    (ship / "SHIP-CANDIDATE-a1.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        SW.active_projects(tmp_path, "p")
    (ship / "SHIP-CANDIDATE-a1.json").write_text(json.dumps({"current_sha256": "0" * 64}), encoding="utf-8")
    from factory.avatar import active_mission as AM
    from factory.recipes import learning as L
    monkeypatch.setattr(L, "current_candidate", lambda _r, _p: {"tag": "a1"})
    monkeypatch.setattr(AM, "derive", lambda *a, **k: (_ for _ in ()).throw(OSError("mission unreadable")))
    with pytest.raises(OSError):
        SW.active_projects(tmp_path, "p")
    monkeypatch.setattr(AM, "derive", lambda *a, **k: None)
    assert SW.active_projects(tmp_path, "p") == {"p-ship-a1"}                                # the control
    monkeypatch.setattr(L, "current_candidate", lambda _r, _p: None)
    with pytest.raises(ValueError):                                                          # pointers exist, no current candidate: unknown, not 'none'
        SW.active_projects(tmp_path, "p")
    readings = iter(["", "unknown"])                               # readable at the start, unreadable just before deleting
    assert run(_policy(["p-ship-a1"]), processes=lambda: next(readings))["state"] == "STOPPED"
    monkeypatch.setattr(RL, "_unity_command_lines", lambda rows="query": "unknown")          # the real default reader, unreadable from the start
    r = run(_policy(["p-ship-a1"]))
    assert r["state"] == "REFUSED" and r["deleted_files"] == 0 and "could not be read" in r["why"]
    assert len(_files(p)) == ALL


def test_any_running_editor_refuses_the_sweep_however_its_command_line_names_the_project(env):
    """Review 2026-11-23: '-projectPath C:/.../p-ship-a1' with forward slashes was not recognised as holding the project.  Any Editor at all now refuses."""
    unity, run = env
    p = _project(unity, "p-ship-a1")
    for cmd in ("unity.exe -projectpath " + str(p).replace(os.sep, "/").lower(), "unity.exe -batchmode", "unity.exe -projectpath ../p-ship-a1", "unknown"):
        r = run(_policy(["p-ship-a1"]), processes=lambda c=cmd: c)
        assert r["state"] == "REFUSED" and ("Editor is running" in r["why"] or "could not be read" in r["why"]), cmd
        assert len(_files(p)) == ALL
    assert run(_policy(["p-ship-a1"]), processes=lambda: "")["deleted_files"] == 2            # the control: no Editor, the cache goes


def test_a_cache_that_could_not_be_rebuilt_is_refused(env):
    unity, run = env
    p = _project(unity, "p-ship-a1")
    (p / "Assets" / "model.fbx").unlink(); (p / "Assets").rmdir()
    r = run(_policy(["p-ship-a1"]))
    assert r["deleted_files"] == 0 and "could not be rebuilt" in r["refused"][0]["reason"] and (p / "Library" / "a.bin").is_file()


def test_escaping_and_foreign_paths_are_skipped_file_by_file(env, tmp_path):
    unity, run = env
    p = _project(unity, "p-ship-a1")
    other = _project(unity, "p-ship-other")
    outside = tmp_path / "outside.bin"; outside.write_bytes(b"zz")
    cache = p / "Library"
    D = lambda path, n: SW.delete_file(_bound(path, unity, "p-ship-a1", n), unity, "p-ship-a1")  # noqa: E731
    assert D(cache / "a.bin", 6) == "skipped: changed since the manifest was made"
    assert D(outside, 2) == "skipped: outside the project's cache folder"
    assert D(other / "Library" / "a.bin", 5) == "skipped: outside the project's cache folder"
    assert D(p / "Assets" / "model.fbx", 8) == "skipped: outside the project's cache folder"
    assert D(str(cache) + os.sep + ".." + os.sep + "Assets" + os.sep + "model.fbx", 8) == "skipped: not a normalised absolute path"
    assert D("Library/a.bin", 5) == "skipped: not a normalised absolute path"
    assert D(cache / "sub", 0) == "skipped: not a regular file"
    assert SW.delete_file({"path": str(cache / "a.bin"), "bytes": 5}, unity, "p-ship-a1") == "skipped: not bound to a file identity and content digest"      # an unbound entry is never deleted
    assert outside.is_file() and len(_files(p)) == ALL and len(_files(other)) == ALL
    planner = lambda names, keep, root: {"refused": [], "delete": [{"path": str(cache / "a.bin"), "bytes": 5}, {"path": str(cache / "sub" / "b.bin"), "bytes": 99},  # noqa: E731
                                                                     {"path": str(other / "Library" / "a.bin"), "bytes": 5}]}
    r = run(_policy(["p-ship-a1"]), planner=planner)
    assert r["state"] == "PARTIAL" and r["deleted_files"] == 1 and (cache / "sub" / "b.bin").is_file() and (other / "Library" / "a.bin").is_file()


def test_review_2_a_file_rewritten_at_the_same_size_and_time_after_planning_is_not_deleted(env):
    """The reviewer's measured case made deterministic: same length, and the modification time put back, so volume, file id, size and mtime all still match."""
    unity, run = env
    p = _project(unity, "p-ship-a1")
    f = p / "Library" / "a.bin"
    b = _bound(f, unity, "p-ship-a1", 5)
    with open(f, "r+b") as fh:                                     # rewritten in place: the file id is unchanged
        fh.write(b"NEW!!")
    os.utime(f, ns=(b["identity"][3], b["identity"][3]))
    st = os.lstat(f)
    assert [int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns)] == b["identity"]      # the identity alone cannot tell
    assert SW.delete_file(b, unity, "p-ship-a1") == "skipped: changed since the manifest was made" and f.read_bytes() == b"NEW!!"
    g = p / "Library" / "sub" / "b.bin"
    assert SW.delete_file(_bound(g, unity, "p-ship-a1", 7), unity, "p-ship-a1") == "deleted" and not g.exists()      # the control: an unchanged bound file goes
    planner = lambda names, keep, root: {"refused": [], "delete": [{"path": str(f), "bytes": 5}]}  # noqa: E731

    def rewrite_then_delete(bound, u, name):                       # through the sweep: changed between planning and deletion
        with open(f, "r+b") as fh:
            fh.write(b"AGAIN")
        os.utime(f, ns=(bound["identity"][3], bound["identity"][3]))
        return SW.delete_file(bound, u, name)
    r = run(_policy(["p-ship-a1"]), planner=planner, remove=rewrite_then_delete)
    assert r["state"] == "PARTIAL" and r["deleted_files"] == 0 and f.read_bytes() == b"AGAIN"


def test_review_3_a_policy_or_active_set_that_changes_during_the_sweep_stops_it(env):
    unity, run = env
    a, b = _project(unity, "p-ship-a1"), _project(unity, "p-ship-a2")
    seen = {"n": 0}

    def revoked():                                                 # enabled when planned, disabled before the first deletion
        seen["n"] += 1
        return _policy(["p-ship-a1", "p-ship-a2"], enabled=seen["n"] == 1)
    r = run(revoked)
    assert r["state"] == "STOPPED" and r["deleted_files"] == 0 and "policy changed" in r["why"] and len(_files(a)) == ALL and len(_files(b)) == ALL
    acts = iter([set(), {"p-ship-a2"}, {"p-ship-a2"}])
    r = run(_policy(["p-ship-a1", "p-ship-a2"]), active=lambda _r, _p: next(acts))
    assert r["state"] == "STOPPED" and r["deleted_files"] == 0 and "in use changed" in r["why"]
    cmds = iter(["", "", "unity.exe -projectpath c:/somewhere/else"])   # an Editor opens (any project) after the first was cooled
    r = run(_policy(["p-ship-a1", "p-ship-a2"]), processes=lambda: next(cmds))
    assert r["state"] == "STOPPED" and r["projects"]["p-ship-a1"]["done"] is True and r["projects"]["p-ship-a2"]["done"] is False
    assert _files(a) == LEFT and len(_files(b)) == ALL


def test_review_4_a_held_unity_lease_refuses_the_sweep_and_a_free_one_is_held_throughout(env):
    unity, run = env
    p = _project(unity, "p-ship-a1")

    def held(_repo):
        raise RuntimeError("held by unity_run:AFGarment.Run")
    r = run(_policy(["p-ship-a1"]), lease=held)
    assert r["state"] == "REFUSED" and "lease is not free" in r["why"] and len(_files(p)) == ALL
    log = []

    @contextlib.contextmanager
    def lease(_repo):
        log.append("in")
        yield
        log.append("out")
    run(_policy(["p-ship-a1"]), lease=lease, remove=lambda b, u, n: log.append("delete") or SW.delete_file(b, u, n))
    assert log[0] == "in" and log[-1] == "out" and "delete" in log[1:-1]
    from factory.supervisor import lease as LS                     # the real default: this process holding the Unity lease refuses
    orig = LS.held_locally
    LS.held_locally = lambda resource=LS.BLENDER: resource == "unity"
    try:
        with pytest.raises(RuntimeError):
            SW._unity_lease(".")
    finally:
        LS.held_locally = orig


def test_review_5_no_record_no_deletion_and_an_interrupted_sweep_is_reported_truthfully(env, tmp_path, monkeypatch):
    unity, run = env
    p = _project(unity, "p-ship-a1")
    blocked = tmp_path / "receipts_is_a_file"; blocked.write_text("x", encoding="utf-8")
    r = run(_policy(["p-ship-a1"]), receipts=blocked)             # the record cannot be started
    assert r["deleted_files"] == 0 and len(_files(p)) == ALL
    n = {"k": 0}

    def dies(b, u, name):                                          # the process is lost after the first real deletion
        n["k"] += 1
        if n["k"] == 2:
            raise KeyboardInterrupt
        return SW.delete_file(b, u, name)
    with pytest.raises(KeyboardInterrupt):
        run(_policy(["p-ship-a1"]), remove=dies)
    last = SW.last_receipt(tmp_path)
    assert last["state"] == "INCOMPLETE" and last["listed_files"] == 2 and last["gone_files"] == 1          # read from the disk against the write-ahead manifest
    monkeypatch.setattr(SW, "sweep", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("died")))
    got = S._auto_sweep(tmp_path, "t")
    assert got["state"] == "FAILED" and got["deleted_files"] == 1                               # not 'zero deleted'


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows reparse point")
def test_review_1_no_junction_anywhere_from_the_unity_root_down_is_followed(env, tmp_path):
    unity, run = env
    mk = lambda link, target: subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True).returncode == 0  # noqa: E731
    # the PROJECT folder is a junction to a look-alike project outside the Unity root (the reviewer's reproduction)
    outside = _project(tmp_path / "elsewhere", "p-ship-cold")
    assert mk(unity / "p-ship-cold", outside)
    r = run(_policy(["p-ship-cold"]))
    assert r["deleted_files"] == 0 and len(_files(outside)) == ALL
    b = {"path": str(unity / "p-ship-cold" / "Library" / "a.bin"), "bytes": 5}
    assert SW.bind(b, unity, "p-ship-cold")["skip"] == "skipped: a link, junction or reparse point on the way to the file"
    # a junction under Library
    p = _project(unity, "p-ship-a1")
    target = tmp_path / "target"; target.mkdir(); (target / "precious.bin").write_bytes(b"12345")
    assert mk(p / "Library" / "jn", target)
    r = run(_policy(["p-ship-a1"]))
    assert r["deleted_files"] == 0 and (target / "precious.bin").is_file() and (p / "Library" / "a.bin").is_file()
    assert "skip" in SW.bind({"path": str(p / "Library" / "jn" / "precious.bin"), "bytes": 5}, unity, "p-ship-a1")
    # the Unity root itself reached through a junction
    real = tmp_path / "real_unity"; real.mkdir(); _project(real, "p-ship-a1")
    assert mk(tmp_path / "junction_unity", real)
    r = SW.sweep(tmp_path, reason="t", unity_root=tmp_path / "junction_unity", policy=lambda: _policy(["p-ship-a1"]), active=lambda _r, _p: set(), free_bytes=lambda: 1, lease=lambda _r: _free_lease())
    assert r["state"] == "REFUSED" and len(_files(real / "p-ship-a1")) == ALL


def test_a_kept_candidate_can_have_a_cold_cache_and_no_disposition_is_read_or_written(env, monkeypatch):
    """Residency is not retention: an explicitly cold project is cooled without consulting candidate retention; the candidate's files stay."""
    unity, run = env
    p = _project(unity, "p-ship-a1")
    from factory.recipes import learning as L
    monkeypatch.setattr(L, "record_disposition", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a sweep must not write a disposition")))
    monkeypatch.setattr(S, "retention_keep", lambda *a, **k: (_ for _ in ()).throw(AssertionError("an explicit cold entry must not consult candidate retention")))
    assert run(_policy(["p-ship-a1"]))["deleted_files"] == 2 and _files(p) == LEFT


def test_ongoing_only_positively_finished_projects_become_cold_and_a_new_one_stays(env, tmp_path, monkeypatch):
    """Review 2026-11-23: 'absent from the keep set' made a project still being built cold.  Cold by derivation needs a record that says finished."""
    unity, run = env
    from factory.recipes import learning as L
    P = {n: _project(unity, n) for n in ("p-ship-old", "p-ship-rej", "p-ship-failed", "p-ship-kept", "p-ship-cur", "p-ship-new-in-progress", "p-ship-reviewable", "q-ship-b1")}
    monkeypatch.setattr(L, "_pointers", lambda _r, _p: {"old": {}, "rej": {"not_retained": True}, "kept": {}, "cur": {}})
    keep = {"keep": {"p-ship-old", "p-ship-kept", "p-ship-cur"}, "rejected": ["p-ship-rej"]}
    monkeypatch.setattr(S, "retention_keep", lambda _r, _p, **k: keep)
    ship = tmp_path / "avatar-projects" / "p" / "ship"
    ship.mkdir(parents=True)
    (ship / "failed-trial-result.json").write_text(json.dumps({"status": "FAILED_TRIAL_NOT_A_REPAIR"}), encoding="utf-8")
    (ship / "reviewable-trial-result.json").write_text(json.dumps({"status": "REVIEWABLE_SUCCESSOR_NOT_APPROVED"}), encoding="utf-8")
    pol = _policy([], derived=True)
    act = lambda _r, _p: {"p-ship-cur"}  # noqa: E731
    assert SW.cold_set(tmp_path, "p", pol["products"]["p"], unity)[0] == ["p-ship-failed", "p-ship-rej"]
    r = run(pol, active=act)
    assert r["deleted_files"] == 4 and _files(P["p-ship-rej"]) == LEFT and _files(P["p-ship-failed"]) == LEFT
    for n in ("p-ship-old", "p-ship-kept", "p-ship-cur", "p-ship-new-in-progress", "p-ship-reviewable", "q-ship-b1"):
        assert len(_files(P[n])) == ALL, n                                                    # kept, current, unknown/new, reviewable, another product
    keep["keep"] = {"p-ship-kept", "p-ship-cur"}                                              # 'old' is superseded later: it has a pointer and is no longer kept
    r = run(pol, active=act)
    assert r["deleted_files"] == 2 and _files(P["p-ship-old"]) == LEFT and len(_files(P["p-ship-new-in-progress"])) == ALL
    monkeypatch.setattr(S, "retention_keep", lambda _r, _p, **k: (_ for _ in ()).throw(RuntimeError("unreadable")))
    r = run(pol, active=act)
    assert r["deleted_files"] == 0 and "could not be derived" in r["refused"][0]["reason"]   # an unreadable succession adds nothing


def test_the_live_lifecycle_calls_the_sweep_before_refusing_and_after_a_job(env, tmp_path, monkeypatch):
    """Wiring, not the helper: storage.reserve() sweeps once before a refusal and measures again; close_lifecycle() sweeps after the job; the ship chain's capacity
    preflight sweeps before its refusal; status shows the policy."""
    calls = []
    free = {"v": 10 * S.GB}

    def fake_sweep(repo, *, reason, **kw):
        calls.append(reason)
        free["v"] = 40 * S.GB                                     # the sweep freed enough
        return {"state": "SWEPT", "deleted_files": 3, "deleted_gb": 30.0, "receipt": "r.json"}
    monkeypatch.setattr(SW, "sweep", fake_sweep)
    monkeypatch.setattr(S, "measure", lambda repo, bud=None, **kw: {"free_bytes": free["v"], "items": {}})
    monkeypatch.setattr(S, "observe", lambda *a, **k: {})
    with S.reserve(tmp_path, "job", 1.0):
        pass
    assert len(calls) == 1 and calls[0].startswith("reserve refused for job")
    free["v"] = 10 * S.GB
    monkeypatch.setattr(SW, "sweep", lambda repo, *, reason, **kw: calls.append(reason) or {"state": "NOTHING_ELIGIBLE", "deleted_files": 0})
    with pytest.raises(S.StorageRefused) as e:                     # a sweep that frees nothing changes nothing: the same floor refuses
        S.reserve(tmp_path, "job2", 1.0)
    assert "cache sweep: NOTHING_ELIGIBLE" in str(e.value)
    free["v"] = 40 * S.GB
    S.open_lifecycle(tmp_path, "k1", "job3", 1.0, phase="build").release()
    rep = S.close_lifecycle(tmp_path, "k1", "finished")
    assert calls[-1].startswith("after job job3") and rep["cache_sweep"]["state"] == "NOTHING_ELIGIBLE"
    assert S.status(tmp_path)["cache_sweep"]["policy_enabled"] is False
    # the ship chain's own capacity preflight (the first refusal a build meets)
    from tools.phase import ship_finish_chain as SC
    monkeypatch.setattr(SC, "REPO", tmp_path)
    monkeypatch.setattr(S, "available_ram_gb", lambda: 64.0)
    monkeypatch.setattr(S, "ram_admission", lambda *a, **k: {"ok": True, "why": "", "numbers": {}})
    free["v"] = 10 * S.GB
    monkeypatch.setattr(SW, "sweep", fake_sweep)
    n = len(calls)
    pf = SC.capacity_preflight(cfg={})
    assert len(calls) == n + 1 and calls[-1].startswith("ship-chain capacity preflight") and pf["ok"] is True
    free["v"] = 10 * S.GB
    monkeypatch.setattr(SW, "sweep", lambda repo, *, reason, **kw: {"state": "NOTHING_ELIGIBLE", "deleted_files": 0})
    pf = SC.capacity_preflight(cfg={})
    assert pf["ok"] is False and "cache sweep: NOTHING_ELIGIBLE" in pf["why"]                # the floor still refuses


def test_the_tracked_policy_is_well_formed_and_keeps_the_candidates_in_use_warm():
    repo = Path(__file__).resolve().parents[3]
    doc = json.loads((repo / SW.POLICY).read_text(encoding="utf-8"))
    pol = SW.load_policy(repo)
    assert pol["problem"] in (None, "the policy is not enabled") and pol["enabled"] is (doc["enabled"] is True) and "lord-z" in pol["products"]
    row = pol["products"]["lord-z"]
    assert {"lord-z-ship-z5i", "lord-z-ship-z5c", "lord-z-ship-z4m"} <= set(row["warm"]) and not set(row["warm"]) & set(row["cold"])          # 2026-11-26: the worn candidate, the one worn before it, the rollback
    assert all(n.startswith("lord-z-ship-") for n in row["cold"])
