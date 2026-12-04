"""The learning protections THROUGH THEIR PRODUCTION CALLERS (Gary, 2026-11-05: `upgrade_problems`, `may_rerun` and `ingest` had no caller outside tests).

  ENFORCED   factory/avatar/blender_lock.run_registered        every Blender job        -> version refusal before Popen
             tools/runtime_probe/unity_run.run_project_job     every Unity job          -> REFUSED_VERSION before the Editor, the lease and the project lock
             tools/phase/ship_finish_chain.Chain.adopt         production adoption      -> a qualification copy is refused
             tools/phase/successor_records.main                ship-candidate records   -> a qualification copy is refused
             factory/avatar/humantest.certify                  the human-test gate      -> a qualification copy is never READY
             tools/af/recipes.py software qualify              qualification dispatch   -> a failed or exhausted trial is not re-run
  ADVISORY   factory/chronicle/iteration.open_iteration        plan opening             -> inbox intake once, recorded in the plan, never blocking

Application boundaries are faked the way the existing suites do it (Popen, run_locked, the Unity runner); nothing here starts Blender, Unity or a network call."""
import json
from pathlib import Path

import pytest

from factory.avatar import blender_lock as BL
from factory.recipes import learning as L
from tests.unit.recipes.test_learning import SDK_ENTRY, _entry, _repo, _trial
from tools.phase import plan_gate, writer_gate
from tools.runtime_probe import unity_run as UR

BASE = {"blender": "4.5.12", "blender_mcp": "1.8.7", "unity": "2022.3.22f1", "vrchat_sdk": "3.10.4"}
BLENDER_ENTRY = {**SDK_ENTRY, "id": "blender-4.6", "proposed": {"blender": "4.6.0"}, "why": "a Blender release", "smallest_test": "one export of a copy on 4.6.0"}


class FakeProc:
    pid, returncode = 4242, 0

    def communicate(self):
        return b"", b""


@pytest.fixture(autouse=True)
def _no_real_memory_reading(monkeypatch):
    monkeypatch.setattr("factory.storage.ram_admission", lambda *a, **k: {"ok": True, "why": "fixture", "numbers": {}})


@pytest.fixture

def blender(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_BLENDER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(plan_gate, "check", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "grant", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "classify", lambda script, repo_root=None: {"class": "read_only"})
    monkeypatch.delenv(L.QUALIFICATION_ENV, raising=False)
    repo = _repo(tmp_path, [], [], entries=[SDK_ENTRY, BLENDER_ENTRY], baseline=BASE)
    launched = []
    monkeypatch.setattr(BL.subprocess, "Popen", lambda cmd, **kw: launched.append((cmd, kw.get("env"))) or FakeProc())

    def run(blend, env=None):
        kw = {"env": env} if env is not None else {}
        return BL.run_registered(["blender", "-b", str(blend), "--python", "tools/phase/inspect.py"], "t", repo_root=repo, **kw)
    return {"repo": repo, "run": run, "launched": launched}


def _pin_blender(repo, version):
    (repo / "config/factory.toml").write_text('[blender]\nrequired_version = "%s"\n[mcp]\nvendor_dir = "vendor/blender-mcp/1.8.7"\n' % version, "utf-8")


# --------------------------------------------------------------------------- every Blender job
def test_the_blender_lock_launches_the_baseline_and_refuses_an_unqualified_version_before_blender_exists(blender):
    repo = blender["repo"]
    cand = repo / "candidate.blend"
    cand.write_bytes(b"x")
    assert blender["run"](cand).returncode == 0 and len(blender["launched"]) == 1                              # the verified baseline is not disturbed
    _pin_blender(repo, "4.6.0")                                                                                 # somebody edits the pin file
    with pytest.raises(writer_gate.GateRefused, match="VERSION REFUSED: blender 4.6.0 is not the qualified 4.5.12"):
        blender["run"](cand)
    assert len(blender["launched"]) == 1                                                                        # nothing was started


def test_a_qualification_trial_launches_only_on_its_marked_copy_and_never_on_a_candidate(blender):
    repo = blender["repo"]
    _pin_blender(repo, "4.6.0")
    cand = repo / "candidate.blend"
    cand.write_bytes(b"x")
    env = {L.QUALIFICATION_ENV: "blender-4.6"}
    with pytest.raises(writer_gate.GateRefused, match="runs only on an isolated copy marked for it"):
        blender["run"](cand, env)                                                                               # naming a qualification does not open the production candidate to it
    copy = repo / "builds/_qualification/blender-4.6/work"
    L.mark_qualification_copy(copy, "blender-4.6", "blender", "4.6.0", source=cand)
    (copy / "candidate.blend").write_bytes(b"x")
    assert blender["run"](copy / "candidate.blend", env).returncode == 0 and len(blender["launched"]) == 1    # the diagnostic copy can be opened, exported, measured
    with pytest.raises(writer_gate.GateRefused, match="qualification sdk-3.10.6 is not a trial of blender 4.6.0"):
        blender["run"](copy / "candidate.blend", {L.QUALIFICATION_ENV: "sdk-3.10.6"})                         # another entry's trial does not cover this version
    assert L.production_refusals(copy / "candidate.blend") and not L.production_refusals(cand)


def test_a_failed_trial_is_not_relaunched_on_resume_and_is_after_its_inputs_change(blender):
    repo = blender["repo"]
    _pin_blender(repo, "4.6.0")
    copy = repo / "builds/_qualification/blender-4.6/work"
    L.mark_qualification_copy(copy, "blender-4.6", "blender", "4.6.0")
    (copy / "c.blend").write_bytes(b"x")
    env = {L.QUALIFICATION_ENV: "blender-4.6"}
    blender["run"](copy / "c.blend", env)
    art = repo / "builds/_qualification/blender-4.6/export.json"
    art.write_text("{}", "utf-8")
    L.record_qualification(repo, "blender-4.6", {"run_kind": "isolated_copy", "level": "exported", "result": "FAIL", "subject": {"component": "blender", "version": "4.6.0"}, "claims": ["export"],
                                                 "artifacts": [{"path": "builds/_qualification/blender-4.6/export.json", "sha256": L._file_sha(art)}]})
    with pytest.raises(writer_gate.GateRefused, match="already decided on these exact inputs \\(a failed trial\\)"):
        blender["run"](copy / "c.blend", env)                                                                   # resume: the rejected trial is not run again
    assert len(blender["launched"]) == 1
    t = L.load(repo)
    next(e for e in t["entries"] if e["id"] == "blender-4.6")["smallest_test"] = "one export of a copy on 4.6.0 with the exporter fix from release notes 4.6.0a"      # new causal evidence: a revised trial
    (repo / L.TABLE).write_text(json.dumps(t), "utf-8")
    assert blender["run"](copy / "c.blend", env).returncode == 0 and len(blender["launched"]) == 2


# --------------------------------------------------------------------------- every Unity job
def _project(root, name, editor="2022.3.22f1", sdk="3.10.4"):
    p = root / name
    (p / "ProjectSettings").mkdir(parents=True)
    (p / "Packages").mkdir()
    (p / "ProjectSettings/ProjectVersion.txt").write_text("m_EditorVersion: %s\nm_EditorVersionWithRevision: %s (abc)\n" % (editor, editor), "utf-8")
    (p / "Packages/vpm-manifest.json").write_text(json.dumps({"dependencies": {"com.vrchat.avatars": {"version": sdk}}, "locked": {"com.vrchat.avatars": {"version": sdk}, "com.vrchat.base": {"version": sdk}}}), "utf-8")
    return p


@pytest.fixture
def unity(tmp_path, monkeypatch):
    repo = _repo(tmp_path, [], [], entries=[SDK_ENTRY], baseline=BASE)
    monkeypatch.delenv(L.QUALIFICATION_ENV, raising=False)
    started = []
    monkeypatch.setattr(UR, "run_locked", lambda editor, project, method, log, extra=(), **kw: started.append((str(project), method, kw.get("env"))) or {"status": "COMPLETED", "ok": True})
    from factory.avatar import bridge
    monkeypatch.setattr(bridge, "find_editor", lambda repo: {"path": "Unity.exe"})

    def run(project, env=None):
        return UR.run_project_job(project, "LordZShip.Build", tmp_path / "log.txt", repo=repo, env=env)
    return {"repo": repo, "run": run, "started": started, "tmp": tmp_path}


def test_the_unity_runner_launches_the_baseline_project_and_refuses_another_sdk_or_editor_before_the_editor(unity):
    tmp = unity["tmp"]
    assert unity["run"](_project(tmp, "p-ship-a"))["status"] == "COMPLETED" and len(unity["started"]) == 1
    res = unity["run"](_project(tmp, "p-ship-b", sdk="3.10.6"))
    assert res["status"] == "REFUSED_VERSION" and res["ok"] is False and "vrchat_sdk 3.10.6 is not the qualified 3.10.4" in res["reason"]
    res = unity["run"](_project(tmp, "p-ship-c", editor="6000.0.23f1"))
    assert res["status"] == "REFUSED_VERSION" and "outside the 2022.3 line" in res["reason"]
    assert len(unity["started"]) == 1                                                                           # neither reached the Editor, the lease or the project lock
    assert unity["run"](_project(tmp, "fixture-without-versions", editor="2022.3.22f1", sdk="3.10.4"))["status"] == "COMPLETED"
    bare = tmp / "bare"
    bare.mkdir()
    assert unity["run"](bare)["status"] == "COMPLETED"                                                          # versions that cannot be read are not this gate's finding: existing projects and fixtures keep working


def test_a_qualification_copy_can_import_build_and_capture_but_a_production_project_cannot_borrow_the_trial(unity):
    tmp, repo = unity["tmp"], unity["repo"]
    env = {L.QUALIFICATION_ENV: "sdk-3.10.6"}
    prod = _project(tmp, "p-ship-prod", sdk="3.10.6")
    res = unity["run"](prod, env)
    assert res["status"] == "REFUSED_VERSION" and "runs only on an isolated copy marked for it" in res["reason"] and unity["started"] == []
    copy = _project(tmp / "builds/_qualification/sdk-3.10.6", "p-ship-copy", sdk="3.10.6")
    L.mark_qualification_copy(copy, "sdk-3.10.6", "vrchat_sdk", "3.10.6", source="builds/_unity/p-ship-a")
    for method in ("build", "readback", "captures"):                                                            # the diagnostic copy runs the same jobs to collect evidence
        assert unity["run"](copy, env)["status"] == "COMPLETED"
    assert len(unity["started"]) == 3 and all(s[2] == env for s in unity["started"])
    assert unity["run"](copy)["status"] == "REFUSED_VERSION"                                                    # ...and only as the named trial
    _trial(repo, artifact="builds/_qualification/sdk-3.10.6/readback.json")                                    # the trial's one bounded run is recorded (PASS)
    res = unity["run"](copy, env)
    assert res["status"] == "REFUSED_VERSION" and "used its 1 bounded trial(s)" in res["reason"]               # a passed trial is not an open door either: adoption is a separate checked step
    L.adopt(repo, "sdk-3.10.6", claims=["unity_import"], evidence_level="exported", why="qualified on a project copy")
    assert unity["run"](prod)["status"] == "COMPLETED"                                                          # separately qualified and adopted: now the version may run in production


# --------------------------------------------------------------------------- a qualification copy never becomes a candidate, a test-menu bundle or a promotion
def test_the_chain_refuses_to_adopt_a_qualification_copy_and_still_runs_its_evidence_stages(tmp_path):
    from tests.unit.phase.test_ship_finish_chain import _chain
    from tools.phase import ship_finish_chain as SC
    calls = []
    ch, repo, can, blend = _chain(tmp_path, "q1", unity=lambda *a: calls.append(a[1]) or {"ok": True})
    ch.run(["export"])                                                                                          # export of the copy is ordinary evidence work
    L.mark_qualification_copy(ch.proj, "sdk-3.10.6", "vrchat_sdk", "3.10.6")
    with pytest.raises(SC.ChainError, match="adopt refused: .*excluded from production adoption, the test menu and promotion"):
        ch.adopt()
    assert not (ch.work / "assemble-report.json").exists()


def test_successor_records_refuse_a_qualification_copy(tmp_path):
    from tools.phase import successor_records as SR
    copy = tmp_path / "builds/_qualification/sdk-3.10.6"
    L.mark_qualification_copy(copy, "sdk-3.10.6", "vrchat_sdk", "3.10.6")
    (copy / "attempt.blend").write_bytes(b"x")
    with pytest.raises(SystemExit, match="successor records refused: .*qualification copy for sdk-3.10.6"):
        SR.main(["--from", "a", "--to", "b", "--avatar", "p", "--note", "n", "--title", "t", "--blend", str(copy / "attempt.blend")], repo=tmp_path)
    assert not (tmp_path / "manifests").exists()


def test_the_human_test_gate_reads_the_same_exclusion():
    """The gate's own suites cover certify(); this pins that the gate calls the exclusion on the candidate's project and model, and what the exclusion answers."""
    src = (Path(L.__file__).parents[1] / "avatar" / "humantest.py").read_text(encoding="utf-8")
    assert '_learning.production_refusals((manifest.get("unity") or {}).get("project"), (manifest.get("source_assets") or {}).get("fbx"))' in src
    assert L.production_refusals(None, "") == []


# --------------------------------------------------------------------------- qualification dispatch (the command)
def test_the_qualify_command_runs_one_fixture_trial_records_it_and_does_not_rerun_a_failure(tmp_path, capsys):
    from tools.af import recipes as CLI
    entry = {**SDK_ENTRY, "id": "meshy-contract", "proposed": {}, "subject": {"component": "meshy_request_contract", "version": "2026-11-03"}, "smallest_test": "an offline request-schema fixture"}
    repo = _repo(tmp_path, [], [], entries=[entry], baseline=BASE)
    (repo / "tests").mkdir()
    (repo / "tests/test_contract.py").write_text("def test_payload():\n    assert 1 + 1 == 3\n", "utf-8")
    rc = CLI.main(["--repo", str(repo), "software", "qualify", "meshy-contract", "--fixture", "tests/test_contract.py", "--claim", "request_schema"])
    out = json.loads(capsys.readouterr().out)
    e = _entry(repo, "meshy-contract")
    assert rc == 1 and out["result"] == "FAIL" and e["failed_qualification"] is True and (repo / out["receipt"]).is_file()
    logs = sorted((repo / "builds/_qualification/meshy-contract").glob("fixture-*.log"))
    assert len(logs) == 1 and "assert 1 + 1 == 3" in logs[0].read_text("utf-8")                                 # the real run's output is the artifact
    rc = CLI.main(["--repo", str(repo), "software", "qualify", "meshy-contract", "--fixture", "tests/test_contract.py", "--claim", "request_schema"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and "already decided on these exact inputs (a failed trial)" in out["refused"][0]
    assert len(sorted((repo / "builds/_qualification/meshy-contract").glob("fixture-*.log"))) == 1             # nothing ran
    assert CLI.main(["--repo", str(repo), "software", "check", "--component", "vrchat_sdk", "--version", "3.10.6"]) == 1
    assert CLI.main(["--repo", str(repo), "software", "check", "--component", "vrchat_sdk", "--version", "3.10.4"]) == 0


def test_a_passing_fixture_trial_reaches_exercised_and_changes_no_disposition(tmp_path):
    entry = {**SDK_ENTRY, "id": "meshy-contract", "proposed": {}, "subject": {"component": "meshy_request_contract", "version": "2026-11-03"}, "smallest_test": "an offline request-schema fixture"}
    repo = _repo(tmp_path, [], [], entries=[entry], baseline=BASE)
    got = L.qualify_fixture(repo, "meshy-contract", "tests/test_contract.py", claims=["request_schema"], run=lambda cmd, cwd: (0, "1 passed"))
    e = _entry(repo, "meshy-contract")
    assert got["result"] == "PASS" and e["disposition"] == "qualification_needed" and e["evidence"][0]["level"] == "exercised"
    with pytest.raises(L.LearningError):
        L.adopt(repo, "meshy-contract", claims=["request_schema"], evidence_level="exported", why="x")        # a fixture pass is not an exported result
    L.adopt(repo, "meshy-contract", claims=["request_schema"], evidence_level="exercised", why="the offline contract fixture passes")
    assert _entry(repo, "meshy-contract")["disposition"] == "adopted_with_evidence"
