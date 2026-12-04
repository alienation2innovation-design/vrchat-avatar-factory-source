"""The four reported failures of tools/runtime_probe/unity_run.py and unity_job.py, each as a negative regression written against the CURRENT behaviour first (they failed before the fix).

  1. a preflight that exits 42 with no recognised C# error was treated as success and cached
  2. a change to Packages/manifest.json did not change the compile signature
  3. the preflight ran before the Unity writer lease was acquired
  4. classify(running=True) accepted an old COMPLETED DONE.json
Everything is synthetic: a fake Editor and two synthetic avatar identities; nothing here names a real avatar."""
import json
import sys
import textwrap

from tools.runtime_probe import unity_job as U
from tools.runtime_probe import unity_run as R

FAKE = textwrap.dedent('''
    import json, os, sys, time
    a = sys.argv[1:]
    log = a[a.index("-logFile") + 1]
    ev = os.environ.get("FAKE_EVENTS")
    def note(x):
        if ev: open(ev, "a").write(x + "\\n")
    if "-executeMethod" not in a:
        note("PREFLIGHT")
        open(log, "w").write(os.environ.get("FAKE_PRE_LOG", "ok\\nExiting batchmode successfully now!\\n"))
        sys.exit(int(os.environ.get("FAKE_PRE_RC", "0")))
    note("JOB")
    open(log, "w").write("job\\n")
    out = a[a.index("-afCaptureOut") + 1] if "-afCaptureOut" in a else None
    if out:
        os.makedirs(out, exist_ok=True)
        rid = a[a.index("-afRunId") + 1] if "-afRunId" in a else None
        d = {"status": "COMPLETED", "exit_code": 0, "closes_editor": True}
        if rid:
            for k, f in (("run_id", "-afRunId"), ("avatar_id", "-afAvatarId"), ("candidate_sha256", "-afCandidate"), ("operation", "-afOperation"), ("project", "-projectPath")):
                if f in a: d[k] = a[a.index(f) + 1]
        open(os.path.join(out, "DONE.json"), "w").write(json.dumps(d))
''')


def _project(tmp_path, name="proj"):
    fake = tmp_path / "fake_unity.py"; fake.write_text(FAKE, encoding="utf-8")
    proj = tmp_path / name
    (proj / "Assets" / "Editor").mkdir(parents=True)
    (proj / "Packages").mkdir()
    (proj / "ProjectSettings").mkdir()
    (proj / "Assets" / "Editor" / "A.cs").write_text("class A {}", encoding="utf-8")
    (proj / "Packages" / "manifest.json").write_text(json.dumps({"dependencies": {"com.x": "1.0.0"}}), encoding="utf-8")
    (proj / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 2022.3.22f1\n", encoding="utf-8")
    return [sys.executable, str(fake)], proj


def test_1_an_unknown_preflight_failure_is_neither_success_nor_cached(tmp_path, monkeypatch):
    cmd, proj = _project(tmp_path)
    monkeypatch.setenv("FAKE_PRE_RC", "42")
    monkeypatch.setenv("FAKE_PRE_LOG", "something unrecognised went wrong\n")                 # no 'error CS', no success line
    res = R.preflight(cmd, proj, tmp_path / "work")
    assert res is not None and res["status"] in ("COMPILE_ERROR", "COMPILE_UNVERIFIED") and res["job_launched"] is False
    assert res["exit_status"] == 42 and res.get("evidence")                                    # actionable: the exit status and what the log did say
    assert not (proj / ".af-compile-ok.json").exists()


def test_1b_a_clean_exit_without_the_success_line_is_not_verified_either(tmp_path, monkeypatch):
    cmd, proj = _project(tmp_path)
    monkeypatch.setenv("FAKE_PRE_RC", "0")
    monkeypatch.setenv("FAKE_PRE_LOG", "the log never says the editor exited successfully\n")
    res = R.preflight(cmd, proj, tmp_path / "work")
    assert res is not None and res["status"] == "COMPILE_UNVERIFIED" and not (proj / ".af-compile-ok.json").exists()


def test_2_the_compile_signature_follows_every_compilation_input(tmp_path):
    cmd, proj = _project(tmp_path)
    base = R.compile_signature(proj, cmd)
    (proj / "Packages" / "manifest.json").write_text(json.dumps({"dependencies": {"com.x": "2.0.0"}}), encoding="utf-8")
    assert R.compile_signature(proj, cmd) != base                                               # packages
    (proj / "Packages" / "manifest.json").write_text(json.dumps({"dependencies": {"com.x": "1.0.0"}}), encoding="utf-8")
    assert R.compile_signature(proj, cmd) == base
    (proj / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 2023.1.0f1\n", encoding="utf-8")
    assert R.compile_signature(proj, cmd) != base                                               # Unity version
    (proj / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 2022.3.22f1\n", encoding="utf-8")
    (proj / "Assets" / "Editor" / "X.asmdef").write_text("{}", encoding="utf-8")
    assert R.compile_signature(proj, cmd) != base                                               # assembly definitions
    (proj / "Assets" / "Editor" / "X.asmdef").unlink()
    (proj / "Assets" / "csc.rsp").write_text("-define:FOO", encoding="utf-8")
    assert R.compile_signature(proj, cmd) != base                                               # compiler settings


def test_3_the_preflight_runs_inside_the_lease_never_before_it(tmp_path, monkeypatch):
    cmd, proj = _project(tmp_path)
    ev = tmp_path / "events.txt"
    monkeypatch.setenv("FAKE_EVENTS", str(ev))

    class Lease:
        def __enter__(self):
            with open(ev, "a") as f: f.write("ENTER\n")
            return self

        def __exit__(self, *a):
            with open(ev, "a") as f: f.write("EXIT\n")
            return False
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "job.log", [], lease=Lease(), poll=0.1)
    assert [x for x in ev.read_text().split()] == ["ENTER", "PREFLIGHT", "JOB", "EXIT"], ev.read_text()


def test_4_an_old_completed_marker_never_establishes_success(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    (out / "DONE.json").write_text(json.dumps({"status": "COMPLETED", "exit_code": 0, "closes_editor": True}), encoding="utf-8")        # left by a previous run
    r = U.classify(out, running=True)
    assert r["status"] == "COMPLETION_UNCONFIRMED" and r["cause"] == "STILL_RUNNING"
    r2 = U.classify(out, returncode=0, expect={"run_id": "this-run"})
    assert r2["status"] != "COMPLETED" and r2["cause"] in ("STALE_OR_FOREIGN_MARKER",)        # a marker that does not carry this run's identity establishes nothing


def test_5_markers_are_bound_to_run_project_candidate_and_operation_two_avatars(tmp_path, monkeypatch):
    cmd, pa = _project(tmp_path, "proj_a")
    _, pb = _project(tmp_path, "proj_b")
    out_a, out_b = tmp_path / "out_a", tmp_path / "out_b"
    ident_a = {"avatar_id": "avatar-a", "candidate_sha256": "a" * 64, "operation": "op-a"}
    ident_b = {"avatar_id": "avatar-b", "candidate_sha256": "b" * 64, "operation": "op-b"}
    ra = R.run_job(cmd, pa, "X.Run", tmp_path / "a.log", ["-afCaptureOut", str(out_a)], out_dir=out_a, identity=ident_a, poll=0.1)
    rb = R.run_job(cmd, pb, "X.Run", tmp_path / "b.log", ["-afCaptureOut", str(out_b)], out_dir=out_b, identity=ident_b, poll=0.1)
    assert ra["status"] == "COMPLETED" and rb["status"] == "COMPLETED"
    done_a = json.loads((out_a / "DONE.json").read_text())
    assert done_a["avatar_id"] == "avatar-a" and done_a["candidate_sha256"] == "a" * 64 and done_a["run_id"] and done_a["operation"] == "op-a"
    # avatar B's marker presented as avatar A's evidence is rejected, and so is a marker from another run of A
    assert U.classify(out_b, returncode=0, expect={"run_id": done_a["run_id"], "avatar_id": "avatar-a", "candidate_sha256": "a" * 64, "operation": "op-a"})["status"] != "COMPLETED"
    assert U.classify(out_a, returncode=0, expect={"run_id": "another-run", "avatar_id": "avatar-a", "candidate_sha256": "a" * 64, "operation": "op-a"})["status"] != "COMPLETED"
    assert U.classify(out_a, returncode=0, expect={"run_id": done_a["run_id"], "avatar_id": "avatar-a", "candidate_sha256": "c" * 64, "operation": "op-a"})["status"] != "COMPLETED"      # a different candidate
    assert U.classify(out_a, returncode=0, expect={"run_id": done_a["run_id"], "avatar_id": "avatar-a", "candidate_sha256": "a" * 64, "operation": "op-a"})["status"] == "COMPLETED"
    # a stale marker in the output folder is quarantined before the next run, so a run that never writes one cannot inherit it
    rc = R.run_job([sys.executable, "-c", "pass"], pa, "X.Run", tmp_path / "c.log", ["-afCaptureOut", str(out_a)], out_dir=out_a, identity=ident_a, poll=0.1)
    assert rc["status"] != "COMPLETED" and not (out_a / "DONE.json").exists() and list(out_a.glob("DONE.json.stale-*"))
