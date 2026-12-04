"""tools/runtime_probe/unity_run.py with a fake Editor: a compile error is caught BEFORE any window would open, a job that hits one is stopped cleanly, and a clean job is classified from its marker."""
import json
import sys
import textwrap

from tools.runtime_probe import unity_run as R

FAKE = textwrap.dedent('''
    import json, os, sys, time
    a = sys.argv[1:]
    log = a[a.index("-logFile") + 1]
    job = "-executeMethod" in a
    if not job:
        open(log, "w").write(os.environ.get("FAKE_PRE_LOG", "ok\\nExiting batchmode successfully now!\\n"))
        sys.exit(int(os.environ.get("FAKE_PRE_RC", "0")))
    open(os.environ["FAKE_JOB_MARK"], "w").write("launched")
    open(log, "w").write(os.environ.get("FAKE_JOB_LOG", "starting\\n"))
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
    out = a[a.index("-afCaptureOut") + 1] if "-afCaptureOut" in a else None
    if out and os.environ.get("FAKE_WRITE_DONE", "1") == "1":
        os.makedirs(out, exist_ok=True)
        d = {"status": "COMPLETED", "exit_code": 0, "closes_editor": True}
        for k, f in (("run_id", "-afRunId"), ("avatar_id", "-afAvatarId"), ("candidate_sha256", "-afCandidate"), ("operation", "-afOperation"), ("project", "-projectPath")):
            if f in a: d[k] = a[a.index(f) + 1]
        open(os.path.join(out, "DONE.json"), "w").write(json.dumps(d))
''')


def _setup(tmp_path):
    fake = tmp_path / "fake_unity.py"; fake.write_text(FAKE, encoding="utf-8")
    proj = tmp_path / "proj"; (proj / "Assets" / "Editor").mkdir(parents=True)
    (proj / "Assets" / "Editor" / "A.cs").write_text("class A {}", encoding="utf-8")
    return [sys.executable, str(fake)], proj


def test_a_compile_error_is_caught_in_the_preflight_and_no_job_is_launched(tmp_path, monkeypatch):
    cmd, proj = _setup(tmp_path)
    mark = tmp_path / "launched"
    monkeypatch.setenv("FAKE_JOB_MARK", str(mark))
    monkeypatch.setenv("FAKE_PRE_LOG", "Assets\\Editor\\A.cs(246,85): error CS1503: Argument 2: cannot convert from 'out Vector3' to 'out Vector3[]'\n")
    monkeypatch.setenv("FAKE_PRE_RC", "1")
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "job.log", [], poll=0.1)
    assert res["status"] == "COMPILE_ERROR" and res["stage"] == "preflight" and res["job_launched"] is False
    assert res["errors"] == ["Assets\\Editor\\A.cs(246,85): error CS1503: Argument 2: cannot convert from 'out Vector3' to 'out Vector3[]'"]
    assert not mark.exists() and not (proj / ".af-compile-ok.json").exists()           # never launched, and the failing set is not remembered as good


def test_a_clean_job_is_classified_from_its_marker_and_the_compile_check_is_cached(tmp_path, monkeypatch):
    cmd, proj = _setup(tmp_path)
    mark = tmp_path / "launched"; out = tmp_path / "out"
    monkeypatch.setenv("FAKE_JOB_MARK", str(mark))
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "job.log", ["-afCaptureOut", str(out)], out_dir=out, poll=0.1)
    assert res["status"] == "COMPLETED" and mark.exists() and (proj / ".af-compile-ok.json").is_file()
    monkeypatch.setenv("FAKE_PRE_LOG", "error CS0000 would be here if the preflight ran again\n")
    res2 = R.run_job(cmd, proj, "X.Run", tmp_path / "job2.log", ["-afCaptureOut", str(out)], out_dir=out, poll=0.1)
    assert res2["status"] == "COMPLETED"                                                # unchanged scripts: the preflight is skipped
    (proj / "Assets" / "Editor" / "A.cs").write_text("class A { int x; }", encoding="utf-8")
    monkeypatch.setenv("FAKE_PRE_LOG", "ok\nExiting batchmode successfully now!\n")
    res3 = R.run_job(cmd, proj, "X.Run", tmp_path / "job3.log", [], poll=0.1)
    assert json.loads((proj / ".af-compile-ok.json").read_text())["signature"] == R.compile_signature(proj, cmd)      # changed scripts were checked again, verified, and remembered


def test_a_job_that_hits_a_compile_error_while_running_is_stopped_not_left_on_a_dialog(tmp_path, monkeypatch):
    cmd, proj = _setup(tmp_path)
    (proj / ".af-compile-ok.json").write_text(json.dumps({"signature": R.compile_signature(proj, cmd)}), encoding="utf-8")      # as if the preflight had passed
    monkeypatch.setenv("FAKE_JOB_MARK", str(tmp_path / "launched"))
    monkeypatch.setenv("FAKE_JOB_LOG", "Assets\\Editor\\B.cs(5,9): error CS0103: The name 'x' does not exist\nSafe Mode: Only loading a subset of assemblies\n")
    monkeypatch.setenv("FAKE_SLEEP", "30")                                                # it would sit there, as the Editor does on its Safe Mode dialog
    t = __import__("time").time()
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "job.log", [], poll=0.2)
    assert res["status"] == "COMPILE_ERROR" and res["stage"] == "job" and res["job_launched"] is True
    assert res["errors"] and "closed politely" in res["stopped"] or "forced" in res["stopped"]
    assert __import__("time").time() - t < 25                                             # stopped well before the 30 s it would have waited
