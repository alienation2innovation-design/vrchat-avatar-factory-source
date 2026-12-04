"""A result file is evidence of a run only when it is bound to THAT run and to the exact candidate.  Proven by BEHAVIOUR: a real child process stands in for the Editor (it echoes its argv into the log the way Unity does,
writes - or fails to write - its result files), the real run_job / run_command / bind logic judges it.  A clean exit alone is never a completion; an unstamped report is a diagnostic."""
import contextlib
import json
import sys
import textwrap
import time
from pathlib import Path

import pytest

from factory.avatar import bridge as bridge_mod
from tools.af import unity_tests
from tools.runtime_probe import unity_run as R

# a fake Editor: preflight (no -executeMethod) just compiles; the job echoes its argv into the log like Unity, then does what FAKE_MODE says
FAKE = textwrap.dedent('''
    import json, os, sys, time
    a = sys.argv[1:]
    log = a[a.index("-logFile") + 1]
    if "-executeMethod" not in a:
        open(log, "w").write("ok\\nExiting batchmode successfully now!\\n"); sys.exit(0)
    mode = os.environ.get("FAKE_MODE", "write")
    run_id = a[a.index("-afRunId") + 1] if "-afRunId" in a else ""
    open(log, "w").write("job\\n" + ("" if mode == "noecho" else "\\n".join(a) + "\\n"))
    out = os.environ.get("FAKE_OUT")
    cand = os.environ.get("FAKE_CAND")
    if mode in ("write", "noecho", "stamped", "foreign"):
        body = {"result": "PASS"}
        if mode == "stamped": body["af_run"] = {"run_id": run_id, "operation": a[a.index("-afOperation") + 1]}
        if mode == "foreign": body["af_run"] = {"run_id": "some-other-run"}
        open(out, "w").write(json.dumps(body))
    if mode == "alter_candidate":
        open(out, "w").write("{}"); open(cand, "ab").write(b"changed under the run")
''')


def _setup(tmp_path, monkeypatch, mode):
    fake = tmp_path / "fake_unity.py"
    fake.write_text(FAKE, encoding="utf-8")
    proj = tmp_path / "proj"
    (proj / "Assets").mkdir(parents=True)
    (proj / "Assets" / "A.cs").write_text("class A {}", encoding="utf-8")
    cand = tmp_path / "candidate.fbx"
    cand.write_bytes(b"CANDIDATE BYTES")
    out = proj / "result.json"
    monkeypatch.setenv("FAKE_MODE", mode); monkeypatch.setenv("FAKE_OUT", str(out)); monkeypatch.setenv("FAKE_CAND", str(cand))
    return [sys.executable, str(fake)], proj, cand, out


def _run(tmp_path, monkeypatch, mode, **kw):
    cmd, proj, cand, out = _setup(tmp_path, monkeypatch, mode)
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "j.log", [], poll=0.1, candidate=kw.pop("candidate", cand), outputs=kw.pop("outputs", [out]), **kw)
    return res, out, cand


def test_a_clean_exit_with_nothing_declared_is_a_diagnostic_never_a_completion(tmp_path, monkeypatch):
    cmd, proj, _c, _o = _setup(tmp_path, monkeypatch, "none")
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "j.log", [], poll=0.1)
    assert res["status"] == "EXITED_CLEAN_UNBOUND" and res["exit_status"] == 0


def test_outputs_written_by_this_run_on_the_unchanged_candidate_complete_it_with_a_recorded_chain(tmp_path, monkeypatch):
    res, out, cand = _run(tmp_path, monkeypatch, "write")
    assert res["status"] == "COMPLETED" and res["binding"]["status"] == "BOUND" and res["binding"]["chain"] == "MANIFEST"
    man = json.loads((tmp_path / ("run-manifest-%s.json" % res["run_id"])).read_text(encoding="utf-8"))
    assert man["candidate_sha256_before"] == man["candidate_sha256_after"] == R._sha(cand)
    assert man["binding"]["files"][0]["sha256"] == R._sha(out) and man["status"] == "COMPLETED"


def test_a_result_stamped_with_this_run_is_bound_by_the_stamp(tmp_path, monkeypatch):
    res, _o, _c = _run(tmp_path, monkeypatch, "stamped")
    assert res["status"] == "COMPLETED" and res["binding"]["chain"] == "STAMPED"


def test_a_result_left_by_an_earlier_run_cannot_complete_this_one(tmp_path, monkeypatch):
    cmd, proj, cand, out = _setup(tmp_path, monkeypatch, "none")
    out.write_text('{"result": "PASS"}', encoding="utf-8")                                   # an old PASS, fresh enough to fool an mtime check
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "j.log", [], poll=0.1, candidate=cand, outputs=[out])
    assert res["status"] != "COMPLETED" and any("missing" in p for p in res["binding"]["problems"])
    assert not out.exists() and list(proj.glob("result.json.stale-*"))                      # it was set aside, not read


def test_a_result_stamped_by_another_run_is_refused(tmp_path, monkeypatch):
    res, _o, _c = _run(tmp_path, monkeypatch, "foreign")
    assert res["status"] != "COMPLETED"
    assert any("stamped by another run" in p for p in res["binding"]["problems"])


def test_a_candidate_that_changes_under_the_run_is_not_the_candidate_that_was_judged(tmp_path, monkeypatch):
    res, _o, _c = _run(tmp_path, monkeypatch, "alter_candidate")
    assert res["status"] != "COMPLETED" and any("candidate bytes changed" in p for p in res["binding"]["problems"])


def test_a_log_that_never_echoes_the_run_id_does_not_prove_the_files_came_from_this_run(tmp_path, monkeypatch):
    res, _o, _c = _run(tmp_path, monkeypatch, "noecho")
    assert res["status"] != "COMPLETED" and any("does not echo this run's id" in p for p in res["binding"]["problems"])


def test_no_candidate_means_nothing_is_bound(tmp_path, monkeypatch):
    res, _o, _c = _run(tmp_path, monkeypatch, "write", candidate=tmp_path / "does-not-exist.fbx")
    assert res["status"] != "COMPLETED" and any("not hashed" in p for p in res["binding"]["problems"])


# ---------------------------------------------------------------------------------- unity_tests: a results file is judged only when bound
def _xml(path, ok=True):
    path.write_text('<test-run result="%s" total="1" passed="1" failed="0"><test-suite type="Assembly" result="Passed" fullname="s"><test-case fullname="A.B" result="Passed"/></test-suite></test-run>' % ("Passed" if ok else "Failed"), encoding="utf-8")
    return path


def test_a_passing_results_file_that_is_not_bound_to_the_run_is_no_results(tmp_path):
    x = _xml(tmp_path / "r.xml")
    bound = {"status": "BOUND", "problems": []}
    unbound = {"status": "UNBOUND", "problems": ["the Unity log does not echo this run's id"]}
    assert unity_tests.judge(x, 0, ["A.B"], run_binding=bound)["verdict"] == "PASS"
    v = unity_tests.judge(x, 0, ["A.B"], run_binding=unbound)
    assert v["verdict"] == "NO_RESULTS" and "not bound" in v["reasons"][0]
    assert unity_tests.judge(x, 0, ["A.B"])["verdict"] == "PASS"                              # callers that pass no binding are judged as before (pure function)


# ---------------------------------------------------------------------------------- the bridge: only a BOUND report establishes the run
def test_admit_report_only_a_bound_report_establishes_a_result():
    rep = {"result": "PASS"}
    assert R is not None and bridge_mod.admit_report(rep, {"status": "BOUND"}) == (rep, None)
    assert bridge_mod.admit_report(rep, {"status": "UNSTAMPED"}) == (None, rep)               # kept for diagnosis, never success
    assert bridge_mod.admit_report(rep, {"status": "FOREIGN"}) == (None, None)


IDENT = {"run_id": "run-A", "avatar_id": "fox", "operation": "build", "candidate_sha256": "c" * 64}


def _write(tmp_path, body):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    return body, p


@pytest.mark.parametrize("stamp_cand, after, want", [("c" * 64, "c" * 64, "BOUND"), ("d" * 64, "c" * 64, "FOREIGN"), (None, "c" * 64, "UNSTAMPED"), ("c" * 64, "e" * 64, "FOREIGN")])
def test_the_stamp_must_carry_the_candidate_the_run_started_on(tmp_path, stamp_cand, after, want):
    stamp = {"run_id": "run-A", "avatar_id": "fox", "operation": "build"}
    if stamp_cand:
        stamp["candidate_sha256"] = stamp_cand
    body, p = _write(tmp_path, {"result": "PASS", "af_run": stamp})
    assert bridge_mod.bind_report(body, p, IDENT, time.time() - 5, after)["status"] == want


def test_a_report_with_no_stamp_is_unstamped_and_says_why(tmp_path):
    body, p = _write(tmp_path, {"result": "PASS"})
    r = bridge_mod.bind_report(body, p, IDENT, time.time() - 5, "c" * 64)
    assert r["status"] == "UNSTAMPED" and r["problems"]


def test_the_production_bridge_does_not_report_an_unstamped_pass_as_a_pass(tmp_path, monkeypatch):
    """the whole production path with a stand-in Editor process: the same PASS report is a PASS when the run stamped it and REPORT_UNSTAMPED (diagnostic only) when it did not"""
    from tests.unit.avatar.test_bridge import manifest, project
    project(tmp_path)
    (tmp_path / "manifests").mkdir()
    monkeypatch.setattr(bridge_mod, "find_editor", lambda repo_root, pins_path=None: {"version": "2022.3.22f1", "path": "u.exe"})
    monkeypatch.setattr(bridge_mod, "sync_bridge", lambda r, p: {"files": []})
    monkeypatch.setattr(bridge_mod, "_unity_guard", lambda *a, **k: contextlib.nullcontext({}))
    monkeypatch.setattr(bridge_mod, "_candidate_fbx_sha", lambda *a, **k: "c" * 64)
    mode = {"stamp": True}

    def fake_run_command(argv, **kw):
        argv = list(argv)
        report = Path(argv[argv.index("-afOut") + 1]) if "-afOut" in argv else None
        assert report is not None, argv
        body = {"result": "PASS"}
        if mode["stamp"]:
            body["af_run"] = {"run_id": argv[argv.index("-afRunId") + 1], "avatar_id": argv[argv.index("-afAvatarId") + 1], "operation": argv[argv.index("-afOperation") + 1],
                              "candidate_sha256": argv[argv.index("-afCandidate") + 1]}
        report.write_text(json.dumps(body), encoding="utf-8")
        Path(argv[argv.index("-logFile") + 1]).write_text("a log long enough to not look like a handoff\n" * 60, encoding="utf-8")
        from factory.vrchat.probe import Ran
        return Ran(tuple(argv), 0, "", "")

    monkeypatch.setattr(bridge_mod.probes, "run_command", fake_run_command)
    good = bridge_mod.run(tmp_path, manifest(tmp_path), verb="inspect")
    assert good["run_binding"]["status"] == "BOUND" and good["result"] == "PASS" and good["diagnostic_report"] is None
    mode["stamp"] = False
    bad = bridge_mod.run(tmp_path, manifest(tmp_path), verb="inspect")
    assert bad["run_binding"]["status"] == "UNSTAMPED" and bad["result"] == "REPORT_UNSTAMPED" and bad["report"] is None and bad["diagnostic_report"] == {"result": "PASS"}
