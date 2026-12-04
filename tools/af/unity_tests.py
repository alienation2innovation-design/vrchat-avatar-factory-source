"""Run the bridge's known-answer tests INSIDE the Unity editor.

    python -m tools.af.unity_tests <lineage manifest id> [--timeout S]

WHY. The C# harnesses under tests/csharp compiled the live bridge files into
standalone executables and ran them from Git's sh.exe. Windows Smart App
Control blocked two of those unsigned local executables (CodeIntegrity
3077/3118: pinch_controls.exe 2026-09-28 20:34, tpose_reference.exe 23:41).
That is a test-ENVIRONMENT failure, never a result: those harnesses are not
relaunched, and their verification stays PENDING until it passes here.

HOW. Unity's own supported workflow: the Unity Test Framework (EditMode),
`-batchmode -nographics -runTests -testPlatform EditMode -assemblyNames
AvatarFactory.Bridge.Tests -testResults <xml>`. The tests (`unity/tests/`)
are compiled and loaded by the signed editor the same way the bridge is and
call the LIVE bridge code. Route proved 2026-09-29 (RouteProbeTests passed,
no CodeIntegrity event).

THE VERDICT (`judge`, Codex 2026-09-29: the first version counted test
cases only and called a FAILED suite containing one passed test PASS):
PASS only if Unity exited 0, a non-empty results file was written by THIS
run, the root run and EVERY suite passed (a SetUp/TearDown/fixture failure
fails its suite), every EXPECTED test (`unity/tests/EXPECTED-TESTS.txt`) is
present and passed, and no expected test was skipped or inconclusive.
Anything else is FAIL, or NO_RESULTS when there is nothing to judge.

RECEIPTS. Every run writes its own `unity-tests-<UTC>.json` beside the
evidence -- HEAD, the sha256 of every bridge and test source, the command,
the exit code and the results file's sha256 -- and `unity-tests.json`
points at the latest. A receipt is bound to the code it ran.

Exit 0 PASS; 1 FAIL; 2 NO_RESULTS or the run could not start.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TESTS_SOURCE = Path("unity") / "tests"
TESTS_TARGET = Path("Assets") / "AvatarFactory" / "Tests" / "Editor"
EXPECTED = TESTS_SOURCE / "EXPECTED-TESTS.txt"
ASSEMBLY = "AvatarFactory.Bridge.Tests"
#: fixtures the ported harness tests read at run time through AF_REPO_ROOT;
#: bound into the receipt with the sources, so a changed fixture is a
#: different run
FIXTURES = (Path("tests") / "csharp" / "tpose_reference" / "fixture",
            Path("tests") / "csharp" / "pinch_controls" / "fixture",
            Path("tests") / "fixtures" / "humanoid_reference",
            Path("tests") / "fixtures" / "twist_helpers")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sync_tests(repo_root: Path, project_root: Path) -> list:
    src = Path(repo_root) / TESTS_SOURCE
    dst = Path(project_root) / TESTS_TARGET
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for item in sorted(src.rglob("*")):
        if item.is_file() and item.suffix in (".cs", ".asmdef", ".json", ".txt"):
            target = dst / item.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            copied.append(item.relative_to(src).as_posix())
    return copied


def expected_tests(repo_root: Path = REPO_ROOT) -> list:
    path = Path(repo_root) / EXPECTED
    if not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def _passed(result) -> bool:
    return (result or "").split("(")[0] == "Passed"


def judge(xml_path, exit_code, expected, *, started_at=None, run_binding=None) -> dict:
    """The verdict of one run. Pure: reads the file, never Unity.  `run_binding` (unity_run.bind_outputs) says whether this results file belongs to THIS run and to the exact test+bridge sources; when it is
    given and is not BOUND the run is NO_RESULTS whatever the file says (a results file is not evidence of a run it cannot be tied to)."""
    reasons = []
    if run_binding is not None and run_binding.get("status") != "BOUND":
        return {"verdict": "NO_RESULTS", "reasons": ["the results are not bound to this run and these sources: " + "; ".join(run_binding.get("problems") or ["unbound"])], "unity_exit": exit_code}
    xml_path = Path(xml_path) if xml_path else None
    if xml_path is None or not xml_path.is_file() or xml_path.stat().st_size == 0:
        return {"verdict": "NO_RESULTS", "reasons": ["no (or an empty) results file was written"],
                "unity_exit": exit_code}
    if started_at is not None and xml_path.stat().st_mtime < started_at:
        return {"verdict": "NO_RESULTS", "reasons": ["the results file predates this run"], "unity_exit": exit_code}
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        return {"verdict": "NO_RESULTS", "reasons": ["unreadable results: %s" % exc], "unity_exit": exit_code}
    if exit_code != 0:
        reasons.append("Unity exited %r" % exit_code)
    if root.tag != "test-run":
        reasons.append("the results root is <%s>, not <test-run>" % root.tag)
    elif not _passed(root.get("result")):
        reasons.append("the test run's result is %r" % root.get("result"))
    suites = []
    for s in root.iter("test-suite"):
        row = {"name": s.get("fullname") or s.get("name"), "type": s.get("type"), "result": s.get("result"),
               "site": s.get("site")}
        suites.append(row)
        if not _passed(row["result"]):
            reasons.append("suite %s: %s%s" % (row["name"], row["result"],
                                                (" at " + row["site"]) if row["site"] else ""))
    cases = []
    for tc in root.iter("test-case"):
        msg = tc.find("./failure/message")
        cases.append({"name": tc.get("fullname") or tc.get("name"), "result": tc.get("result"),
                      "site": tc.get("site"),
                      "message": (msg.text or "").strip()[:2000] if msg is not None else None})
    if not cases:
        reasons.append("no test case ran")
    # UNIQUE IDENTITIES: a duplicated fullname lets a passed copy mask a
    # failed one (a dict keeps whichever came last), so duplicates fail
    from collections import Counter
    dup_cases = sorted(n for n, k in Counter(c["name"] for c in cases).items() if k > 1)
    if dup_cases:
        reasons.append("duplicate test identities in the results: %s" % dup_cases[:10])
    dup_expected = sorted(n for n, k in Counter(expected).items() if k > 1)
    if dup_expected:
        reasons.append("duplicate entries in the expected-test list: %s" % dup_expected[:10])
    # COUNTERS: the run's own totals must agree with the cases it lists
    for attr, want in (("total", len(cases)),
                       ("passed", sum(_passed(c["result"]) for c in cases)),
                       ("failed", sum((c["result"] or "").split("(")[0] == "Failed" for c in cases))):
        got = root.get(attr) if root.tag == "test-run" else None
        if got is not None and got.isdigit() and int(got) != want:
            reasons.append("the run's %s counter says %s but %d cases are listed" % (attr, got, want))
    # SUBSTITUTION: a case that is not expected runs in our assembly -- a
    # renamed or swapped test keeps the count and hides the missing one
    unexpected = sorted({c["name"] for c in cases} - set(expected)) if expected else []
    if unexpected:
        reasons.append("tests ran that the expected list does not name: %s" % unexpected[:10])
    by_name = {c["name"]: c for c in cases}
    missing = [n for n in expected if n not in by_name]
    if missing:
        reasons.append("expected tests did not run: %s" % missing[:20]
                       + (" (+%d more)" % (len(missing) - 20) if len(missing) > 20 else ""))
    not_passed = [n for n in expected if n in by_name and not _passed(by_name[n]["result"])]
    if not_passed:
        reasons.append("expected tests did not pass: %s" % not_passed[:20])
    failed = [c for c in cases if (c["result"] or "").split("(")[0] == "Failed"]
    if failed:
        reasons.append("%d test case(s) failed" % len(failed))
    if not expected:
        reasons.append("no expected-test list (unity/tests/EXPECTED-TESTS.txt): coverage cannot be judged")
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "unity_exit": exit_code,
            "total": len(cases), "passed": sum(_passed(c["result"]) for c in cases),
            "failed": failed, "missing_expected": missing, "suites": len(suites),
            "results_sha256": _sha(xml_path)}


def code_binding(repo_root: Path = REPO_ROOT) -> dict:
    head = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True)
    files = {}
    for base in (Path("unity") / "bridge", TESTS_SOURCE) + FIXTURES:
        for p in sorted((Path(repo_root) / base).rglob("*")):
            if p.is_file():
                files[p.relative_to(repo_root).as_posix()] = _sha(p)
    return {"head": head.stdout.strip(), "sources": files,
            "sources_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def main(argv=None) -> int:
    import os
    from factory.avatar import bridge, editor_lock
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("lineage")
    ap.add_argument("--timeout", type=float, default=1800.0)
    a = ap.parse_args(argv)
    manifest = json.loads((REPO_ROOT / "manifests" / (a.lineage + ".json")).read_text(encoding="utf-8"))
    project_root = REPO_ROOT / manifest["unity"]["project"]
    evidence = REPO_ROOT / bridge.EVIDENCE_DIR / manifest["avatar"]["id"]
    evidence.mkdir(parents=True, exist_ok=True)
    owner = editor_lock.observe(project_root, evidence)
    if owner.must_refuse:
        print(editor_lock.refusal(owner, project_root))
        return 2
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    binding = code_binding()
    editor = bridge.find_editor(REPO_ROOT)
    synced = bridge.sync_bridge(REPO_ROOT, project_root)
    tests = sync_tests(REPO_ROOT, project_root)
    results = evidence / ("unity-tests-%s-results.xml" % stamp)
    log = evidence / ("unity-tests-%s-unity.log" % stamp)
    cmd = [editor["path"], "-batchmode", "-nographics", "-projectPath", str(project_root),
           "-runTests", "-testPlatform", "EditMode", "-testResults", str(results), "-logFile", str(log),
           # OUR assembly only: the SDK ships its own tests (one exercises a
           # send path), and running a third party's suite is not this tool's job
           "-assemblyNames", ASSEMBLY]
    started = time.time()
    run_id = uuid.uuid4().hex
    cmd += ["-afRunId", run_id, "-afOperation", "unity-tests", "-afCandidate", binding["sources_sha256"]]      # the run's identity; the candidate IS the bridge + test sources and fixtures
    # the tests find the repo's fixtures through AF_REPO_ROOT, never a guessed
    # path, and write what the Python side re-reads (e.g. the T-pose solver's
    # facts) under AF_UNITY_TEST_OUT, a directory of THIS run
    out_dir = evidence / ("unity-tests-%s-out" % stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    watchdog_stop = None
    from tools.runtime_probe import unity_run
    env = dict(os.environ, AF_REPO_ROOT=str(REPO_ROOT), AF_UNITY_TEST_OUT=str(out_dir))
    try:
        from factory.supervisor.lease import WriterLease
        from tools.runtime_probe import unity_run                  # the shared protections: the Unity writer lease, then a VERIFIED compile before the tests start
        with WriterLease(REPO_ROOT, resource="unity", holder="unity_tests:" + a.lineage, timeout=120):
            blocked = unity_run.preflight([editor["path"]], project_root, evidence, memory_repo=REPO_ROOT) or unity_run.ram_refusal(REPO_ROOT, "unity-tests", True, project_root, stage="job")
            if blocked:
                print("not launched: %s %s" % (blocked["status"], "; ".join(blocked.get("errors") or blocked.get("evidence") or [])[:600]))
                return 3
            from factory.vrchat import probe
            wd = unity_run.LogWatchdog(log)                      # a compile error or Safe Mode stops THIS Editor instead of leaving it on a dialog until the timeout
            proc = probe.run_command(cmd, timeout=a.timeout, env=env, watchdog=wd)
            watchdog_stop = wd.result
        exit_code = "TIMEOUT" if proc.returncode == probe.TIMEOUT_RETURNCODE else proc.returncode
        if watchdog_stop:
            exit_code = watchdog_stop["status"]
    except subprocess.TimeoutExpired:
        exit_code = "TIMEOUT"
    finished = time.time()
    run_bound = unity_run.bind_outputs([results], run_id=run_id, started_at=started, finished_at=finished, candidate_before=binding["sources_sha256"],
                                       candidate_after=code_binding()["sources_sha256"], identity={"operation": "unity-tests"},
                                       log_text=Path(log).read_text(encoding="utf-8", errors="replace") if Path(log).is_file() else "")
    verdict = judge(results, exit_code, expected_tests(), started_at=started - 1.0, run_binding=run_bound)
    receipt = {"schema": "af-unity-tests/2", "lineage": a.lineage, "stamp": stamp,
               "route": "Unity Test Framework EditMode (-runTests), in the signed editor, assembly " + ASSEMBLY,
               "command": cmd, "code": binding, "bridge_files": len(synced["files"]), "test_files": tests,
               "results": str(results), "log": str(log), "out_dir": str(out_dir), "run_id": run_id, "evidence_binding": run_bound, "watchdog": watchdog_stop, **verdict}
    if verdict["verdict"] == "NO_RESULTS":
        receipt["log_tail"] = bridge.log_tail(log)
    path = evidence / ("unity-tests-%s.json" % stamp)
    path.write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    (evidence / "unity-tests.json").write_text(json.dumps({"latest": str(path), "verdict": verdict["verdict"],
                                                           "stamp": stamp, "head": binding["head"],
                                                           "sources_sha256": binding["sources_sha256"]},
                                                          indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt.get(k) for k in ("verdict", "unity_exit", "total", "passed", "reasons")},
                     indent=1, default=str))
    return {"PASS": 0, "FAIL": 1}.get(verdict["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
