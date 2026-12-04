"""Run one Unity Editor job through the factory's own rules, and never leave a compile failure for a person to deal with.  Avatar-agnostic: the avatar's identity is an argument, never a constant.

    python tools/runtime_probe/unity_run.py PROJECT METHOD LOG [-afSomething value ...]       env UNITY_BATCH=1 (no window), UNITY_QUIT=1 (-quit), AF_AVATAR_ID, AF_CANDIDATE_SHA256, AF_OPERATION

ORDER (all of it inside the Unity writer lease, after the project's own Editor lock is clear; nothing runs before the lease):
  1. COMPILE PREFLIGHT in batch mode (no window, no Safe Mode dialog), whenever the compilation inputs differ from the last set that VERIFIABLY compiled.  Success is cached only when the Editor exited 0, reported
     "Exiting batchmode successfully" and the log holds no C# error; anything else is COMPILE_ERROR (errors listed) or COMPILE_UNVERIFIED (exit status and log evidence listed) and the job is NOT launched.
     The cache key (compile_signature) covers: the Unity version and editor binary, Packages/manifest.json and packages-lock.json, every .cs / .asmdef / .asmref / .rsp / .props / .targets under Assets and
     Packages, and ProjectSettings (scripting defines and API level).
  2. The job.  A run identity (run_id, project, avatar id, candidate sha256, operation) is passed as -afRunId/-afAvatarId/-afCandidate/-afOperation; jobs echo it into DONE.json (AFCapture.WriteDone).  Any DONE.json
     already in the output folder is first QUARANTINED (renamed DONE.json.stale-<time>), so a run that never writes one cannot inherit an old one.  While the job runs the log is watched: a compile error or Safe Mode
     entry stops THAT process (polite close first, forced only if ignored); a time limit stops it as TIMEOUT; a cancel file stops it as CANCELLED.
  3. The outcome is classified from evidence bound to this run (tools/runtime_probe/unity_job.py): COMPLETED / FAILED / COMPILE_ERROR / TIMEOUT / CANCELLED / CRASHED (confirmed only) / COMPLETION_UNCONFIRMED.
  4. EVIDENCE BINDING.  A job that writes its own result files declares them (`outputs`) and the exact candidate it consumed (`candidate`).  Inside the lease the runner hashes the candidate, QUARANTINES any earlier
     copy of each declared output (so nothing that exists afterwards can be an old file), and passes the run identity.  Afterwards `bind_outputs` accepts the run only if the candidate bytes are unchanged, every output
     exists, is non-empty and was written during this run, and no output carries another run's `af_run` stamp; `run-manifest-<run_id>.json` records the chain (candidate sha before/after, each output's sha256).  A job with
     no marker and no declared outputs that merely exits 0 is EXITED_CLEAN_UNBOUND: a diagnostic, never COMPLETED.
Exit status 0 only for COMPLETED.  Standard library plus the factory's lease and editor lock."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import unity_job  # noqa: E402

ERR = re.compile(r"^(?:Assets|Packages)[^\n]*?\(\d+,\d+\): error CS\d+:[^\n]*", re.M)
SAFE = re.compile(r"Safe Mode: Only loading a subset of assemblies|entered Safe Mode", re.I)
SUCCESS_LINE = "Exiting batchmode successfully"
COMPILE_FILE_SUFFIXES = {".cs", ".asmdef", ".asmref", ".rsp", ".props", ".targets"}


EDITOR_FLAGS_ENV = "AF_UNITY_EDITOR_FLAGS"
EDITOR_FLAGS_ALLOWED = ("--burst-disable-compilation",)               # Unity's own documented switch: the Editor runs Burst-compiled jobs as managed code instead


def editor_flags(env=None) -> list:
    """Editor command-line switches a run was asked to add (AF_UNITY_EDITOR_FLAGS, space separated).  A CLOSED list: anything else raises, so the variable cannot become a
    way to pass arbitrary arguments.  2026-11-19: Smart App Control refused the Burst JIT library the Editor had just generated (Code Integrity 3077; the load failed with
    4551).  Windows security is not changed for that; a candidate whose Editor runs need it declares `--burst-disable-compilation` and every launch of that run carries it."""
    raw = (env or {}).get(EDITOR_FLAGS_ENV) or os.environ.get(EDITOR_FLAGS_ENV, "") or ""
    flags = [f for f in raw.split() if f]
    bad = [f for f in flags if f not in EDITOR_FLAGS_ALLOWED]
    if bad:
        raise ValueError("%s names %s; allowed: %s" % (EDITOR_FLAGS_ENV, ", ".join(bad), ", ".join(EDITOR_FLAGS_ALLOWED)))
    return flags


def compile_inputs(project, editor_cmd=None) -> dict:
    """a hash for each kind of input the C# compilation depends on"""
    project = Path(project)

    def h_files(files):
        h = hashlib.sha256()
        for f in sorted(files):
            h.update(str(f.relative_to(project)).replace("\\", "/").encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
        return h.hexdigest()

    def tree(sub):
        base = project / sub
        return [f for f in base.rglob("*") if f.is_file() and f.suffix.lower() in COMPILE_FILE_SUFFIXES] if base.is_dir() else []

    def one(rel):
        f = project / rel
        return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
    editor = None
    if editor_cmd:
        e = Path(str(editor_cmd[-1] if len(editor_cmd) > 1 and str(editor_cmd[0]).lower().endswith(("python", "python.exe")) else editor_cmd[0]))
        editor = {"path": str(e), "size": e.stat().st_size if e.is_file() else None, "mtime": int(e.stat().st_mtime) if e.is_file() else None}
    return {"unity_version": (project / "ProjectSettings" / "ProjectVersion.txt").read_text(encoding="utf-8", errors="replace") if (project / "ProjectSettings" / "ProjectVersion.txt").is_file() else None,
            "editor_binary": editor, "packages_manifest": one("Packages/manifest.json"), "packages_lock": one("Packages/packages-lock.json"), "project_settings": one("ProjectSettings/ProjectSettings.asset"),
            "assets_sources": h_files(tree("Assets")), "packages_sources": h_files(tree("Packages"))}


def compile_signature(project, editor_cmd=None) -> str:
    return hashlib.sha256(json.dumps(compile_inputs(project, editor_cmd), sort_keys=True).encode()).hexdigest()


def errors_in(text) -> list:
    return sorted(set(m.group(0).strip() for m in ERR.finditer(text)))


def stop_process(proc, grace=20.0):
    """a polite close first (taskkill without /F on Windows), forced only after `grace` seconds"""
    if proc.poll() is not None:
        return "already exited"
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid)], capture_output=True, text=True)
    else:
        proc.terminate()
    t = time.time()
    while time.time() - t < grace:
        if proc.poll() is not None:
            return "closed politely"
        time.sleep(0.5)
    proc.kill()
    proc.wait(timeout=30)
    return "forced after %ss" % grace


def log_stop_reason(text):
    """None, or {status, cause, errors}: the Editor's own log says the scripts do not compile or it entered Safe Mode (a dialog nobody should have to close)"""
    errs = errors_in(text)
    if errs:
        return {"status": "COMPILE_ERROR", "cause": None, "errors": errs}
    if SAFE.search(text):
        return {"status": "COMPLETION_UNCONFIRMED", "cause": "SAFE_MODE", "errors": []}
    return None


class LogWatchdog:
    """Called repeatedly with the running process (anything with .poll()); stops THAT process when its log shows a compile error or Safe Mode.  `result` holds what it did.  One implementation for run_job, the
    production bridge (probe.run_command(watchdog=...)) and the viewers' bounded launch window."""

    def __init__(self, log, *, stopper=None):
        self.log, self.stopper, self.result = Path(log), stopper or stop_process, None

    def __call__(self, proc):
        if self.result is not None or proc.poll() is not None:
            return self.result
        text = self.log.read_text(encoding="utf-8", errors="replace") if self.log.is_file() else ""
        why = log_stop_reason(text)
        if why:
            self.result = dict(why, stage="job", job_launched=True, log=str(self.log), stopped=self.stopper(proc),
                               message="the Editor reported compile errors / Safe Mode while running; it was stopped, no dialog is left open")
        return self.result


def ram_refusal(repo, method, batch, project, *, stage):
    """Why this Editor may not start NOW, as the result to report; None when memory admits it.  Called inside the Unity writer lease, immediately before each launch: an admission
    given before a wait for the lease or the project lock says nothing about the memory left after that wait.  An unknown reading refuses."""
    from factory import storage as _st
    a = _st.ram_admission(repo, method, batch)
    if a["ok"]:
        return None
    return {"status": "REFUSED_RESOURCES", "ok": False, "stage": stage, "job_launched": False, "method": method, "project": str(project), "reason": a["why"], "memory": a["numbers"],
            "message": "rechecked inside the Unity lease, immediately before the launch; no Editor was started: " + a["why"]}


def viewer_preflight(editor_cmd, project, work, *, lease, observe, memory_repo=None):
    """Before a long-lived VIEWER opens a project: inside the Unity writer lease, with the project's own Editor lock clear, the scripts must verifiably compile (same cache and rules as a job).  Returns None when the viewer
    may open; otherwise the result to report and the viewer is NOT opened.  A project that an Editor already holds is not compiled again (that Editor is the viewer or someone's): reported as skipped, never as verified."""
    with lease:
        st = observe(project, work)
        if not st.may_launch:
            return {"status": "PREFLIGHT_SKIPPED", "cause": "EDITOR_HOLDS_PROJECT", "job_launched": False, "verified": False, "editor": st.as_dict() if hasattr(st, "as_dict") else str(st)} if not st.must_refuse else                    {"status": "REFUSED", "cause": "EDITOR_HOLDS_PROJECT", "job_launched": False, "message": "a user's Editor holds the project"}
        if memory_repo is None:
            return preflight(editor_cmd, project, work)
        return preflight(editor_cmd, project, work, memory_repo=memory_repo) or ram_refusal(memory_repo, "unity-viewer", False, project, stage="viewer")


def watch_launch(proc_or_pid, log, *, window=60.0, poll=2.0, sleep=time.sleep, clock=time.time, stopper=None, pid_alive=None):
    """The BOUNDED launch window of a viewer: for at most `window` seconds the log is watched and a compile error / Safe Mode closes the viewer it just opened; afterwards the viewer is never touched (it is long-lived
    on purpose).  Returns None (nothing wrong seen) or the stop result."""
    class _P:
        def __init__(self, pid): self.pid = pid
        def poll(self): return None if (pid_alive or _pid_alive)(self.pid) else 0
    proc = proc_or_pid if hasattr(proc_or_pid, "poll") else _P(proc_or_pid)
    if stopper is None and not hasattr(proc_or_pid, "kill"):
        stopper = _stop_pid
    wd = LogWatchdog(log, stopper=stopper)
    end = clock() + window
    while clock() < end:
        if proc.poll() is not None:
            return wd.result
        if wd(proc):
            return wd.result
        sleep(poll)
    return wd.result


def _pid_alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", "PID eq %s" % pid, "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def _stop_pid(proc, grace=20.0):
    pid = proc.pid
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid)], capture_output=True, text=True)
    else:
        os.kill(pid, 15)
    t = time.time()
    while time.time() - t < grace:
        if not _pid_alive(pid):
            return "closed politely"
        time.sleep(0.5)
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, text=True)
    else:
        os.kill(pid, 9)
    return "forced after %ss" % grace


def preflight(editor_cmd, project, work, timeout=900, memory_repo=None):
    """None only when the scripts VERIFIABLY compile (now, or unchanged since they last did); otherwise the result dict to report, and nothing is cached"""
    project = Path(project)
    sig = compile_signature(project, editor_cmd)
    ok = project / ".af-compile-ok.json"
    if ok.is_file():
        try:
            if json.loads(ok.read_text(encoding="utf-8")).get("signature") == sig:
                return None
        except ValueError:
            pass
    if memory_repo is not None:
        refused = ram_refusal(memory_repo, "compile-preflight", True, project, stage="preflight")     # the signature did not match, so this IS an Editor launch; a cached compile launches nothing and needs no memory
        if refused:
            return refused
    log = Path(work) / "compile-preflight.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        # sampled like every job: this is a real Editor, and on 2026-11-06 it was the stage running when the machine ran out of memory
        proc = subprocess.Popen(list(editor_cmd) + editor_flags() + ["-batchmode", "-nographics", "-quit", "-projectPath", str(project), "-logFile", str(log)])
        peak = _Peak(proc.pid)
        ended = time.time() + timeout
        while proc.poll() is None:
            peak.sample()
            if time.time() > ended:
                proc.kill()
                raise subprocess.TimeoutExpired(editor_cmd, timeout)
            time.sleep(1.0)
        rc = proc.returncode
        if memory_repo is not None and peak.bytes:
            from factory import storage as _st
            _st.record_unity_peak(memory_repo, "compile-preflight", True, peak.bytes, project=project)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "stage": "preflight", "job_launched": False, "preflight_log": str(log), "message": "the compile preflight did not finish within %ss; nothing was launched" % timeout}
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    errs = errors_in(text)
    if errs:
        return {"status": "COMPILE_ERROR", "stage": "preflight", "job_launched": False, "errors": errs, "preflight_log": str(log), "exit_status": rc,
                "message": "the project's scripts do not compile: nothing was launched; fix the source and run again"}
    if rc == 0 and SUCCESS_LINE in text:
        ok.write_text(json.dumps({"signature": sig, "inputs": compile_inputs(project, editor_cmd), "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), encoding="utf-8")
        return None
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return {"status": "COMPILE_UNVERIFIED", "stage": "preflight", "job_launched": False, "exit_status": rc, "preflight_log": str(log), "job_launched_note": "not launched",
            "evidence": ["exit status %s" % rc, "the log %s the success line %r" % ("holds" if SUCCESS_LINE in text else "does not hold", SUCCESS_LINE)]
                        + ["log tail: " + l for l in lines[-5:]] + ["log lines mentioning an error: " + l for l in [x for x in lines if re.search(r"\berror\b|exception|failed", x, re.I)][:5]],
            "message": "compilation could not be VERIFIED (no recognised C# error, but no verified success either): nothing was launched and nothing was cached"}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _maybe_sha(path):
    try:
        return _sha(path) if path and Path(path).is_file() else None
    except OSError:
        return None


def quarantine_outputs(outputs) -> list:
    """rename each earlier copy of a declared output aside, so a file found after the run was written by it"""
    moved = []
    for o in outputs:
        o = Path(o)
        if o.is_file():
            stamp = time.strftime("%Y%m%dT%H%M%S")
            dst = o.with_name(o.name + ".stale-" + stamp)
            n = 0
            while dst.exists():
                n += 1
                dst = o.with_name("%s.stale-%s-%d" % (o.name, stamp, n))
            o.rename(dst)
            moved.append(str(dst))
    return moved


def bind_outputs(outputs, *, run_id, started_at, finished_at, candidate_before, candidate_after, identity=None, slack=5.0, log_text=None) -> dict:
    """Does what the job left behind belong to THIS run and to the exact candidate?  BOUND only when: the candidate was hashed before AND after and is unchanged; every declared output exists, is non-empty and was
    written during the run; no output is stamped (`af_run`) by another run, avatar or operation.  `chain` says how: STAMPED (every output is JSON carrying this run's stamp) or MANIFEST (the host-verified chain above).
    UNBOUND carries the problems; an UNBOUND result is a diagnostic and never establishes success."""
    ident = identity or {}
    problems, files, stamped = [], [], 0
    if not outputs:
        problems.append("no output was declared, so nothing can be bound to this run")
    if log_text is not None and run_id not in log_text:
        problems.append("the Unity log does not echo this run's id: the process that wrote these files was not started for this run")
    if not candidate_before:
        problems.append("the candidate was not hashed before the run")
    elif candidate_before != candidate_after:
        problems.append("the candidate bytes changed during the run (%s -> %s)" % (candidate_before[:12], (candidate_after or "missing")[:12]))
    for o in outputs or []:
        o = Path(o)
        row = {"path": str(o), "stamped": False}
        files.append(row)
        if not o.is_file():
            problems.append("declared output missing: %s" % o)
            continue
        st = o.stat()
        row.update({"size": st.st_size, "mtime": st.st_mtime, "sha256": _maybe_sha(o)})
        if st.st_size == 0:
            problems.append("declared output is empty: %s" % o)
        if st.st_mtime < started_at - 1.0 or st.st_mtime > finished_at + slack:
            problems.append("output not written during this run: %s" % o)
        if o.suffix.lower() == ".json":
            try:
                doc = json.loads(o.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                doc = None
            stamp = doc.get("af_run") if isinstance(doc, dict) else None
            if isinstance(stamp, dict):
                for k, want in (("run_id", run_id), ("avatar_id", ident.get("avatar_id")), ("operation", ident.get("operation"))):
                    if want and stamp.get(k) != want:
                        problems.append("%s is stamped by another run (%s %r, this run %r)" % (o.name, k, stamp.get(k), want))
                row["stamped"] = True
                stamped += 1
    ok = not problems
    return {"status": "BOUND" if ok else "UNBOUND", "chain": "STAMPED" if ok and stamped and stamped == len(files) else "MANIFEST", "problems": problems, "files": files,
            "candidate_sha256": candidate_before, "run_id": run_id}


def _write_manifest(work, run_id, doc):
    try:
        (Path(work) / ("run-manifest-%s.json" % run_id)).write_text(json.dumps(doc, indent=1, default=str) + "\n", encoding="utf-8")
    except OSError:
        pass


class _NullLease:
    def __enter__(self): return self
    def __exit__(self, *a): return False


#: Editor arguments whose value is a path the EDITOR will open or write.  The Editor resolves a relative value against
#: the project it opened, never against this Python process's cwd -- found 2026-11-03 when the finish mission (started
#: with repo='.') passed relative -afCaptureOut values and every capture landed under builds/_unity/<project>/builds/...
#: where no audit looked, so the adapters reported "missing outputs" after exit-0 runs.  Absolutised here, at the one
#: boundary every caller crosses, so no caller has to remember.
PATH_FLAGS = ("-afCaptureOut", "-afDump", "-afOut", "-afBoneDump", "-afManifest", "-afFxSpec", "-afSpec", "-afReport")


def absolutise_args(extra, log=None, cwd=None):
    """`extra` with every PATH_FLAGS value made absolute (against `cwd`, default this process's cwd); `log` likewise.
    Pure; returns (extra, log).  Non-path values and already-absolute values are untouched."""
    base = Path(cwd) if cwd else Path.cwd()
    out = list(extra)
    for i in range(len(out) - 1):
        if str(out[i]) in PATH_FLAGS:
            v = Path(str(out[i + 1]))
            if str(v) and not v.is_absolute():
                out[i + 1] = str((base / v).resolve())
    if log is not None:
        log = Path(log)
        if not log.is_absolute():
            log = (base / log).resolve()
    return out, log


def run_job(editor_cmd, project, method, log, extra=(), *, batch=False, quit_after=False, out_dir=None, lease=None, poll=2.0, timeout=3000, work=None, identity=None, cancel_file=None, env=None, candidate=None, outputs=(), memory_repo=None):
    """identity = {avatar_id, candidate_sha256, operation}: bound into this run's marker.  Everything, the preflight included, happens inside `lease`.
    candidate = the exact file the job consumes; outputs = the files it must produce (EVIDENCE BINDING in the module docstring)."""
    extra, log = absolutise_args(extra, log)
    project, log = Path(project).resolve(), Path(log)
    work = Path(work) if work else log.parent
    lease = lease if lease is not None else _NullLease()
    run_id = uuid.uuid4().hex
    ident = dict(identity or {})
    with lease:
        bad = preflight(editor_cmd, project, work, memory_repo=memory_repo) if memory_repo is not None else preflight(editor_cmd, project, work)
        if bad:
            return bad
        extra = list(extra)
        expect = None
        outputs = [Path(o) for o in (outputs or ())]
        cand_before = _maybe_sha(candidate) if candidate else None
        if memory_repo is not None:
            refused = ram_refusal(memory_repo, method, batch, project, stage="job")      # after the preflight's Editor has gone and the candidate is hashed; before anything is moved aside, so a refusal leaves earlier outputs where they are
            if refused:
                return refused
        quarantined = quarantine_outputs(outputs)
        if cand_before:
            ident = dict(ident, candidate_sha256=cand_before)
        ident.setdefault("operation", method)
        if out_dir is None:
            extra += ["-afRunId", run_id]                                       # the process always knows which run it is; a job that can stamp, does
            for k, flag in (("avatar_id", "-afAvatarId"), ("candidate_sha256", "-afCandidate"), ("operation", "-afOperation")):
                if ident.get(k):
                    extra += [flag, str(ident[k])]
        if out_dir is not None:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            old = out / "DONE.json"
            if old.exists():                                                   # an earlier run's marker is quarantined, never inherited
                old.rename(out / ("DONE.json.stale-%s" % time.strftime("%Y%m%dT%H%M%S")))
            extra += ["-afRunId", run_id]
            expect = {"run_id": run_id, "project": str(project)}
            for k, flag in (("avatar_id", "-afAvatarId"), ("candidate_sha256", "-afCandidate"), ("operation", "-afOperation")):
                if ident.get(k):
                    extra += [flag, str(ident[k])]; expect[k] = ident[k]
        argv = list(editor_cmd) + editor_flags(env) + (["-batchmode", "-nographics"] if batch else []) + (["-quit"] if quit_after else []) + ["-projectPath", str(project), "-executeMethod", method, "-logFile", str(log)] + extra
        if log.exists():
            log.unlink()
        started = time.time()
        proc = subprocess.Popen(argv, env=env)
        active = active_record_path(work, run_id)
        try:
            from factory.avatar.livepreview import proc_start as _ps
            active.write_text(json.dumps({"schema": "af-unity-active-run/1", "run_id": run_id, "editor_pid": proc.pid, "proc_start": _ps(proc.pid), "runner_pid": os.getpid(),
                                          "project": str(project), "method": method, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), "identity": ident},
                                         indent=1, default=str), encoding="utf-8")
        except Exception:  # noqa: BLE001 - the record is for recovery after a dead dispatcher; its absence must not stop the job
            pass
        stopped, timed_out, cancelled = None, False, False
        watchdog = LogWatchdog(log)
        peak = _Peak(proc.pid)
        try:
            while proc.poll() is None:
                time.sleep(poll)
                peak.sample()
                stopped = watchdog(proc)
                if stopped:
                    break
                if cancel_file and Path(cancel_file).exists():
                    cancelled = True; stop_note = stop_process(proc); break
                if time.time() - started > timeout:
                    timed_out = True; stop_note = stop_process(proc); break
        except KeyboardInterrupt:
            cancelled = True; stop_note = stop_process(proc)
        rc = proc.poll()
        finished = time.time()
        if memory_repo is not None and peak.bytes:
            from factory import storage as _st
            _st.record_unity_peak(memory_repo, method, batch, peak.bytes, project=project)
        try:
            active.unlink()                                                    # the Editor ended (by itself, stopped, timed out or cancelled): no live worker is recorded any more
        except OSError:
            pass
        cand_after = _maybe_sha(candidate) if candidate else None
    if stopped:
        (work / "unity_run.status.json").write_text(json.dumps(stopped, indent=1), encoding="utf-8")
        return stopped
    res = unity_job.classify(out_dir, log_path=log, returncode=rc, expect=expect, started_at=started, timed_out=timed_out, cancelled=cancelled)
    binding = None
    if outputs:
        binding = bind_outputs(outputs, run_id=run_id, started_at=started, finished_at=finished, candidate_before=cand_before, candidate_after=cand_after,
                               identity=ident,
                               log_text=log.read_text(encoding="utf-8", errors="replace") if log.is_file() else "")
        if res["status"] == "COMPLETION_UNCONFIRMED" and out_dir is None and rc == 0 and binding["status"] == "BOUND":
            res = {"status": "COMPLETED", "cause": "exit status 0 and every declared output is bound to this run and the exact candidate (%s)" % binding["chain"], "evidence": res["evidence"]}
        elif res["status"] == "COMPLETED" and binding["status"] != "BOUND":
            res = {"status": "COMPLETION_UNCONFIRMED", "cause": "EVIDENCE_NOT_BOUND", "evidence": res["evidence"] + binding["problems"]}
    elif out_dir is None and res["status"] == "COMPLETION_UNCONFIRMED" and rc == 0:
        res = {"status": "EXITED_CLEAN_UNBOUND", "cause": "exit status 0, but no marker and no declared output: nothing ties this run to a result or to the candidate (a diagnostic, not a completion)", "evidence": res["evidence"]}
    res.update({"exit_status": rc, "log": str(log), "run_id": run_id, "binding": binding})
    _write_manifest(work, run_id, {"schema": "af-unity-run-manifest/1", "run_id": run_id, "project": str(project), "method": method, "identity": ident, "candidate": str(candidate) if candidate else None,
                                   "candidate_sha256_before": cand_before, "candidate_sha256_after": cand_after, "quarantined_earlier_outputs": quarantined, "started": started, "finished": finished,
                                   "exit_status": rc, "status": res["status"], "binding": binding, "log": str(log), "log_sha256": _maybe_sha(log)})
    return res


class _Peak:
    """The highest working set of an Editor's process tree seen at the poll points (a sampled measurement: a shorter spike can be missed)."""

    def __init__(self, pid):
        self.pid, self.bytes = pid, 0

    def sample(self):
        from factory import storage as _st
        try:
            self.bytes = max(self.bytes, _st.tree_working_set_bytes(self.pid) or 0)
        except Exception:  # noqa: BLE001 - a failed sample must not stop the job; no number is recorded from nothing
            pass


def active_record_path(work, run_id):
    """Where a running Editor's identity is recorded while it runs: beside the job's logs, one file per run, gone when the Editor ends."""
    return Path(work) / ("active-unity-%s.json" % run_id)


def active_editors(work, alive=None):
    """The Editors recorded as running under `work` whose process is STILL the recorded one (pid and creation time), and the records whose process is gone (a runner that died
    with its Editor, or an Editor that ended while its runner could not remove the record).  {live: [...], dead: [...]}"""
    from factory.avatar.livepreview import proc_start as _ps
    live, dead = [], []
    for f in sorted(Path(work).glob("active-unity-*.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rec["_file"] = str(f)
        ok = (alive or (lambda r: _ps(r.get("editor_pid")) is not None and _ps(r.get("editor_pid")) == r.get("proc_start")))(rec)
        (live if ok else dead).append(rec)
    return {"live": live, "dead": dead}


def run_locked(editor_cmd, project, method, log, extra=(), *, observe, lease_factory, sleep=time.sleep, retry_seconds=20, max_waits=90, **kw):
    """wait for the project's own Editor lock to clear AND the Unity writer lease to be free, then run (preflight inside the lease).  Bounded: it reports instead of waiting for ever."""
    for _ in range(max_waits):
        st = observe(project, Path(log).parent)
        if not st.may_launch:
            print("editor holds project", st.as_dict()); sleep(retry_seconds); continue
        try:
            lease = lease_factory()
            lease.__enter__(); lease.__exit__(None, None, None)           # probe that it is free; the real hold is taken by run_job below
        except Exception as e:                                             # LeaseError or anything else the lease raises
            print("lease busy", str(e)[:100]); sleep(retry_seconds); continue
        return run_job(editor_cmd, project, method, log, extra, lease=lease_factory(), **kw)
    return {"status": "COMPLETION_UNCONFIRMED", "cause": "NOT_STARTED_LOCK_NOT_CLEARED", "evidence": ["the editor lock or the Unity lease was still held after %d waits of %ss" % (max_waits, retry_seconds)]}


def version_refusals(repo, project, env=None) -> list:
    """Why a Unity job may not start in `project` with the Editor and VRChat SDK versions that project actually holds (factory/recipes/learning.launch_refusals).  The qualified baseline starts; a version
    adopted on valid exported evidence starts; anything else only as a named qualification trial (env AF_QUALIFICATION) on the project copy marked for it."""
    from factory.recipes import learning
    q = (env if env is not None else os.environ).get(learning.QUALIFICATION_ENV)
    return learning.launch_refusals(repo, learning.unity_in_use(project), qualification=q, subject=project)


def run_project_job(project, method, log, extra=(), *, batch=False, quit_after=False, out_dir=None, identity=None, timeout=3000, env=None, repo=None, editor_path=None, holder=None, candidate=None, outputs=()):
    """THE entry point for any tool that runs a Unity method in a project: the project's own Editor lock and the capacity-one Unity writer lease are honoured, the compile preflight and the run watchdog apply, and
    the outcome is classified from evidence bound to this run.  Returns the result dict (status COMPLETED only when it completed)."""
    repo = Path(repo) if repo else REPO
    refused = version_refusals(repo, project, env)
    if refused:                                                   # before the Editor, the lease and the project lock: a refusal consumes nothing
        return {"status": "REFUSED_VERSION", "ok": False, "method": method, "project": str(project), "refusals": refused, "reason": "; ".join(refused)}
    from factory import storage as _st
    admitted = _st.ram_admission(repo, method, batch)              # EVERY Unity invocation: before the Editor, the lease and the project lock.  Unknown readings refuse
    if not admitted["ok"]:
        return {"status": "REFUSED_RESOURCES", "ok": False, "method": method, "project": str(project), "reason": admitted["why"], "memory": admitted["numbers"], "message": admitted["why"]}
    from factory.avatar import bridge, editor_lock
    from factory.supervisor.lease import WriterLease
    editor = editor_path or bridge.find_editor(repo)["path"]
    return run_locked([editor], project, method, log, extra, observe=editor_lock.observe, lease_factory=lambda: WriterLease(repo, resource="unity", holder=holder or ("unity_run:" + method), timeout=60),
                      batch=batch, quit_after=quit_after, out_dir=out_dir, identity=identity, timeout=timeout, env=env, candidate=candidate, outputs=outputs, memory_repo=repo)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    project, method, log, extra = a[0], a[1], a[2], a[3:]
    out_dir = extra[extra.index("-afCaptureOut") + 1] if "-afCaptureOut" in extra else None
    ident = {"avatar_id": os.environ.get("AF_AVATAR_ID"), "candidate_sha256": os.environ.get("AF_CANDIDATE_SHA256"), "operation": os.environ.get("AF_OPERATION") or method}
    # AF_CANDIDATE_PATH / AF_OUTPUTS (JSON list): the exact file the job consumes and the files it must write, so a CLI caller gets the same evidence binding as run_project_job (2026-11-05: the ship
    # chain passed neither, so its build jobs ended EXITED_CLEAN_UNBOUND and were waved through on a log grep).
    cand = os.environ.get("AF_CANDIDATE_PATH") or None
    try:
        outs = [str(o) for o in json.loads(os.environ.get("AF_OUTPUTS") or "[]")]
    except ValueError:
        outs = []
    res = run_project_job(project, method, log, extra, batch=os.environ.get("UNITY_BATCH", "0") == "1", quit_after=os.environ.get("UNITY_QUIT", "0") == "1", out_dir=out_dir, identity=ident,
                          candidate=cand, outputs=outs)
    print(json.dumps(res, indent=1))
    return 0 if res.get("status") == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
