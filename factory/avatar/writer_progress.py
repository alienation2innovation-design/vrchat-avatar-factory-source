"""Visible progress for a HEADLESS Blender writer (Gary, 2026-10-13).

Why this exists: `livepreview.release_blender_for_writer` closes the read-only Blender review viewer before a writer takes the
capacity-one lease, so while a long writer runs nothing shows what it is doing.  The old "live preview" is a post-stage review
system.  This module closes that gap WITHOUT a second Blender process:

  * a progress WINDOW (plain Python/tkinter, not Blender) shows the exact candidate identity, input hash, stage, writer pid, a clear "HEADLESS BLENDER WRITER RUNNING" banner, a LIVE LOG TAIL fed
    from the writer's own stdout/stderr (Blender render progress lines, the REGION_PACKAGE_DONE marker, and the gate rows as they pass or fail), and on failure the exact failure tail.  Headless Blender has
    no viewport, so there is NO screenshot anywhere in this module: nothing renders a frame for the window and nothing reads an image;
  * a CONTROLLER (`run_visible_writer`) opens the window BEFORE it closes the review viewer, refuses to start the writer while any other
    Blender process exists, runs the writer, tails its log into the window state, enforces the progress contract (a progress line within `first_line_s` of the start, else the monitor reports
    STALLED with the writer's pid; and a progress line at least every `max_gap_s`), and on success closes the window and opens the
    verified byte-identical review copy (the caller's publisher command).  On failure the window and its failure tail stay up.
  * `mode="gui"` is the explicit alternative for a writer that can run visibly inside the single leased Blender process
    (Blender started with its UI as THE writer): no second process is ever launched to view.

Visibility is best effort: a window that cannot open, a state file that cannot be written or a review copy that cannot be opened is
recorded under result["visibility"] and NEVER changes `build_ok` or the writer's exit code.

    python -m factory.avatar.writer_progress run --spec <spec.json>
    python -m factory.avatar.writer_progress window --state <state.json>
    python -m factory.avatar.writer_progress demo --state <state.json>
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import os
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "af-writer-progress/1"
BANNER_RUNNING = "HEADLESS BLENDER WRITER RUNNING - the Blender editor is closed so only one Blender process exists (capacity one)"
BANNER_GUI = "BLENDER WRITER RUNNING VISIBLY in the single leased Blender process (no second Blender is launched to view)"
BANNER_FAILED = "WRITER FAILED - the failure tail is kept below"
BANNER_STALLED = "WRITER STALLED - no progress line yet"
BANNER_DONE = "WRITER FINISHED - closing this window and opening the verified review copy"
BANNER_READY = "NO WRITER RUNNING - progress display rehearsal"
NOT_FOR_PRODUCTION = "NOT_FOR_PRODUCTION"


class WriterScriptRefused(RuntimeError):
    """A writer script does not compile: refused before any window, state file, viewer release or Blender process exists (M8: a SyntaxError is found in milliseconds, not after Blender starts)."""


def script_compile_problems(repo_root, writer_cmd: list[str]) -> list[str]:
    """compile every Python script a writer launch names: each .py argument of the command, and each .py path written inside a runner script it names (the generated runner that starts Blender with
    `--python <script>`).  Returns one `path:line: error` string per script that does not compile."""
    root = Path(repo_root)
    seen, out, queue = set(), [], []
    for arg in writer_cmd or []:
        raw = Path(str(arg))
        cand = raw if raw.is_absolute() else root / raw
        if str(arg).endswith(".py") and cand.is_file():
            queue.append(cand)
    while queue:
        path = queue.pop()
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            text = path.read_text("utf-8", "replace")
        except OSError as exc:
            out.append(f"{path}: unreadable ({exc})")
            continue
        try:
            compile(text, str(path), "exec")                  # the same check py_compile makes, without writing a .pyc anywhere
        except SyntaxError as exc:
            out.append(f"{path}:{exc.lineno}: {exc.msg}")
            continue
        for m in re.finditer(r"""['"]([^'"\n]+?\.py)['"]""", text):
            ref = Path(m.group(1).replace("\\\\", "\\"))
            ref = ref if ref.is_absolute() else root / ref
            if ref.is_file() and str(ref.resolve()) not in seen:
                queue.append(ref)
    return out


def legacy_writer_reason(repo_root, writer_cmd: list[str]) -> str | None:
    """Refuse historical launchers by marker or the frozen path registry."""
    root = Path(repo_root).resolve()
    contract_path = root / "contracts/workflow/not-for-production-launchers.json"
    patterns = []
    if contract_path.is_file():
        try:
            patterns = json.loads(contract_path.read_text("utf-8")).get("patterns") or []
        except (OSError, ValueError) as exc:
            return f"legacy-writer registry is unreadable: {exc}"
    for arg in writer_cmd or []:
        raw = Path(str(arg))
        candidate = raw if raw.is_absolute() else root / raw
        if not candidate.is_file():
            continue
        try:
            relative = candidate.resolve().relative_to(root).as_posix()
        except ValueError:
            relative = candidate.resolve().as_posix()
        try:
            first_line = candidate.open("r", encoding="utf-8", errors="replace").readline()
        except OSError:
            first_line = ""
        if NOT_FOR_PRODUCTION in first_line:
            return f"writer {relative} carries {NOT_FOR_PRODUCTION}"
        if any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns):
            return f"writer {relative} is registered {NOT_FOR_PRODUCTION}"
    return None


# --------------------------------------------------------------------------------------------- state file
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_state(path, state: dict) -> bool:
    """Atomic write; a failure is reported to the caller, never raised (visibility must not break a build)."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        return True
    except Exception:
        return False


def read_state(path) -> dict | None:
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except Exception:
        return None


# lines the monitor treats as PROGRESS (anything else is shown in the tail but does not satisfy the contract: the Blender start banner proves nothing about the script)
PROGRESS_RE = re.compile(r"^(PROGRESS\b|GATE\b|Fra:|Saved:|Rendering\b|Append frame|Time:|\w*_DONE\b)")
GATE_RE = re.compile(r"^GATE\s+(?P<row>\S+)\s+(?P<status>PASS|FAIL)\b\s*(?P<detail>.*)$")
MARKER_RE = re.compile(r"^(?P<marker>\w*_DONE)\b")
TAIL_LINES = 40


def is_progress_line(line: str) -> bool:
    return bool(PROGRESS_RE.match(line.strip()))


def parse_gate_row(line: str):
    m = GATE_RE.match(line.strip())
    return {"row": m["row"], "status": m["status"], "detail": m["detail"][:160]} if m else None


def tail_log(path, offset: int, carry: str = ""):
    """New complete lines of the writer's log since `offset` (bytes), the new offset and the carried partial line."""
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return [], offset, carry
    text = carry + data.decode("utf-8", "replace")
    parts = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return parts[:-1], offset + len(data), parts[-1]


def gate_lines(problems, *, ok_row="host-plan") -> list[str]:
    """Host-side plan rows as `GATE <row> PASS|FAIL <detail>` lines for the window's gate pane: one FAIL line per problem (row = the text before its first colon or number), else one PASS line."""
    out = []
    for text in problems or []:
        head = re.split(r"[:\d]", str(text), 1)[0].strip() or ok_row
        out.append(f"GATE {re.sub(r'[^A-Za-z0-9_.-]+', '-', head).strip('-') or ok_row} FAIL {text}")
    return out or [f"GATE {ok_row} PASS every row green on the host plan"]


def view_model(state: dict, now: float) -> dict:
    """Everything the window shows, as data (so it is testable without a display)."""
    status = state.get("status", "READY")
    stalled = bool(state.get("stalled")) and status == "RUNNING"
    if stalled:
        banner = BANNER_STALLED + f" (writer pid {state['stalled'].get('pid')})"
    else:
        banner = {"RUNNING": BANNER_GUI if state.get("mode") == "gui" else BANNER_RUNNING, "FAILED": BANNER_FAILED, "SUCCEEDED": BANNER_DONE}.get(status, BANNER_READY)
    colour = "#b36b00" if stalled else {"RUNNING": "#b00020", "FAILED": "#7a0000", "SUCCEEDED": "#1b6e2e"}.get(status, "#8a6d00")
    started = state.get("started_at")
    elapsed = int(now - started) if started else 0
    last = state.get("last_progress_at")
    since = int(now - last) if last else None
    lines = [
        f"Candidate : {state.get('candidate_name', '?')}",
        f"Input     : {state.get('input_path', '?')}",
        f"Input sha256: {state.get('input_sha256', '?')}",
        f"Output    : {state.get('output_path', '?')}",
        f"Stage     : {state.get('stage', '?')}    operation {state.get('operation', '?')}    writer pid {state.get('writer_pid', '-')}",
        f"Iteration : {state.get('iteration', '-')}    progress lines so far {state.get('progress_lines', 0)}",
        f"Elapsed   : {elapsed // 60} min {elapsed % 60} s    last progress line: " + ("none yet" if since is None else f"{since // 60} min {since % 60} s ago"),
    ]
    warn = list(state.get("violations", []))
    if state.get("warning"):
        warn.append(state["warning"])
    return {"banner": banner, "colour": colour, "lines": lines, "warnings": warn, "failure": state.get("failure"), "status": status,
            "log_tail": list(state.get("log_tail", []))[-TAIL_LINES:], "gate_rows": list(state.get("gate_rows", [])), "markers": list(state.get("markers", []))}


# --------------------------------------------------------------------------------------------- the window
def run_window(state_path, poll_ms: int = 1000) -> int:  # pragma: no cover - needs a display
    import tkinter as tk
    root = tk.Tk()
    root.title("Blender writer progress")
    root.geometry("1240x860+40+20")
    banner = tk.Label(root, text="", fg="white", bg="#8a6d00", font=("Segoe UI", 15, "bold"), wraplength=1200, justify="left", padx=10, pady=8)
    banner.pack(fill="x")
    info = tk.Label(root, text="", justify="left", anchor="w", font=("Consolas", 10), padx=10)
    info.pack(fill="x")
    warn = tk.Label(root, text="", justify="left", anchor="w", fg="#b00020", font=("Consolas", 10, "bold"), padx=10, wraplength=1200)
    warn.pack(fill="x")
    gates = tk.Label(root, text="", justify="left", anchor="w", font=("Consolas", 10), padx=10)
    gates.pack(fill="x")
    logbox = tk.Text(root, bg="#111", fg="#d8d8d8", font=("Consolas", 9), height=24, state="disabled")
    logbox.pack(fill="both", expand=True, padx=10, pady=6)
    logbox.tag_configure("progress", foreground="#7ee787")
    logbox.tag_configure("fail", foreground="#ff7b72")
    fail = tk.Text(root, height=8, fg="#7a0000", font=("Consolas", 9))
    keep = {"sig": None}
    Path(str(state_path) + ".window").write_text(json.dumps({"pid": os.getpid(), "at": time.time()}), "utf-8")

    def tick():
        st = read_state(state_path) or {}
        vm = view_model(st, time.time())
        banner.config(text=vm["banner"], bg=vm["colour"])
        info.config(text="\n".join(vm["lines"]))
        warn.config(text="\n".join(vm["warnings"]))
        gates.config(text="\n".join(f"  {'OK  ' if g['status'] == 'PASS' else 'FAIL'}  {g['row']}  {g['detail']}" for g in vm["gate_rows"]) or "")
        sig = (tuple(vm["log_tail"][-5:]), len(vm["log_tail"]))
        if sig != keep["sig"]:
            keep["sig"] = sig
            logbox.config(state="normal")
            logbox.delete("1.0", "end")
            for ln in vm["log_tail"]:
                logbox.insert("end", ln + "\n", ("progress",) if is_progress_line(ln) else (("fail",) if "Traceback" in ln or "Error" in ln else ()))
            logbox.see("end")
            logbox.config(state="disabled")
        if vm["status"] == "FAILED" and vm["failure"]:
            fail.pack(fill="x", padx=10, pady=4)
            fail.delete("1.0", "end")
            fail.insert("end", json.dumps(vm["failure"], indent=1)[-3000:])
        if vm["status"] == "SUCCEEDED":
            root.after(2500, root.destroy)
            return
        root.after(poll_ms, tick)

    tick()
    root.mainloop()
    return 0


# --------------------------------------------------------------------------------------------- controller
def blender_processes() -> list[int]:
    """pids of every running blender.exe / blender (capacity one is about processes, not about our records)."""
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq blender.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30).stdout
            pids = []
            for ln in out.splitlines():
                parts = [x.strip('"') for x in ln.split('","')]
                if len(parts) > 1 and parts[0].lower().startswith("blender"):
                    pids.append(int(parts[1]))
            return pids
        out = subprocess.run(["pgrep", "-x", "blender"], capture_output=True, text=True, timeout=30).stdout
        return [int(x) for x in out.split()]
    except Exception:
        return []


def _kill_tree(proc) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=30)
        else:
            proc.kill()
    except Exception:
        pass


def spawn_window_default(state_path):
    return subprocess.Popen([sys.executable, "-m", "factory.avatar.writer_progress", "window", "--state", str(state_path)],
                            cwd=str(Path(__file__).resolve().parents[2]))


def release_viewers_default(repo_root, product):
    from factory.avatar import livepreview
    return livepreview.release_blender_for_writer(repo_root, product)


def run_visible_writer(*, repo_root, product: str, candidate_name: str, writer_cmd: list[str], progress_dir, input_path, stage: str,
                       operation: str, output_path=None, review_cmd: list[str] | None = None, state_path=None, log_path=None,
                       mode: str = "headless", max_gap_s: float = 600.0, start_grace_s: float = 180.0, kill_grace_s: float = 120.0, first_line_s: float = 15.0, preamble: list[str] | None = None,
                       enforce: bool = True, poll_s: float = 1.0, window_wait_s: float = 15.0, blender_wait_s: float = 1800.0, blender_poll_s: float = 5.0, hooks: dict | None = None, launch: dict | None = None, launch_gate=None, run_gate=None) -> dict:
    """Run ONE Blender writer with visible progress.  Returns a result dict; `build_ok` depends only on the writer."""
    run_started = None
    broken = script_compile_problems(repo_root, writer_cmd)
    if broken:
        raise WriterScriptRefused("LAUNCH REFUSED before any window or Blender process: a writer script does not compile: " + "; ".join(broken))
    legacy_reason = legacy_writer_reason(repo_root, writer_cmd)
    if legacy_reason:
        from factory.avatar.writer_gate import LaunchRefused
        raise LaunchRefused(
            "LAUNCH REFUSED before any window or output staging: " + legacy_reason)
    if product == "lord-z":  # director 2026-10-14: mission + compatibility gates run BEFORE any window, state file, viewer release or Blender process
        from factory.avatar import writer_gate
        if isinstance(launch, dict) and launch.get("profile") == "views":   # a read-only render may not declare a writable output
            launch = dict(launch, metrics=dict(launch.get("metrics") or {}, output_path=str(output_path) if output_path else None))
        (launch_gate or writer_gate.require_launch)(repo_root, launch)
        # CHRONICLE RESTORE directive 2026-10-15 section 1.2: no writer run without a live recorder.  A `run_started` event is appended AND read back from the Chronicle in this process BEFORE any window, state
        # file or Blender exists; the decisions the run operates under are retrieved from it at run start and a region outside every cited scope stops here.  Read-only renders (profile "views") are not writers.
        # `run_gate` is injectable for tests; when a test injects only `launch_gate` the real recorder is not engaged (that test is about the controller, not the Chronicle).
        if not (isinstance(launch, dict) and launch.get("profile") == "views") and (run_gate is not None or launch_gate is None):
            from factory.chronicle import run_record
            rec = (run_gate or run_record.require_run_started)(repo_root, avatar_id="lord-z", region=run_record.region_of(launch) or "unknown", stage=stage, candidate=str(output_path or candidate_name),
                                                              task_id=(launch or {}).get("task_id"))
            run_started = {"event_id": rec["event"]["event_id"], "run_id": rec["run_id"], "decisions": rec["decisions"]}
    h = {"spawn_window": spawn_window_default, "release_viewers": release_viewers_default, "blender_processes": blender_processes,
         "spawn_writer": lambda cmd, log: subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), "run_review": None,
         "sleep": time.sleep, "now": time.time}
    h.update(hooks or {})
    now = h["now"]
    pdir = Path(progress_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    state_path = Path(state_path) if state_path else pdir / "_writer_state.json"
    log_path = Path(log_path) if log_path else pdir / "_writer.log"
    vis = {"window_opened": False, "window_error": None, "state_write_failures": 0, "review_opened": False, "review_error": None, "events": []}
    res = {"schema": SCHEMA, "build_ok": False, "refused": None, "exit_code": None, "violations": [], "visibility": vis, "mode": mode, "run_started": run_started}
    in_sha = sha256_file(input_path) if Path(input_path).is_file() else None
    state = {"schema": SCHEMA, "status": "READY", "mode": mode, "candidate_name": candidate_name, "input_path": str(input_path), "input_sha256": in_sha,
             "output_path": str(output_path) if output_path else None, "stage": stage, "operation": operation, "iteration": "starting",
             "progress_lines": 0, "last_progress_at": None, "first_progress_at": None, "log_tail": [], "gate_rows": [], "markers": [], "stalled": None, "violations": [], "started_at": now(), "writer_pid": None, "failure": None}

    def push():
        if not write_state(state_path, state):
            vis["state_write_failures"] += 1

    push()
    # 1. the visible window FIRST (before any viewer is closed); a window that cannot open never blocks the writer
    window = None
    if mode != "gui":
        try:
            window = h["spawn_window"](state_path)
            t0 = now()
            while now() - t0 < window_wait_s:
                if Path(str(state_path) + ".window").exists() or (window is not None and getattr(window, "poll", lambda: None)() is not None):
                    break
                h["sleep"](0.2)
            vis["window_opened"] = bool(window is not None and getattr(window, "poll", lambda: None)() is None)
            vis["events"].append("window_spawned_before_viewer_release")
            if not vis["window_opened"]:
                vis["window_error"] = "window process exited or never signalled ready"
        except Exception as e:
            vis["window_error"] = f"{type(e).__name__}: {e}"
    # 2. capacity one: the review viewer goes, then NO other Blender process may exist
    try:
        released = h["release_viewers"](repo_root, product)
    except Exception as e:
        released = [{"closed": False, "blocked": True, "error": str(e)}]
    vis["events"].append("viewer_released")
    if any(r.get("blocked") for r in released):
        res["refused"] = "a Blender review viewer could not be verified closed; refusing the writer (capacity one)"
    else:
        from factory.avatar import blender_lock as BL
        def on_wait(msg, waited):                                        # a bounded WAIT, said out loud in the state and the log (Gary 2026-10-20); the guard refuses only after the deadline
            state.update(status="WAITING_FOR_BLENDER", failure=None, waiting_for=msg, waited_s=round(waited, 1))
            push()
            vis["events"].append("waiting_for_blender: " + msg)
        others, waited = BL.wait_for_free(h["blender_processes"], wait_s=blender_wait_s, poll_s=blender_poll_s, sleep=h["sleep"], now=h["now"], repo_root=repo_root, on_wait=on_wait)
        if waited > 0:
            vis["events"].append(f"waited_for_blender_s={waited:.1f}")
        if others:
            res["refused"] = f"another Blender process is still running after {waited:.0f} s (waiting for: {BL.describe(others, repo_root)}); capacity one - refusing the writer"
    if res["refused"]:
        state.update(status="FAILED", failure={"refused": res["refused"]})
        push()
        res["window_pid"] = getattr(window, "pid", None)
        return res
    # 3. the writer
    state.update(status="RUNNING", started_at=now())
    log = open(log_path, "wb")
    for ln in preamble or []:                                         # host-side gate rows evaluated before launch appear first in the tail (written BEFORE the writer owns the file)
        log.write((ln + "\n").encode("utf-8"))
    log.flush()
    proc = h["spawn_writer"](writer_cmd, log)
    state["writer_pid"] = getattr(proc, "pid", None)
    try:
        from factory.avatar import blender_lock as _BL
        _reg = _BL.register(proc.pid, f"writer:{stage}:{candidate_name}", writer_cmd, repo_root) if getattr(proc, "pid", None) else None
    except Exception:
        _reg = None
    vis["events"].append("writer_started")
    push()
    killed = False
    carry = ""
    offset = log.tell()                                                 # the preamble (host gate rows) is ingested directly, not re-read as writer output

    def ingest(lines, count_progress=True):
        """Feed new writer lines into the state: tail, progress count, gate rows, markers.  Host preamble lines (count_progress=False) show in the tail and the gate rows but never satisfy the progress contract."""
        for ln in lines:
            text = ln.rstrip()
            if not text:
                continue
            state["log_tail"] = (state["log_tail"] + [text[:300]])[-TAIL_LINES:]
            g = parse_gate_row(text)
            if g:
                state["gate_rows"] = [x for x in state["gate_rows"] if x["row"] != g["row"]] + [g]
            mk = MARKER_RE.match(text)
            if mk and mk["marker"] not in state["markers"]:
                state["markers"].append(mk["marker"])
            if count_progress and is_progress_line(text):
                state["progress_lines"] += 1
                state["last_progress_at"] = now()
                state["first_progress_at"] = state["first_progress_at"] or state["last_progress_at"]
                state["iteration"] = text[:80]
                state["stalled"] = None

    ingest(preamble or [], count_progress=False)
    while True:
        rc = proc.poll()
        try:
            log.flush()
        except Exception:
            pass
        new, offset, carry = tail_log(log_path, offset, carry)
        ingest(new)
        t = now()
        viol = []
        if state["first_progress_at"] is None and t - state["started_at"] > first_line_s:
            state["stalled"] = {"pid": state["writer_pid"], "after_s": int(t - state["started_at"]), "limit_s": first_line_s}
            viol.append(f"STALLED: writer pid {state['writer_pid']} emitted no progress line within {int(first_line_s)} s of its start")
        if state["last_progress_at"] is not None and t - state["last_progress_at"] > max_gap_s:
            state["stalled"] = {"pid": state["writer_pid"], "after_s": int(t - state["last_progress_at"]), "limit_s": max_gap_s}
            viol.append(f"STALLED: writer pid {state['writer_pid']} emitted no progress line for {int((t - state['last_progress_at']) // 60)} min (limit {int(max_gap_s // 60)} min)")
        state["violations"] = viol
        for v in viol:
            if v not in res["violations"]:
                res["violations"].append(v)
        push()
        if rc is not None:
            break
        gap_ref = state["last_progress_at"] if state["last_progress_at"] is not None else state["started_at"]
        limit = (max_gap_s if state["last_progress_at"] is not None else start_grace_s) + kill_grace_s
        if enforce and t - gap_ref > limit:
            _kill_tree(proc)
            killed = True
            res["violations"].append(f"writer pid {state['writer_pid']} terminated: no progress line for more than {int(limit)} s")
            state["violations"] = res["violations"]
            h["sleep"](0.5)
            rc = proc.poll() if proc.poll() is not None else -9
            break
        h["sleep"](poll_s)
    try:
        log.flush()
    except Exception:
        pass
    new, offset, carry = tail_log(log_path, offset, carry)
    ingest(new + ([carry] if carry else []))
    try:
        log.close()
    except Exception:
        pass
    res["exit_code"] = rc
    out_ok = output_path is None or Path(output_path).is_file()
    res["build_ok"] = bool(rc == 0 and out_ok and not killed)
    if not res["build_ok"]:
        # the writer's pid is gone: say why at once instead of leaving a silent FAILED (a Blender that swallowed a script error exits 0 unless it was started with --python-exit-code 1)
        res["failure_reason"] = ("writer terminated by the progress contract" if killed else
                                 f"writer exited {rc} without its output {output_path}" + (" (exit 0: Blender swallowed a script error?)" if rc == 0 else ""))
    if output_path and Path(output_path).is_file():
        res["output_sha256"] = sha256_file(output_path)
        state["output_sha256"] = res["output_sha256"]
    res["log"] = str(log_path)
    # 4. result: failure stays visible; success closes the window and opens the verified review copy
    if res["build_ok"]:
        state.update(status="SUCCEEDED")
        push()
        if window is not None:
            h["sleep"](0.5)
            try:
                window.terminate()
            except Exception:
                pass
        vis["events"].append("window_closed")
        if review_cmd or h["run_review"]:
            try:
                if h["run_review"]:
                    rv = h["run_review"](review_cmd)
                else:
                    cp = subprocess.run(review_cmd, capture_output=True, text=True, timeout=1800)
                    rv = {"returncode": cp.returncode, "stdout": cp.stdout[-2000:], "stderr": cp.stderr[-1000:]}
                vis["review_opened"] = bool(rv.get("returncode", 0) == 0)
                vis["review_result"] = rv
                if not vis["review_opened"]:
                    vis["review_error"] = "review command returned non-zero"
            except Exception as e:
                vis["review_error"] = f"{type(e).__name__}: {e}"
        vis["events"].append("review_open_attempted")
    else:
        tail = ""
        try:
            tail = Path(log_path).read_text("utf-8", "replace")[-2500:]
        except Exception:
            pass
        state.update(status="FAILED", failure={"exit_code": rc, "killed_by_contract": killed, "output_exists": out_ok, "reason": res.get("failure_reason"), "log_tail": tail})
        push()
        vis["events"].append("failure_kept_visible")
        res["window_pid"] = getattr(window, "pid", None)
    try:
        if _reg:
            _BL.unregister(_reg)
    except Exception:
        pass
    return res


# --------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("window")
    w.add_argument("--state", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--state", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "window":
        return run_window(a.state)
    if a.cmd == "run":
        spec = json.loads(Path(a.spec).read_text("utf-8"))
        try:
            res = run_visible_writer(**spec)
        except Exception as e:  # LaunchRefused from the mission/compatibility gate: nothing was staged
            if type(e).__name__ not in ("LaunchRefused", "RunRefused"):
                raise
            print(json.dumps({"build_ok": False, "refused": str(e), "staged": False}, indent=1))
            return 1
        print(json.dumps(res, indent=1, default=str))
        return 0 if res["build_ok"] else 1
    if a.cmd == "demo":
        t = time.time()
        st = {"schema": SCHEMA, "status": "RUNNING", "mode": "headless", "candidate_name": "DEMO rehearsal (no writer is running)", "input_path": "-", "input_sha256": "-", "output_path": "-", "stage": "rehearsal",
              "operation": "demo", "iteration": "PROGRESS 1-built", "progress_lines": 3, "last_progress_at": t - 5, "first_progress_at": t - 60, "started_at": t - 65, "writer_pid": "-", "violations": [], "failure": None,
              "log_tail": ["PROGRESS start demo", "GATE coverage PASS 0.56 mm", "GATE silhouette FAIL 6.1 mm > 5.0 mm", "PROGRESS 1-built"],
              "gate_rows": [{"row": "coverage", "status": "PASS", "detail": "0.56 mm"}, {"row": "silhouette", "status": "FAIL", "detail": "6.1 mm > 5.0 mm"}], "markers": [], "stalled": None}
        write_state(a.state, st)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
