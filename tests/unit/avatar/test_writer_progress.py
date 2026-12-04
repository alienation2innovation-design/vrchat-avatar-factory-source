"""Visible progress for a headless Blender writer: ordering, capacity one, live LOG-TAIL updates (no screenshots), STALLED with the pid, failure, success, visibility never changes a build."""
import subprocess
import sys
import threading
import time
from pathlib import Path

from factory.avatar import writer_progress as WP

class FakeWindow:
    pid = 4242

    def __init__(self, state_path, log, alive=True):
        self.terminated = False
        self.alive = alive
        log.append("window_spawn")
        Path(str(state_path) + ".window").write_text("{}")

    def poll(self):
        return None if self.alive and not self.terminated else 1

    def terminate(self):
        self.terminated = True


def writer_script(tmp, frames=3, delay=0.25, exit_code=0, out=None, emit=True, hold_lease=False):
    body = ["import sys,time,pathlib"]
    if hold_lease:
        body += ["from factory.supervisor.lease import WriterLease",
                 f"lease=WriterLease(r'{tmp}', holder='silent-test-writer')", "lease.acquire()"]
    if emit:
        body += [f"for i in range({frames}):", "    print('PROGRESS iter%d' % i, flush=True)", f"    time.sleep({delay})"]
    else:
        body += ["time.sleep(30)"]
    if out:
        body += [f"pathlib.Path(r'{out}').write_bytes(b'BLEND-RESULT')"]
    if exit_code:
        body += ["print('Traceback: boom at stage X')", f"sys.exit({exit_code})"]
    p = tmp / "writer.py"
    p.write_text("\n".join(body))
    return [sys.executable, str(p)]


def base(tmp, log, **kw):
    inp = tmp / "in.blend"
    inp.write_bytes(b"INPUT")
    hooks = {"spawn_window": lambda sp: FakeWindow(sp, log), "release_viewers": lambda r, p: (log.append("release_viewers") or [{"closed": True, "blocked": False}]),
             "blender_processes": lambda: (log.append("blender_scan") or []), "sleep": time.sleep}
    hooks.update(kw.pop("hooks", {}))
    args = dict(repo_root=tmp, product="lord-z", candidate_name="C4 topo-test", progress_dir=tmp / "progress", input_path=inp, stage="topo", operation="op-1",
                poll_s=0.05, window_wait_s=2.0, hooks=hooks, launch_gate=lambda root, launch: None)  # writer mechanics only; the launch gate has its own tests
    args.update(kw)
    return args


def _boom(msg):
    def f(*a, **k):
        raise AssertionError(msg)
    return f


def test_window_opens_before_viewer_release_and_review_after_success(tmp_path):
    log = []
    out = tmp_path / "out.blend"

    def spawn_writer(cmd, lg):
        log.append("writer_spawn")
        return subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT)

    def review(cmd):
        log.append("review_open")
        assert Path(out).read_bytes() == b"BLEND-RESULT"                     # opened only once the exact output exists
        return {"returncode": 0, "cmd": cmd}

    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path, out=out), output_path=out, review_cmd=["publish", str(out)],
             hooks={"spawn_writer": spawn_writer, "run_review": review})
    res = WP.run_visible_writer(**a)
    assert res["build_ok"] and res["exit_code"] == 0
    assert log.index("window_spawn") < log.index("release_viewers") < log.index("blender_scan") < log.index("writer_spawn") < log.index("review_open")
    assert res["output_sha256"] == WP.sha256_file(out)
    assert res["visibility"]["review_opened"] is True
    st = WP.read_state(tmp_path / "progress/_writer_state.json")
    assert st["status"] == "SUCCEEDED" and st["progress_lines"] >= 3 and st["input_sha256"] == WP.sha256_file(tmp_path / "in.blend")


def test_never_concurrent_with_another_blender(tmp_path):
    log = []
    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path), hooks={"blender_processes": lambda: [777], "spawn_writer": _boom("writer must not start"), "sleep": lambda s: None, "now": _clock()})
    a["blender_wait_s"] = 60.0
    res = WP.run_visible_writer(**a)
    assert res["refused"] and "another Blender process" in res["refused"] and "unregistered blender.exe pid 777" in res["refused"] and not res["build_ok"]
    assert WP.read_state(tmp_path / "progress/_writer_state.json")["status"] == "FAILED"


def test_viewer_that_cannot_be_closed_refuses_the_writer(tmp_path):
    log = []
    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path), hooks={"release_viewers": lambda r, p: [{"blocked": True}], "spawn_writer": _boom("no")})
    assert "could not be verified closed" in WP.run_visible_writer(**a)["refused"]


def test_long_writer_updates_the_visible_log_tail_and_keeps_it(tmp_path):
    log = []
    snaps = []
    stop = threading.Event()

    def watcher():
        while not stop.is_set():
            s = WP.read_state(tmp_path / "progress/_writer_state.json") or {}
            snaps.append((s.get("status"), s.get("progress_lines")))
            time.sleep(0.05)

    t = threading.Thread(target=watcher)
    t.start()
    res = WP.run_visible_writer(**base(tmp_path, log, writer_cmd=writer_script(tmp_path, frames=4, delay=0.5)))
    stop.set()
    t.join()
    counts = sorted({c for s, c in snaps if s == "RUNNING" and c})
    assert len(counts) >= 2, snaps                                          # the displayed progress count really changed while the writer ran
    assert res["build_ok"]
    assert "PROGRESS iter3" in WP.read_state(tmp_path / "progress/_writer_state.json")["log_tail"], "the last lines stay in the state"


def test_failure_stays_visible_with_exact_failure(tmp_path):
    log = []
    holder = {}
    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path, frames=2, delay=0.1, exit_code=3),
             hooks={"spawn_window": lambda sp: holder.setdefault("w", FakeWindow(sp, log))})
    res = WP.run_visible_writer(**a)
    assert not res["build_ok"] and res["exit_code"] == 3
    st = WP.read_state(tmp_path / "progress/_writer_state.json")
    assert st["status"] == "FAILED" and "boom at stage X" in st["failure"]["log_tail"] and st["failure"]["exit_code"] == 3
    assert any("boom at stage X" in ln for ln in st["log_tail"]), "the failure tail is kept in the window state"
    assert holder["w"].terminated is False, "the window is NOT closed on failure"
    vm = WP.view_model(st, time.time())
    assert vm["banner"] == WP.BANNER_FAILED and vm["failure"]["exit_code"] == 3


def test_visibility_failures_never_change_the_build_result(tmp_path, monkeypatch):
    log = []
    out = tmp_path / "out.blend"
    monkeypatch.setattr(WP, "write_state", lambda p, s: False)             # the state file cannot be written

    def no_display(sp):
        raise RuntimeError("no display")

    def viewer_fails(c):
        raise RuntimeError("viewer failed")

    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path, out=out), output_path=out, review_cmd=["x"],
             hooks={"spawn_window": no_display, "run_review": viewer_fails})
    res = WP.run_visible_writer(**a)
    assert res["build_ok"] is True and res["exit_code"] == 0
    v = res["visibility"]
    assert "no display" in v["window_error"] and v["state_write_failures"] > 0 and "viewer failed" in v["review_error"] and v["review_opened"] is False


def test_silent_writer_is_reported_stalled_then_terminated_and_releases_the_lease(tmp_path):
    log = []
    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path, emit=False, hold_lease=True), first_line_s=0.2, start_grace_s=0.3, kill_grace_s=0.3)
    res = WP.run_visible_writer(**a)
    assert not res["build_ok"]
    assert any("STALLED: writer pid" in v for v in res["violations"]) and any("terminated" in v for v in res["violations"])
    # The silent process held the real capacity-one lease. Killing the
    # process must let the kernel release that lease before another writer.
    from factory.supervisor.lease import WriterLease
    with WriterLease(tmp_path, holder="successor-after-silent-writer") as successor:
        assert successor.held


class FakeProc:
    def __init__(self, pid, clock, exit_at):
        self.pid, self.clock, self.exit_at = pid, clock, exit_at

    def poll(self):
        return 0 if self.clock["t"] >= self.exit_at else None


def _clocked(tmp_path, pid, exit_at, lines_at=None, first_line_s=15.0):
    """A synthetic writer on a fake clock: `lines_at` = [(t, text)] written to the log when the clock passes t."""
    clock = {"t": 1000.0}
    pending = sorted(lines_at or [])
    log = []

    def spawn(cmd, lg):
        proc = FakeProc(pid, clock, 1000.0 + exit_at)

        def feed():
            while pending and clock["t"] - 1000.0 >= pending[0][0]:
                lg.write((pending.pop(0)[1] + "\n").encode())
                lg.flush()
        proc.feed = feed
        proc_ref["p"] = proc
        return proc

    proc_ref = {}

    def sleep(dt):
        clock["t"] += 1.0
        if "p" in proc_ref:
            proc_ref["p"].feed()

    a = base(tmp_path, log, writer_cmd=["x"], first_line_s=first_line_s, enforce=False, hooks={"spawn_writer": spawn, "sleep": sleep, "now": lambda: clock["t"]})
    a["launch_gate"] = lambda root, launch: None
    return WP.run_visible_writer(**a), WP.read_state(tmp_path / "progress/_writer_state.json")


def test_a_writer_with_no_progress_line_in_15_s_is_reported_stalled_with_its_pid(tmp_path):
    res, st = _clocked(tmp_path, pid=9191, exit_at=40, lines_at=[(2, "Blender 4.2 (hash abc)"), (3, "Read prefs: C:/x")])   # start-up banner noise is not progress
    assert any(v == "STALLED: writer pid 9191 emitted no progress line within 15 s of its start" for v in res["violations"]), res["violations"]
    assert st["writer_pid"] == 9191 and st["status"] in ("SUCCEEDED", "FAILED")
    assert [ln for ln in st["log_tail"]] == ["Blender 4.2 (hash abc)", "Read prefs: C:/x"] and st["progress_lines"] == 0


def test_a_progress_line_inside_15_s_means_no_stall_and_gate_rows_and_markers_are_shown(tmp_path):
    res, st = _clocked(tmp_path, pid=77, exit_at=30, lines_at=[(1, "PROGRESS start tail"), (5, "GATE coverage PASS 0.56 mm"), (9, "GATE silhouette FAIL 12.4 mm > 5.0 mm"),
                                                               (12, "Fra:1 Mem:10M | Time:00:01.00 | Rendering 3/9"), (20, 'REGION_PACKAGE_DONE tail {"faces": 8639}')])
    assert not any("STALLED" in v for v in res["violations"])
    assert st["stalled"] is None and st["first_progress_at"] is not None and st["progress_lines"] == 5
    rows = {g["row"]: g["status"] for g in st["gate_rows"]}
    assert rows == {"coverage": "PASS", "silhouette": "FAIL"} and st["markers"] == ["REGION_PACKAGE_DONE"]
    vm = WP.view_model(dict(st, status="RUNNING"), time.time())
    assert vm["log_tail"][-1].startswith("REGION_PACKAGE_DONE") and len(vm["gate_rows"]) == 2


def test_the_monitor_reports_stalled_on_the_running_state_before_the_writer_ends(tmp_path):
    seen = []
    clock = {"t": 1000.0}
    log = []

    class P:
        pid = 31337

        def poll(self):
            seen.append(WP.read_state(tmp_path / "progress/_writer_state.json"))
            return 0 if clock["t"] > 1030 else None

    def sleep(dt):
        clock["t"] += 1.0

    a = base(tmp_path, log, writer_cmd=["x"], enforce=False, hooks={"spawn_writer": lambda cmd, lg: P(), "sleep": sleep, "now": lambda: clock["t"]})
    WP.run_visible_writer(**a)
    running = [s for s in seen if s and s.get("status") == "RUNNING" and s.get("stalled")]
    assert running and running[0]["stalled"]["pid"] == 31337
    vm = WP.view_model(running[0], clock["t"])
    assert "STALLED" in vm["banner"] and "31337" in vm["banner"]


def test_there_is_no_screenshot_path_left_in_the_writer_progress_module():
    src = Path(WP.__file__).read_text("utf-8")
    for needle in ("newest_captures", "ImageTk", "from PIL", "latest_captures", "capture_count", "write_still", ".png"):
        assert needle not in src, needle
    assert not hasattr(WP, "newest_captures")


def test_gui_mode_launches_no_second_process_for_viewing(tmp_path):
    log = []
    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path), mode="gui", hooks={"spawn_window": _boom("no window process in gui mode")})
    res = WP.run_visible_writer(**a)
    assert res["build_ok"] and res["mode"] == "gui"
    st = dict(WP.read_state(tmp_path / "progress/_writer_state.json"), status="RUNNING")
    assert WP.view_model(st, time.time())["banner"] == WP.BANNER_GUI


def test_view_model_names_identity_and_the_headless_reason():
    st = {"status": "RUNNING", "mode": "headless", "candidate_name": "C4 topo26", "input_path": "C:/x/geom10.blend", "input_sha256": "ab" * 32, "stage": "topo",
          "operation": "op", "iteration": "armL_front", "progress_lines": 7, "started_at": 100.0, "last_progress_at": 150.0, "writer_pid": 55}
    vm = WP.view_model(st, 400.0)
    text = "\n".join(vm["lines"])
    assert "HEADLESS BLENDER WRITER RUNNING" in vm["banner"]
    assert "C4 topo26" in text and ("ab" * 32) in text and "armL_front" in text
    assert "Elapsed   : 5 min 0 s" in text and "last progress line: 4 min 10 s ago" in text


def test_not_for_production_marker_refuses_before_progress_staging(tmp_path):
    log = []
    old = tmp_path / "old.py"
    old.write_text("# NOT_FOR_PRODUCTION: history only\nprint('must not run')\n")
    progress = tmp_path / "progress"
    with __import__("pytest").raises(Exception, match="NOT_FOR_PRODUCTION"):
        WP.run_visible_writer(**base(
            tmp_path, log, writer_cmd=[sys.executable, str(old)],
            progress_dir=progress))
    assert not progress.exists()


def test_registered_legacy_path_refuses_even_without_inline_marker(tmp_path):
    log = []
    legacy = tmp_path / "tools" / "lb_old.py"
    legacy.parent.mkdir()
    legacy.write_text("print('must not run')\n")
    contract = tmp_path / "contracts" / "workflow"
    contract.mkdir(parents=True)
    (contract / "not-for-production-launchers.json").write_text(
        '{"patterns":["tools/lb_*.py"]}')
    with __import__("pytest").raises(Exception, match="registered NOT_FOR_PRODUCTION"):
        WP.run_visible_writer(**base(
            tmp_path, log, writer_cmd=[sys.executable, str(legacy)]))
    assert not (tmp_path / "progress").exists()


def test_host_preamble_gate_rows_show_in_the_pane_but_do_not_satisfy_the_stall_contract(tmp_path):
    clock = {"t": 1000.0}
    log = []

    class P:
        pid = 4141

        def poll(self):
            return 0 if clock["t"] > 1030 else None

    a = base(tmp_path, log, writer_cmd=["x"], enforce=False, preamble=WP.gate_lines(["tiny faces 5, need 0"]),
             hooks={"spawn_writer": lambda cmd, lg: P(), "sleep": lambda dt: clock.__setitem__("t", clock["t"] + 1.0), "now": lambda: clock["t"]})
    res = WP.run_visible_writer(**a)
    st = WP.read_state(tmp_path / "progress/_writer_state.json")
    assert [g["status"] for g in st["gate_rows"]] == ["FAIL"] and st["gate_rows"][0]["row"] == "tiny-faces"
    assert st["progress_lines"] == 0 and any("STALLED: writer pid 4141" in v for v in res["violations"])      # the host's own lines are not the writer's first progress line


def _clock(step=10.0):
    t = [1000.0]

    def now():
        t[0] += step
        return t[0]
    return now


def test_a_busy_blender_is_waited_for_then_the_writer_runs(tmp_path):
    log = []
    calls = {"n": 0}

    def procs():
        calls["n"] += 1
        return [4242] if calls["n"] < 4 else []                       # the other Blender finishes after three looks
    a = base(tmp_path, log, writer_cmd=writer_script(tmp_path), hooks={"blender_processes": procs, "sleep": lambda s: time.sleep(0.01)})
    a["blender_wait_s"] = 600.0
    res = WP.run_visible_writer(**a)
    assert not res["refused"] and res["build_ok"]
    assert any(e.startswith("waiting_for_blender") for e in res["visibility"]["events"])
