"""An admission given before a wait says nothing about the memory left after it: inside the Unity writer lease, immediately before each Editor launch (compile preflight and method), RAM is read again.
The Editor is a fake Popen; the runner, its ordering and its refusals are real."""
import json
from pathlib import Path

import pytest

from factory import storage as ST
from tools.runtime_probe import unity_run as UR


class World:
    pass


@pytest.fixture
def w(tmp_path, monkeypatch):
    """A project whose compile cache does not match (so the preflight is a real launch), a recording Editor and lease, and memory the test can take away."""
    x = World()
    x.events, x.launches, x.ram = [], [], {"ok": True}
    x.repo, x.project, x.work = tmp_path / "repo", tmp_path / "proj", tmp_path / "work"
    for d in (x.repo, x.project, x.work):
        d.mkdir()
    x.log = x.work / "job.log"
    x.output = x.work / "out.json"
    x.output.write_text("{}", "utf-8")

    class Proc:
        pid, returncode = 0, 0
        def poll(self): return 0

    def popen(argv, **kw):
        x.launches.append(argv)
        x.events.append("launch-method" if "-executeMethod" in argv else "launch-preflight")
        Path(argv[argv.index("-logFile") + 1]).write_text(UR.SUCCESS_LINE + "\n", "utf-8")
        if x.__dict__.get("fall_after_preflight") and "-executeMethod" not in argv:
            x.ram["ok"] = False
        return Proc()
    monkeypatch.setattr(UR.subprocess, "Popen", popen)

    def admission(repo, method, batch, **k):
        x.events.append("ram:%s:%s" % (method, "batch" if batch else "window"))
        return {"ok": x.ram["ok"], "why": "available RAM 3.0 GB < 6.0 GB required" if not x.ram["ok"] else "fixture", "numbers": {"available_gb": 3.0} if not x.ram["ok"] else {}}
    monkeypatch.setattr(ST, "ram_admission", admission)
    monkeypatch.setattr(UR, "version_refusals", lambda *a, **k: [])
    from factory.avatar import editor_lock
    from factory.supervisor import lease as L
    monkeypatch.setattr(editor_lock, "observe", lambda *a, **k: type("S", (), {"may_launch": True, "must_refuse": False, "as_dict": lambda s: {}})())
    x.holds = []

    class Lease:
        def __init__(self, *a, **k): pass

        def __enter__(self):
            x.holds.append("enter")
            x.events.append("lease-enter")
            if len(x.holds) == 2 and x.__dict__.get("fall_during_wait"):     # the second enter is the real hold: run_locked's first is its probe
                x.ram["ok"] = False
            return self

        def __exit__(self, *a):
            x.events.append("lease-exit")
            return False
    monkeypatch.setattr(L, "WriterLease", Lease)
    x.run = lambda **kw: UR.run_project_job(x.project, "AFGarment.Run", x.log, [], repo=x.repo, editor_path="Unity.exe", outputs=[x.output], **kw)
    return x


def test_ram_falling_during_the_wait_for_the_lease_starts_no_editor(w):
    w.fall_during_wait = True
    res = w.run()
    assert w.launches == []                                                                     # neither the preflight nor the method
    assert res["status"] == "REFUSED_RESOURCES" and res["stage"] == "preflight" and res["job_launched"] is False and "3.0 GB" in res["message"]
    assert w.output.read_text("utf-8") == "{}" and not list(w.work.glob("*.stale-*"))           # nothing was moved aside for a job that never ran
    assert w.events[-1] == "lease-exit"                                                         # and the lease is not left held


def test_a_cached_compile_launches_nothing_and_the_method_is_still_rechecked(w):
    w.fall_during_wait = True
    (w.project / ".af-compile-ok.json").write_text(json.dumps({"signature": UR.compile_signature(w.project, ["Unity.exe"])}), "utf-8")
    res = w.run()
    assert w.launches == [] and res["status"] == "REFUSED_RESOURCES" and res["stage"] == "job"
    assert "ram:compile-preflight:batch" not in w.events


def test_ram_falling_between_the_preflight_and_the_method_stops_the_method(w):
    w.fall_after_preflight = True
    res = w.run()
    assert len(w.launches) == 1 and "-executeMethod" not in w.launches[0]
    assert res["status"] == "REFUSED_RESOURCES" and res["stage"] == "job"
    assert w.output.read_text("utf-8") == "{}" and not list(w.work.glob("*.stale-*"))


def test_each_launch_is_preceded_by_its_own_check_inside_the_one_lease(w):
    w.run()
    held = w.events[w.events.index("lease-enter", w.events.index("lease-exit")):]               # after run_locked's probe
    assert held[:5] == ["lease-enter", "ram:compile-preflight:batch", "launch-preflight", "ram:AFGarment.Run:window", "launch-method"]
    assert held[-1] == "lease-exit"
    assert w.events[0] == "ram:AFGarment.Run:window"                                            # the early check still refuses before any wait


def test_an_unknown_reading_inside_the_lease_refuses(w, monkeypatch):
    real = ST.ram_admission
    calls = []

    def first_ok_then_unknown(repo, method, batch, **k):
        calls.append(method)
        if len(calls) == 1:
            return real(repo, method, batch, **k)
        return {"ok": False, "why": "available RAM cannot be read: an unknown reading is not enough memory; nothing was started", "numbers": {}}
    monkeypatch.setattr(ST, "ram_admission", first_ok_then_unknown)
    res = w.run()
    assert w.launches == [] and res["status"] == "REFUSED_RESOURCES" and "cannot be read" in res["message"]


def test_every_other_launcher_takes_the_check_through_its_preflight(monkeypatch, tmp_path):
    """The viewer gate: refused on memory inside the lease, the viewer does not open."""
    monkeypatch.setattr(ST, "ram_admission", lambda *a, **k: {"ok": False, "why": "low", "numbers": {}})
    events = []

    class L:
        def __enter__(self): events.append("in"); return self
        def __exit__(self, *a): events.append("out"); return False
    (tmp_path / "w").mkdir()
    st = type("S", (), {"may_launch": True, "must_refuse": False})()
    got = UR.viewer_preflight(["Unity.exe"], tmp_path, tmp_path / "w", lease=L(), observe=lambda *a: st, memory_repo=tmp_path)
    assert got["status"] == "REFUSED_RESOURCES" and got["stage"] == "preflight" and events == ["in", "out"]


def test_the_bridge_guard_refuses_on_memory_inside_its_lease(monkeypatch, tmp_path):
    from factory.avatar import bridge
    from factory.supervisor import lease as L
    events = []

    class Lease:
        def __init__(self, *a, **kw): pass
        def __enter__(self): events.append("in"); return self
        def __exit__(self, *a): events.append("out"); return False
    monkeypatch.setattr(L, "WriterLease", Lease)
    monkeypatch.setattr(UR, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(ST, "ram_admission", lambda *a, **k: {"ok": False, "why": "low", "numbers": {}})
    with bridge._unity_guard(tmp_path, "assemble", tmp_path / "proj", {"path": "Unity.exe"}, tmp_path, enabled=True) as pre:
        assert pre["blocked"]["status"] == "REFUSED_RESOURCES" and events == ["in"]
    assert events == ["in", "out"]
