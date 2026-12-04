"""Hard time bound: expensive non-interruptible units run in a bounded CHILD process that is killed at min(hard max, remaining + cleanup).

Real subprocesses, real (monotonic) time; every test is short (hangs are killed after 1.5-3 s).  Child-side units live in ``_guard_child_fns.py`` next to this file."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from factory.qa import face_carrier_bake as CB
from factory.qa import face_fidelity as FF
from tools import relay_fidelity_calibrate as C
from tools import relay_fidelity_carrier_control as K
from tools import relay_fidelity_guard as G

HERE = Path(__file__).resolve().parent
FN = "_guard_child_fns"
CLEANUP_BOUND_S = 6.0           # the declared "small cleanup bound": kill + wait + bookkeeping, generous for a loaded CI host


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def bounded(tmp_path, name, fn, args=None, timeout=10.0, **kw):
    return G.run_bounded(name, f"{FN}:{fn}", args or {}, timeout, tmp_path / f"{name}.ckpt.json", pythonpath=[str(HERE)], **kw)


# --------------------------------------------------------------------------- the primitive
def test_normal_child_result_round_trips_with_checkpoints(tmp_path):
    r = bounded(tmp_path, "ok", "ok", {"a": [1, 2], "b": "x"})
    assert r["result"]["echo"] == {"a": [1, 2], "b": "x"}
    assert r["completed_phases"] == ["started", "computed"]
    assert r["result"]["pid"] == r["pid"] != os.getpid()
    assert Path(r["result_path"]).is_file() and not list(tmp_path.glob("*.tmp*"))          # atomic rename left no temp file


def test_hung_child_is_killed_within_allowance_plus_cleanup_bound(tmp_path):
    t0 = time.monotonic()
    with pytest.raises(G.TimeBudgetExceeded) as ei:
        bounded(tmp_path, "hang", "hang", timeout=2.0)
    wall = time.monotonic() - t0
    rec = ei.value.record
    assert 2.0 <= rec["elapsed_s"] <= 2.0 + CLEANUP_BOUND_S and wall <= 2.0 + CLEANUP_BOUND_S + 1.0
    assert rec["status"] == "TIME_BUDGET_EXCEEDED" and rec["unit"] == "hang" and rec["allowance_s"] == 2.0
    assert rec["completed_phases"] == ["before_hang"]                                      # the phase-boundary checkpoint is retained
    assert Path(rec["checkpoint_path"]).is_file()
    assert not pid_alive(rec["pid"])


def test_child_that_ignores_term_signals_is_still_killed(tmp_path):
    with pytest.raises(G.TimeBudgetExceeded) as ei:
        bounded(tmp_path, "stubborn", "hang_ignoring_term", timeout=2.0)
    rec = ei.value.record
    assert rec["elapsed_s"] <= 2.0 + CLEANUP_BOUND_S
    assert not pid_alive(rec["pid"])


def test_only_the_child_and_its_descendants_die_a_sibling_survives(tmp_path):
    sibling = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(0.2)"])
    try:
        pidfile = tmp_path / "pids.json"
        with pytest.raises(G.TimeBudgetExceeded) as ei:
            bounded(tmp_path, "tree", "hang_with_grandchild", {"pidfile": str(pidfile)}, timeout=2.5)
        gc = json.loads(pidfile.read_text("utf-8"))["grandchild"]
        deadline = time.monotonic() + 3.0
        while pid_alive(gc) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not pid_alive(gc), "the child's own descendant must be killed with it"
        assert not pid_alive(ei.value.record["pid"])
        assert sibling.poll() is None and pid_alive(sibling.pid), "an unrelated process must not be touched"
    finally:
        sibling.kill()
        sibling.wait(timeout=10)


def test_child_exception_is_a_failure_not_a_hang(tmp_path):
    t0 = time.monotonic()
    with pytest.raises(G.UnitFailed) as ei:
        bounded(tmp_path, "boom", "boom", timeout=30.0)
    assert time.monotonic() - t0 < 15.0
    assert ei.value.record["status"] == "UNIT_FAILED" and "ValueError: deliberate failure" in ei.value.record["error"]
    assert "Traceback" in ei.value.record["traceback"] and ei.value.record["completed_phases"] == ["started"]


def test_child_that_dies_without_a_result_is_a_failure(tmp_path):
    with pytest.raises(G.UnitFailed) as ei:
        bounded(tmp_path, "die", "die", timeout=30.0)
    assert ei.value.record["status"] == "UNIT_DIED" and ei.value.record["exit_code"] == 7


def test_an_earlier_units_checkpoint_survives_a_later_kill(tmp_path):
    a = bounded(tmp_path, "unit_a", "ok", {"k": 1})
    before = (tmp_path / "unit_a.ckpt.json").read_bytes(), Path(a["result_path"]).read_bytes()
    with pytest.raises(G.TimeBudgetExceeded):
        bounded(tmp_path, "unit_b", "hang", timeout=1.5)
    assert ((tmp_path / "unit_a.ckpt.json").read_bytes(), Path(a["result_path"]).read_bytes()) == before


def test_a_stale_result_never_satisfies_a_new_attempt(tmp_path):
    bounded(tmp_path, "same", "ok")
    with pytest.raises(G.TimeBudgetExceeded):                 # the second attempt reuses the paths; the first attempt's result file must not be returned
        bounded(tmp_path, "same", "hang", timeout=1.5)


# --------------------------------------------------------------------------- the budget arithmetic
def test_allowance_is_min_of_hard_max_and_remaining_plus_cleanup():
    t = [1000.0]
    b = G.WallBudget(500.0, clock=lambda: t[0])
    assert b.unit_allowance(900.0, 20.0) == 520.0            # remaining 500 + 20 < 900
    assert b.unit_allowance(300.0, 20.0) == 300.0            # hard max is the smaller
    t[0] += 480.0
    assert b.unit_allowance(900.0, 20.0) == 40.0
    t[0] += 100.0                                             # overdrawn: never negative
    assert b.unit_allowance(900.0, 20.0) == 0.0


def test_exceeded_unit_is_declared_in_the_budget():
    b = G.WallBudget(100.0, clock=lambda: 0.0)
    b.begin("build:X", 10.0, 50.0)
    b.record_exceeded({"unit": "build:X", "allowance_s": 50.0, "elapsed_s": 51.2})
    d = b.declaration()
    assert d["time_budget_exceeded"][0]["unit"] == "build:X" and d["current_unit"] is None and d["units"][0]["time_budget_exceeded"] is True


# --------------------------------------------------------------------------- wired into the carrier control run
class Stop(Exception):
    pass


def make_args(tmp_path, out="out1", **kw):
    for n in ("source.glb", "registration.json", "contract.json", "interface.glb", "topology.json"):
        if not (tmp_path / n).exists():
            (tmp_path / n).write_text(n, encoding="utf-8")
    base = dict(repo_root=str(tmp_path), source=str(tmp_path / "source.glb"), interface=str(tmp_path / "interface.glb"), topology=str(tmp_path / "topology.json"),
                registration=str(tmp_path / "registration.json"), contract=str(tmp_path / "contract.json"), out_dir=str(tmp_path / out), ledger=str(tmp_path / "ledger.json"), alpha=0.5,
                only=None, with_interface=False, keep_layers=False, keep_layers_ids=None, reuse_dir=None, prev_ledger=None, cache_dir=str(tmp_path / "cache"), import_checkpoints=None,
                budget_s=500.0, heartbeat_s=3600.0, override_circuit=False, lead_diagnosis=None, mission="m-test", circuit_dir=str(tmp_path / "persist" / "circuit"), proof_ids=None,
                proof_root=None, write_proposal=True, isolate_units=True, unit_cleanup_s=20.0)
    base.update(kw)
    return types.SimpleNamespace(**base)


@pytest.fixture
def wired(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "UNIT_FNS", {"source": f"{FN}:fake_source", "build": f"{FN}:fake_build", "measure": f"{FN}:fake_measure", "interface": f"{FN}:fake_measure"})
    monkeypatch.setattr(K, "ISOLATION_PYTHONPATH", [str(HERE)])
    monkeypatch.setattr(K, "UNIT_DEFAULTS", {"source_capture": (240.0, 60.0), "build_carrier": (90.0, 3.0), "measure_carrier": (120.0, 60.0), "interface_reference": (600.0, 60.0), "finalize": (60.0, 300.0)})
    monkeypatch.setattr(K, "control_table", lambda ctx=None, env=None: [
        {"id": f"G0{i}_x", "polarity": "positive", "kind": "good", "description": "", "violates": [], "local_violates": [], "local_declared": [], "target": 1, "seed": i} for i in (1, 2, 3)])
    monkeypatch.setattr(K, "Env", lambda c: types.SimpleNamespace(good_glb=None))
    monkeypatch.setattr(K, "GOOD_BASE_ID", "G01_x")                                    # the stub table's base positive
    monkeypatch.setattr(K, "derive_class", lambda *a, **k: (_ for _ in ()).throw(Stop()))
    monkeypatch.setattr(C, "real_context", lambda *a, **k: (_ for _ in ()).throw(AssertionError("in-process source capture must not run when units are isolated")))
    monkeypatch.setattr(CB.SourceSurface, "from_glb", staticmethod(lambda p: (_ for _ in ()).throw(AssertionError("in-process surface load"))))
    monkeypatch.delenv("RELAY_TEST_HANG_BUILD", raising=False)
    return tmp_path


def test_hung_build_unit_gives_incomplete_diagnostic_and_a_resume_reuses_checkpoints(wired, monkeypatch):
    tmp = wired
    (tmp / "contract.json").write_text("CONTRACT-UNTOUCHED", encoding="utf-8")
    monkeypatch.setenv("RELAY_TEST_HANG_BUILD", "G02_x")
    logs = []
    t0 = time.monotonic()
    ledger = K.run(make_args(tmp), log=logs.append)
    wall = time.monotonic() - t0
    assert ledger["status"] == "INCOMPLETE_DIAGNOSTIC" and ledger["reason"] == "TIME_BUDGET_EXCEEDED" and ledger["contract_written"] is False
    tb = ledger["time_budget_exceeded"]
    assert tb["unit"] == "build:G02_x" and tb["allowance_s"] == 3.0 and 3.0 <= tb["elapsed_s"] <= 3.0 + CLEANUP_BOUND_S
    assert tb["completed_phases"] == ["surface_loaded"] and ledger["completed_controls_retained"] == ["G01_x"]
    assert wall < 3.0 + 40.0
    assert (tmp / "contract.json").read_text("utf-8") == "CONTRACT-UNTOUCHED"                 # a partial ledger never writes the contract
    assert json.loads((tmp / "ledger.json").read_text("utf-8"))["status"] == "INCOMPLETE_DIAGNOSTIC"
    assert ledger["timings"]["budget"]["time_budget_exceeded"][0]["unit"] == "build:G02_x"
    assert any("TIME_BUDGET_EXCEEDED" in line for line in logs)
    # the incomplete run is recorded by the persistent breaker but carries no signature and never counts
    circ = K.circuit_for(make_args(tmp))
    runs = [r for r in circ.records() if r["kind"] == "run"]
    assert len(runs) == 1 and runs[0]["complete"] is False and runs[0]["signature"] is None and circ.state()["tripped"] is False
    # RESUME after the kill: the finished control G01 is a cache hit (not rebuilt, not re-measured); G02/G03 run to completion
    monkeypatch.delenv("RELAY_TEST_HANG_BUILD")
    logs2 = []
    created = []
    orig = G.WallBudget

    def capture(total, clock=None):
        b = orig(total, clock=clock) if clock else orig(total)
        created.append(b)
        return b
    monkeypatch.setattr(G, "WallBudget", capture)
    with pytest.raises((Stop, FF.FidelityRefused)):
        K.run(make_args(tmp), log=logs2.append)
    names = [u["unit"] for u in created[-1].units]
    assert "build:G01_x" not in names and "measure:G01_x" not in names
    assert "build:G02_x" in names and "measure:G03_x" in names
    assert any("G01_x] cache hit" in line for line in logs2)


def test_main_exits_3_on_time_budget_exceeded(wired, monkeypatch, capsys):
    tmp = wired
    make_args(tmp)                                           # creates the input files
    monkeypatch.setenv("RELAY_TEST_HANG_BUILD", "G01_x")
    argv = ["--repo-root", str(tmp), "--source", str(tmp / "source.glb"), "--interface", str(tmp / "interface.glb"), "--topology", str(tmp / "topology.json"),
            "--registration", str(tmp / "registration.json"), "--contract", str(tmp / "contract.json"), "--out-dir", str(tmp / "o"), "--ledger", str(tmp / "l.json"),
            "--mission", "m-main", "--circuit-dir", str(tmp / "circ"), "--write-proposal"]
    assert K.main(argv) == 3
    out = capsys.readouterr().out
    printed = json.loads(out[out.rindex("\n{") + 1:])                  # the log lines precede the JSON summary
    assert printed["status"] == "INCOMPLETE_DIAGNOSTIC"
    assert (tmp / "contract.json").read_text("utf-8") == "contract.json"


def test_a_child_failure_in_a_unit_is_a_refusal_not_a_hang(wired, monkeypatch):
    monkeypatch.setitem(K.UNIT_FNS, "build", f"{FN}:boom")
    with pytest.raises(G.UnitFailed, match="deliberate failure"):
        K.run(make_args(wired), log=lambda m: None)
