"""The circuit breaker and the per-unit wall budget as WIRED into tools.relay_fidelity_carrier_control.run (heavy captures replaced by stubs; fake clock)."""
from __future__ import annotations

import types
from pathlib import Path

import pytest

from factory.qa import face_carrier_bake as CB
from factory.qa import face_fidelity as FF
from tools import relay_fidelity_calibrate as C
from tools import relay_fidelity_carrier_control as K
from tools import relay_fidelity_guard as G


class Clock:
    def __init__(self):
        self.t = 5000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class Stop(Exception):
    pass


def args(tmp_path, **kw):
    for n in ("source.glb", "registration.json", "contract.json", "interface.glb", "topology.json"):
        (tmp_path / n).write_text(n, encoding="utf-8")
    base = dict(repo_root=str(tmp_path), source=str(tmp_path / "source.glb"), interface=str(tmp_path / "interface.glb"), topology=str(tmp_path / "topology.json"),
                registration=str(tmp_path / "registration.json"), contract=str(tmp_path / "contract.json"), out_dir=str(tmp_path / "out1"), ledger=None, alpha=0.5, only=None,
                with_interface=False, keep_layers=False, keep_layers_ids=None, reuse_dir=None, prev_ledger=None, cache_dir=None, import_checkpoints=None, budget_s=500.0,
                heartbeat_s=3600.0, override_circuit=False, lead_diagnosis=None, mission="m-test", circuit_dir=str(tmp_path / "persist" / "circuit"), proof_ids=None, proof_root=None,
                write_proposal=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    clock = Clock()
    seen = {"budgets": []}
    ctx = types.SimpleNamespace(equivalence={}, cams={"c": 1}, source_sha="s" * 64, eye_views=[])
    monkeypatch.setattr(C, "real_context", lambda *a, **k: (ctx, {"definition": {"definition_sha256": "d"}, "sha256": "m"}, {}))
    monkeypatch.setattr(C, "Source", lambda *a, **k: types.SimpleNamespace(geo_s=1, app_s=1))
    monkeypatch.setattr(K, "Env", lambda c: types.SimpleNamespace(good_glb=None))
    monkeypatch.setattr(K, "control_table", lambda ctx=None, env=None: [
        {"id": f"G0{i}_x", "polarity": "positive", "kind": "good", "description": "", "violates": [], "local_violates": [], "local_declared": [], "target": 1, "seed": i} for i in (1, 2, 3)])
    monkeypatch.setattr(CB.SourceSurface, "from_glb", staticmethod(lambda p: object()))
    cost = {"build": 100.0, "measure": 150.0}
    # small declared estimates so a 500 s fake-clock budget exercises several controls (the real defaults are the measured 430 s build / 90 s measure)
    monkeypatch.setattr(K, "UNIT_DEFAULTS", {"source_capture": (240.0, 600.0), "build_carrier": (90.0, 300.0), "measure_carrier": (120.0, 360.0), "interface_reference": (600.0, 1500.0), "finalize": (60.0, 300.0)})

    class Pack:
        mesh = types.SimpleNamespace(info={"method": "stub"})
        note = ""
        evidence = {}
        timings = {}

        def emit(self, path, extras):
            Path(path).write_bytes(b"glb")
            return "a" * 64

    def build(S, spec, st, log=print):
        clock.advance(cost["build"])
        return Pack()

    def measure(src, ctx_, S, path, d, *, equivalence):
        clock.advance(cost["measure"])
        agg = {"depth_p95_norm": 0.0, "normal_p99_deg": 0.0, "albedo_err_p95": 0.0}
        return {"geometry": {}, "appearance": {}, "local_defects": {}, "agg": agg, "local_agg": {}, "channels": {}, "_timings": {}}

    monkeypatch.setattr(K, "build_good", build)
    monkeypatch.setattr(K, "measure_pack", measure)
    monkeypatch.setattr(K, "head_density", lambda m: {})
    monkeypatch.setattr(K, "evidence_digest", lambda e: {})

    def stop(*a, **k):
        raise Stop()
    monkeypatch.setattr(K, "derive_class", stop)           # the post-loop phases are not under test here
    orig = G.WallBudget

    def capture(total, clock=None):
        b = orig(total, clock=clock)
        seen["budgets"].append(b)
        return b
    monkeypatch.setattr(G, "WallBudget", capture)
    return types.SimpleNamespace(clock=clock, cost=cost, seen=seen, tmp=tmp_path)


def go(st, tmp_path, **kw):
    logs = []
    with pytest.raises((Stop, FF.FidelityRefused), match="derivation needs|^$") as ei:       # post-loop phases are not under test
        K.run(args(tmp_path, **kw), log=logs.append, clock=st.clock)
    assert isinstance(ei.value, Stop) or "derivation needs" in str(ei.value)
    return st.seen["budgets"][-1], logs


def test_budget_stops_before_a_control_that_cannot_fit(stubbed, tmp_path):
    b, logs = go(stubbed, tmp_path)                       # 3 controls x 250 s against 500 s: two complete, the third is not started
    names = [u["unit"] for u in b.units]
    assert names[:5] == ["source_capture", "build:G01_x", "measure:G01_x", "build:G02_x", "measure:G02_x"]
    assert not any(n.endswith("G03_x") for n in names)
    assert b.refused and b.refused[0]["unit"] == "G03_x"
    assert any("G03_x] NOT STARTED" in line for line in logs)
    assert all("actual_s" in u for u in b.units)


def test_individual_unit_checked_when_the_build_eats_the_measure_budget(stubbed, tmp_path):
    stubbed.cost.update(build=380.0, measure=150.0)       # remaining after the build (500 - 380 = 120 - the 1st check admitted 210 <= 500) is below the 120 s measure estimate? 120 -> fits
    stubbed.cost.update(build=400.0)                      # now 100 s remain: the measure unit (estimate 120 s) must be refused AFTER the build
    b, logs = go(stubbed, tmp_path)
    assert [u["unit"] for u in b.units] == ["source_capture", "build:G01_x"]
    assert any("built but NOT measured" in line for line in logs)
    assert not any(u["unit"].startswith("measure") for u in b.units)


def test_uninterruptible_overrun_is_declared_in_the_unit_record_and_heartbeat(stubbed, tmp_path):
    stubbed.cost.update(build=300.0, measure=90.0)
    b, logs = go(stubbed, tmp_path, budget_s=250.0)
    build = next(u for u in b.units if u["unit"] == "build:G01_x")
    assert build["hard_max_s"] == K.UNIT_DEFAULTS["build_carrier"][1] and build["interruptible"] is False
    assert build["estimate_s"] == K.UNIT_DEFAULTS["build_carrier"][0]
    assert build["max_possible_overrun_s"] == max(0.0, build["hard_max_s"] - build["remaining_before_s"])
    assert build["max_possible_overrun_s"] == 50.0                                  # 250 s left, hard max 300 s: up to 50 s past the end is declared BEFORE the unit starts
    assert any("declared max overrun" in line and "build:G01_x" in line for line in logs)
    assert b.declaration()["max_declared_overrun_s"] >= build["max_possible_overrun_s"]


def test_budget_exhausted_before_the_first_unit_is_a_refusal(stubbed, tmp_path):
    with pytest.raises(FF.FidelityRefused, match="wall budget exhausted"):
        K.run(args(tmp_path, budget_s=10.0), log=lambda s: None, clock=stubbed.clock)


# ---------------------------------------------------------------- the breaker as wired into run()
def seed_tripped(tmp_path, a, dep=None):
    c = K.circuit_for(a)
    dep = dep or K.circuit_dependency_hash(a)
    sig = G.signature(["geometry.normal_p99_deg"], ["V01:optimized_carrier"])
    for _ in range(2):
        c.record_run(complete=True, sig=sig, dep_hash=dep, out_dir="scratch", ledger_sha256=None, measured=3)
    return c


def test_tripped_breaker_refuses_before_any_work_and_a_new_out_dir_does_not_reset_it(stubbed, tmp_path):
    a = args(tmp_path)
    seed_tripped(tmp_path, a)
    with pytest.raises(FF.FidelityRefused, match="CIRCUIT BREAKER"):
        K.run(args(tmp_path, out_dir=str(tmp_path / "a-completely-different-out-dir")), log=lambda s: None, clock=stubbed.clock)
    assert not stubbed.seen["budgets"]                                               # refused before the budget / any capture existed


def test_bare_override_circuit_refuses_in_run(stubbed, tmp_path):
    a = args(tmp_path)
    seed_tripped(tmp_path, a)
    with pytest.raises(FF.FidelityRefused, match="bare override"):
        K.run(args(tmp_path, override_circuit=True), log=lambda s: None, clock=stubbed.clock)


def test_override_with_diagnosis_but_unchanged_dependencies_refuses_then_a_changed_test_allows(stubbed, tmp_path):
    a = args(tmp_path)
    seed_tripped(tmp_path, a)
    d = tmp_path / "diag.txt"
    d.write_text("Lead: V01 fails on atlas range; fixed by test change", encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="dependency hash is unchanged"):
        K.run(args(tmp_path, override_circuit=True, lead_diagnosis=str(d)), log=lambda s: None, clock=stubbed.clock)
    qa = tmp_path / "tests" / "unit" / "qa"
    qa.mkdir(parents=True)
    (qa / "test_relay_fidelity_new.py").write_text("def test_x(): pass\n", encoding="utf-8")        # a changed test dependency
    go(stubbed, tmp_path, override_circuit=True, lead_diagnosis=str(d))                              # proceeds into the run (Stop is the stub's post-loop sentinel)
    kinds = [r["kind"] for r in K.circuit_for(args(tmp_path)).records()]
    assert kinds.count("override") == 1 and "refusal" in kinds


def test_key_changes_with_the_control_set_and_tool_versions(monkeypatch, tmp_path):
    a = args(tmp_path)
    k1 = K.circuit_for(a).key
    monkeypatch.setattr(K, "TOOL_VERSION", "999")
    assert K.circuit_for(a).key != k1
    monkeypatch.undo()
    monkeypatch.setattr(K, "control_table", lambda ctx=None, env=None: [{"id": "only"}])
    assert K.circuit_for(a).key != k1


def test_default_history_dir_is_outside_out_dir_and_gitignored_location(tmp_path):
    a = args(tmp_path, circuit_dir=None)
    p = K.circuit_for(a).dir
    assert p == tmp_path / "builds" / "_work" / "m-test" / "fidelity-circuit"
    assert Path(a.out_dir) not in p.parents


def test_real_unit_defaults_reflect_the_measured_reconstruction_time():
    assert K.UNIT_DEFAULTS["build_carrier"][0] >= 430.0 and K.UNIT_DEFAULTS["build_carrier"][1] > K.UNIT_DEFAULTS["build_carrier"][0]
