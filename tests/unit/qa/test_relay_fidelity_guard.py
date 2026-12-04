"""Direct tests of the persistent circuit breaker and the per-unit wall budget (tools.relay_fidelity_guard)."""
from __future__ import annotations

import json

import pytest

from tools import relay_fidelity_guard as G

VERS = {"tool": "2", "guard": "1"}
SIG_A = G.signature(["geometry.normal_p99_deg"], ["V01:optimized_carrier"])
SIG_B = G.signature(["geometry.normal_p99_deg"], [])             # improved: V01 no longer unexpected
SIG_C = G.signature([], [])                                         # clean


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def circuit(tmp_path, *, mission="m", cls="optimized_carrier", cset="c1", vers=VERS, clock=None):
    return G.Circuit(tmp_path / "hist", G.history_key(mission, cls, cset, vers), clock=clock or Clock())


def run(c, sig, dep="d1", complete=True, out="o1"):
    return c.record_run(complete=complete, sig=sig, dep_hash=dep, out_dir=out, ledger_sha256=None, measured=5)


def diag(tmp_path, text="the elbow weights were wrong; fixed in test X"):
    p = tmp_path / "diagnosis.txt"
    p.write_text(text, encoding="utf-8")
    return p


def test_first_run_never_trips(tmp_path):
    c = circuit(tmp_path)
    assert run(c, SIG_A)["tripped"] is False
    c.precheck(override=False, diagnosis_path=None, dep_hash="d1")


def test_trips_on_second_identical_signature_and_refuses_next_run(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A)
    assert run(c, SIG_A)["tripped"] is True
    with pytest.raises(G.GuardRefused, match="CIRCUIT BREAKER"):
        c.precheck(override=False, diagnosis_path=None, dep_hash="d1")


def test_does_not_trip_when_signature_improved(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A)
    assert run(c, SIG_B)["tripped"] is False
    assert run(c, SIG_C)["tripped"] is False
    run(c, SIG_C)                                   # an empty signature is a clean result, never a trip
    assert c.state()["tripped"] is False


def test_incomplete_runs_do_not_count(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A)
    run(c, SIG_A, complete=False)
    assert c.state()["tripped"] is False
    assert run(c, SIG_A)["tripped"] is True          # the second COMPLETE identical run trips


def test_history_survives_a_different_out_dir(tmp_path):
    c1 = circuit(tmp_path)
    run(c1, SIG_A, out="scratch-1")
    c2 = circuit(tmp_path)                           # a new object over the same persistent directory
    assert run(c2, SIG_A, out="scratch-2-completely-different")["tripped"] is True
    assert (tmp_path / "hist").is_dir()


@pytest.mark.parametrize("change", [{"mission": "other"}, {"cls": "source_copy_integrity"}, {"cset": "c2"}, {"vers": {"tool": "3", "guard": "1"}}])
def test_keyed_separately(tmp_path, change):
    a = circuit(tmp_path)
    run(a, SIG_A)
    run(a, SIG_A)
    assert a.state()["tripped"]
    b = circuit(tmp_path, **change)
    assert b.key != a.key and b.path != a.path
    assert b.state()["tripped"] is False and b.state()["runs"] == 0
    b.precheck(override=False, diagnosis_path=None, dep_hash="d1")


def test_bare_override_refuses(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A)
    run(c, SIG_A)
    with pytest.raises(G.GuardRefused, match="bare override"):
        c.precheck(override=True, diagnosis_path=None, dep_hash="d2")
    assert c.state()["tripped"]


def test_override_refuses_without_changed_dependency_hash(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A, dep="d1")
    run(c, SIG_A, dep="d1")
    with pytest.raises(G.GuardRefused, match="dependency hash is unchanged"):
        c.precheck(override=True, diagnosis_path=diag(tmp_path), dep_hash="d1")
    assert c.state()["tripped"]


@pytest.mark.parametrize("text", ["", "   \n"])
def test_override_refuses_empty_or_missing_diagnosis(tmp_path, text):
    c = circuit(tmp_path)
    run(c, SIG_A)
    run(c, SIG_A)
    with pytest.raises(G.GuardRefused, match="no text"):
        c.precheck(override=True, diagnosis_path=diag(tmp_path, text), dep_hash="d2")
    with pytest.raises(G.GuardRefused, match="no text"):
        c.precheck(override=True, diagnosis_path=tmp_path / "absent.txt", dep_hash="d2")


def test_override_accepted_records_diagnosis_and_allows_exactly_one_run(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A, dep="d1")
    run(c, SIG_A, dep="d1")
    d = diag(tmp_path)
    r = c.precheck(override=True, diagnosis_path=d, dep_hash="d2")
    assert r["overridden"]
    ov = [x for x in c.records() if x["kind"] == "override"]
    assert len(ov) == 1
    assert ov[0]["diagnosis_sha256"] == G.sha_bytes(d.read_bytes()) and ov[0]["diagnosis_path"] == str(d)
    assert "elbow weights" in ov[0]["diagnosis_text"] and ov[0]["dependency_hash"] == "d2" and ov[0]["tripped_run_dependency_hash"] == "d1"
    assert c.state()["tripped"] is False                       # the next run is allowed
    c.precheck(override=False, diagnosis_path=None, dep_hash="d2")
    assert run(c, SIG_A, dep="d2")["tripped"] is True          # unchanged again -> trips immediately
    with pytest.raises(G.GuardRefused):
        c.precheck(override=False, diagnosis_path=None, dep_hash="d2")


def test_override_when_not_tripped_is_refused(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A)
    with pytest.raises(G.GuardRefused, match="not tripped"):
        c.precheck(override=True, diagnosis_path=diag(tmp_path), dep_hash="d2")


def test_history_is_append_only_and_records_each_run(tmp_path):
    c = circuit(tmp_path)
    seen = []
    for i, sig in enumerate([SIG_A, SIG_B, SIG_B]):
        run(c, sig, dep=f"d{i}")
        text = c.path.read_text("utf-8")
        seen.append(text)
        assert all(prev_text == text[:len(prev_text)] for prev_text in seen)       # every earlier file content is a prefix of the later one
    recs = c.records()
    assert [r["kind"] for r in recs] == ["run", "run", "run"] and [r["seq"] for r in recs] == [0, 1, 2]
    assert recs[1]["prev_sha256"] == recs[0]["record_sha256"]
    assert [r["dependency_hash"] for r in recs] == ["d0", "d1", "d2"]


def test_refusals_are_recorded_and_tampering_is_detected(tmp_path):
    c = circuit(tmp_path)
    run(c, SIG_A)
    run(c, SIG_A)
    with pytest.raises(G.GuardRefused):
        c.precheck(override=False, diagnosis_path=None, dep_hash="d1")
    assert [r["kind"] for r in c.records()] == ["run", "run", "refusal"]
    lines = c.path.read_text("utf-8").splitlines()
    first = json.loads(lines[0])
    first["measured"] = 999
    c.path.write_text("\n".join([json.dumps(first, sort_keys=True)] + lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(G.GuardRefused, match="TAMPERED"):
        c.records()


def test_dependency_hash_tracks_test_files(tmp_path):
    t = tmp_path / "test_x.py"
    t.write_text("a", encoding="utf-8")
    h1 = G.dependency_hash([t], "cs", "cam", "src")
    assert G.dependency_hash([t], "cs", "cam", "src") == h1
    t.write_text("b", encoding="utf-8")
    assert G.dependency_hash([t], "cs", "cam", "src") != h1


# ------------------------------------------------------------------ the wall budget with a fake clock
def test_budget_refuses_a_unit_that_does_not_fit():
    k = Clock()
    b = G.WallBudget(100, clock=k)
    k.advance(50)
    with pytest.raises(G.BudgetExhausted):
        b.begin("b", 60, 80)
    assert b.refused[0]["unit"] == "b" and b.refused[0]["remaining_s"] == 50.0


def test_uninterruptible_unit_declares_its_maximum_overrun_before_it_starts():
    k = Clock()
    b = G.WallBudget(100, clock=k)
    k.advance(70)
    u = b.begin("measure", 20, 90)                    # fits by estimate (30 left), but may run 90 s -> up to 60 s past the end
    assert u["max_possible_overrun_s"] == 60.0 and u["interruptible"] is False
    k.advance(85)
    done = b.end()
    assert done["actual_s"] == 85.0 and done["overran_s"] == 55.0
    d = b.declaration()
    assert d["max_declared_overrun_s"] == 60.0 and d["actual_overrun_s"] == 55.0 and d["units"][0]["unit"] == "measure"


def test_interruptible_unit_declares_no_overrun():
    k = Clock()
    b = G.WallBudget(100, clock=k)
    assert b.begin("x", 10, 500, interruptible=True)["max_possible_overrun_s"] == 0.0


def test_mandatory_unit_starts_even_when_exhausted_and_declares_overrun():
    k = Clock()
    b = G.WallBudget(100, clock=k)
    k.advance(120)
    u = b.begin("finalize", 60, 300, mandatory=True)
    assert u["max_possible_overrun_s"] == 300 + 20 and u["mandatory"]


def test_heartbeat_line_names_the_unit_and_its_declared_overrun():
    k = Clock()
    b = G.WallBudget(100, clock=k)
    b.begin("measure:G01", 20, 90)
    line = b.heartbeat_line()
    assert "unit=measure:G01" in line and "est 20.0 s" in line and "hard max 90.0 s" in line and "declared max overrun" in line
