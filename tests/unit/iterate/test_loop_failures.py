import argparse
import json

import numpy as np
import pytest

from factory.iterate import FAST_STATUS, failures as F, loop, regress, deform


def _args(*argv):
    p = argparse.ArgumentParser()
    loop.add_iteration_args(p)
    return p.parse_args(list(argv))


def test_default_is_fast_and_never_certifiable():
    m = loop.resolve_mode(_args())
    assert m.kind == "FAST" and not m.certifiable and not m.export and not m.captures
    assert loop.resolve_mode(_args("--side", "left", "--only", "global_deformation")).sides == ("left",)


@pytest.mark.parametrize("argv", [["--side", "left"], ["--only", "g"], ["--no-export"], ["--no-captures"],
                                  ["--resume", "builds/_dev/x/y/z"]])
def test_full_certification_refuses_contradictions(argv):
    with pytest.raises(loop.ModeError):
        loop.resolve_mode(_args("--full-certification", *argv))
    assert loop.resolve_mode(_args("--full-certification")).certifiable


def test_resume_must_be_a_dev_output():
    with pytest.raises(loop.ModeError):
        loop.resolve_mode(_args("--resume", "builds/_work/relay-v1/eye-author-1"))


class Adapter:
    def __init__(self, fail=True):
        self.fail = fail

    def run_fast(self, ctx):
        with ctx.prof.phase("gates.x"):
            pass
        return {"status": "PASS", "verdict": "PASS"}

    def run_full(self, ctx):
        return {"status": "FAIL" if self.fail else "PASS"}

    def extract_failures(self, report):
        return [F.FailureRecord("triangle_collapse", [1, 2], "left", "patch", "Blink")]

    def fixture_inputs(self, report, records):
        return {"arrays": {"a": np.arange(3)}, "meta": {"check": {"kind": "x"}}}


def test_fast_output_location_marker_and_status(tmp_path):
    r = loop.run_iteration(Adapter(), loop.resolve_mode(_args()), repo_root=tmp_path, product="relay", stage="eye",
                           inputs={"src": "a" * 64}, now="20261007T000000Z")
    assert r.out_dir == tmp_path / "builds" / "_dev" / "relay" / "eye" / "20261007T000000Z"
    marker = json.loads((r.out_dir / "FAST_LOOP.json").read_text())
    assert marker["fast_loop"] is True and marker["certifiable"] is False and marker["inputs"] == {"src": "a" * 64}
    rep = json.loads((r.out_dir / "report.json").read_text())
    assert rep["status"] == FAST_STATUS == rep["verdict"] and rep["certifiable"] is False
    assert json.loads((r.out_dir / "profile.json").read_text())["schema"] == "af-stage-profile/1"


def _full(tmp_path, adapter, name="r1"):
    return loop.run_iteration(adapter, loop.resolve_mode(_args("--full-certification")), repo_root=tmp_path,
                              product="relay", stage="eye", inputs={}, full_out_dir=tmp_path / "builds" / "_work" / name)


def test_full_failure_routes_and_blocks_next_full_until_regression_passes(tmp_path):
    r = _full(tmp_path, Adapter())
    assert r.exit_code == 1 and r.routing["fixture"].endswith("fixture.json")
    sp = F.state_path(tmp_path, "relay", "eye")
    st = json.loads(sp.read_text())
    assert st["regression"]["required"] and not st["regression"]["passed"]
    r2 = _full(tmp_path, Adapter(), "r2")
    assert r2.exit_code == 2 and "FOCUSED REGRESSION" in r2.message
    # the passing regression is recorded only by the explicit runner; a trivially passing test stands in
    test = tmp_path / "test_ok.py"
    test.write_text("def test_ok():\n    assert True\n")
    F.record_regression(sp, passed=True, test_path=test, fixture_dir=tmp_path / "builds/_dev/relay/eye/failure-r1")
    assert _full(tmp_path, Adapter(fail=False), "r3").exit_code == 0


def test_signature_is_order_independent_and_sensitive():
    a = F.FailureRecord("c", [3, 1], "left", "patch")
    b = F.FailureRecord("c", [2], "right", "collar")
    assert F.signature([a, b]) == F.signature([b, a])
    assert F.signature([a]) != F.signature([F.FailureRecord("c", [3, 2], "left", "patch")])
    assert F.signature([a]) != F.signature([F.FailureRecord("d", [3, 1], "left", "patch")])


def test_circuit_breaker_trips_on_same_signature_and_needs_diagnosis_and_changed_test(tmp_path):
    sp = tmp_path / "state.json"
    test = tmp_path / "t.py"
    test.write_text("def test_a():\n    assert True\n")
    fx = tmp_path / "fx"
    fx.mkdir()
    rec = [F.FailureRecord("triangle_collapse", [1], "left", "patch")]
    F.record_full_failure(sp, rec, fixture_dir=fx, test_path=test)
    F.record_regression(sp, passed=True, test_path=test, fixture_dir=fx)      # unchanged test: counter NOT reset
    F.check_full_allowed(sp)                                                  # one failure: allowed
    st = F.record_full_failure(sp, rec, fixture_dir=fx, test_path=test)       # second, same signature
    assert st["breaker"]["tripped"] and st["breaker"]["consecutive"] == 2
    with pytest.raises(F.FullRunRefused, match="CIRCUIT BREAKER"):
        F.check_full_allowed(sp)
    F.record_regression(sp, passed=True, test_path=test, fixture_dir=fx)      # no diagnosis, same test
    with pytest.raises(F.FullRunRefused):
        F.check_full_allowed(sp)
    diag = tmp_path / "diag.md"
    diag.write_text("Diagnosis: the lid closure is single valued in x; the notch wall is near vertical. " * 2)
    F.record_diagnosis(sp, diag)
    F.record_regression(sp, passed=True, test_path=test, fixture_dir=fx)      # diagnosis but unchanged test
    with pytest.raises(F.FullRunRefused):
        F.check_full_allowed(sp)
    test.write_text("def test_a():\n    assert 1 == 1  # new regression\n")
    F.record_regression(sp, passed=True, test_path=test, fixture_dir=fx)
    F.check_full_allowed(sp)
    assert F.load_state(sp)["breaker"]["consecutive"] == 0


def test_changed_signature_resets_counter(tmp_path):
    sp = tmp_path / "s.json"
    F.record_full_failure(sp, [F.FailureRecord("a", [1], "left", "p")])
    st = F.record_full_failure(sp, [F.FailureRecord("a", [9], "left", "p")])
    assert st["breaker"]["consecutive"] == 1 and not st["breaker"]["tripped"]


def test_unreadable_state_fails_closed(tmp_path):
    sp = tmp_path / "s.json"
    sp.write_text("{not json")
    with pytest.raises(F.FullRunRefused):
        F.check_full_allowed(sp)


def test_fixture_regression_reproduces_then_clears(tmp_path):
    """Synthetic: one inverted triangle at the last frame -> fixture fails; a fixed subject passes."""
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]], float) * 0.001
    tris = np.array([[0, 1, 2], [1, 3, 2]])
    bad = rest.copy()
    bad[2] = [1e-3, -1e-3, 0]                       # flips triangle 0
    ok_ = rest.copy()

    def write_npz(path, last):
        np.savez(path, rest_positions=rest, frame_Blink=(last - rest), budget_tris=tris, patch_tris=np.zeros((0, 3), int),
                 collar_tris=np.zeros((0, 3), int), shell_tris=np.zeros((0, 3), int), w_upper=np.ones(4), w_lower=np.zeros(4),
                 vertex_side=-np.ones(4, int))
    broken, fixed = tmp_path / "broken.npz", tmp_path / "fixed.npz"
    write_npz(broken, bad)
    write_npz(fixed, ok_)
    S = deform.load_eye_author_npz(broken)
    thr = dict(deform.DEFAULT_THRESHOLDS)
    recs, table = deform.extract_failures(S, thr)
    assert table["n_failing_triangles"] >= 1
    fx = deform.build_fixture_from_subject(S, broken, "eye_author_npz", thr, [r for rec in recs for r in rec.ids])
    out = tmp_path / "fx"
    r = F.route_failure(repo_root=tmp_path, product="p", stage="s", out_dir=out, records=recs, arrays=fx["arrays"],
                        meta={"check": fx["check"]})
    assert deform.check_fixture(out)                                   # reproduces
    assert deform.check_fixture(out, subject=str(broken))
    assert deform.check_fixture(out, subject=str(fixed)) == []         # a fixed output clears it
    res = regress.run_regression(F.state_path(tmp_path, "p", "s"), repo_root=tmp_path)
    assert res["exit_code"] == 1 and not F.load_state(F.state_path(tmp_path, "p", "s"))["regression"]["passed"]
    res = regress.run_regression(F.state_path(tmp_path, "p", "s"), subject=fixed, repo_root=tmp_path)
    assert res["exit_code"] == 0 and F.load_state(F.state_path(tmp_path, "p", "s"))["regression"]["passed"]
    assert r["view"] is None
