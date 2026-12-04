"""The mechanics oracle on a committed EXCERPT of the real verify-d5f8fe43
Unity Play-Mode evidence (tests/fixtures/limbs/d5f8fe43, provenance.json).

These pin what the evidence SAYS, measured: the helpers execute their aim/up
design to ~0.002 deg, they cancel the forearm's twist with gain exactly -1 at
any fixed elbow swing, and they still FAIL the mechanics expectation because
Unity's elbow swing (against the bind) is oblique to the up-object direction,
so the helper's roll against the upper arm moves with elbow flexion. A FAIL
here is the finding, not a broken test; it is not a motion verdict."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.limbs import mechruntime as M

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "d5f8fe43"
RECIPE = Path(__file__).resolve().parents[3] / "contracts" / "recipes" / "arm-mechanics.json"
CAND = "d5f8fe43ca3c091b3e31fe6c56b4af731506a48189c01bc7a01883fb0b62c22e"


def _j(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def result():
    v = _j("verify-excerpt.json")
    return M.evaluate_run(_j("pose-transforms-excerpt.json"), _j("assemble-helper-constraints.json"),
                          _j("play-probe-report-excerpt.json"), json.loads(RECIPE.read_text(encoding="utf-8")),
                          v["runtime_helpers"], certified_sha256=v["certified_candidate"]["sha256"],
                          fbx_sha256=v["export"]["fbx_sha256"], lineage="lord-z-replay-r1",
                          verify_dir_name="verify-d5f8fe43")


def test_the_excerpt_is_what_its_provenance_says():
    prov = _j("provenance.json")
    for name, rec in prov["files"].items():
        assert hashlib.sha256((FIX / name).read_bytes()).hexdigest() == rec["excerpt_sha256"], name
        assert rec["source"].startswith("builds/_work/lord-z-replay-r1/verify-d5f8fe43/")
        assert len(rec["source_sha256"]) == 64


def test_the_real_dump_binds_to_the_certified_candidate(result):
    assert result["binding"]["bound"] and result["binding"]["failed"] == []
    assert result["oracle"]["subject"] == {"declared": CAND, "evidence": CAND, "bound": True}
    assert result["binding"]["info"]["bone_count"] == {"dump": 10, "report": 69, "compared": False,
                                                       "why": result["binding"]["info"]["bone_count"]["why"]}


def test_the_declarations_derived_from_the_real_constraints(result):
    hs = {h["bone"]: h for h in result["declarations"]["helpers"]}
    for side in ("Left", "Right"):
        h = hs["Z%sLowerArmTwist" % side]
        assert (h["carrier"], h["driven"], h["axis_from"], h["axis_to"]) == (
            side + "UpperArm", side + "LowerArm", side + "LowerArm", side + "Hand")
        assert h["signed_gain"] == -1.0 and h["constraint_strength"] == 1.0 and h["strength_relation"] == "aim_cancel"
    for f in result["design_facts"]:
        assert f["helper_head_off_forearm_axis_m"] == 0.0 and f["up_direction_from_bind_hinge_deg"] < 0.01


def test_the_runtime_profile_is_bound_from_this_runs_noise(result):
    t = result["spec"]["tolerances"]
    assert t["residual_deg"] == 0.0015                     # max design_error_deg, verify.json runtime_helpers
    assert t["twist_quantum_rad"] == pytest.approx(8e-6)   # 'quantised to 1e-6'
    assert result["declarations"]["spec_sha256"] == result["spec"]["sha256"]
    assert result["oracle"]["refusals"] == []


def test_what_the_real_evidence_says(result):
    assert result["status"] == "FAIL" and result["not_a_motion_verdict"] and result["blocks_acceptance"] is False
    rows = {(r["helper"], r["sweep"]): r for r in result["table"]}
    # the runtime executes the design: every residual IS the design geometry
    assert max(abs(r["execution_departure_deg"]) for r in result["table"]) < 0.002
    # at rest (19.4 deg of elbow swing from the bind) the offset is small and opposite per side
    assert rows[("ZLeftLowerArmTwist", "unity.rest")]["residual_deg"] == pytest.approx(-1.424, abs=1e-3)
    assert rows[("ZRightLowerArmTwist", "unity.rest")]["residual_deg"] == pytest.approx(1.396, abs=1e-3)
    # and it grows with elbow flexion
    assert rows[("ZLeftLowerArmTwist", "angle.elbow_90")]["residual_deg"] == pytest.approx(68.310, abs=1e-2)
    assert rows[("ZRightLowerArmTwist", "angle.elbow_90")]["residual_deg"] == pytest.approx(-66.614, abs=1e-2)
    # the gain at fixed swing is exactly the declared -1: the fit's pooled GAIN_ERROR is the swing offset
    for bone, fam in result["swing_families"].items():
        slopes = [f["response_slope"] for f in fam if f["response_slope"] is not None]
        assert slopes and all(s == pytest.approx(-1.0, abs=2e-3) for s in slopes), bone
