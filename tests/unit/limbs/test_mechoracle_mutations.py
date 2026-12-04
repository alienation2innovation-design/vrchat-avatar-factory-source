"""Mutation controls for the mechanics oracle. Every mutation must FAIL for
the RIGHT reason, and each test first proves the mutation produced the
intended defect in the evidence -- measured independently of the oracle --
so a pass here cannot be a mutation that silently did nothing."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from factory.limbs import mechfixtures as F
from factory.limbs import mechoracle as O

NAMES = ["rest.play", "forearm_twist_+4", "forearm_twist_+30", "forearm_twist_+60", "forearm_twist_-60",
         "forearm_twist_+90", "combined_bend90_twist60_dev20", "elbow_bend_90", "reach_forward_twist60"]
POSES = [F.pose(n) for n in NAMES]
H = "ZLeftLowerArmTwist"


def _q(doc, sweep, bone):
    ix = [b["name"] for b in doc["bones"]].index(bone)
    row = next(r for r in doc["poses"] if r.get("sweep") == sweep or (sweep == "rest" and r["source"] == "rest"))
    return O.q_from_row(row["transforms"][ix])


def _angle(qa, qb):
    return O.qangle(O.qmul(O.qconj(qa), qb))


def _helper(r, bone=H):
    return next(h for h in r["helpers"] if h["bone"] == bone)


def _codes(xs):
    return [x["code"] for x in xs]


@pytest.fixture(scope="module")
def clean_doc():
    return F.build_dump(POSES, helpers=("forearm",))


def _run(doc, decl=None, **kw):
    return O.evaluate(doc, decl or F.declarations(), F.SPEC, **kw)


def test_the_clean_control_passes(clean_doc):
    r = _run(clean_doc, mesh=F.build_mesh())
    assert r["verdict"] == "PASS"


def test_wrong_sign(clean_doc):
    bad = F.build_dump(POSES, helpers=("forearm",), mutation="wrong_sign")
    # the defect: at +60 the helper turned the other way -- 120 deg from the clean one
    assert _angle(_q(clean_doc, "forearm_twist_+60", H)[1], _q(bad, "forearm_twist_+60", H)[1]) == pytest.approx(
        120.0, abs=1e-3)
    h = _helper(_run(bad))
    assert h["verdict"] == "FAIL" and "RESIDUAL" in _codes(h["reasons"])
    assert _codes(h["diagnosis"]) == ["WRONG_SIGN"]
    assert h["fit"]["actual_slope"] == pytest.approx(1.0, abs=1e-3)
    p = next(p for p in h["poses"] if p["sweep"] == "forearm_twist_+4")
    assert p["residual_deg"] == pytest.approx(8.0, abs=1e-3) and p["pass"] is False   # small input caught too


def test_doubled(clean_doc):
    bad = F.build_dump(POSES, helpers=("forearm",), mutation="doubled")
    assert _angle(_q(clean_doc, "forearm_twist_+60", H)[1], _q(bad, "forearm_twist_+60", H)[1]) == pytest.approx(
        60.0, abs=1e-3)
    h = _helper(_run(bad))
    assert h["verdict"] == "FAIL" and "RESIDUAL" in _codes(h["reasons"])
    assert _codes(h["diagnosis"]) == ["GAIN_ERROR"] and h["fit"]["actual_slope"] == pytest.approx(-2.0, abs=1e-3)
    assert abs(h["fit"]["offset_deg"]) < F.TOLERANCES["offset_deg"]


def test_disconnected_constraint(clean_doc):
    bad = F.build_dump(POSES, helpers=("forearm",), mutation="disconnected")
    # the defect: the helper merely rides its parent -- its local rotation never leaves the bind
    rest_local = O.qmul(O.qconj(_q(bad, "rest", "LeftLowerArm")[1]), _q(bad, "rest", H)[1])
    for n in NAMES:
        local = O.qmul(O.qconj(_q(bad, n, "LeftLowerArm")[1]), _q(bad, n, H)[1])
        assert _angle(rest_local, local) < 1e-3
    r = _run(bad, mesh=F.build_mesh())
    h = _helper(r)
    assert h["verdict"] == "FAIL" and "RESIDUAL" in _codes(h["reasons"])
    assert _codes(h["diagnosis"]) == ["DISCONNECTED"]
    assert "ZERO_INFLUENCE" not in _codes(h["reasons"])   # it moved nothing because it never MOVED


def test_zero_influence(clean_doc):
    mesh = F.build_mesh(zero_influence=True)
    # the defect: the helper still rotates (clean runtime) but no vertex is weighted to it
    local = lambda n: O.qmul(O.qconj(_q(clean_doc, n, "LeftLowerArm")[1]), _q(clean_doc, n, H)[1])   # noqa: E731
    assert _angle(local("rest"), local("forearm_twist_+60")) == pytest.approx(60.0, abs=1e-3)
    col = [w.get(H, 0.0) for w in mesh["weights"]]
    assert sum(col) == 0.0
    h = _helper(_run(clean_doc, mesh=mesh))
    assert h["verdict"] == "FAIL" and _codes(h["reasons"]) == ["ZERO_INFLUENCE"]   # the bone mechanics are right
    assert h["lbs"]["max_influence_mm"] == 0.0 and h["diagnosis"] == []


def test_mirrored_up_object_is_an_offset_not_a_gain(clean_doc):
    bad = F.build_dump(POSES, helpers=("forearm",), mutation="mirrored_up")
    for n in NAMES:                                     # the defect: a constant 180 deg flip about the aim
        assert _angle(_q(clean_doc, n, H)[1], _q(bad, n, H)[1]) == pytest.approx(180.0, abs=1e-3)
    h = _helper(_run(bad))
    assert h["verdict"] == "FAIL" and "RESIDUAL" in _codes(h["reasons"])
    assert _codes(h["diagnosis"]) == ["OFFSET"]
    assert abs(h["fit"]["offset_deg"]) == pytest.approx(180.0, abs=1e-3)
    assert h["fit"]["actual_slope"] == pytest.approx(-1.0, abs=1e-3)      # the response slope is intact


def test_side_corruption_left_helper_driven_by_the_right_arm(clean_doc):
    o = {("Left", "forearm"): {"driven": "RightLowerArm"}}
    decl = F.declarations(overrides=o)
    assert decl["helpers"][0]["driven"].startswith("Right") and decl["helpers"][0]["side"] == "Left"
    h = _helper(_run(clean_doc, decl))
    assert h["verdict"] == "FAIL" and _codes(h["reasons"]) == ["SIDE_MISMATCH"] and h["poses"] == []


def test_frame_corruption_a_reversed_axis_declaration(clean_doc):
    good = F.declarations()["helpers"][0]["aim_axis_local"]
    o = {("Left", "forearm"): {"aim_axis_local": [-v for v in good]}}
    # the defect: a reversed segment frame; unchecked, it would flip every twist sign
    q = O.qaxis([0.2, 0.9, 0.1], 40.0)
    a = np.array(good)
    assert O.decompose(q, -a, 170.0)["twist_deg"] == pytest.approx(-O.decompose(q, a, 170.0)["twist_deg"])
    h = _helper(_run(clean_doc, F.declarations(overrides=o)))
    assert h["verdict"] == "FAIL" and _codes(h["reasons"]) == ["AXIS_DECLARATION_MISMATCH"]


def test_frame_corruption_determinant_minus_one(clean_doc):
    bad = F.mutated(clean_doc, avatar_root={"name": "MechFixture", "lossy_scale": [-1.0, 1.0, 1.0]})
    assert np.prod(bad["avatar_root"]["lossy_scale"]) < 0
    r = _run(bad)
    assert r["verdict"] == "REFUSED" and _codes(r["refusals"]) == ["FRAME_HANDEDNESS"] and r["helpers"] == []
    mesh = F.build_mesh()
    mesh["bindposes"] = [np.diag([1.0, -1.0, 1.0, 1.0]).tolist()]
    assert np.linalg.det(np.array(mesh["bindposes"][0])[:3, :3]) < 0
    r = _run(clean_doc, mesh=mesh)
    assert r["verdict"] == "REFUSED" and _codes(r["refusals"]) == ["FRAME_HANDEDNESS"]


def test_non_unit_quaternions_are_refused(clean_doc):
    bad = copy.deepcopy(clean_doc)
    bad["poses"][1]["transforms"][3][6] *= 1.5
    assert _codes(_run(bad)["refusals"]) == ["NONUNIT_QUATERNION"]


def test_stale_subject_binding(clean_doc):
    other = "0" * 64
    assert other != F.SUBJECT_SHA256
    r = _run(clean_doc, evidence_subject_sha256=other)
    assert r["verdict"] == "REFUSED" and _codes(r["refusals"]) == ["STALE_SUBJECT"] and r["helpers"] == []
    assert r["subject"]["bound"] is False


def test_evidence_without_a_subject_is_unbound(clean_doc):
    doc = copy.deepcopy(clean_doc)
    del doc["subject_sha256"]
    r = _run(doc)
    assert r["verdict"] == "REFUSED" and _codes(r["refusals"]) == ["UNBOUND_SUBJECT"]


def test_small_span_wrong_sign_is_not_mislabelled_as_an_offset():
    doc = F.build_dump([F.pose(n) for n in ("rest.play", "forearm_twist_+4", "forearm_twist_-3")],
                       helpers=("forearm",), mutation="wrong_sign")
    h = _helper(_run(doc))
    assert h["verdict"] == "FAIL" and h["fit"]["status"] == "SLOPE_UNMEASURED"
    assert _codes(h["diagnosis"]) == ["UNRESOLVED"]


@pytest.mark.parametrize("mutation,diag", [("wrong_sign", "WRONG_SIGN"), ("doubled", "GAIN_ERROR"),
                                           ("disconnected", "DISCONNECTED"), ("mirrored_up", "OFFSET")])
def test_every_mutation_fails_on_the_right_side_too(mutation, diag):
    r = _run(F.build_dump(POSES, helpers=("forearm",), mutation=mutation))
    h = _helper(r, "ZRightLowerArmTwist")
    assert h["verdict"] == "FAIL" and _codes(h["diagnosis"]) == [diag]
