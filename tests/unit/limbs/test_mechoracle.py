"""factory.limbs.mechoracle: the conventions (relative order, axis, sign,
unwrap, validity) and the analytic known-answer controls on the declared
fixture matrix (factory.limbs.mechfixtures). No Unity, no Blender."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from factory.limbs import mechfixtures as F
from factory.limbs import mechoracle as O

X, Y, Z = np.eye(3)
TOL = F.TOLERANCES
MAXSW = TOL["max_valid_swing_deg"]


def rq(seed):
    q = np.random.default_rng(seed).normal(size=4)
    return q / np.linalg.norm(q)


# ------------------------------------------------------------ conventions
@pytest.mark.parametrize("deg", [-170.0, -30.0, -3.0, 0.0, 0.5, 4.0, 90.0, 179.0])
def test_pure_twist_reads_its_signed_angle(deg):
    r = O.decompose(O.qaxis(Z, deg), Z, MAXSW)
    assert r["valid"] and r["twist_deg"] == pytest.approx(deg, abs=1e-9) and r["swing_deg"] == pytest.approx(0, abs=1e-6)


def test_sign_is_hemisphere_independent_and_principal():
    q = O.qaxis(Z, 190.0)                        # the same rotation as -170
    assert O.decompose(q, Z, MAXSW)["twist_deg"] == pytest.approx(-170.0)
    assert O.decompose(-q, Z, MAXSW)["twist_deg"] == pytest.approx(-170.0)
    assert O.decompose(O.qaxis(-Z, 40.0), Z, MAXSW)["twist_deg"] == pytest.approx(-40.0)   # axis sign is the sign


def test_unwrap_follows_a_path_through_180():
    assert O.unwrap([150.0, 170.0, -170.0, -150.0]) == pytest.approx([150.0, 170.0, 190.0, 210.0])
    assert O.wrap(190.0) == pytest.approx(-170.0) and O.wrap(-180.0) == pytest.approx(180.0)


@pytest.mark.parametrize("seed", range(8))
def test_swing_twist_reconstructs_and_swing_is_perpendicular(seed):
    q, a = rq(seed), np.random.default_rng(100 + seed).normal(size=3)
    a /= np.linalg.norm(a)
    r = O.decompose(q, a, 179.999)
    s = O.swing_part(q, a)
    t = O.qaxis(a, r["twist_deg"])
    assert abs(float(O.canon(O.qmul(s, t)) @ O.canon(q))) == pytest.approx(1.0, abs=1e-9)
    assert abs(float(s[1:] @ a)) < 1e-9                  # the swing has no component about a


def test_undefined_is_never_zero():
    fold = np.array([0.0, *X])                          # 180 deg about an axis perpendicular to Z
    r = O.decompose(fold, Z, MAXSW)
    assert r["valid"] is False and r["twist_deg"] is None and r["twist_norm"] == pytest.approx(0.0)
    near = O.qaxis(X, 175.0)                             # beyond the declared 170 deg swing
    assert O.decompose(near, Z, MAXSW)["twist_deg"] is None
    assert O.decompose(O.qaxis(X, 169.0), Z, MAXSW)["twist_deg"] == pytest.approx(0.0, abs=1e-9)
    assert O.decompose(rq(1), [0.0, 0.0, 0.0], MAXSW)["valid"] is False


def test_relative_order_removes_bind_and_a_world_yaw():
    pb, cb = rq(2), rq(3)
    motion = O.qaxis([0.3, 0.1, 0.9], 50.0)
    pn = O.qmul(O.qaxis(Z, 25.0), pb)
    cn = O.qmul(pn, O.qmul(O.qmul(O.qconj(pb), cb), motion))    # child moved by `motion` in its own frame
    D = O.relative(pb, cb, pn, cn)
    assert abs(float(O.canon(D) @ O.canon(motion))) == pytest.approx(1.0, abs=1e-12)
    yaw = O.qaxis(Z, 133.0)
    D2 = O.relative(pb, cb, O.qmul(yaw, pn), O.qmul(yaw, cn))
    assert abs(float(O.canon(D2) @ O.canon(D))) == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------ the named WRONG oracle
@pytest.mark.parametrize("deg", [20.0, 60.0, 100.0])
def test_a_pure_diagonal_swing_has_no_twist_but_the_projection_invents_one(deg):
    s = (X + Y) / math.sqrt(2.0)                         # diagonal between the transverse X and Z x X = Y
    q = O.qaxis(s, deg)
    assert O.decompose(q, Z, MAXSW)["twist_deg"] == pytest.approx(0.0, abs=1e-9)
    wrong = O.WRONG_transverse_projection_twist_deg(q, Z, X)
    assert wrong == pytest.approx(math.degrees(math.atan(math.tan(math.radians(deg) / 2) ** 2)), abs=1e-9)


def test_the_60_degree_counterexample_is_18_4():
    q = O.qaxis((X + Y) / math.sqrt(2.0), 60.0)
    assert O.WRONG_transverse_projection_twist_deg(q, Z, X) == pytest.approx(18.4349, abs=1e-4)


# ------------------------------------------------------------ the spec is bound before the run
def test_spec_is_versioned_bound_and_declares_no_quality_limits():
    assert F.SPEC["version"] == "0.1.0" and F.SPEC_SHA256 == O.spec_digest(F.SPEC)
    assert set(O.REQUIRED_TOLERANCES) <= set(F.SPEC["tolerances"])
    assert F.RUNTIME_TOLERANCES is None                # a Unity run must bind its own profile first
    flat = str(F.SPEC["tolerances"]) + str(F.SPEC["lbs"])
    assert "area_retention" not in flat and "per_frame" not in flat


def test_a_spec_changed_after_the_declarations_is_refused():
    spec = copy.deepcopy(F.SPEC)
    spec["tolerances"]["residual_deg"] = 5.0            # loosened after the fact
    r = O.evaluate(F.build_dump(), F.declarations(), spec)
    assert r["verdict"] == "REFUSED" and [x["code"] for x in r["refusals"]] == ["SPEC_UNBOUND"]


def test_undeclared_tolerances_are_refused():
    spec = copy.deepcopy(F.SPEC)
    del spec["tolerances"]["residual_deg"]
    r = O.evaluate(F.build_dump(), F.declarations(spec_sha256=O.spec_digest(spec)), spec)
    assert r["verdict"] == "REFUSED" and r["refusals"][0]["code"] == "SPEC_UNBOUND"


# ------------------------------------------------------------ the clean matrix
@pytest.fixture(scope="module")
def clean():
    return O.evaluate(F.build_dump(), F.declarations(("forearm", "upperarm")), F.SPEC, mesh=F.build_mesh())


def _pose(helper, name):
    return next(p for p in helper["poses"] if p["sweep"] == name)


def _helper(r, bone):
    return next(h for h in r["helpers"] if h["bone"] == bone)


def test_clean_fixture_passes_every_helper(clean):
    assert clean["refusals"] == [] and clean["verdict"] == "PASS"
    assert [h["verdict"] for h in clean["helpers"]] == ["PASS"] * 4
    assert all(h["diagnosis"] == [] for h in clean["helpers"])


def test_every_declared_pose_reaches_its_analytic_joint_twists(clean):
    """Achieved, not labelled: every joint's measured twist against the
    spec's analytic value (Right = mirrored Left = negated)."""
    spec = {p["name"]: p for p in F.SPEC["poses"]}
    for row in clean["joint_twists"]:
        want = spec[row["sweep"]]["analytic_left"]
        for side, sgn in (("Left", 1.0), ("Right", -1.0)):
            for key, v in want.items():
                got = row["sides"][side][key]
                if v is None:
                    assert got["valid"] is False and got["twist_deg"] is None, (row["sweep"], side, key)
                else:
                    assert got["valid"], (row["sweep"], side, key)
                    assert O.wrap(got["twist_deg"] - sgn * v) == pytest.approx(0.0, abs=TOL["residual_deg"]), \
                        (row["sweep"], side, key, got["twist_deg"])


@pytest.mark.parametrize("name,tau", [("forearm_twist_+4", 4.0), ("forearm_twist_-3", -3.0),
                                      ("forearm_twist_+0.5", 0.5), ("rest.play", 0.0)])
def test_small_and_zero_inputs_pass_on_their_residual(clean, name, tau):
    p = _pose(_helper(clean, "ZLeftLowerArmTwist"), name)
    assert p["driver_twist_deg"] == pytest.approx(tau, abs=1e-3)
    assert p["expected_response_deg"] == pytest.approx(-tau, abs=1e-3)
    assert p["actual_response_deg"] == pytest.approx(-tau, abs=1e-3)
    assert abs(p["residual_deg"]) <= TOL["residual_deg"] and p["pass"] is True
    if abs(tau) >= TOL["ratio_defined_min_deg"]:
        assert p["ratio"] == pytest.approx(-1.0, abs=1e-3)
    else:
        assert p["ratio"] is None                      # a ratio is undefined near zero -- and never gated


def test_a_cancelling_minus_4_helper_passes_where_it_would_fail_a_band_on_zero():
    """R3: do not force a correctly cancelling -4 deg helper within 0.5 deg
    because its driver is below 5 deg. The gate is the residual."""
    p = _pose(_helper(_evaluate_only(["forearm_twist_+4"]), "ZLeftLowerArmTwist"), "forearm_twist_+4")
    assert abs(p["actual_response_deg"]) > 0.5 and p["pass"] is True


def _evaluate_only(names, **kw):
    poses = [F.pose(n) for n in names]
    return O.evaluate(F.build_dump(poses, **kw), F.declarations(), F.SPEC)


@pytest.mark.parametrize("name", ["elbow_bend_45", "elbow_bend_90", "elbow_bend_120", "wrist_diagonal_60",
                                  "wrist_flex_40", "wrist_dev_20", "reach_forward", "reach_overhead",
                                  "reach_crossbody", "upperarm_roll_30"])
def test_motions_without_forearm_twist_expect_and_get_zero(clean, name):
    p = _pose(_helper(clean, "ZLeftLowerArmTwist"), name)
    assert abs(p["driver_twist_deg"]) < TOL["residual_deg"] and abs(p["residual_deg"]) <= TOL["residual_deg"]
    assert p["aim_residual_deg"] <= TOL["aim_residual_deg"]


def test_combined_and_reach_with_twist(clean):
    h = _helper(clean, "ZLeftLowerArmTwist")
    for name, tau in (("combined_bend90_twist60_dev20", 60.0), ("combined_bend120_twist-45_diag30", -45.0),
                      ("reach_forward_twist60", 60.0)):
        p = _pose(h, name)
        assert p["driver_twist_deg"] == pytest.approx(tau, abs=1e-3) and p["pass"] is True


def test_upper_arm_swing_only_helper_follows_reach_without_roll(clean):
    """EXPERIMENT control: the swing-only helper, driven by a from-to
    rotation, reads zero roll against the shoulder in every reach -- and
    points along the humerus -- while a humeral roll is its driver."""
    h = _helper(clean, "ZLeftUpperArmTwist")
    for name in ("reach_forward", "reach_overhead", "reach_crossbody", "heading+90.reach_overhead"):
        p = _pose(h, name)
        assert abs(p["actual_response_deg"]) <= TOL["residual_deg"] and p["aim_residual_deg"] <= TOL["aim_residual_deg"]
    assert _pose(h, "upperarm_roll_30")["driver_twist_deg"] == pytest.approx(30.0, abs=1e-3)


def test_whole_body_heading_does_not_change_the_relative_result(clean):
    for side in ("Left", "Right"):
        h = _helper(clean, "Z%sLowerArmTwist" % side)
        base = _pose(h, "combined_bend90_twist60_dev20")
        for yaw in ("heading+90.combined", "heading-135.combined"):
            p = _pose(h, yaw)
            for k in ("driver_twist_deg", "actual_response_deg", "residual_deg"):
                assert p[k] == pytest.approx(base[k], abs=1e-3)


def test_a_yawed_bind_changes_nothing():
    doc = F.build_dump([F.pose("combined_bend90_twist60_dev20"), F.pose("forearm_twist_+120")])
    yaw = O.qaxis(Z, 77.0)
    turned = copy.deepcopy(doc)
    for row in turned["poses"]:
        row["transforms"] = [O.q_to_row(O.qrot(yaw, p), O.qmul(yaw, q))
                             for p, q in (O.q_from_row(t) for t in row["transforms"])]
    a = O.evaluate(doc, F.declarations(), F.SPEC)
    b = O.evaluate(turned, F.declarations(), F.SPEC)
    assert a["verdict"] == b["verdict"] == "PASS"
    for ha, hb in zip(a["helpers"], b["helpers"]):
        for pa, pb in zip(ha["poses"], hb["poses"]):
            assert pa["residual_deg"] == pytest.approx(pb["residual_deg"], abs=1e-3)
            assert pa["driver_twist_deg"] == pytest.approx(pb["driver_twist_deg"], abs=1e-3)


def test_different_paths_to_the_same_pose_agree(clean):
    h = _helper(clean, "ZLeftLowerArmTwist")
    a, b = _pose(h, "path_A.final"), _pose(h, "path_B.final")
    for k in ("driver_twist_deg", "actual_response_deg", "residual_deg", "aim_residual_deg"):
        assert a[k] == pytest.approx(b[k], abs=1e-9)
    assert _pose(h, "path_A.1_bend90")["driver_twist_deg"] == pytest.approx(0.0, abs=1e-3)
    assert _pose(h, "path_B.1_twist60")["driver_twist_deg"] == pytest.approx(60.0, abs=1e-3)


def test_repeated_return_to_rest(clean):
    h = _helper(clean, "ZLeftLowerArmTwist")
    for i in range(3):
        p = _pose(h, "cycle%d.rest" % i)
        assert p["driver_twist_deg"] == pytest.approx(0.0, abs=1e-6)
        assert p["actual_response_deg"] == pytest.approx(0.0, abs=1e-6) and p["pass"] is True


def test_the_wrap_path_is_principal_per_pose_and_continuous_unwrapped(clean):
    h = _helper(clean, "ZLeftLowerArmTwist")
    drv = [_pose(h, "wrap_path_%d" % a)["driver_twist_deg"] for a in (150, 190, 210)]
    assert drv == pytest.approx([150.0, -170.0, -150.0], abs=1e-3)
    assert O.unwrap(drv) == pytest.approx([150.0, 190.0, 210.0], abs=1e-3)
    assert all(_pose(h, "wrap_path_%d" % a)["pass"] for a in (150, 190, 210))


def test_the_singular_pose_is_undefined_not_zero(clean):
    p = _pose(_helper(clean, "ZLeftLowerArmTwist"), "singular.elbow_fold_180")
    assert p["validity"] == "UNDEFINED" and p["driver_twist_deg"] is None and p["residual_deg"] is None
    assert "UNDEFINED" in p["why_undefined"] and p["pass"] is True   # the spec declared it singular


def test_an_undefined_pose_inside_the_range_can_never_pass():
    spec = copy.deepcopy(F.SPEC)
    for p in spec["poses"]:
        if p["name"] == "singular.elbow_fold_180":
            p["in_operating_range"], p["expect_undefined"] = True, []
    r = O.evaluate(F.build_dump([F.pose("forearm_twist_+60"), F.pose("singular.elbow_fold_180")]),
                   F.declarations(spec_sha256=O.spec_digest(spec)), spec)
    h = _helper(r, "ZLeftLowerArmTwist")
    assert h["verdict"] == "FAIL" and [x["code"] for x in h["reasons"]] == ["UNDEFINED_IN_RANGE"]


def test_sample_timing_is_measured_not_limited(clean):
    h = _helper(clean, "ZLeftLowerArmTwist")
    assert h["poses"][0]["frames_since_previous"] is None
    assert {p["frames_since_previous"] for p in h["poses"][1:]} == {3}


def test_the_mirrored_side_is_a_legitimate_mirror_not_a_corruption(clean):
    L, R = _helper(clean, "ZLeftLowerArmTwist"), _helper(clean, "ZRightLowerArmTwist")
    for pl, pr in zip(L["poses"], R["poses"]):
        if pl["validity"] == "VALID":
            assert pr["driver_twist_deg"] == pytest.approx(-pl["driver_twist_deg"], abs=1e-3)
    assert R["verdict"] == "PASS"


def test_half_strength_is_a_separate_declared_quantity():
    """Strength and gain are declared separately: a 0.5-strength constraint
    that honestly declares gain -0.5 passes; the same runtime declared as
    full strength is a GAIN error, not an offset."""
    names = ["rest.play", "forearm_twist_+30", "forearm_twist_+90", "forearm_twist_-60",
             "combined_bend90_twist60_dev20"]
    doc = F.build_dump([F.pose(n) for n in names], strength=0.5, helpers=("forearm",))
    half = {("Left", "forearm"): {"signed_gain": -0.5, "constraint_strength": 0.5},
            ("Right", "forearm"): {"signed_gain": -0.5, "constraint_strength": 0.5}}
    ok = O.evaluate(doc, F.declarations(overrides=half), F.SPEC)
    assert ok["verdict"] == "PASS"
    bad = O.evaluate(doc, F.declarations(), F.SPEC)
    h = _helper(bad, "ZLeftLowerArmTwist")
    assert h["verdict"] == "FAIL" and [d["code"] for d in h["diagnosis"]] == ["GAIN_ERROR"]
    assert h["fit"]["actual_slope"] == pytest.approx(-0.5, abs=1e-3)


def test_an_inconsistent_strength_and_gain_declaration_is_refused():
    o = {("Left", "forearm"): {"signed_gain": -1.0, "constraint_strength": 0.5}}
    r = O.evaluate(F.build_dump([F.pose("forearm_twist_+30")]), F.declarations(overrides=o), F.SPEC)
    assert [x["code"] for x in _helper(r, "ZLeftLowerArmTwist")["reasons"]] == ["DECLARATION_INCONSISTENT"]


# ------------------------------------------------------------ the fixture exposes the wrong oracle
def test_the_fixture_exposes_the_transverse_projection():
    """Substituting the named WRONG oracle for the decomposition: the pure
    diagonal wrist swing reads 18.4 deg of false wrist roll where the
    spec's analytic answer is 0, and the swing-only helper fails reach
    poses it passes under swing-twist."""
    rig = F.build_rig()
    hand_q = rig["bind"]["LeftHand"][1]
    hinge_local = O.qrot(O.qconj(hand_q), F.arm_axes_left()["h"])

    def wrong(q, a):
        t = hinge_local - a * float(hinge_local @ a)
        if np.linalg.norm(t) < 1e-6:
            t = np.cross(a, X)
        return {"valid": True, "twist_deg": O.WRONG_transverse_projection_twist_deg(q, a, t), "swing_deg": None,
                "twist_norm": None, "reason": None}

    names = ["rest.play", "wrist_diagonal_60", "reach_forward", "reach_overhead", "reach_crossbody",
             "upperarm_roll_30"]
    doc = F.build_dump([F.pose(n) for n in names])
    decl = F.declarations(("forearm", "upperarm"))
    right = O.evaluate(doc, decl, F.SPEC)
    wrong_r = O.evaluate(doc, decl, F.SPEC, _twist_impl=wrong)
    row = lambda r: next(j for j in r["joint_twists"] if j["sweep"] == "wrist_diagonal_60")   # noqa: E731
    assert row(right)["sides"]["Left"]["Hand|LowerArm"]["twist_deg"] == pytest.approx(0.0, abs=1e-3)
    assert row(wrong_r)["sides"]["Left"]["Hand|LowerArm"]["twist_deg"] == pytest.approx(18.4349, abs=1e-3)
    assert right["verdict"] == "PASS"
    up = _helper(wrong_r, "ZLeftUpperArmTwist")
    assert up["verdict"] == "FAIL" and any(x["code"] == "RESIDUAL" for x in up["reasons"])
