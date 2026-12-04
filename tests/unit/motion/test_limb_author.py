"""The Zyvrax limb field, tested where it is decided: off Blender.

Everything that chooses a SHAPE in this lane lives in
`blender_scripts/authoring/limb/limbfield.py` as pure functions over
plain floats, so the whole design is testable without opening a 27 MB
file. What Blender does with the field — write it onto the base mesh
and all 62 shape-key blocks, save, freeze-verify — is measured by
`limbjob` and recorded in `builds/_agents/z10-arm-author/probe/`; those
records are evidence, not tests, and they are quoted in the report by
number.

THE TEST THIS FILE EXISTS FOR is `test_the_field_is_additive_not_a_
radial_redistribution`. Two authoring methods are forbidden by name in
this lane's brief and one of them is committed in this repository as a
negative control. The difference between them and this field is one
line of arithmetic, and a paragraph in a docstring claiming the
difference is not the same thing as a test that fails if it stops being
true.
"""

from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.limb import limbfield as lf
from blender_scripts.authoring.limb import solve
from blender_scripts.authoring.motion import region_contract as rc

# The subject's own rig, as the survey measured it. Exact mirrors in x,
# which is what makes a field evaluated in two frames a true mirror.
LEFT = ((0.2054502, 0.052619, 1.1962385),
        (0.5131717, -0.0131098, 1.1962385),
        (0.7649438, -0.0668879, 1.1962385))
RIGHT = tuple((-p[0], p[1], p[2]) for p in LEFT)


@pytest.fixture()
def left():
    return lf.Chain(*LEFT, lateral=(1.0, 0.0, 0.0))


@pytest.fixture()
def right():
    return lf.Chain(*RIGHT, lateral=(-1.0, 0.0, 0.0))


@pytest.fixture()
def knots():
    return solve.knots(1.0)


# ---------------------------------------------------------------------
# the frame
# ---------------------------------------------------------------------


def test_the_chain_puts_zero_at_the_joint_one_at_the_elbow_two_at_the_wrist(
        left):
    for point, expected in ((left.shoulder, 0.0), (left.elbow, 1.0),
                            (left.wrist, 2.0)):
        # a point ON the axis has no radial direction, so nudge it off
        off = lf.add(point, (0.0, 0.0, 0.02))
        s, _r, _d = left.project(off)
        assert s == pytest.approx(expected, abs=0.02)


def test_a_point_on_the_axis_returns_none_rather_than_a_made_up_direction(
        left):
    assert left.project(left.elbow) is None


def test_the_station_runs_negative_proximal_of_the_joint(left):
    """The cap sits above the joint and must be describable.

    `region_contract.MUTABLE_GEOMETRY['s_lo_m']` is negative for the
    same reason.
    """
    above = lf.add(left.shoulder, lf.scale(left.u1, -0.05))
    s, _r, _d = left.project(lf.add(above, (0.0, 0.0, 0.03)))
    assert s < 0.0
    assert rc.MUTABLE_GEOMETRY["s_lo_m"] < 0.0


def test_lateral_is_perpendicular_to_the_arm_not_the_world_side_axis(left):
    """The defect this catches cost this lane a whole candidate.

    On a T-rest rig the humerus points along +X, so the WORLD side axis
    is nearly parallel to the arm and every radial direction has a
    near-zero component on it. Anisotropic knots were being modulated
    by noise until `Chain` stopped using the supplied vector directly.
    """
    assert abs(lf.dot(left.u1, left.side_axis)) > 0.9
    assert lf.dot(left.u1, left.lat1) == pytest.approx(0.0, abs=1e-12)
    assert lf.dot(left.u2, left.lat2) == pytest.approx(0.0, abs=1e-12)
    assert lf.dot(left.u1, left.ant1) == pytest.approx(0.0, abs=1e-12)


def test_lateral_resolves_the_same_way_on_both_sides(left, right):
    """+Z on both arms, so a reflection in x maps one onto the other.

    `limb_silhouette_probe.arm_frame` flips on `lat[0] * side_sign < 0`,
    and with the arm along x that component is exactly zero, so the two
    sides would end up pointing opposite ways and the mirror would not
    hold.
    """
    assert left.lat1[2] > 0.0 and right.lat1[2] > 0.0
    assert left.lat1 == pytest.approx(right.lat1, abs=1e-12)
    assert left.ant1[0] == pytest.approx(-right.ant1[0], abs=1e-12)


# ---------------------------------------------------------------------
# the forbidden method
# ---------------------------------------------------------------------


def _forbidden_radial_redistribution(r_old, r_target, r_ref):
    """`rescued/s3_armvolume.py:226-227`, the committed negative control."""
    return r_target * min(1.0, r_old / r_ref)


def test_the_field_is_additive_not_a_radial_redistribution(left, knots):
    """Two features at the same station keep their radial separation.

    THE WHOLE DESIGN. Uniform radial redistribution multiplies the
    radius, so a 5 mm surface feature is rescaled by the same factor as
    the gross girth and the shell comes back smooth. This field adds an
    offset that depends on the station and the direction but NOT on the
    radius, so the separation survives exactly.
    """
    base = lf.add(left.shoulder, lf.scale(left.u1, 0.5 * left.l1))
    direction = left.lat1
    inner = lf.add(base, lf.scale(direction, 0.060))
    outer = lf.add(base, lf.scale(direction, 0.065))

    d_in, rec_in = lf.displacement_mm(inner, left, knots,
                                      lf.REGION_MUTABLE, 1.0)
    d_out, rec_out = lf.displacement_mm(outer, left, knots,
                                        lf.REGION_MUTABLE, 1.0)
    assert rec_in["reason"] == rec_out["reason"] == "APPLIED"

    r_in = lf.length(lf.sub(lf.add(inner, lf.scale(d_in, 0.001)), base))
    r_out = lf.length(lf.sub(lf.add(outer, lf.scale(d_out, 0.001)), base))
    assert (r_out - r_in) == pytest.approx(0.005, abs=1e-9)

    # and the forbidden form does NOT preserve it, on the same numbers
    scaled_in = _forbidden_radial_redistribution(0.060, 0.088, 0.070)
    scaled_out = _forbidden_radial_redistribution(0.065, 0.088, 0.070)
    assert (scaled_out - scaled_in) != pytest.approx(0.005, abs=1e-6)


def test_the_offset_at_one_station_does_not_depend_on_the_radius(left, knots):
    base = lf.add(left.shoulder, lf.scale(left.u1, 0.62 * left.l1))
    magnitudes = []
    for radius in (0.030, 0.045, 0.060, 0.075):
        point = lf.add(base, lf.scale(left.ant1, radius))
        vector, record = lf.displacement_mm(point, left, knots,
                                            lf.REGION_MUTABLE, 1.0)
        assert record["reason"] == "APPLIED"
        magnitudes.append(lf.length(vector))
    assert max(magnitudes) - min(magnitudes) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------
# the mirror
# ---------------------------------------------------------------------


def test_the_right_side_is_the_exact_mirror_of_the_left(left, right, knots):
    """Proved as a FIELD, because a partner map does not exist here.

    This mesh is not vertex-symmetric — the survey's own crest rows put
    the left widest vertex at y 44.260 mm and the right at 63.357 mm —
    so `axilla_anatomy`'s partner-map mirror is unavailable. What IS
    exactly symmetric is the rig, so the two chains are reflections and
    one function evaluated in both frames is the mirror.
    """
    worst = 0.0
    for s in (0.2, 0.35, 0.5, 0.62, 0.75, 0.88, 1.04, 1.25, 1.45, 1.78):
        base = (lf.add(left.shoulder, lf.scale(left.u1, s * left.l1))
                if s <= 1.0 else
                lf.add(left.elbow, lf.scale(left.u2, (s - 1.0) * left.l2)))
        for direction in (left.ant1, lf.scale(left.ant1, -1.0), left.lat1,
                          lf.scale(left.lat1, -1.0)):
            point = lf.add(base, lf.scale(direction, 0.055))
            mirrored = (-point[0], point[1], point[2])
            a, _ra = lf.displacement_mm(point, left, knots,
                                        lf.REGION_MUTABLE, 1.0)
            b, _rb = lf.displacement_mm(mirrored, right, knots,
                                        lf.REGION_MUTABLE, 1.0)
            worst = max(worst, abs(a[0] + b[0]), abs(a[1] - b[1]),
                        abs(a[2] - b[2]))
    assert worst == 0.0


# ---------------------------------------------------------------------
# the guards
# ---------------------------------------------------------------------


def test_an_immutable_vertex_receives_exactly_zero(left, knots):
    point = lf.add(lf.add(left.shoulder, lf.scale(left.u1, 0.5 * left.l1)),
                   lf.scale(left.ant1, 0.05))
    vector, record = lf.displacement_mm(point, left, knots,
                                        lf.REGION_IMMUTABLE, 0.0)
    assert vector == (0.0, 0.0, 0.0)
    assert record["reason"] == "IMMUTABLE"


def test_zero_is_not_a_small_number_it_is_the_contracts_own_epsilon():
    """`region_freeze.MOVE_EPS_MM` is what "did not move" means."""
    assert lf.allowance_mm(lf.REGION_IMMUTABLE, 0.0) == (
        rc.IMMUTABLE_MAX_DISPLACEMENT_MM)
    assert lf.region_gate(lf.REGION_IMMUTABLE) == 0.0


def test_the_allowance_matches_the_region_contracts_own_grading():
    """The field's copy of the contract is asserted equal, not trusted."""
    for share in (0.0, 0.01, 0.02, 0.25, 0.5, 0.75, 0.97, 0.98, 1.0):
        for region, name in ((lf.REGION_MUTABLE, rc.MUTABLE),
                             (lf.REGION_BUFFER, rc.BUFFER),
                             (lf.REGION_IMMUTABLE, rc.IMMUTABLE)):
            mine = lf.allowance_mm(region, share)
            theirs = rc.allowed_displacement_mm(name, share)
            if theirs is None:
                assert mine is None
            else:
                # EXACT, not approximate. The contract rounds to six
                # decimals and the freeze compares against ITS number,
                # so a field that agreed only to a tolerance could
                # clamp fractionally above what the check allows.
                assert mine == theirs


def test_a_buffer_vertex_is_clamped_to_its_graded_allowance(left):
    """A deliberately huge profile must not out-run the contract."""
    big = ((0.40, 0.0, 1.0, 0.0, 0.0), (0.60, 400.0, 1.0, 0.0, 0.0),
           (0.80, 0.0, 1.0, 0.0, 0.0))
    point = lf.add(lf.add(left.shoulder, lf.scale(left.u1, 0.60 * left.l1)),
                   lf.scale(left.ant1, 0.05))
    share = 0.75
    vector, record = lf.displacement_mm(point, left, big,
                                        lf.REGION_BUFFER, share)
    assert record["clamped"] is True
    allowed = rc.allowed_displacement_mm(rc.BUFFER, share)
    assert lf.length(vector) <= allowed - lf.CONTRACT_MARGIN_MM + 1e-9


def test_the_share_gate_closes_the_seam_step(left, knots):
    """The fix for the freeze failure this lane caused itself.

    Without it a vertex at share 0.981 took the whole offset and its
    neighbour at 0.018 took none, and 69 frozen vertices at the axilla
    turned their shading normals. The gate must be continuous and it
    must reach zero at the buffer floor.
    """
    assert lf.share_gate(rc.BUFFER_LIMB_WEIGHT_FLOOR) == 0.0
    assert lf.share_gate(1.0) == 1.0
    previous = 0.0
    for step in range(0, 101):
        value = lf.share_gate(step / 100.0)
        assert value >= previous - 1e-12
        previous = value

    base = lf.add(left.shoulder, lf.scale(left.u1, 0.5 * left.l1))
    point = lf.add(base, lf.scale(left.ant1, 0.05))
    low, _r = lf.displacement_mm(point, left, knots, lf.REGION_BUFFER, 0.03)
    assert lf.length(low) < 0.1


def test_nothing_is_displaced_outside_the_roi(left, knots):
    base = lf.add(left.shoulder, lf.scale(left.u1, 0.5 * left.l1))
    point = lf.add(base, lf.scale(left.ant1, solve.ROI_RADIUS_M + 0.001))
    vector, record = lf.displacement_mm(
        point, left, knots, lf.REGION_MUTABLE, 1.0,
        roi_radius_m=solve.ROI_RADIUS_M, fade_m=solve.ROI_FADE_M)
    assert vector == (0.0, 0.0, 0.0)
    assert record["reason"] == "OUTSIDE_ROI"


def test_the_field_stops_at_the_wrist_because_the_hand_is_not_this_lanes(
        left, knots):
    """s = 2.0 is the wrist joint and the last knot. Beyond it, zero.

    The hand's shell cannot currently carry a measurement — every
    fingertip fails its own topology contract — so it is a separate
    authoring problem, and a profile that extrapolated would author it
    anyway.
    """
    assert max(k[0] for k in knots) == 2.0
    for s in (2.02, 2.2, 2.6, 3.0):
        offset, _iso, ant, post = lf.profile(knots, s)
        assert (offset, ant, post) == (0.0, 0.0, 0.0)


def test_the_profile_is_zero_before_its_first_knot(knots):
    for s in (-1.0, -0.4, 0.0, 0.05):
        offset, _iso, ant, post = lf.profile(knots, s)
        assert (offset, ant, post) == (0.0, 0.0, 0.0)


def test_the_cap_and_the_axilla_are_untouched_by_the_shipped_profile():
    """A decision, recorded as a test so it cannot drift silently.

    The deltoid's measured 117.6 mm over a 67.1 mm supracondylar is a
    ratio of 1.75, which is `docs/r10` 5.3's spec exactly. The cap is
    the one proportion this subject already satisfies, so the profile
    starts distal of it.
    """
    assert min(k[0] for k in solve.PROFILE) >= 0.12


# ---------------------------------------------------------------------
# the arithmetic contract
# ---------------------------------------------------------------------


def test_only_smoothstep_and_sqrt_are_used():
    """No libm transcendental, so two interpreters cannot disagree.

    Read off the module's own source rather than asserted in prose:
    `axilla_anatomy` makes the same promise and this is what checking
    it looks like.
    """
    import inspect

    source = inspect.getsource(lf)
    for banned in ("math.sin", "math.cos", "math.tan", "math.exp",
                   "math.log", "math.pow", "math.atan", "math.acos",
                   "math.asin", "math.hypot", "**0.5"):
        assert banned not in source, banned
    assert "math.sqrt" in source


def test_smoothstep_is_flat_at_both_ends_and_monotone():
    assert lf.smoothstep01(-1.0) == 0.0
    assert lf.smoothstep01(0.0) == 0.0
    assert lf.smoothstep01(1.0) == 1.0
    assert lf.smoothstep01(2.0) == 1.0
    previous = -1.0
    for step in range(0, 201):
        value = lf.smoothstep01(step / 200.0)
        assert value >= previous
        previous = value


def test_the_profile_is_continuous_across_every_knot():
    """No step anywhere. A step in the profile is a crease in the arm."""
    worst, where = 0.0, None
    step = 0.001
    s = 0.0
    previous = None
    while s <= 2.10:
        offset, _iso, ant, post = lf.profile(solve.PROFILE, s)
        value = offset + ant + post
        if previous is not None and abs(value - previous) > worst:
            worst, where = abs(value - previous), s
        previous = value
        s += step
    assert worst < 0.25, (worst, where)


def test_the_lobes_do_not_add_up_into_a_ring(left):
    """Anterior and posterior are complementary halves of one ramp.

    A direction on the lateral or the medial line must get NOTHING from
    either lobe; if both leaked there the two heads would sum back into
    the girth channel this design took them out of.
    """
    a, p = lf.lobe_gains(left.lat1, left.ant1)
    assert a == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(0.0, abs=1e-12)
    a, p = lf.lobe_gains(left.ant1, left.ant1)
    assert (a, p) == (1.0, 0.0)
    a, p = lf.lobe_gains(lf.scale(left.ant1, -1.0), left.ant1)
    assert (a, p) == (0.0, 1.0)


def test_the_upper_arm_ends_up_deeper_than_it_is_wide(left, knots):
    """The anatomy the lobes exist to produce, asserted as a shape.

    A humerus is deeper front-to-back at the biceps than it is wide
    side-to-side. The first pass of this lane put the whole offset in
    the girth channel and produced a ring, which measured well and
    rendered as a sausage.
    """
    base = lf.add(left.shoulder, lf.scale(left.u1, 0.55 * left.l1))
    got = {}
    for name, direction in (("anterior", left.ant1),
                            ("posterior", lf.scale(left.ant1, -1.0)),
                            ("lateral", left.lat1),
                            ("medial", lf.scale(left.lat1, -1.0))):
        point = lf.add(base, lf.scale(direction, 0.055))
        vector, _record = lf.displacement_mm(point, left, knots,
                                             lf.REGION_MUTABLE, 1.0)
        got[name] = lf.length(vector)
    assert got["anterior"] > got["lateral"]
    assert got["posterior"] > got["lateral"]
    assert got["lateral"] == pytest.approx(got["medial"], abs=1e-9)


def test_the_amplitudes_are_one_shape_at_three_intensities():
    """A lineup of three different ideas cannot be compared."""
    shapes = {}
    for name, amplitude in solve.CANDIDATES.items():
        rows = solve.knots(amplitude)
        shapes[name] = [(round(k[0], 6), round(k[2], 6)) for k in rows]
        assert all(k[1] == pytest.approx(base[1] * amplitude, abs=1e-9)
                   for k, base in zip(rows, solve.knots(1.0)))
    assert len(set(map(tuple, shapes.values()))) == 1


def test_the_field_is_deterministic(left, knots):
    point = lf.add(lf.add(left.shoulder, lf.scale(left.u1, 0.5 * left.l1)),
                   lf.scale(left.ant1, 0.052))
    first, _a = lf.displacement_mm(point, left, knots, lf.REGION_MUTABLE, 1.0)
    for _ in range(5):
        again, _b = lf.displacement_mm(point, left, knots,
                                       lf.REGION_MUTABLE, 1.0)
        assert again == first


# ---------------------------------------------------------------------
# linear blend skinning, the thing every offline number rests on
# ---------------------------------------------------------------------


def test_skinning_by_the_identity_returns_the_rest_shape():
    numpy = pytest.importorskip("numpy")
    rest = numpy.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    weights = numpy.array([[1.0], [1.0]])
    got = lf.skin(rest, weights, ["Bone"], {"Bone": numpy.eye(4)})
    assert got == pytest.approx(rest, abs=1e-12)


def test_skinning_normalises_by_the_deforming_groups_only():
    """A mesh with a non-bone vertex group must not shrink.

    Blender normalises by the total over DEFORMING groups. Dividing by
    the total over ALL groups would drag every vertex toward the origin
    in proportion to weight this rig does not deform by.
    """
    numpy = pytest.importorskip("numpy")
    rest = numpy.array([[1.0, 0.0, 0.0]])
    translate = numpy.eye(4)
    translate[0, 3] = 2.0
    weights = numpy.array([[0.5, 0.5]])
    got = lf.skin(rest, weights, ["Bone", "NotABone"], {"Bone": translate})
    assert got[0] == pytest.approx([3.0, 0.0, 0.0], abs=1e-12)


def test_an_undriven_vertex_is_carried_not_collapsed():
    numpy = pytest.importorskip("numpy")
    rest = numpy.array([[1.0, 2.0, 3.0]])
    weights = numpy.zeros((1, 1))
    got = lf.skin(rest, weights, ["Bone"], {"Bone": numpy.eye(4) * 5.0})
    assert got[0] == pytest.approx([1.0, 2.0, 3.0], abs=1e-12)


# ---------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------


def test_a_plan_digest_ignores_the_digest_and_the_subject_hash():
    plan = {"candidate_id": "c2-balanced", "amplitude": 1.0,
            "knots": [[0.5, 12.0, 1.0, 8.0, 6.0]]}
    first = lf.plan_digest(dict(plan))
    plan["plan_digest"] = first
    plan["subject_sha256"] = "0" * 64
    assert lf.plan_digest(plan) == first
    plan["amplitude"] = 1.4
    assert lf.plan_digest(plan) != first


def test_the_chain_refuses_a_degenerate_limb():
    with pytest.raises(lf.LimbFieldError):
        lf.Chain((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                 (1.0, 0.0, 0.0))


def test_normalise_refuses_a_zero_vector():
    with pytest.raises(lf.LimbFieldError):
        lf.normalise((0.0, 0.0, 0.0))


def test_the_bideltoid_band_is_quoted_without_a_midpoint():
    """534.2 and 523.5 are a target and a boundary, never two authorities.

    Delegated to `shoulder_candidates.bideltoid_verdict` rather than
    restated, so this lane cannot hold a second opinion about the one
    number Gary ruled on.
    """
    verdict = solve.bideltoid_verdict(579.154)
    assert verdict["primary_mm"] == 534.2
    assert verdict["lower_boundary_mm"] == 523.5
    assert "no_midpoint" in verdict
    assert (534.2 + 523.5) / 2 not in verdict.values()


def test_the_isotropy_channel_is_not_scaled_by_amplitude():
    strong = solve.knots(1.4)
    plain = solve.knots(1.0)
    assert [k[2] for k in strong] == [k[2] for k in plain]


def test_the_chain_lengths_are_this_rigs_own(left):
    """314.663 mm of humerus and 257.452 mm of forearm, from the survey.

    The station parameter means nothing without them, and a candidate
    cut against a different chain would land its biceps somewhere else.
    """
    assert left.l1 * 1000.0 == pytest.approx(314.663, abs=0.001)
    assert left.l2 * 1000.0 == pytest.approx(257.452, abs=0.001)
    assert math.isfinite(left.l1) and math.isfinite(left.l2)


def test_the_profile_continuity_number_is_measured_not_asserted():
    """`solve.smoothness` reports the step it actually found."""
    got = solve.smoothness()
    assert got["max_step_mm_per_0_002_s"] < 0.30
    assert 0.0 <= got["at_s"] <= 2.0
