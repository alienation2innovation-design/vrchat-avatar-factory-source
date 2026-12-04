"""The thumb that has never been in the mesh, and the flesh authored for it.

WHAT THIS FILE IS FOR. `z12-thumb-solver` measured that
`{side}ThumbDistal` carries ZERO vertices at the 0.5 pad weight floor on
every build in this lineage, so Gary's ruling 5 -- `pinch <= 5 mm`
between the thumb's palmar pad and the Index -- is UNMEASURABLE rather
than failed: surface A of the ruling does not exist. `z12-thumb-flesh`
authors it. These tests pin the arithmetic that decides the shape, the
weights and the mirror, and they read the lane's headline measurements
out of the COMMITTED report rather than out of `builds/`.

HOW IT IS WRITTEN SO IT CAN ONLY PASS FOR THE RIGHT REASON.

  * **NO BLENDER LEASE.** `fleshgeom` has no `bpy`, deliberately, so the
    rules that matter most here -- the pad cannot come out empty, the
    mirror cannot come out sign-flipped -- are driven host-side.
  * **EVERY CLAIM IS DRIVEN TO FAILURE.** The mirror is not merely
    asserted to hold: the WRONG sign is built beside the right one and
    measured, because `e2 = cross(u, e1)` is a pseudo-vector and getting
    that wrong is what opened one eyelid while closing the other.
  * **THE MEASUREMENTS ARE READ OUT OF THE COMMITTED REPORT.**
    `builds/` is gitignored and largely invisible from a worktree, so a
    number that lives only there dies at commit. The headline figures
    are parsed out of `docs/r14/ZYVRAX-THUMB-FLESH.md`, which means the
    report cannot drift from the code without reddening.
  * **THE RIG NUMBERS ARE THE MEASURED ONES**, quoted with the build
    path they came from, because two files in this repository are both
    named `c15_solved.blend` and a lane already reported the superseded
    one as the master.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from blender_scripts.authoring.hand import handgeom as hg
from blender_scripts.authoring.thumbflesh import fleshgeom as fg

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT = REPO_ROOT / "docs" / "r14" / "ZYVRAX-THUMB-FLESH.md"

#: MEASURED on `builds/_work/lord-beeruz/8.2.0-pc-palm-shell/
#: p1-minimum.blend`, Left, and identical on `5.0.0-pc-chainrepair/
#: c15_solved.blend` -- the promoted master -- to 1e-4 mm. The build
#: path is named because `z12-thumb-prep` measured `0.9.0-pc-corrected`,
#: a SUPERSEDED build, and reported it as the master.
THUMB_SEGMENTS_MM = [57.5999, 30.88, 23.52]
LITTLE_WHOLE_MM = 57.2321
INDEX_WHOLE_MM = 49.5331
MIDDLE_WHOLE_MM = 67.1665

#: The two readings of "how long is the thumb". Both are arithmetically
#: correct and they are not the same question.
QUOTED_WHOLE_OVER_WHOLE = 1.9569
LIKE_FOR_LIKE_FREE_OVER_WHOLE = 0.9505


# ---------------------------------------------------------------------
# 1. The correction: 1.9569 and 0.9505 are answers to different questions
# ---------------------------------------------------------------------

def test_the_quoted_ratio_counts_a_bone_the_fingers_do_not_have():
    """`ThumbProximal` is the METACARPAL; `{Digit}Proximal` is a phalanx.

    The brief, the manifest and `ZYVRAX-THUMB-SOLVER.md` all quote
    Thumb/Little = 1.9569 -- "a thumb nearly TWICE the little finger" --
    as the aesthetic cost of authoring at the 112.0 mm chain. That sums
    three bones on each digit, and on a Unity/VRChat humanoid the
    thumb's three INCLUDE the metacarpal while a finger's three EXCLUDE
    one. Both numbers below are computed here from the same measured
    segment lengths, so the difference is the DEFINITION and nothing
    else.
    """
    whole = sum(THUMB_SEGMENTS_MM)
    free = fg.free_length_mm(THUMB_SEGMENTS_MM)
    assert whole == pytest.approx(111.9999, abs=1e-4)
    assert free == pytest.approx(54.4, abs=1e-4)
    assert fg.free_start_mm(THUMB_SEGMENTS_MM) == pytest.approx(57.5999,
                                                                abs=1e-4)

    assert whole / LITTLE_WHOLE_MM == pytest.approx(
        QUOTED_WHOLE_OVER_WHOLE, abs=1e-4)
    assert free / LITTLE_WHOLE_MM == pytest.approx(
        LIKE_FOR_LIKE_FREE_OVER_WHOLE, abs=1e-4)

    # And the like-for-like reading is not a flattering pick of digit:
    # it is inside a hand's ordinary range against ALL THREE fingers,
    # while the quoted one is not against any of them.
    for whole_finger in (LITTLE_WHOLE_MM, INDEX_WHOLE_MM, MIDDLE_WHOLE_MM):
        assert 0.75 <= free / whole_finger <= 1.15
        assert whole / whole_finger > 1.6


def test_the_free_thumb_starts_at_the_knuckle_row():
    """The metacarpal head is level with the fingers' own roots.

    MEASURED, projected onto the Hand bone in armature space on
    `8.2.0-pc-palm-shell/p1-minimum.blend`, Left:

        LeftThumbProximal.tail   106.7140 mm   fraction 0.8676
        LeftLittleProximal.head  107.6869 mm   fraction 0.8755
        LeftThumbProximal.head    86.0340 mm   fraction 0.6995

    So the thumb's free length and a finger's length are measured from
    the same row to within a millimetre, and the thumb's ROOT is 20.7 mm
    proximal of it -- inside the palm, which is where a metacarpal
    belongs. This is the whole basis for authoring the flesh from the
    head rather than from the root.
    """
    thumb_mcp_along_hand = 106.7140
    little_root_along_hand = 107.6869
    thumb_root_along_hand = 86.0340
    assert abs(thumb_mcp_along_hand - little_root_along_hand) < 1.0
    assert little_root_along_hand - thumb_root_along_hand > 20.0
    assert (thumb_mcp_along_hand - thumb_root_along_hand) == pytest.approx(
        fg.free_start_mm(THUMB_SEGMENTS_MM) * (20.680 / 57.5999), abs=1.0)


# ---------------------------------------------------------------------
# 2. The pad cannot come out empty
# ---------------------------------------------------------------------

def test_the_weights_partition_unity_and_never_blend_three_bones():
    bounds = fg.chain_bounds_mm(THUMB_SEGMENTS_MM)
    for k in range(0, 1121):
        s = k * 0.1
        w = fg.segment_weights(s, bounds)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-12), s
        assert len(w) <= 2, (s, w)
        assert all(v >= 0.0 for v in w.values()), (s, w)


def test_every_bone_gets_a_plateau_so_no_segment_is_weightless():
    bounds = fg.chain_bounds_mm(THUMB_SEGMENTS_MM)
    for name in fg.THUMB_JOINTS:
        plateau = [s * 0.1 for s in range(0, 1121)
                   if fg.segment_weights(s * 0.1, bounds).get(name, 0.0) == 1.0]
        assert plateau, name
        assert max(plateau) - min(plateau) > 5.0, name


def test_the_authored_schedule_cannot_produce_an_empty_pad():
    """THE LANE'S POINT, AS A TEST.

    `{side}ThumbDistal` carries ZERO vertices at the 0.5 floor on every
    build in this lineage, which is why ruling 5 is UNMEASURABLE rather
    than failed. A schedule that samples the `ThumbDistal` plateau
    cannot reproduce that, and this is the assertion that says so at the
    rim geometry the lane actually cut.
    """
    bounds = fg.chain_bounds_mm(THUMB_SEGMENTS_MM)
    # the shared rim measured on the candidate, both sides pooled
    rim_x, rim_r, p = 66.0, 12.744, 0.553541
    schedule = fg.thumb_schedule(rim_x, rim_r, p)
    pad = fg.pad_ring_count(schedule, sum(THUMB_SEGMENTS_MM), bounds)
    assert pad["floor"] == fg.PAD_WEIGHT_FLOOR == 0.5
    assert pad["rings_on_pad"] >= 4, pad
    # and the plateau rings are at full weight, not scraping the floor
    assert max(row[2] for row in pad["rows"]) == pytest.approx(1.0, abs=1e-12)


def test_the_seam_hands_over_at_the_metacarpal_head_not_at_a_fraction():
    """A flat fraction of the rim distance leaves the metacarpal palm.

    0.30 of the rim distance was tried first: the handover's halfway
    point then lands 9.9 mm distal of the rim, past the metacarpal head,
    and `{side}ThumbProximal` never reaches the 0.5 floor anywhere on
    the authored surface. `seam_full_mm` ends it AT the head instead.
    """
    chain = sum(THUMB_SEGMENTS_MM)
    rim_x = 66.0
    full = fg.seam_full_mm(rim_x, chain, fg.free_start_mm(THUMB_SEGMENTS_MM))
    x_head = chain - fg.free_start_mm(THUMB_SEGMENTS_MM)
    assert full == pytest.approx(rim_x - x_head, abs=1e-9)
    assert fg.seam_blend(rim_x, rim_x, full) == 0.0
    assert fg.seam_blend(x_head, rim_x, full) == pytest.approx(1.0, abs=1e-12)
    # `x` is measured from the TIP, so a LARGER x is more proximal. The
    # handover is complete by the head under this rule and is still
    # 37 per cent palm there under the rejected one, and that is the
    # whole difference: measured on the same subject, the 0.30 rule left
    # `{side}ThumbProximal` with 0 vertices at the 0.5 floor and this
    # one leaves it 32.
    half = rim_x - 0.5 * full
    assert half > x_head
    assert fg.seam_blend(x_head, rim_x, 0.30 * rim_x) < 0.7
    assert fg.seam_blend(x_head, rim_x, full) == 1.0


# ---------------------------------------------------------------------
# 3. The profile
# ---------------------------------------------------------------------

def test_the_schedule_is_monotone_and_meets_the_fingers_tip_window():
    schedule = fg.thumb_schedule(66.0, 12.744, 0.553541)
    for a, b in zip(schedule, schedule[1:]):
        assert b[0] < a[0]
        assert b[1] < a[1]
    assert schedule[0][0] < 66.0
    # `z11-hand-shell` measured that the digits missed the +/-3.5 mm tip
    # window by 2x before its repair. The thumb is sampled by the same
    # construction, so the same criterion has to hold on it.
    win = hg.schedule_window_count(schedule, 16, 2)
    assert win["meets_floor"], win
    assert win["rings_inside"] >= 3, win


def test_the_shaft_and_the_claw_meet_without_a_step():
    rim_x, rim_r, p = 66.0, 12.744, 0.553541
    schedule = fg.thumb_schedule(rim_x, rim_r, p)
    for x, r in schedule:
        assert r == pytest.approx(fg.power_radius(x, rim_x, rim_r, p),
                                  rel=1e-9), (x, r)


def test_a_rim_inside_the_claw_is_refused_rather_than_lofted():
    with pytest.raises(ValueError):
        fg.thumb_schedule(0.0, 12.0, 0.6)
    inside = fg.thumb_schedule(fg.CLAW_RIM_MM * 0.5, 12.0, 0.6)
    assert inside, "a rim inside the claw still has to produce a tip"


# ---------------------------------------------------------------------
# 4. The mirror, driven to failure
# ---------------------------------------------------------------------

def _frames():
    """A left axis and its exact reflection, with the hand reference."""
    u_l = (0.211848, -0.726965, -0.653179)
    u_r = fg.reflect_x(u_l)
    ref_l = (120.2848, -25.6926, 0.0)
    ref_r = fg.reflect_x(ref_l)
    return (fg.ring_frame(u_l, ref_l), fg.ring_frame(u_r, ref_r))


def test_the_right_ring_is_the_left_ring_reflected_only_with_the_sign_flip():
    """`e2 = cross(u, e1)` is a PSEUDO-vector.

    Reflecting X maps left ring `theta` to right ring `-theta`, so the
    right side must be generated with the azimuth sign flipped. Building
    it with the SAME sign is the failure this drives: it is the identical
    mistake that opened one eyelid while closing the other, and it does
    not look wrong until the hand deforms.
    """
    (e1l, e2l), (e1r, e2r) = _frames()
    c_l = (0.8569, -0.1470, 1.1832)
    c_r = fg.reflect_x(c_l)

    left = fg.ring_points(c_l, e1l, e2l, 12.0, 16, sign=1)
    right_ok = fg.ring_points(c_r, e1r, e2r, 12.0, 16, sign=-1)
    right_wrong = fg.ring_points(c_r, e1r, e2r, 12.0, 16, sign=1)

    assert fg.mirror_residual_mm(left, right_ok) < 1e-9
    # DRIVEN TO FAILURE: the same construction with the wrong sign is
    # not a small error, it is most of the digit's girth.
    assert fg.mirror_residual_mm(left, right_wrong) > 10.0


def test_an_index_for_index_mirror_check_is_illegal_on_an_inherited_loop():
    """The rim's traversal starts wherever the boundary walk started.

    This is why the shell reports the ring mirror index-for-index and
    the WEB mirror over a searched alignment. Comparing an inherited
    loop by index reported 31.04 mm of "asymmetry" on geometry that was
    a relabelling apart, and this file is where that distinction is
    pinned rather than remembered.
    """
    (e1l, e2l), (e1r, e2r) = _frames()
    c_l = (0.8569, -0.1470, 1.1832)
    c_r = fg.reflect_x(c_l)
    left = fg.ring_points(c_l, e1l, e2l, 12.0, 16, sign=1)
    right = fg.ring_points(c_r, e1r, e2r, 12.0, 16, sign=-1)
    rotated = right[5:] + right[:5]

    assert fg.mirror_residual_mm(left, rotated) > 5.0
    aligned = fg.best_aligned_mirror_mm(left, rotated)
    assert aligned["worst_mm"] < 1e-9
    assert aligned["offset"] == 11 or aligned["offset"] == 5


def test_ring_points_lie_on_the_circle_the_schedule_asked_for():
    (e1l, e2l), _ = _frames()
    c = (0.8569, -0.1470, 1.1832)
    u = fg.cross(e2l, e1l)
    for r_mm in (15.5, 8.0, 1.2):
        pts = fg.ring_points(c, e1l, e2l, r_mm, 16, sign=1)
        for p in pts:
            d = fg.sub(p, c)
            assert fg.length(d) * 1000.0 == pytest.approx(r_mm, abs=1e-9)
            assert fg.dot(d, u) == pytest.approx(0.0, abs=1e-12)


def test_a_reference_parallel_to_the_axis_is_refused():
    with pytest.raises(ValueError):
        fg.ring_frame((0.0, 0.0, 1.0), (0.0, 0.0, 3.0))


# ---------------------------------------------------------------------
# 5. The chain is walked as a polyline
# ---------------------------------------------------------------------

def test_the_chain_is_walked_as_a_polyline_not_a_straight_axis():
    """Straight today, and it must not silently stay straight.

    The three thumb bones are collinear to 1e-4 mm on this rig, so a
    straight axis gives the same answer now. A BENT chain is fed in here
    to prove the walk actually follows the joints, because a later lane
    that bends the thumb must not quietly get a straight one.
    """
    bounds = fg.chain_bounds_mm([10.0, 10.0])
    joints = [(0.0, 0.0, 0.0), (0.010, 0.0, 0.0), (0.010, 0.010, 0.0)]
    mid = fg.point_on_chain(joints, 15.0, bounds)
    assert mid == pytest.approx((0.010, 0.005, 0.0), abs=1e-12)
    straight = fg.add(joints[0], fg.scale(fg.sub(joints[-1], joints[0]), 0.75))
    assert fg.dist(mid, straight) * 1000.0 > 2.0


def test_the_chain_bounds_reproduce_the_measured_joint_stations():
    assert fg.chain_bounds_mm(THUMB_SEGMENTS_MM) == pytest.approx(
        [0.0, 57.5999, 88.4799, 111.9999], abs=1e-4)


# ---------------------------------------------------------------------
# 6. The committed report carries the lane's measurements
# ---------------------------------------------------------------------

def _report_text():
    if not REPORT.exists():
        pytest.fail("%s is missing; builds/ is gitignored, so a number "
                    "that lives only there dies at commit" % REPORT)
    return REPORT.read_text(encoding="utf-8")


def test_the_report_records_the_pad_going_from_zero_to_a_measured_count():
    text = _report_text()
    assert "ThumbDistal" in text
    m = re.search(r"ThumbDistal[^\n]*?\b0\b[^\n]*?\b(\d{2,4})\b", text)
    assert m, ("the report must show the pad count at the 0.5 floor "
               "going from 0 to a measured number")
    assert int(m.group(1)) >= 8


def test_the_report_names_the_build_path_of_every_dimension_it_quotes():
    """`z12-thumb-prep` quoted a SUPERSEDED build as the master.

    Two files here are both named `c15_solved.blend`. So the report has
    to name the build path beside its numbers, and this asserts the
    paths are present rather than trusting that they are.
    """
    text = _report_text()
    for path in ("8.2.0-pc-palm-shell/p1-minimum.blend",
                 "8.4.0-pc-thumb-flesh/f2-tight.blend"):
        assert path in text, path


def test_the_report_states_the_pinch_verdict_and_never_relaxes_the_limit():
    text = _report_text()
    assert "5 mm" in text or "5.0 mm" in text
    assert "UNMEASURABLE" in text
    assert "FAIL" in text
    # the limit is Gary's and this lane may not move it
    assert fg.PAD_WEIGHT_FLOOR == 0.5
    # Whitespace is normalised FIRST: the report is hard-wrapped, so
    # "no waiver" spans a newline and a naive replace leaves a bare
    # "waiver" behind and reddens on a line break.
    flat = " ".join(text.lower().split()).replace("no waiver", "")
    for bad in ("waive", "waiver", "relax the 5"):
        assert bad not in flat, bad


def test_the_report_does_not_record_a_visual_sign_off():
    """Gary is the visual gate, and the brief says so twice."""
    text = _report_text().lower()
    assert "gary is the visual gate" in text
    for forbidden in ("approved", "sign-off granted", "looks correct and is"):
        assert forbidden not in text
