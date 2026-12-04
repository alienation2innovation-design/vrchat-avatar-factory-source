"""The committed cameras — and the measured reason they cannot be reused.

The load-bearing test in this file is
`test_a_ruling_pose_camera_transfer_is_refused`. Everything this package
does about pose follows from one number, and that number is measured
from committed data rather than assumed.
"""

from __future__ import annotations

import json

import pytest

from factory.visualqa import cameraplan as CP
from factory.visualqa.contracts import CameraTransferError, VisualQAError


def test_the_committed_plan_exists_and_carries_thirteen_views():
    """Z2-R produced 13 matched views; builds/ is gitignored, so the
    plan being committed is the only reason any of them survive into a
    worktree."""
    assert CP.PLAN_PATH.exists()
    assert len(CP.view_ids()) == 13
    assert len(set(CP.view_ids())) == 13


def test_every_frame_carries_a_full_camera_and_both_hashes():
    for view in CP.view_ids():
        frame = CP.frame(view)
        for field in CP.CAMERA_FIELDS:
            assert field in frame, (view, field)
        assert len(frame["frame_sha256"]) == 64
        assert len(frame["alpha_sha256"]) == 64, view


def test_the_subject_is_unrigged_and_may_not_be_posed():
    subject = CP.plan()["subject"]
    assert subject["armatures"] == 0
    assert subject["may_be_posed"] is False
    assert subject["blend_bytes_match"] is True


def test_cameras_are_subject_attached_by_byte_equality():
    """Not an interpretation. The camera's `up` IS the fitted arm axis."""
    report = CP.assert_subject_attached()
    assert report["verdict"] == "SUBJECT_ATTACHED"
    assert report["equalities_checked"] == 12
    assert CP.frame("arm_anterior_l")["up"] == \
        CP.plan()["recon"]["arms"]["L"]["axis_direction"]


def test_the_masters_arm_sits_at_forty_four_degrees_of_abduction():
    arms = CP.plan()["recon"]["arms"]
    assert arms["L"]["abduction_from_vertical_deg"] == pytest.approx(44.433)
    assert arms["R"]["abduction_from_vertical_deg"] == pytest.approx(44.1915)
    # Bilaterally symmetric: the recipe refuses above 3 deg and this is
    # 0.242, so the pose is not the confound — the ABDUCTION is.
    assert abs(arms["L"]["abduction_from_vertical_deg"]
               - arms["R"]["abduction_from_vertical_deg"]) < 3.0


@pytest.mark.parametrize("axis,label", [
    ((1.0, 0.0, 0.0), "T-pose / 90 deg abduction, arm along world X"),
    ((0.0, 0.0, 1.0), "arms down, arm along world Z"),
])
def test_a_ruling_pose_camera_transfer_is_refused(axis, label):
    """THE measurement this package is built on.

    Both plausible readings of where a candidate's arm points in a
    ruling pose are tens of degrees from the original's own axis, so the
    conclusion does not depend on picking one. A WORLD_LOCKED reuse of a
    Z2-R camera on any ruling pose is refused either way.
    """
    for side in ("L", "R"):
        verdict = CP.transfer_verdict(axis, side=side)
        assert verdict["world_locked_transfer_valid"] is False, label
        assert verdict["verdict"] == "FRAMING_INVALID"
        assert verdict["off_axis_deg"] > 40.0, (side, label)
        with pytest.raises(CameraTransferError):
            CP.assert_transferable(axis, side=side)


def test_the_original_transfers_onto_itself():
    """The tolerance is a real check, not a rejection of everything."""
    for side in ("L", "R"):
        verdict = CP.transfer_verdict(CP.arm_axis(side), side=side)
        assert verdict["world_locked_transfer_valid"] is True
        assert verdict["off_axis_deg"] == pytest.approx(0.0, abs=1e-9)


def test_an_axis_and_its_negation_are_the_same_line():
    """A fitted axis has no sign; a signed angle would report ~180 deg
    for two arms that are identical."""
    axis = CP.arm_axis("L")
    flipped = tuple(-c for c in axis)
    assert CP.angle_between_deg(axis, flipped) == pytest.approx(0.0, abs=1e-9)


def test_a_zero_length_direction_is_refused():
    with pytest.raises(VisualQAError):
        CP.angle_between_deg(CP.arm_axis("L"), (0.0, 0.0, 0.0))


def test_camera_identity_covers_placement_not_only_recipe():
    """Two frames with the same scale and different aim must not read as
    the same camera."""
    a = CP.frame("arm_anterior_l")
    b = CP.frame("arm_posterior_l")
    assert a["ortho_scale_m"] == b["ortho_scale_m"]
    assert a["resolution"] == b["resolution"]
    assert not CP.cameras_identical(a, b)
    assert CP.cameras_identical(a, dict(a))


def test_a_frame_missing_a_camera_field_is_not_a_camera():
    broken = {k: v for k, v in CP.frame("arm_anterior_l").items()
              if k != "camera_matrix"}
    with pytest.raises(VisualQAError):
        CP.camera_identity_digest(broken)


def test_body_contaminated_alphas_are_marked():
    """Z2-R measured that three views' alpha is the limb unioned with the
    body. They stay usable as pictures and unusable as silhouettes."""
    for view in ("arm_lateral_l", "arm_lateral_r", "forearm_lateral_l"):
        assert CP.frame(view)["alpha_is_body_contaminated"] is True
    assert CP.frame("arm_anterior_l")["alpha_is_body_contaminated"] is False


def test_the_axilla_view_is_diagnostic_only():
    assert CP.frame("axilla_apose_l")["diagnostic_only"] is True
    assert CP.DIAGNOSTIC_ONLY_VIEWS == {"axilla_apose_l"}


def test_hand_views_carry_a_depth_slab():
    """Without it, hand_palmar_l is a picture of the robe: the palmar
    face points medially, so the torso sits between camera and hand."""
    for view in ("hand_palmar_l", "hand_dorsal_l", "hand_lateral_l"):
        assert CP.frame(view)["clip_slab_m"] == pytest.approx(0.30)
    assert CP.frame("arm_anterior_l")["clip_slab_m"] is None


def test_opposite_orthographic_views_of_one_solid_share_a_scale():
    anterior, posterior = CP.frame("arm_anterior_l"), CP.frame("arm_posterior_l")
    assert anterior["ortho_scale_m"] == posterior["ortho_scale_m"]
    assert anterior["mm_per_px"] == posterior["mm_per_px"]
    assert anterior["target_m"] == posterior["target_m"]


def test_extract_refuses_a_relative_manifest_path():
    with pytest.raises(VisualQAError, match="ABSOLUTE"):
        CP.extract("builds/_review/z2r-reference/limbref_render_manifest.json",
                   write=False)


def test_verify_reports_an_absent_manifest_instead_of_failing():
    """builds/ is gitignored, so a worktree legitimately has no live
    manifest. That is a state, not an error."""
    report = CP.verify_against_live(
        CP.live_manifest_path("C:/nonexistent-checkout-for-this-test"))
    assert report["state"] == "LIVE_MANIFEST_ABSENT"
    assert report["committed_plan_digest"] == CP.plan()["plan_digest"]


def test_the_plan_digest_covers_the_plan(tmp_path):
    body = json.loads(CP.PLAN_PATH.read_text(encoding="utf-8"))
    recorded = body.pop("plan_digest")
    from factory.visualqa.contracts import digest
    assert digest(body) == recorded


def test_drift_is_compared_canonically_not_by_raw_float(monkeypatch):
    """`ortho_scale_m` is 0.24700000000000003 in the manifest and 0.247
    in the committed plan, because canonical_json rounds to 9 decimals.
    A raw `!=` reported five drifted fields that are the same number —
    the false-red twin of a false green."""
    from factory.visualqa.contracts import canonical_json
    assert canonical_json(0.24700000000000003) == canonical_json(0.247)
    assert 0.24700000000000003 != 0.247


# ---------------------------------------------------------------------
# THE SIGN TRAP — z14-packet-hygiene
#
# `angle_between_deg` took `abs(dot)` and was documented as the angle
# "between two directions". That is correct for a fitted AXIS, which is
# a line with no sign, and wrong for a camera FORWARD, which is an
# arrow. The two are now different functions.
# ---------------------------------------------------------------------

def test_a_back_camera_pointed_at_the_front_is_caught():
    """DRIVEN TO FAILURE, on the committed body forward set.

    A `back` camera whose forward is the FRONT forward photographs the
    front and captions itself `back`. Every panel still renders, so
    nothing downstream notices. The axis comparator reports the two
    cameras as the SAME camera; the direction comparator reports 180.
    """
    from factory.bodycam import recipe

    forwards = recipe.body_forwards()
    front, back = forwards["front"], forwards["back"]

    # the defect, still reproducible, kept as the negative control
    assert CP.axis_angle_deg(front, back) == pytest.approx(0.0, abs=1e-9)
    assert CP.angle_between_deg(front, back) == pytest.approx(0.0, abs=1e-9)

    # the fix: a direction is an arrow, and these two are opposed
    assert CP.direction_angle_deg(front, back) == pytest.approx(180.0,
                                                                abs=1e-9)

    # and the substitution itself is what gets caught: a `back` camera
    # built with the front's forward is 180 deg from the real `back`.
    impostor_back = front
    assert CP.direction_angle_deg(impostor_back, back) == pytest.approx(
        180.0, abs=1e-9)
    assert CP.axis_angle_deg(impostor_back, back) == pytest.approx(
        0.0, abs=1e-9)


def test_the_axis_comparator_still_treats_a_negation_as_the_same_line():
    """The behaviour that must NOT regress. A fitted axis has no sign."""
    for side in ("L", "R"):
        axis = CP.arm_axis(side)
        flipped = tuple(-c for c in axis)
        assert CP.axis_angle_deg(axis, flipped) == pytest.approx(0.0,
                                                                 abs=1e-9)
        # the signed one deliberately disagrees, which is the point
        assert CP.direction_angle_deg(axis, flipped) == pytest.approx(
            180.0, abs=1e-9)


def test_the_retained_name_is_identical_to_the_axis_comparator():
    """`angle_between_deg` has eight production call sites in files this
    lane does not own. It delegates, and the delegation is proven equal
    on the exact inputs those call sites use rather than asserted."""
    recon = CP.plan()["recon"]
    world_up = (0.0, 0.0, 1.0)
    cases = [
        (recon["arms"]["L"]["axis_direction"], world_up),
        (recon["arms"]["R"]["axis_direction"], world_up),
        (CP.arm_axis("L"), (1.0, 0.0, 0.0)),
        (CP.arm_axis("L"), tuple(-c for c in CP.arm_axis("L"))),
        (recon["hands"]["L"]["long_axis"], recon["hands"]["L"]["across_axis"]),
    ]
    for u, v in cases:
        assert CP.angle_between_deg(u, v) == CP.axis_angle_deg(u, v)


def test_the_two_numbers_a_signed_angle_would_have_broken():
    """WHY the axis behaviour may not simply be made signed, measured
    rather than argued. The first of these is quoted into Gary-facing
    prose by `visualqa.plan`.
    """
    assert CP.axis_angle_deg(CP.arm_axis("L"), (1.0, 0.0, 0.0)) == \
        pytest.approx(47.833084, abs=1e-5)
    assert CP.direction_angle_deg(CP.arm_axis("L"), (1.0, 0.0, 0.0)) == \
        pytest.approx(132.166916, abs=1e-5)

    # `packet.cameras.assert_vertical_is_z` checks this against the
    # plan's own recorded abduction, and there the two AGREE — so that
    # call site is axis-by-contract but sign-clean on today's data.
    recon = CP.plan()["recon"]
    for side in ("L", "R"):
        axis = recon["arms"][side]["axis_direction"]
        recorded = float(recon["arms"][side]["abduction_from_vertical_deg"])
        assert CP.axis_angle_deg(axis, (0.0, 0.0, 1.0)) == pytest.approx(
            recorded, abs=0.001)
        assert CP.direction_angle_deg(axis, (0.0, 0.0, 1.0)) == \
            pytest.approx(recorded, abs=0.001)


def test_both_comparators_refuse_a_zero_length_vector():
    for fn in (CP.angle_between_deg, CP.axis_angle_deg,
               CP.direction_angle_deg):
        with pytest.raises(VisualQAError):
            fn(CP.arm_axis("L"), (0.0, 0.0, 0.0))
        with pytest.raises(VisualQAError):
            fn((0.0, 0.0, 0.0), CP.arm_axis("L"))


def test_the_ranges_are_what_the_docstrings_claim():
    """0..90 for an axis, 0..180 for a direction. SWEPT to the
    boundary, not asserted at one convenient point."""
    import math

    for i in range(0, 181):
        theta = math.radians(i)
        u = (1.0, 0.0, 0.0)
        v = (math.cos(theta), math.sin(theta), 0.0)
        axis = CP.axis_angle_deg(u, v)
        direction = CP.direction_angle_deg(u, v)
        assert 0.0 - 1e-9 <= axis <= 90.0 + 1e-9, (i, axis)
        assert direction == pytest.approx(float(i), abs=1e-6), i
        expected_axis = float(i) if i <= 90 else 180.0 - float(i)
        assert axis == pytest.approx(expected_axis, abs=1e-6), i


def test_the_signed_copy_in_bodycam_agrees_with_the_shared_one():
    """`bodycam.recipe.signed_angle_deg` is a SECOND derivation of this
    arithmetic, written because the shared module had no signed form.
    It now does. The duplicate is not removed here — `factory/bodycam/`
    is not this lane's to rewrite — but it is PINNED, so the two cannot
    drift apart in silence.
    """
    from factory.bodycam import recipe

    forwards = recipe.body_forwards()
    names = sorted(forwards)
    compared = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert recipe.signed_angle_deg(forwards[a], forwards[b]) == \
                pytest.approx(
                    CP.direction_angle_deg(forwards[a], forwards[b]),
                    abs=1e-9), (a, b)
            compared += 1
    assert compared >= 6


# ---------------------------------------------------------------------
# the audit that stops the trap being re-entered
# ---------------------------------------------------------------------

#: Comparators that answer with an UNSIGNED angle. Passing a camera
#: forward to one of these is the defect this section exists for.
AXIS_ONLY_COMPARATORS = frozenset({"angle_between_deg", "axis_angle_deg"})

AUDITED_TREES = ("factory", "blender_scripts")


def _forward_arguments_to_axis_comparators(source: str, label: str):
    """PARSED, never grepped. This file and `cameraplan` both DISCUSS
    the word `forward` at length, and a textual count would report the
    warning as the offence — the same mistake
    `tests/unit/packet/test_discipline.py` was written to avoid.
    """
    import ast

    tree = ast.parse(source, filename=label)
    offences = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = (func.attr if isinstance(func, ast.Attribute)
                else func.id if isinstance(func, ast.Name) else None)
        if name not in AXIS_ONLY_COMPARATORS:
            continue
        for arg in node.args:
            segment = ast.get_source_segment(source, arg) or ""
            if "forward" in segment.lower():
                offences.append(f"{label}:{node.lineno}: {name}({segment})")
    return offences


def test_no_camera_forward_is_ever_passed_to_an_axis_comparator():
    """The property, over the whole tree that can reach these
    functions."""
    import pathlib

    repo = pathlib.Path(CP.__file__).resolve().parents[2]
    offences = []
    for tree_name in AUDITED_TREES:
        root = repo / tree_name
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            offences += _forward_arguments_to_axis_comparators(
                path.read_text(encoding="utf-8"),
                path.relative_to(repo).as_posix())
    assert offences == [], offences


def test_that_audit_goes_red_on_the_defect_it_is_for():
    """NEGATIVE CONTROL. The audit above passes on a clean tree, which
    is exactly when an audit is worth nothing. Here is the call it
    exists to catch.
    """
    offending = (
        "from factory.visualqa import cameraplan\n"
        "def verify(frame, expected):\n"
        "    return cameraplan.angle_between_deg(frame['forward'], "
        "expected)\n"
    )
    caught = _forward_arguments_to_axis_comparators(offending, "synthetic.py")
    assert len(caught) == 1, caught
    assert "angle_between_deg" in caught[0]
    assert "forward" in caught[0]

    # the CORRECT call is not flagged, so the audit is not simply
    # refusing the word
    clean = (
        "from factory.visualqa import cameraplan\n"
        "def verify(frame, expected):\n"
        "    return cameraplan.direction_angle_deg(frame['forward'], "
        "expected)\n"
    )
    assert _forward_arguments_to_axis_comparators(clean, "synthetic.py") == []

    # nor is an axis comparison that merely sits near the word
    axis_call = (
        "from factory.visualqa import cameraplan\n"
        "forward = 1\n"
        "cameraplan.axis_angle_deg(frame['up'], anatomy)\n"
    )
    assert _forward_arguments_to_axis_comparators(axis_call,
                                                  "synthetic.py") == []
