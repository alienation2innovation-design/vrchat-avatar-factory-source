"""No generated part reaches retopology without a complete contract.

THE NEGATIVE FIXTURE IS SOMETHING I ACTUALLY DID. On 2026-09-09 the
hand4-a master was scaled by one uniform factor, placed with its wrist
ring on the live Hand bone head, and rendered against the arm -- and
that picture was offered as progress toward integration. Nothing was
bridged, nothing was welded, both meshes still carried their own flat
caps, and the live hand had merely been deleted in memory so the two
would not overlap.

`test_a_placement_is_not_an_attachment` is that exact state, asserted
to be REFUSED.

REUSABLE BY CONSTRUCTION. Nothing in the module knows what a hand is,
and these tests exercise it through a foot and a tail as well, because
the failure -- two caps near each other, called joined -- is identical
in every region.
"""
from __future__ import annotations

import copy
import json
import pathlib

import pytest

from factory.attach import contract as C

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
V3 = [0.0, 0.0, 1.0]


def _loop(n=64):
    return {"closed": True, "vertex_count": n, "contours": 1}


def complete(region="hand", side="left") -> dict:
    """A contract that SHOULD pass, so the refusals mean something."""
    return {
        "schema_version": C.SCHEMA_ID,
        "region": region,
        "side": side,
        "body_side_cut": {
            "candidate": "c15_solved.blend",
            "lineage": "A2 5.0.0-pc-chainrepair",
            "subject_sha256": "7" * 64,
            "armature_relative": {
                "bone": "LeftHand", "station_m": 0.0,
                "axis_direction": V3,
                "why_this_station": "the Hand bone head is the joint"},
            "boundary_loop": _loop(103),
            "circumference_mm": 349.503,
            "area_mm2": 5813.2,
            "centroid": [0.0, 0.0, 0.0],
            "normal": V3,
            "principal_axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "neighbourhood": {
                "bones": ["LeftHand", "LeftLowerArm"],
                "materials": ["skin"], "uv_regions": ["arm_left"],
                "weight_groups": ["LeftHand", "LeftLowerArm"]},
        },
        "part_side_cut": {
            "candidate": "hand4-a",
            "subject_sha256": "4" * 64,
            "equivalent_station": {
                "described_as": "the hand's own wrist narrowing",
                "why_equivalent": ("both are the wrist joint: the body "
                                   "side is the Hand bone head and the "
                                   "part side is its least-perimeter "
                                   "wrist ring"),
                "station_t": 0.85},
            "boundary_loop": _loop(64),
            "circumference_mm": 209.9,
            "area_mm2": None,
            "centroid": [0.0, 0.0, 0.0],
            "normal": V3,
            "principal_axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "preserved_region": {
                "described_as": "everything distal of the wrist ring",
                "enforced_by": "region_freeze against the vaulted GLB",
                "vertex_count": 900000},
        },
        "overlap_zone": {
            "longitudinal_overlap_mm": 18.0,
            "adapter_mask": {"described_as": "wrist to mid-forearm",
                             "only_region_reshapeable": True},
            "part_frozen_outside": True,
            "body_frozen_outside": True,
            "no_flat_cap_join": True,
        },
        "alignment": {
            "joint_centre": [0.0, 0.0, 0.0], "limb_axis": V3,
            "reference_plane": {"named": "palm plane", "normal": V3},
            "handedness": side if side in ("left", "right")
                          else "n/a",
            "fitted_per_side_independently": True,
            "uniform_scale": 145.493,
            "anisotropic_scale_used": False,
            "approved_dimensions_preserved": [
                {"name": "hand length", "before_mm": 122.998,
                 "after_mm": 122.998, "tolerance_mm": 0.5}],
        },
        "topology_integration": {
            "temporary_caps_removed": True,
            "internal_duplicate_surfaces_removed": True,
            "loops_compatible_and_ordered": {
                "body_loop_verts": 64, "part_loop_verts": 64,
                "how_matched": "resampled to a common count, then paired "
                               "by angle about the shared axis"},
            "overlap_bridged": True,
            "welded_to_one_manifold": True,
            "deformation_loops_preserved": {"longitudinal": 8,
                                            "circumferential": 6},
        },
        "appearance_continuity": {
            "normals_reconciled": True, "uvs_reconciled": True,
            "texture_scale_matched": True, "skin_colour_matched": True,
            "material_assignment": "skin",
            "seam_concealment": {"concealed_by": "cuff",
                                 "structurally_valid_without_it": True},
        },
        "rigging": {
            "weights_transferred": True, "weights_normalised": True,
            "skeleton_unchanged": True, "joint_location_unchanged": True,
            "region_override": None,
        },
        "required_proof": {
            "one_connected_shell": True,
            "boundary_edges_at_attachment": 0,
            "true_non_manifold_edges": 0,
            "internal_faces": 0,
            "self_intersections": 0,
            "silhouette_defects": {
                "gap": False, "shelf": False, "spike": False,
                "hourglass": False, "sudden_circumference_change": False},
            "renders": {"clay": ["a.png"], "textured": ["b.png"],
                        "close_up_seam": ["c.png"]},
            "deformation_controls": {"rest": "r.png", "flexion": "f.png",
                                     "extension": "e.png",
                                     "twist": "t.png"},
            "preservation_outside_mask": {
                "measured": True, "max_deviation_mm": 0.0,
                "tolerance_mm": 0.05},
        },
    }


# =====================================================================
# the positive control -- without it every refusal below is vacuous
# =====================================================================

def test_a_complete_contract_authorises_retopology():
    assert C.refusals(complete(), repo_root=REPO_ROOT) == []
    assert C.may_retopologize(complete(), repo_root=REPO_ROOT)


@pytest.mark.parametrize("region,side", [
    ("foot", "right"), ("tail", "centre"), ("head", "centre"),
    ("forearm", "left"), ("cuff", "right")])
def test_the_contract_is_not_about_hands(region, side):
    """Nothing in the module knows what a hand is.

    The failure it prevents is identical for a foot, a tail, a head and
    a clothing interface, so it must accept all of them unchanged.
    """
    assert C.refusals(complete(region, side), repo_root=REPO_ROOT) == []


# =====================================================================
# the negative fixture: what I actually did
# =====================================================================

def test_a_placement_is_not_an_attachment():
    """THE THING THIS CONTRACT EXISTS FOR.

    Scaled uniformly, positioned on the joint, rendered against the arm
    -- and refused, because nothing was bridged, nothing welded, both
    caps still present, and the overlap is zero.
    """
    placement = complete()
    placement["overlap_zone"]["longitudinal_overlap_mm"] = 0.0
    placement["overlap_zone"]["no_flat_cap_join"] = False
    placement["topology_integration"]["temporary_caps_removed"] = False
    placement["topology_integration"]["overlap_bridged"] = False
    placement["topology_integration"]["welded_to_one_manifold"] = False
    placement["required_proof"]["one_connected_shell"] = False
    placement["required_proof"]["boundary_edges_at_attachment"] = 2

    problems = C.refusals(placement, repo_root=REPO_ROOT)
    assert problems, "a bare placement must never authorise retopology"
    assert not C.may_retopologize(placement, repo_root=REPO_ROOT)
    joined = " ".join(problems).lower()
    assert "butt joint" in joined or "overlap" in joined


@pytest.mark.parametrize("stage,_what", C.STAGES)
def test_every_missing_stage_is_refused_by_name(stage, _what):
    """A part missing any stage is refused, and told which.

    Emitting a schema path nobody reads is how a refusal gets waved
    through.
    """
    partial = complete()
    partial.pop(stage)
    problems = C.refusals(partial, repo_root=REPO_ROOT)
    assert problems
    assert any(stage in p for p in problems), problems


# =====================================================================
# the specific rules a schema cannot state
# =====================================================================

def test_a_zero_overlap_is_a_butt_joint_and_is_refused():
    bad = complete()
    bad["overlap_zone"]["longitudinal_overlap_mm"] = 0.0
    problems = C.refusals(bad, repo_root=REPO_ROOT)
    assert any("butt joint" in p.lower() for p in problems), problems


def test_anisotropic_scale_is_refused_as_concealment():
    """It hides a mismatched source part rather than joining it."""
    bad = complete()
    bad["alignment"]["anisotropic_scale_used"] = True
    problems = C.refusals(bad, repo_root=REPO_ROOT)
    assert any("hides" in p.lower() or "non-uniform" in p.lower()
               for p in problems), problems


def test_a_cuff_may_hide_a_seam_but_not_replace_the_join():
    bad = complete()
    bad["appearance_continuity"]["seam_concealment"][
        "structurally_valid_without_it"] = False
    problems = C.refusals(bad, repo_root=REPO_ROOT)
    assert any("substitute" in p.lower() for p in problems), problems


def test_the_approved_design_may_not_move_outside_the_mask():
    bad = complete()
    bad["alignment"]["approved_dimensions_preserved"][0]["after_mm"] = 131.0
    problems = C.refusals(bad, repo_root=REPO_ROOT)
    assert any("approved design" in p.lower() or "moved" in p.lower()
               for p in problems), problems


def test_the_rest_of_the_avatar_may_not_be_reshaped():
    bad = complete()
    bad["required_proof"]["preservation_outside_mask"][
        "max_deviation_mm"] = 1.4
    problems = C.refusals(bad, repo_root=REPO_ROOT)
    assert any("outside the adapter mask" in p for p in problems), problems


@pytest.mark.parametrize("field", [
    "one_connected_shell", "boundary_edges_at_attachment",
    "true_non_manifold_edges", "internal_faces", "self_intersections"])
def test_the_proof_numbers_are_pinned(field):
    """Each is a const in the schema. One shell, and zeroes."""
    bad = complete()
    bad["required_proof"][field] = (
        False if field == "one_connected_shell" else 3)
    assert C.refusals(bad, repo_root=REPO_ROOT)


@pytest.mark.parametrize("defect", [
    "gap", "shelf", "spike", "hourglass", "sudden_circumference_change"])
def test_each_silhouette_defect_refuses_on_its_own(defect):
    bad = complete()
    bad["required_proof"]["silhouette_defects"][defect] = True
    assert C.refusals(bad, repo_root=REPO_ROOT)


@pytest.mark.parametrize("control", ["rest", "flexion", "extension",
                                     "twist"])
def test_every_deformation_control_is_required(control):
    bad = complete()
    bad["required_proof"]["deformation_controls"].pop(control)
    assert C.refusals(bad, repo_root=REPO_ROOT)


def test_a_cut_station_must_be_one_closed_loop():
    """Two contours means the plane caught something else as well, and
    bridging it would join the wrong things."""
    for key in ("body_side_cut", "part_side_cut"):
        bad = complete()
        bad[key]["boundary_loop"]["contours"] = 2
        assert C.refusals(bad, repo_root=REPO_ROOT), key
        bad = complete()
        bad[key]["boundary_loop"]["closed"] = False
        assert C.refusals(bad, repo_root=REPO_ROOT), key


def test_the_part_side_station_must_argue_its_equivalence():
    """A station chosen because its number was convenient is the defect
    this field exists to expose -- and the 104.263-vs-122.998 lesson is
    exactly that error made once already."""
    bad = complete()
    bad["part_side_cut"]["equivalent_station"]["why_equivalent"] = ""
    assert C.refusals(bad, repo_root=REPO_ROOT)


def test_the_skeleton_and_joint_may_not_move():
    for field in ("skeleton_unchanged", "joint_location_unchanged"):
        bad = complete()
        bad["rigging"][field] = False
        assert C.refusals(bad, repo_root=REPO_ROOT), field


# =====================================================================
# the schema is real and reachable
# =====================================================================

def test_the_schema_exists_and_is_valid_json_schema():
    import jsonschema
    schema = json.loads(
        (REPO_ROOT / C.SCHEMA_PATH).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"] == C.SCHEMA_ID


def test_load_refuses_a_bad_contract_rather_than_returning_it(tmp_path):
    bad = complete()
    bad.pop("rigging")
    path = tmp_path / "c.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(C.AttachmentRefused) as excinfo:
        C.load(path, repo_root=REPO_ROOT)
    assert any("rigging" in r for r in excinfo.value.reasons)


def test_side_and_handedness_must_agree():
    """A left part is not a right hand, and a centre part has no hand.

    Two fields describe the same fact, so they can disagree -- and a
    contract whose `side` and `handedness` disagree would place a
    mirrored part and pass every other check.
    """
    for side, bad_handed in (("left", "right"), ("right", "left"),
                             ("centre", "left"), ("left", "n/a")):
        c = complete(side=side)
        c["alignment"]["handedness"] = bad_handed
        problems = C.refusals(c, repo_root=REPO_ROOT)
        assert any("handedness" in p for p in problems), (side, bad_handed)


# =====================================================================
# the two phases
# =====================================================================

def test_a_plan_may_declare_a_target_it_has_not_reached():
    """The gate runs BEFORE the work, and half the contract cannot be
    true until after it.

    Writing `welded_to_one_manifold: true` before welding would be a
    false claim. So the plan phase requires the four MEASURABLE stages
    and requires the result stages to be DECLARED -- fixing the
    acceptance criteria before anyone knows whether they were met,
    because a target written after the fact is not a target.
    """
    plan = complete()
    plan["topology_integration"]["welded_to_one_manifold"] = False
    plan["topology_integration"]["overlap_bridged"] = False
    plan["required_proof"]["one_connected_shell"] = False

    assert C.may_retopologize(plan, repo_root=REPO_ROOT), (
        C.refusals(plan, repo_root=REPO_ROOT, phase="plan"))
    assert not C.is_attached(plan, repo_root=REPO_ROOT), (
        "a plan that has not been executed is not an attachment")


def test_the_plan_phase_still_refuses_a_missing_stage():
    """Declared, not absent. A plan with no rigging section has not
    planned the rigging."""
    for stage in C.RESULT_STAGES:
        plan = complete()
        plan.pop(stage)
        assert not C.may_retopologize(plan, repo_root=REPO_ROOT), stage


@pytest.mark.parametrize("stage", C.PLAN_STAGES)
def test_the_plan_phase_refuses_a_bad_measurable_stage(stage):
    """The four up-front stages are MEASURED, so their values bind even
    in the plan phase -- a station is either a closed loop or it is not,
    and no later work changes that."""
    plan = complete()
    if stage == "overlap_zone":
        plan[stage]["longitudinal_overlap_mm"] = 0.0
    elif stage == "alignment":
        plan[stage]["anisotropic_scale_used"] = True
    else:
        plan[stage]["boundary_loop"]["contours"] = 2
    assert not C.may_retopologize(plan, repo_root=REPO_ROOT), stage


def test_a_completed_contract_passes_both_phases():
    assert C.may_retopologize(complete(), repo_root=REPO_ROOT)
    assert C.is_attached(complete(), repo_root=REPO_ROOT)
