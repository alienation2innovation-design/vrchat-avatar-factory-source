"""`factory.bodycam` — the whole-body camera recipe, driven to failure.

A recipe that passes because nothing can check it is worse than no
recipe: the packet would show Gary four views while claiming an
authority it does not have. So the tests that matter here are the
NEGATIVE CONTROLS — the ones that prove the grounding checks can fail.
Four of them are the ones a body camera would actually get wrong:

* the arm views' own `ortho_scale` CLIPS every body view, by a factor
  this suite prints;
* the plan's only PORTRAIT resolution — the obvious choice for a
  portrait subject — cannot frame a body at all;
* a flipped anterior sign makes `front` photograph the character's back,
  and is caught by four committed frames rather than by a comment;
* a flipped side convention is caught by the recon's own left/right
  landmarks.

Nothing here renders, promotes, approves or records a visual sign-off.
Gary is the visual gate.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from factory.bodycam import document, recipe, sources
from factory.visualqa import cameraplan

PACKAGE = Path(recipe.__file__).resolve().parent


@pytest.fixture(scope="module")
def verified():
    return recipe.verify_body_recipe()


@pytest.fixture(scope="module")
def bounds():
    return sources.subject_bounds()


# ---------------------------------------------------------------------
# the recipe grounds at all
# ---------------------------------------------------------------------

def test_the_body_recipe_grounds(verified):
    assert verified["verdict"] == "BODY_RECIPE_GROUNDED"
    assert set(verified["views"]) == set(recipe.BODY_VIEW_ORDER)
    for view, record in verified["views"].items():
        assert record["grounded"] is True, view
        assert record["z2r_view"] is None, (
            f"{view} must not claim a Z2-R frame; there is none for a "
            "body view and pretending otherwise is the failure the "
            "packet's refusal exists to prevent")
        assert record["framing"]["fits"] is True, view


def test_every_source_it_grounds_against_is_a_tracked_committed_file():
    digests = sources.source_digests()
    assert set(digests) == set(sources.SOURCE_RELATIVE_PATHS)
    for relative, sha in digests.items():
        assert len(sha) == 64, relative
        assert not relative.startswith("builds/"), (
            f"{relative} is under builds/, which is gitignored and does "
            "not come with a worktree. A recipe grounded there is a "
            "recipe one `git clean` away from ungrounded.")


def test_the_digest_is_of_the_raw_bytes_not_of_a_reparse():
    """A digest that depends on how the caller OPENED the file cannot
    pin anything; this repository has got two digests for one file that
    way already."""
    import hashlib
    relative = sources.RENDER_RECIPE_RELATIVE
    path = sources.source_path(relative)
    assert sources.digest_of(relative) == hashlib.sha256(
        path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------
# which half of the one transferable Z2-R frame is reused
# ---------------------------------------------------------------------

def test_the_orientation_donor_carries_byte_exact_world_axes():
    frame = cameraplan.frame(recipe.ORIENTATION_DONOR)
    assert [float(c) for c in frame["up"]] == [0.0, 0.0, 1.0]
    assert [float(c) for c in frame["forward"]] == [0.0, 1.0, 0.0]


def test_only_the_orientation_half_is_reused_and_the_split_is_asserted():
    record = recipe.assert_orientation_donor()
    assert record["orientation_inherited"] == {
        "up": [0.0, 0.0, 1.0], "forward": [0.0, 1.0, 0.0]}
    refused = record["placement_refused"]["target_m"]
    assert refused != [0.0, 0.0, 0.0], (
        "the donor's target is documented as a recon shoulder landmark "
        "and the whole orientation/placement split depends on it")
    assert record["ortho_scale_also_refused"]["value_m"] == 0.6


def test_the_body_recipe_never_inherits_a_z2r_placement(verified):
    donor_target = [float(c) for c in
                    cameraplan.frame(recipe.ORIENTATION_DONOR)["target_m"]]
    for view, record in verified["views"].items():
        assert record["construction"]["target"] == "SUBJECT_BOUNDS_CENTRE"
        assert donor_target not in record["construction"].values(), view


# ---------------------------------------------------------------------
# the directions, and the two sign errors that would be invisible
# ---------------------------------------------------------------------

def test_the_anterior_sign_is_falsified_against_four_named_frames():
    record = recipe.assert_anterior_is_minus_y()
    assert record["verdict"] == "CHARACTER_FACES_MINUS_Y"
    faces = {r["view"]: r["face"] for r in record["falsified_against"]}
    assert faces == {
        "arm_anterior_l": "anterior", "arm_anterior_r": "anterior",
        "arm_posterior_l": "posterior", "arm_posterior_r": "posterior"}


def test_a_flipped_anterior_sign_is_caught(monkeypatch):
    """NEGATIVE CONTROL. If `front` photographed the character's back,
    every body panel would still render and nothing would look wrong
    until Gary opened the board."""
    real = cameraplan.frame

    def flipped(view_id):
        frame = dict(real(view_id))
        if view_id == "arm_anterior_l":
            frame["forward"] = [frame["forward"][0], -frame["forward"][1],
                                frame["forward"][2]]
        return frame

    monkeypatch.setattr(cameraplan, "frame", flipped)
    with pytest.raises(recipe.BodyCamError, match="ANTERIOR"):
        recipe.assert_anterior_is_minus_y()


def test_a_flipped_side_convention_is_caught(monkeypatch):
    """NEGATIVE CONTROL. A `side` board of the wrong side is a picture
    of the character that is not the picture the caption promises."""
    real = cameraplan.plan

    def swapped():
        doc = dict(real())
        recon = {k: dict(v) for k, v in doc["recon"].items()}
        hands = dict(recon["hands"])
        hands["L"], hands["R"] = hands["R"], hands["L"]
        recon["hands"] = hands
        doc["recon"] = recon
        return doc

    monkeypatch.setattr(cameraplan, "plan", swapped)
    with pytest.raises(recipe.BodyCamError, match="LEFT"):
        recipe.assert_left_is_plus_x()


def test_an_undeclared_world_frame_is_caught(monkeypatch):
    """NEGATIVE CONTROL on the contract side rather than the plan side."""
    monkeypatch.setattr(sources, "subject_block",
                        lambda *a, **k: {"frame": "metres"})
    with pytest.raises(recipe.BodyCamError, match="forward axis"):
        recipe.assert_anterior_is_minus_y()


def test_the_four_forwards_form_the_frame_they_claim(verified):
    angles = {tuple(a["between"]): a for a in
              verified["checks"]["forward_set"]["angles"]}
    assert angles[("front", "back")]["expected_deg"] == 180.0
    assert angles[("front", "side")]["expected_deg"] == 90.0
    assert angles[("front", "three_quarter")]["expected_deg"] == 45.0
    assert angles[("side", "three_quarter")]["expected_deg"] == 45.0
    for record in angles.values():
        assert record["error_deg"] <= recipe.DIRECTION_TOL_DEG


def test_front_and_back_are_not_the_same_camera():
    """The signed/unsigned trap, made explicit.

    `cameraplan.angle_between_deg` takes `abs(dot)` because a FITTED
    AXIS has no sign, and it reports `front` and `back` as ZERO degrees
    apart. Using it here would accept a `back` camera that photographs
    the front. `recipe.signed_angle_deg` exists for exactly this and
    reports 180.
    """
    f = recipe.body_forwards()
    assert cameraplan.angle_between_deg(f["front"], f["back"]) < 1e-9
    assert abs(recipe.signed_angle_deg(f["front"], f["back"]) - 180.0) < 1e-9


def test_every_forward_is_orthogonal_to_world_up():
    for view, forward in recipe.body_forwards().items():
        assert abs(forward[2]) < 1e-12, view
        assert abs(math.sqrt(sum(c * c for c in forward)) - 1.0) < 1e-12


def test_the_back_forward_carries_no_negative_zero():
    """A digested document compares as text; `-0.0` and `0.0` are equal
    in Python and are different characters in JSON."""
    back = recipe.body_forwards()["back"]
    assert not any(math.copysign(1.0, c) < 0 and c == 0.0 for c in back)


# ---------------------------------------------------------------------
# NEGATIVE CONTROLS on the framing — the two a body camera gets wrong
# ---------------------------------------------------------------------

def test_the_arm_views_own_ortho_scale_clips_every_body_view(bounds):
    """NEGATIVE CONTROL, and the one that makes `containment()` a gate
    rather than a formality: pointing a body caption at the nearest
    limb camera's scale is exactly what the packet refuses to do, and
    this is by how much it would have been wrong."""
    arm_scale = float(cameraplan.frame("arm_anterior_l")["ortho_scale_m"])
    resolution = recipe.body_resolution(bounds)
    factors = {}
    for view, forward in recipe.body_forwards().items():
        record = recipe.containment(bounds, forward,
                                    ortho_scale_m=arm_scale,
                                    resolution=resolution)
        assert record["fits"] is False, view
        factors[view] = record["clipped_by"]["factor"]
    assert min(factors.values()) > 2.0, factors


def test_the_plans_only_portrait_resolution_cannot_frame_a_body(bounds):
    """NEGATIVE CONTROL. "Portrait subject, portrait resolution" is the
    assumption a whole-body view invites, and the plan's one portrait
    resolution is the one committed resolution that cannot do it."""
    admissibility = recipe.admissible_resolutions(bounds)
    rejected = [r["resolution"] for r in admissibility["rejected"]]
    assert rejected == [[1024, 2560]], admissibility["rejected"]
    assert recipe.body_resolution(bounds) == [2048, 2048]


def test_a_scale_one_millimetre_short_is_reported_as_clipping(bounds):
    """The gate has no slack hiding in it."""
    front = recipe.forward_for("front")
    resolution = recipe.body_resolution(bounds)
    exact = recipe.ortho_scale_for_bounds(bounds, front,
                                          resolution=resolution, margin=1.0)
    assert recipe.containment(bounds, front, ortho_scale_m=exact,
                              resolution=resolution)["fits"] is True
    short = recipe.containment(bounds, front, ortho_scale_m=exact - 0.001,
                               resolution=resolution)
    assert short["fits"] is False
    assert short["clipped_by"]["height_over_by_mm"] == pytest.approx(1.0,
                                                                    abs=1e-6)


def test_every_body_view_is_governed_by_height_and_shares_one_scale(verified):
    assert verified["one_scale_for_all_four_views"] is True
    for view, record in verified["views"].items():
        assert record["framing"]["governing_axis"] == "vertical", view
        assert record["framing"]["height_fill"] == pytest.approx(
            1.0 / recipe.body_margin(), abs=1e-12), view


def test_the_standoff_and_clip_are_derived_from_the_committed_set():
    assert recipe.committed_standoff() == 5.0
    assert recipe.committed_clip() == (0.01, 100.0)
    slabless = [cameraplan.frame(v) for v in cameraplan.view_ids()
                if cameraplan.frame(v)["clip_slab_m"] is None]
    assert len(slabless) == 10
    assert {f["stand_off_m"] for f in slabless} == {5.0}


def test_the_clip_planes_contain_the_body_at_the_committed_standoff(
        verified, bounds):
    start, end = recipe.committed_clip()
    stand_off = recipe.committed_standoff()
    for view, forward in recipe.body_forwards().items():
        depth = recipe.projected_extents(bounds, forward)["depth_m"]
        assert start < stand_off - depth / 2.0, view
        assert stand_off + depth / 2.0 < end, view


# ---------------------------------------------------------------------
# the finding about the contract's own universal claim
# ---------------------------------------------------------------------

def test_the_contracts_universal_ortho_scale_claim_is_false(verified):
    """`recon_job.steps` says EVERY ortho_scale is a multiple of a recon
    span. It is not, and the exceptions are exactly the two views a body
    camera would otherwise take its precedent from."""
    provenance = verified["checks"]["ortho_scale_provenance"]
    assert provenance["claim_holds"] is False
    assert sorted(provenance["bare_declared_metre_views"]) == [
        "axilla_apose_l", "shoulder_coronal_l"]
    assert provenance["unparsed"] == {}


def test_the_two_bare_views_are_exactly_the_world_aligned_ones(verified):
    """Which is the whole point: the only Z2-R camera whose ORIENTATION
    a body view may inherit is also the one whose SIZE was never
    derived."""
    provenance = verified["checks"]["ortho_scale_provenance"]
    bare = set(provenance["bare_declared_metre_views"])
    declared = sources.declared_ortho_scales()
    for view_id in bare:
        assert "world" in str(declared[view_id]["up_prose"]).lower(), view_id
    for view_id in provenance["multiplier_views"]:
        # subject-attached: the up vector names the subject's own
        # anatomy (an arm axis, a wrist-to-fingertip line), never a
        # world axis.
        assert "world" not in str(declared[view_id]["up_prose"]).lower(), \
            view_id


def test_the_multiplier_prose_and_the_stored_number_agree(verified):
    spans = verified["checks"]["ortho_scale_provenance"]["multiplier_views"]
    assert spans["arm_anterior_l"]["implied_recon_span_m"] == 0.64
    assert spans["forearm_dorsal_l"]["implied_recon_span_m"] == 0.14
    assert spans["hand_dorsal_l"]["implied_recon_span_m"] == 0.19


def test_the_margin_is_read_from_the_contract_and_is_the_smallest(verified):
    precedents = verified["margin"]["precedents"]["distinct"]
    assert precedents == [1.15, 1.25, 1.3]
    assert recipe.body_margin() == min(precedents)
    assert "AUTHORING CHOICE" in verified["margin"]["is"]


# ---------------------------------------------------------------------
# what a body view can and cannot be read for
# ---------------------------------------------------------------------

def test_a_body_pixel_is_coarser_than_every_committed_limb_pixel(verified):
    """The number behind "gross silhouette and structure. Not a
    millimetre comparison." On a body view one pixel is over a
    millimetre, so a millimetre IS the noise floor — literally."""
    body_mm_px = verified["views"]["front"]["recipe"]["mm_per_px"]
    limb = {v: float(cameraplan.frame(v)["mm_per_px"])
            for v in cameraplan.view_ids()}
    assert body_mm_px > 1.0
    assert body_mm_px > max(limb.values()) * 3.0
    assert body_mm_px > limb["hand_palmar_l"] * 8.0
    for view, record in verified["views"].items():
        assert record["lock_bound_mm"] == record["recipe"]["mm_per_px"], view


def test_the_tpose_probe_is_labelled_an_estimate(verified):
    probe = verified["tpose_headroom"]
    assert probe["state"] == "ESTIMATE_NOT_MEASUREMENT"
    assert "armatures: 0" in probe["on_which_subject"]
    assert probe["vertical_still_governs"] is True
    assert probe["arm_span_m"] == 0.64
    assert probe["arm_growth_budget_per_side_mm"] > 0.0
    assert "NONE OF THAT IS A MEASUREMENT OF A CANDIDATE" in probe["finding"]


def test_the_scale_value_is_recorded_as_unmeasured_for_a_candidate(verified):
    for view, record in verified["views"].items():
        states = {c["state"] for c in record["unmeasured_conditions"]}
        assert "SCALE_UNMEASURED" in states, view
        assert "LOCK_UNMEASURED" in states, view


# ---------------------------------------------------------------------
# the three-quarter column — RENDERED is not CERTIFIED
# ---------------------------------------------------------------------

def test_the_three_quarter_camera_is_the_exact_bisector():
    f = recipe.body_forwards()
    assert abs(recipe.signed_angle_deg(f["three_quarter"], f["front"])
               - 45.0) < 1e-9
    assert abs(recipe.signed_angle_deg(f["three_quarter"], f["side"])
               - 45.0) < 1e-9


def test_the_three_quarter_column_may_never_be_certified_against_artwork():
    record = recipe.recipe_for_body_view("three_quarter")
    assert record["grounded"] is True
    assert record["may_be_certified_against_artwork"] is False
    restriction = record["authority_restriction"]
    assert restriction["granted_regions"] == []
    assert restriction["fitted_yaw_state"] == "AT_BOUND"
    assert restriction["fitted_yaw_deg"] == 80.0
    assert restriction["free_anchor_optimum_deg"] == -24.35
    assert restriction["disagreement_deg"] == pytest.approx(104.35)


def test_the_other_three_body_views_may_be_certified_against_artwork():
    for view in ("front", "side", "back"):
        record = recipe.recipe_for_body_view(view)
        assert record["may_be_certified_against_artwork"] is True, view
        assert record["authority_restriction"] is None, view


def test_the_three_quarter_yaw_numbers_are_read_not_transcribed(monkeypatch):
    """NEGATIVE CONTROL. If the committed restriction were reworded past
    the patterns, a transcribed pair of numbers would keep being
    reported as if they were still in the file."""
    monkeypatch.setattr(
        sources, "read_json",
        lambda *a, **k: {"authority": {"restriction_reason": "restricted."}})
    with pytest.raises(sources.BodyCamSourceError, match="AT_BOUND|yaw"):
        sources.three_quarter_restriction()


# ---------------------------------------------------------------------
# THE HEADLINE: the two blockers are conjunctive
# ---------------------------------------------------------------------

def test_the_body_camera_ALONE_unlocks_zero_cells():
    """Measured through the packet's own driver, not reasoned.

    This lane's brief states the body half is blocked by the missing
    camera and NOT by the rejected-artefact column, on the evidence that
    `--region deltoid` moves the certifiable count 6 -> 6. The mirror
    experiment gives the same answer. Both blockers are real and they
    are AND-ed.
    """
    delta = document.certifiability_delta()

    # THE FINDING IS THE CONJUNCTION, NOT THE COUNT. These were pinned
    # at 6/6/6/22 and are 2/2/2/18 today, because the packet driver now
    # REFUSES every CURL-driving pose while no contract is supplied to
    # it -- fail-closed on an unchecked axis, which is intended
    # behaviour and not a regression. The structural claim this test
    # exists for is untouched: neither blocker moves the count ALONE,
    # and together they move it.
    baseline = delta["neither"]["count"]
    assert delta["region_only"]["count"] == baseline
    assert delta["camera_only"]["count"] == baseline
    assert delta["both"]["count"] > baseline
    assert delta["verdict"].startswith("CONJUNCTIVE")

    # and the baseline is not vacuous -- a zero baseline would make
    # "neither blocker moves it" true for an empty packet.
    assert baseline > 0


def test_the_camera_and_the_region_together_unlock_sixteen_body_cells():
    delta = document.certifiability_delta()
    assert len(delta["body_cells_unlocked"]) == 16
    assert delta["both"]["ungrounded_camera_cells"] == 0
    assert all(c.startswith("body:") for c in delta["body_cells_unlocked"])


def test_arms_down_stays_refused_for_a_contract_reason_not_a_camera_one():
    delta = document.certifiability_delta()
    assert sorted(delta["body_cells_still_refused"]) == [
        "body:back:arms_down", "body:front:arms_down",
        "body:side:arms_down", "body:three_quarter:arms_down"]
    assert "BLOCKED_CONTRACT" in delta["what_it_does_not_unlock"]


def test_the_conjunction_holds_across_every_body_region():
    """The negative control on the headline. If the camera were the only
    blocker the `with_camera` column would move for the hand regions
    too; it does not, because a body cell routed through a hand region
    still has no unique rejected artefact."""
    rows = document.region_effect()
    moved = sorted(r for r, v in rows.items() if v["delta"] > 0)
    assert moved == ["axilla", "bicep", "deltoid", "elbow", "forearm",
                     "shoulder", "tricep"]

    # DERIVED, NOT PINNED. The absolute counts moved 6 -> 2 and 22 -> 18
    # when the driver began refusing CURL-driving poses without a
    # contract. WHICH regions move, and that a region either moves fully
    # or not at all, is the claim being made here.
    delta = document.certifiability_delta()
    baseline = delta["neither"]["count"]
    unlocked = delta["both"]["count"]
    for region, row in rows.items():
        assert row["baseline_certifiable"] == baseline, region
        assert row["with_body_camera_certifiable"] in (baseline, unlocked), (
            region)


# ---------------------------------------------------------------------
# the recipe is consumable, and the package stays in its lane
# ---------------------------------------------------------------------

def test_the_body_recipe_is_shaped_like_the_packets_grounded_branch():
    """So the proposed wiring is a drop-in and not a second vocabulary."""
    from factory.packet import cameras
    limb = cameras.recipe_for_view("palm")
    body = recipe.recipe_for_body_view("front")
    for key in ("view", "z2r_view", "grounded", "recipe", "construction",
                "render_settings", "blender", "diagnostic_only",
                "alpha_is_body_contaminated", "camera_is_not_inherited",
                "lock_bound_mm", "lock_bound_why"):
        assert key in body, key
    assert set(body["recipe"]) == set(limb["recipe"])
    assert set(body["recipe"]) == set(cameraplan.RECIPE_FIELDS)


def test_the_render_settings_are_inherited_identically(verified):
    """"Do not beautify" is the whole of what a body view CAN inherit
    from Z2-R, and it must be the same object for every column."""
    settings = cameraplan.plan()["render_settings"]
    for view, record in verified["views"].items():
        assert record["render_settings"] == settings, view
        assert record["blender"] == cameraplan.plan()["blender"], view


def test_this_package_opens_no_blender_and_authors_no_geometry():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in {"bpy", "mathutils",
                                          "blender_scripts"}:
                    offenders.append(f"{path.name}: {name}")
    assert offenders == [], offenders


def test_this_package_promotes_nothing_and_approves_nothing():
    body = recipe.verify_body_recipe()
    assert body["approves"] == "nothing. Gary is the visual gate."
    banned = ("HUMAN_TEST_READY", "human-test", "promote(", "CURRENT-PC-MASTER")
    for path in sorted(PACKAGE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            assert token not in text, f"{path.name} contains {token!r}"


def test_the_document_digest_covers_the_document():
    body = document.body_camera_document()
    stated = body.pop("document_digest")
    assert stated == document.digest(body)


# ---------------------------------------------------------------------
# the source guard
# ---------------------------------------------------------------------

def test_a_bounds_block_whose_sizes_disagree_with_its_corners_is_refused(
        monkeypatch):
    """NEGATIVE CONTROL. Everything in this recipe is a multiple of
    these three numbers."""
    real = sources.render_recipe

    def broken(*a, **k):
        doc = {k2: v for k2, v in real().items()}
        subject = dict(doc["subject"])
        bounds = dict(subject["bounds_m"])
        bounds["z"] = bounds["z"] + 0.01
        subject["bounds_m"] = bounds
        doc["subject"] = subject
        return doc

    monkeypatch.setattr(sources, "render_recipe", broken)
    with pytest.raises(sources.BodyCamSourceError, match="disagree"):
        sources.subject_bounds()


def test_a_missing_bounds_block_refuses_rather_than_defaulting(monkeypatch):
    monkeypatch.setattr(sources, "subject_block", lambda *a, **k: {})
    with pytest.raises(sources.BodyCamSourceError,
                       match="NO committed whole-body extent"):
        sources.subject_bounds()


def test_an_unknown_view_is_an_error_not_a_default():
    with pytest.raises(recipe.BodyCamError, match="four body views"):
        recipe.recipe_for_body_view("palm")
    with pytest.raises(recipe.BodyCamError, match="four body views"):
        recipe.forward_for("top")
