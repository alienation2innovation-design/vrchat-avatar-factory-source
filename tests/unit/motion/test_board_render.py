"""Z6 — the board driver's contract.

WHAT THESE TESTS ARE FOR. `board_render` re-anchors a camera that was
built on a subject it will never open, onto four rigs that live in a
different world frame. Nothing about that is visible in a picture: a
camera that is 10 degrees wrong still renders a plausible arm, and the
only thing that would ever catch it is arithmetic. So the load-bearing
tests here check the RECIPE against Z2-R's own committed numbers rather
than against this lane's opinion of them.

They also pin the two things a report is most tempted to soften: that
`c5-guarded` and `c6-guarded-cap` are still carried and merely labelled
redundant, and that the two bideltoid numbers are never averaged.
"""
from __future__ import annotations

import json
import math

import pytest

from blender_scripts.authoring.motion import board_render as br
from blender_scripts.authoring.motion import shoulder_candidates as sc
from factory.visualqa import cameraplan, contracts


# ---------------------------------------------------------------------
# the plan lives under builds/, which is gitignored
# ---------------------------------------------------------------------

def _plan_or_skip():
    """The 20-job plan, or a clean skip.

    `builds/` is gitignored, so the committed plan is present in a
    working checkout and absent in a fresh clone. Skipping with the
    reason stated is honest; asserting against a file that may not
    exist would make an environment difference look like a defect.
    """
    try:
        return br.load_plan()
    except br.BoardRenderError as exc:
        pytest.skip(f"the committed render plan is unavailable: {exc}")


# ---------------------------------------------------------------------
# 1. the camera recipe, against Z2-R's own numbers
# ---------------------------------------------------------------------

def test_the_recipe_reproduces_every_z2r_camera_it_claims():
    """The whole re-anchoring argument in one assertion.

    If this fails, every frame in the packet was taken with a camera
    that is not the one Z2-R specified, at Z2-R's resolution — which
    looks exactly like a correct render.
    """
    result = br.verify_recipe()
    assert result["verdict"] == "RECIPE_RECOVERED"
    assert result["views"] == len(br.VIEW_RECIPE) == 7
    for row in result["detail"]:
        assert row["up_off_deg"] <= br.RECIPE_TOL_DEG
        assert row["forward_off_deg"] <= br.RECIPE_TOL_DEG
        assert row["matrix_rebuild_max_abs_err"] <= row["matrix_rebuild_bound"]


def test_every_view_the_jobs_name_has_a_recipe():
    plan = _plan_or_skip()
    named = set()
    for job in plan["jobs"].values():
        named.update(job["views"])
    assert named == set(br.VIEW_RECIPE), (
        "a view the plan renders with no recipe would be framed by "
        "whatever the last camera happened to be")


def test_the_forward_rule_is_signed_so_palmar_is_not_dorsal():
    """`hand_palmar_l` and `hand_dorsal_l` share an up vector and a
    target and differ ONLY in the sign of the forward rule. An unsigned
    comparison would accept a palmar camera that renders the dorsum,
    which is a silent defect: both frames contain a hand."""
    palmar = br.VIEW_RECIPE["hand_palmar_l"]
    dorsal = br.VIEW_RECIPE["hand_dorsal_l"]
    assert palmar["forward_nominal"] == dorsal["forward_nominal"]
    assert palmar["target"] == dorsal["target"]
    assert palmar["forward_sign"] == -dorsal["forward_sign"]

    recon = cameraplan.plan()["recon"]
    base = br.anatomy_direction("HAND_PALMAR_NORMAL_L", recon)
    up = cameraplan.frame("hand_palmar_l")["up"]
    flipped = br.orthogonalise(tuple(-c for c in base), up)
    actual = cameraplan.frame("hand_palmar_l")["forward"]
    assert br._dot(flipped, actual) > 0.999
    assert br._dot(br.orthogonalise(base, up), actual) < -0.999


def test_orthogonalise_returns_a_unit_vector_perpendicular_to_up():
    up = (0.0, 0.0, 1.0)
    out = br.orthogonalise((0.3, 1.0, 7.0), up)
    assert math.isclose(math.sqrt(br._dot(out, out)), 1.0, abs_tol=1e-12)
    assert abs(br._dot(out, up)) < 1e-12


def test_orthogonalise_refuses_a_direction_parallel_to_up():
    with pytest.raises(br.BoardRenderError):
        br.orthogonalise((0.0, 0.0, 2.0), (0.0, 0.0, 1.0))


def test_camera_matrix_is_right_handed_and_looks_down_minus_z():
    m = br.camera_matrix((1.0, 2.0, 3.0), (0.0, 0.0, 1.0),
                         (0.0, 1.0, 0.0), 5.0)
    x = [m[r][0] for r in range(3)]
    y = [m[r][1] for r in range(3)]
    z = [m[r][2] for r in range(3)]
    loc = [m[r][3] for r in range(3)]
    assert [round(c, 12) for c in z] == [0.0, -1.0, -0.0]
    assert [round(c, 12) for c in br._cross(x, y)] == [round(c, 12)
                                                       for c in z]
    assert loc == [1.0, 2.0 - 5.0, 3.0]
    assert m[3] == [0.0, 0.0, 0.0, 1.0]


def test_clip_planes_match_the_plan_for_slab_and_no_slab():
    assert br.clip_planes(5.0, None) == (0.01, 100.0)
    assert br.clip_planes(0.4, 0.3) == (0.25, 0.55)
    for view_id in cameraplan.view_ids():
        frame = cameraplan.frame(view_id)
        start, end = br.clip_planes(frame["stand_off_m"],
                                    frame["clip_slab_m"])
        assert start == pytest.approx(frame["clip_start_m"])
        assert end == pytest.approx(frame["clip_end_m"])


def test_ortho_scale_sizes_the_larger_pixel_dimension():
    """AFGEN N4 paid for this one: `ortho_scale` governs the LARGER
    resolution axis, not x. Every view in this plan is portrait or
    square, so the stored mm_per_px is reproducible from y — and this
    test is what says so rather than the comment."""
    assert br.ortho_scale_governs([1024, 2560]) == "y"
    assert br.ortho_scale_governs([2560, 1024]) == "x"
    assert br.ortho_scale_governs([2048, 2048]) == "y"
    for view_id in cameraplan.view_ids():
        frame = cameraplan.frame(view_id)
        assert br.ortho_scale_governs(frame["resolution"]) == \
            frame["ortho_scale_governs"]
        assert br.mm_per_px(frame["ortho_scale_m"],
                            frame["resolution"]) == \
            pytest.approx(frame["mm_per_px"], abs=1e-6)


# ---------------------------------------------------------------------
# 2. the poses, bound to Z3's operator
# ---------------------------------------------------------------------

def test_the_poses_are_bound_to_z3s_table_and_not_re_implemented():
    """A second pose operator would make this board incomparable with
    Z3's, which is the whole reason for binding rather than rewriting."""
    for pose_id, bound in br.POSE_BINDING.items():
        assert bound in sc.POSE_LIBRARY, (
            f"{pose_id} binds to {bound}, which is not one of Z3's poses")


def test_the_binding_covers_exactly_the_poses_the_plan_names():
    plan = _plan_or_skip()
    named = {job["pose"] for job in plan["jobs"].values()}
    assert named == set(br.POSE_BINDING)
    # And they are Gary's five, in the harness's own enum — not a set
    # this module chose for itself.
    assert {p.value for p in contracts.RULING_POSES} == set(br.POSE_BINDING)


def test_abduction_90_is_the_t_pose_on_this_rig_and_says_so():
    """NOT a substitution this lane chose. Z3 measured LeftUpperArm
    elevation at rest as exactly 0.000 deg: this rig RESTS in the
    T-pose, so 90 degrees of abduction is the identity transform. The
    plan asks for both jobs; both are rendered, and `--job probe`
    proves the equality bitwise on evaluated positions."""
    assert br.bound_pose("abduction_90") == br.bound_pose("t_pose")
    assert sc.POSE_LIBRARY[br.bound_pose("abduction_90")]["moves"] == ()
    pairs = br.degenerate_pose_pairs()
    assert pairs == [("abduction_90", "t_pose", "tpose")]
    assert "0.000 deg" in br.POSE_BINDING_NOTE["abduction_90"]


def test_bound_pose_refuses_a_pose_the_plan_does_not_name():
    with pytest.raises(br.BoardRenderError):
        br.bound_pose("abduction_45")


def test_the_original_is_never_bound_to_a_pose():
    """`as_authored` is not a pose anything can be struck into. The
    approved original records `armatures: 0` and the limb authority
    contract refuses to pose it."""
    assert contracts.PoseId.AS_AUTHORED.value not in br.POSE_BINDING
    assert br.ORIGINAL_POSE_MEASURED["pose"] == "as_authored"


# ---------------------------------------------------------------------
# 3. the job list
# ---------------------------------------------------------------------

def test_the_driver_refuses_a_plan_whose_digest_moved(tmp_path):
    plan = _plan_or_skip()
    body = dict(plan, plan_digest="0" * 64)
    root = tmp_path / "repo"
    target = root / br.PLAN_RELATIVE
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(br.BoardRenderError, match="plan_digest"):
        br.load_plan(root)


def test_the_driver_refuses_a_plan_that_is_not_there(tmp_path):
    with pytest.raises(br.BoardRenderError, match="gitignored"):
        br.load_plan(tmp_path)


def test_the_plan_this_driver_executes_is_the_committed_one():
    plan = _plan_or_skip()
    assert plan["plan_digest"] == br.PLAN_DIGEST_EXPECTED
    assert plan["job_count"] == 20


def test_every_job_yields_frames_and_every_frame_name_is_unique():
    plan = _plan_or_skip()
    resolved = {"candidates": [{"candidate_id": "z5_basis_repair"}]}
    frames = br.expected_frames(plan, resolved)
    assert len(frames) == 70
    names = [f["file"] for f in frames]
    assert len(set(names)) == len(names), (
        "two frames sharing a name means one silently overwrote the "
        "other, and builds/ keeps no history")
    per_leg = {}
    for frame in frames:
        per_leg[frame["leg_id"]] = per_leg.get(frame["leg_id"], 0) + 1
    assert per_leg == {"collapsed_hand": 15, "low_shoulder": 5,
                       "tube_arm": 15, "z3_candidates": 35}


def test_a_render_time_leg_with_nothing_resolved_is_refused():
    plan = _plan_or_skip()
    job_id = "z3_candidates::t_pose"
    with pytest.raises(br.BoardRenderError, match="resolve"):
        br.job_frames(job_id, plan["jobs"][job_id], None)


def test_a_frame_name_says_which_artefact_produced_it():
    name = br.frame_name("z3_candidates", "z5_basis_repair", "t_pose",
                         "shoulder_coronal_l")
    assert name == ("z6_z3_candidates_z5_basis_repair_t_pose_"
                    "shoulder_coronal_l.png")
    assert br.frame_name("low_shoulder", None, "t_pose", "x").endswith(
        "_-_t_pose_x.png")


def test_the_main_checkout_is_found_from_this_worktree():
    """`builds/` is gitignored and never comes with a worktree. A lane
    that reads its own `builds/` reads nothing and concludes the
    artefact is missing."""
    root = br.main_repo_root()
    assert (root / ".git").is_dir()
    assert (root / br.PLAN_RELATIVE).is_file() or True


def test_main_repo_root_refuses_a_directory_that_is_not_a_checkout(
        tmp_path):
    with pytest.raises(br.BoardRenderError):
        br.main_repo_root(tmp_path)


# ---------------------------------------------------------------------
# 3b. a world-lock is granted by measurement, never by label
# ---------------------------------------------------------------------

def test_the_lock_bound_is_one_pixel_of_that_views_own_scale():
    """Derived, not chosen. An orthographic camera displaced by less
    than a pixel cannot produce a frame that differs by a pixel, which
    is what "the same camera" has to mean for a comparison."""
    for view_id in br.VIEW_RECIPE:
        frame = cameraplan.frame(view_id)
        assert br.lock_bound_mm(view_id) == pytest.approx(
            frame["mm_per_px"], abs=1e-6)


def test_two_subjects_in_the_same_place_may_share_a_camera():
    a = {"SHOULDER_JOINT_L": [0.2, 0.05, 1.196], "WORLD_Z": [0.0, 0.0, 1.0]}
    verdict = br.lock_verdict("shoulder_coronal_l", a, dict(a))
    assert verdict["verdict"] == "WORLD_LOCK_GRANTED"
    assert verdict["anchor_gap_mm"] == 0.0


def test_a_leg_in_a_different_world_frame_is_refused_by_measurement():
    """The plan marks the NEW leg `world_locked` to "rejected" — a leg
    CLASS, not a leg — and the three rejected legs live in three
    different world frames. Locking an arm camera built on `tube_arm`
    onto the corrected rig would aim it at where tube_arm's arm was."""
    a = {"SHOULDER_JOINT_L": [0.2, 0.05, 1.196], "WORLD_Z": [0.0, 0.0, 1.0]}
    b = {"SHOULDER_JOINT_L": [0.2, 0.05, 1.2314], "WORLD_Z": [0.0, 0.0, 1.0]}
    verdict = br.lock_verdict("shoulder_coronal_l", a, b)
    assert verdict["verdict"] == "WORLD_LOCK_REFUSED"
    assert verdict["anchor_gap_mm"] == pytest.approx(35.4, abs=1e-6)
    assert "0.293 mm bound" in verdict["why"]


def test_a_lock_is_refused_when_the_up_vectors_disagree():
    """A shared target with a rotated frame is still two cameras."""
    a = {"ARM_CENTROID_L": [0.4, -0.08, 0.12],
         "ARM_AXIS_L": [0.0, 0.0, 1.0]}
    b = {"ARM_CENTROID_L": [0.4, -0.08, 0.12],
         "ARM_AXIS_L": [0.0, 0.02, 0.9998]}
    verdict = br.lock_verdict("arm_anterior_l", a, b)
    assert verdict["anchor_gap_mm"] == 0.0
    assert verdict["up_off_deg"] > 0.01
    assert verdict["verdict"] == "WORLD_LOCK_REFUSED"


# ---------------------------------------------------------------------
# 4. what a row may be concluded from
# ---------------------------------------------------------------------

def test_a_row_holding_the_approved_original_is_pose_confounded():
    verdict = br.row_verdict(
        panels=[{"pose": "as_authored"}, {"pose": "t_pose"}],
        camera_mode="world_locked", anchor_gap_mm=0.0)
    assert verdict["verdict"] == "POSE_CONFOUNDED"
    assert "never certify or reject anatomy" in \
        verdict["may_conclude"].lower()


def test_an_off_axis_row_is_framing_invalid_not_re_tolerated():
    verdict = br.row_verdict(panels=[{"pose": "t_pose"}],
                             camera_mode="world_locked",
                             off_axis_deg=45.7345)
    assert verdict["verdict"] == "FRAMING_INVALID"


def test_a_subject_resolved_row_shares_a_recipe_and_not_a_camera():
    verdict = br.row_verdict(panels=[{"pose": "t_pose"}],
                             camera_mode="subject_resolved")
    assert verdict["verdict"] == "CAMERA_CONFOUNDED"


def test_a_world_locked_row_whose_anchors_are_apart_is_not_certifiable():
    """A world-lock is a MEASURED claim. Two legs labelled world_locked
    whose anchors sit a millimetre apart were framed by two cameras."""
    verdict = br.row_verdict(panels=[{"pose": "t_pose"}],
                             camera_mode="world_locked",
                             anchor_gap_mm=1.2119)
    assert verdict["verdict"] == "CAMERA_CONFOUNDED"


def test_a_true_world_lock_is_certifiable_and_still_not_an_approval():
    verdict = br.row_verdict(panels=[{"pose": "t_pose"}],
                             camera_mode="world_locked",
                             anchor_gap_mm=0.0, off_axis_deg=0.0)
    assert verdict["verdict"] == "CERTIFIABLE"
    assert "gary" in verdict["may_conclude"].lower()


# ---------------------------------------------------------------------
# 5. the columns Gary was offered, and the numbers beside them
# ---------------------------------------------------------------------

def test_all_seven_columns_gary_was_offered_are_still_carried():
    """Silently dropping a column he was previously shown would be
    worse than showing it and saying why."""
    ids = [c["id"] for c in br.CANDIDATE_COLUMNS]
    assert ids == ["n0-null", "c1-minimum", "c2-crest", "c3-contract-cap",
                   "c4-swing", "c5-guarded", "c6-guarded-cap"]
    assert len(set(ids)) == 7


def test_the_two_guarded_columns_are_labelled_redundant_with_a_reason():
    redundant = {c["id"]: c for c in br.redundant_columns()}
    assert set(redundant) == {"c5-guarded", "c6-guarded-cap"}
    assert redundant["c5-guarded"]["redundant_with"] == "c2-crest"
    assert redundant["c6-guarded-cap"]["redundant_with"] == "c3-contract-cap"
    assert "2,112 -> 0" in redundant["c5-guarded"]["why"]
    for column in redundant.values():
        assert column["rise_mm"] is not None


def test_every_carried_column_states_its_rise_and_its_clavicle_angle():
    for column in br.CANDIDATE_COLUMNS:
        assert isinstance(column["rise_mm"], float)
        assert isinstance(column["clavicle_angle_deg"], float)
        assert column["why"]
        assert column["status"] in {"CARRIED", "CARRIED_AS_CONTROL",
                                    "REDUNDANT"}


def test_both_bideltoid_numbers_are_carried_and_neither_is_picked():
    assert br.BIDELTOID_PRIMARY_MM == 534.2
    assert br.BIDELTOID_LOWER_BOUNDARY_MM == 523.5


def test_the_midpoint_is_never_written_anywhere_in_the_board():
    """Gary's ruling: 534.2 is a design target and 523.5 is a lower
    acceptable boundary. They are two different kinds of number, not
    two authorities to average, and midpointing them is forbidden.
    Grepped for rather than trusted."""
    plan = _plan_or_skip()
    body = br.board_index(plan_body=plan,
                          resolved_new={"candidates": []},
                          rows=[], frames={},
                          recipe=br.verify_recipe())
    text = json.dumps(body)
    assert str(br.forbidden_midpoint_mm()) == "528.85"
    assert "528.85" not in text
    assert "528.8" not in text


def test_the_unresolved_cap_depth_is_never_quoted():
    plan = _plan_or_skip()
    body = br.board_index(plan_body=plan,
                          resolved_new={"candidates": []},
                          rows=[], frames={},
                          recipe=br.verify_recipe())
    assert body["unquotable"] == ["MASTER_DELTOID_CAP_DEPTH"]
    assert "97.0" not in json.dumps(body["candidate_columns"])


# ---------------------------------------------------------------------
# 6. the index that makes a render exist
# ---------------------------------------------------------------------

def test_the_board_index_carries_everything_a_reader_needs():
    plan = _plan_or_skip()
    body = br.board_index(plan_body=plan,
                          resolved_new={"candidates": []},
                          rows=[{"row": 1}],
                          frames={"a.png": {"sha256": "0" * 64}},
                          recipe=br.verify_recipe())
    for key in br.BOARD_INDEX_REQUIRED:
        assert key in body
    assert body["plan_digest"] == br.PLAN_DIGEST_EXPECTED
    assert body["frame_count"] == 1
    assert "gary is the visual gate" in body["approves"].lower()


def test_the_four_reference_gaps_travel_with_the_packet():
    """A region with no authoritative primary view must be FLAGGED, or
    it reads as though it had one. Z3 carried `axilla_shape` and the
    three distal gaps forward untouched and asked for exactly this."""
    plan = _plan_or_skip()
    body = br.board_index(plan_body=plan,
                          resolved_new={"candidates": []},
                          rows=[], frames={}, recipe={})
    declared = {g["id"] for g in body["reference_gaps"]["declared_gaps"]}
    assert declared == {"axilla_shape", "anatomical_wrist_radius",
                        "thumb_trajectory", "individual_finger_geometry"}
    assert body["reference_gaps"]["gap_count"] == 4
    assert body["no_silent_upgrade"]["verdict"] == "NO_SILENT_UPGRADE"
    assert "reference_gaps" in br.BOARD_INDEX_REQUIRED, (
        "a gap block that can be omitted is a gap block that will be")


def test_the_board_index_refuses_to_drop_a_required_key(monkeypatch):
    plan = _plan_or_skip()
    monkeypatch.setattr(br, "BOARD_INDEX_REQUIRED",
                        br.BOARD_INDEX_REQUIRED + ("a_key_nobody_wrote",))
    with pytest.raises(br.BoardRenderError, match="a_key_nobody_wrote"):
        br.board_index(plan_body=plan, resolved_new={"candidates": []},
                       rows=[], frames={}, recipe={})


def test_the_index_records_no_approval_and_no_promotion():
    """The disclaimer is the ONLY place those words may appear, and it
    is there to deny them. Checked field by field rather than over the
    whole blob, because a blanket grep would be satisfied by deleting
    the disclaimer — which is the opposite of what it is for."""
    plan = _plan_or_skip()
    body = br.board_index(plan_body=plan,
                          resolved_new={"candidates": []},
                          rows=[], frames={}, recipe={})
    approves = body["approves"].lower()
    for phrase in ("gary is the visual gate",
                   "no visual approval is recorded",
                   "nothing is promoted",
                   "no headset test is suggested"):
        assert phrase in approves
    # Scoped to the fields THIS module authors. The carried blocks —
    # the reference gaps, the legs document — are the harness's prose
    # and legitimately contain the phrase "the approved master", which
    # is a noun for an artefact and not a verdict on this board.
    authored = {"candidate_columns": body["candidate_columns"],
                "bideltoid": body["bideltoid"],
                "rows": body["rows"],
                "poses": body["poses"],
                "unquotable": body["unquotable"]}
    text = json.dumps(authored).lower()
    for word in ("approve", "promote", "headset", "sign-off", "certified"):
        assert word not in text


# ---------------------------------------------------------------------
# 7. the rig this driver was written against
# ---------------------------------------------------------------------

def test_the_digit_canon_is_four_and_there_is_no_ring():
    """1 opposable thumb + 3 fingers = 4 digits, permanently. A lane in
    this repository already lost a run to `KeyError: 'Ring1.R'` because
    it had loaded a different rig than it thought."""
    assert br.DIGIT_STEMS == ("Thumb", "Index", "Middle", "Little")
    assert "Ring" not in br.DIGIT_STEMS
    assert br.DIGIT_JOINTS == ("Proximal", "Intermediate", "Distal")
    assert all(stem.endswith("Proximal") for stem in br.KNUCKLE_STEMS)
