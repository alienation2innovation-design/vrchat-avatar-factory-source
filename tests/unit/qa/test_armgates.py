"""The negative regression fixture for the biceps hinge.

THE FIXTURE IS THE COMMITTED EVIDENCE OF THE BUILD GARY WORE. Not a
number typed into this file, and not a synthetic arm: the three
documents under `docs/r14/evidence/z28-arm-divergence/` measured
`lord-z:Windows:LOCAL_BUILD_TEST:7f33522a3c39:9f1c0b4652b4` -- the
candidate he put on a Quest 3 through PCVR and rejected -- and every
assertion below is those documents run through the gates that should
have refused them.

That matters because the whole defect was a PASS. Every gate the factory
owned was green on this build; `factory/motion/gates.py` declares 43
library gates and not one of them is visual, and the one gate that does
speak to the elbow, `elbow_fraction`, has carried
`fails_on={"pc_frozen": 0.406}` all along. A test that asserted "a
correct arm passes" would have passed just as happily on the day the
arms were wrong. So the primary assertions here are REFUSALS, and the
fixture's job is to keep being refused.

Most of these numbers therefore have a physical referent:

  47.11 mm   how far the armature elbow sits from the subject's own
             visible elbow waist, Left. Against a 12.0 mm band half
             width that is 3.93x tolerance.
  52.51 mm   how far inside the biceps the skin hinges, worst of three
             pure flexion poses on both sides.
  8          governed arm joints with no recorded source provenance --
             `g0_measure.py` placed them at a literal 0.5 of an |X|
             span and wrote nothing down.
  0.32826    what the Left biceps radius collapses to at 90 degrees.
  1.44389    what the forearm stretches to on a 75 degree roll.
  0.000000   how exactly the two arm chains mirror, over surface elbows
             4 mm apart.

THE POSITIVE CONTROL IS SYNTHETIC AND SAYS SO. Phase 2 has not run, so
no corrected candidate exists to assert a PASS from. `_corrected()`
builds the facts a corrected arm WOULD produce and is labelled a
placeholder in the name and the docstring, to be replaced by the real
corrected candidate's measured facts rather than deleted. Its purpose is
narrow: to prove the gates are capable of passing at all, because a gate
that can only fail is not a gate.
"""

import copy
import json
import pathlib

import pytest

from factory.motion import gates as library
from factory.qa import armgates as ag

EVIDENCE = (pathlib.Path(__file__).resolve().parents[3]
            / "docs" / "r14" / "evidence" / "z28-arm-divergence")

#: The candidate Gary wore and rejected.
WORN_CANDIDATE = ("7f33522a3c39dc79cce999443ac8ba5dff86516263"
                  "aa6b5595b4a53537b0e0ed")


def _load(name):
    path = EVIDENCE / name
    if not path.exists():                                # pragma: no cover
        pytest.skip("the committed arm evidence is missing: %s" % path)
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def worn():
    """The measured facts of the build Gary rejected.

    `rig={}` is not a shortcut. The rig that produced this candidate
    recorded NO joint provenance at all, and an empty provenance map is
    the faithful transcription of that -- which is why
    `count_generic_joints` treats silence as generic and this fixture
    reports all eight.
    """
    board = _load("arm-deformation-board.json")
    assert board["subject"]["sha256"] == WORN_CANDIDATE, (
        "this fixture is bound to the candidate Gary physically tested; "
        "if the evidence was regenerated from a different subject the "
        "fixture must be re-derived, not re-pointed")
    return ag.facts(
        compare=_load("arm-profile-compare.json"),
        board=board,
        landmarks=_load("source-arm-landmarks.json"),
        rig={},
        subject="second")


def _verdicts(facts):
    return {row["gate"]: row["status"] for row in ag.evaluate(facts)}


# =====================================================================
# THE REFUSALS
# =====================================================================

def test_the_worn_candidate_is_refused(worn):
    """The headline: the build Gary rejected must not pass these gates.

    Six of the nine refuse it outright. The other three are not
    exonerations -- see the two tests below.
    """
    verdicts = _verdicts(worn)
    failed = sorted(name for name, status in verdicts.items()
                    if status == "FAIL")
    assert failed == [
        "arm_deformation_stretch",
        "arm_deformation_volume",
        "arm_elbow_agrees_with_source",
        "arm_forearm_starts_at_the_elbow",
        "arm_joints_are_source_measured",
        "arm_sides_independently_measured",
    ]
    assert "PASS" != verdicts["arm_unity_bind_matches_blender"]


def test_the_elbow_disagreement_uses_the_subjects_own_band(worn):
    """Gate 1, and the reason it carries no millimetre threshold.

    47.11 mm is meaningless until it is divided by how sharply THIS
    arm's elbow is defined. The subject's own half-millimetre band is
    24 mm wide on the Left, so the tolerance is 12 mm and the ratio is
    3.93. A gate written as "the elbow must be within 15 mm" would have
    convicted a sharp-elbowed character and acquitted a soft one for
    reasons that have nothing to do with its rig.
    """
    facts = worn["arms_source"]
    assert facts["elbow_disagreement_mm"] == pytest.approx(47.11)
    assert facts["elbow_tolerance_mm"] == pytest.approx(12.0)
    assert facts["elbow_disagreement_over_tolerance"] == pytest.approx(
        3.9258, abs=1e-4)

    left = facts["sides"]["Left"]
    assert left["surface_elbow_along_mm"] == pytest.approx(216.0)
    assert left["bone_elbow_along_mm"] == pytest.approx(168.89)

    # AND BOTH SIDES FAIL, on different tolerances. The Right's band is
    # 22 mm wide, so its smaller 43.11 mm disagreement lands at nearly
    # the same ratio.
    right = facts["sides"]["Right"]
    assert right["tolerance_mm"] == pytest.approx(11.0)
    assert right["disagreement_over_tolerance"] == pytest.approx(
        3.9191, abs=1e-4)


def test_the_hinge_is_inside_the_biceps_in_every_pure_flexion_pose(worn):
    """Gate 2. This is Gary's sentence, in millimetres.

    Six measurements -- three flexion angles, two sides -- and all six
    put the skin's hinge between 43.7 mm and 52.5 mm PROXIMAL of the
    avatar's own visible elbow band. It moves less than 1 mm between
    90 and 120 degrees, so it is a fixed property of the rig and not an
    artefact of one pose.
    """
    deform = worn["arms_deformation"]
    assert deform["hinge_proximal_of_elbow_band_mm"] == pytest.approx(
        52.506, abs=1e-3)

    rows = [row
            for side in ("Left", "Right")
            for row in deform["hinges"][side].values()]
    assert len(rows) == 6
    assert all(row["proximal_of_band_mm"] > 40.0 for row in rows)


def test_the_mixed_pose_is_not_read_as_a_hinge(worn):
    """`horizontal_flex90` is counted as flexion and not as a joint.

    It raises the arm AND bends it, and this subject has a SEPARATE
    collapse band near the chord origin, so its deformation centroid is
    a weighted mean of two defects that sit 150 mm apart. Reading it as
    a hinge location more than doubles the measured intrusion -- 111.57
    mm rather than 52.51 -- and attributes the shoulder's collapse to
    the elbow. It still counts toward "was this actually posed".
    """
    assert "horizontal_flex90" in ag.FLEXION_POSES
    assert "horizontal_flex90" not in ag.HINGE_POSES
    assert worn["arms_deformation"]["flexion_poses_measured"] == 4
    for side in ("Left", "Right"):
        assert set(worn["arms_deformation"]["hinges"][side]) == set(
            ag.HINGE_POSES)


def test_the_joints_have_no_recorded_source_provenance(worn):
    """Gate 3, and why SILENCE is the failing case.

    All eight governed joints are generic because the rig that placed
    them recorded nothing. A reader that treated a missing entry as
    "probably measured" would have cleared exactly this build. The
    elbow in question came from a literal 0.5 in
    `blender_scripts/authoring/lb_rig/g0_measure.py`.
    """
    assert worn["arms_source"]["generic_fraction_joints"] == 8
    assert worn["arms_source"]["joint_provenance"] == {}
    assert len(ag.GOVERNED_JOINTS) == 8


@pytest.mark.parametrize("provenance,expected", [
    ({}, 8),
    ({name: ag.SOURCE_MEASURED for name in ag.GOVERNED_JOINTS}, 0),
    ({name: "mirrored_from_left" for name in ag.GOVERNED_JOINTS}, 8),
    ({name: "generic_humanoid_fraction" for name in ag.GOVERNED_JOINTS}, 8),
    ({name: "borrowed_from_hand" for name in ag.GOVERNED_JOINTS}, 8),
])
def test_only_source_measured_clears_the_provenance_count(provenance,
                                                          expected):
    """Every other way of arriving at a joint counts against the rig.

    Named individually because each one is a thing that actually
    happened in this repository: the Left thumb was SUBSTITUTED at
    49.34 mm from the other digits and then MIRRORED onto the Right,
    and nothing refused it.
    """
    assert ag.count_generic_joints(
        {"joint_provenance": provenance}) == expected


def test_approved_protected_clears_only_a_hand_and_only_when_cited():
    """Gary's 2026-09-14 exception, exactly as narrow as he made it.

    An approved Hand may be recorded and protected instead of measured.
    The value clears the count only on a Hand joint, and only when the
    record carries the PASS it rests on; the same word on an elbow, or
    on a Hand with no citation, is generic.
    """
    cited = {"joint_provenance_citation": {ag.APPROVED_PROTECTED: {
        "candidate_id": "lord-z:Windows:LOCAL_BUILD_TEST:7f33522a3c39:9f1c0b4652b4",
        "human_test_result": "PASS"}}}
    measured = {name: ag.SOURCE_MEASURED for name in ag.GOVERNED_JOINTS}
    hands = dict(measured, LeftHand=ag.APPROVED_PROTECTED,
                 RightHand=ag.APPROVED_PROTECTED)
    assert ag.count_generic_joints(dict(cited, joint_provenance=hands)) == 0
    assert ag.count_generic_joints({"joint_provenance": hands}) == 2
    elbows = dict(measured, LeftLowerArm=ag.APPROVED_PROTECTED)
    assert ag.count_generic_joints(dict(cited, joint_provenance=elbows)) == 1
    not_applied = dict(measured, LeftUpperArm="source_measured_not_applied")
    assert ag.count_generic_joints(dict(cited, joint_provenance=not_applied)) == 1


def test_the_hinge_is_read_from_rotation_when_the_board_carries_it():
    """And from the strain centroid only when it does not.

    On a rig with an elbow-support bone the strain centroid drifts
    proximal of a hinge that did not move; the rotation transition
    midpoint is what the gate's sentence describes. A board without the
    rotation field -- every board before this one -- still reads.
    """
    def board(profile):
        return {"poses": {"flex90": {"sides": {"Left": {
            "upper": {"min": 0.9, "max": 1.1}, "lower": {"min": 0.9, "max": 1.1},
            "profile": profile}}}}, "renders": [], "cameras": {}}
    bands = {"Left": (206.0, 230.0)}
    old = ag.deformation_facts(board({"deformation_centroid_mm": 190.0}), bands=bands)
    assert old["hinges"]["Left"]["flex90"]["hinge_estimator"] == "strain centroid"
    assert old["hinge_proximal_of_elbow_band_mm"] == 16.0
    new = ag.deformation_facts(board({"deformation_centroid_mm": 190.0,
                                      "rotation_hinge_mm": 218.0}), bands=bands)
    assert new["hinges"]["Left"]["flex90"]["hinge_estimator"] == "rotation transition midpoint"
    assert new["hinges"]["Left"]["flex90"]["strain_centroid_mm"] == 190.0
    assert new["hinge_proximal_of_elbow_band_mm"] == -12.0


def test_the_elbow_is_measured_against_the_subjects_own_band_when_present():
    """The gate says "within the subject's measured elbow waist band".

    With a band on the profile, the reference is the band's centre and
    the tolerance its half-width; without one, the argmin against the
    source landmark's half-width, as before.
    """
    def compare(waist):
        return {"sides": {"Left": {"axis": {"bone_elbow_along_mm": 224.0},
                                   "second": {"elbow_waist": waist}}},
                "inputs": {"second": {"step_mm": 4.0}}}
    landmarks = {"Left": {"elbow_waist": {"along_mm": 218.0,
                                          "half_mm_band": [206.0, 230.0]}}}
    argmin = ag.source_facts(compare({"along_mm": 212.0}), landmarks=landmarks)
    assert argmin["sides"]["Left"]["reading"].startswith("argmin")
    assert argmin["sides"]["Left"]["disagreement_mm"] == 12.0
    assert argmin["sides"]["Left"]["tolerance_mm"] == 12.0
    banded = ag.source_facts(compare({"along_mm": 212.0,
                                      "half_mm_band": [208.0, 244.0]}),
                             landmarks=landmarks)
    assert banded["sides"]["Left"]["reading"].startswith("subject")
    assert banded["sides"]["Left"]["surface_reference_mm"] == 226.0
    assert banded["sides"]["Left"]["disagreement_mm"] == 2.0
    assert banded["sides"]["Left"]["tolerance_mm"] == 18.0
    assert banded["sides"]["Left"]["surface_elbow_along_mm"] == 212.0


def test_the_arm_collapses_and_stretches_past_the_heatmap_bounds(worn):
    """Gates 4 and 5 -- two defects, not one.

    0.32826 is a 67% radius loss inside the LEFT biceps at 90 degrees
    of flexion, and it is the elbow. 1.44389 is a 44% stretch on a
    75 degree forearm roll, it appears bilaterally, and it is NOT the
    elbow -- it is candy-wrapper twist and it is a third defect that
    nothing in Phase 2 items 1 to 4 addresses.
    """
    deform = worn["arms_deformation"]
    assert deform["worst_collapse_ratio"] == pytest.approx(0.32826)
    assert deform["worst_stretch_ratio"] == pytest.approx(1.44389)
    assert deform["worst_collapse_ratio"] < ag.COLLAPSE_FLOOR
    assert deform["worst_stretch_ratio"] > ag.STRETCH_CEILING


def test_the_rest_pose_cannot_contribute_to_the_extremes(worn):
    """The heat pass's control may not flatter the subject.

    `neutral` is exactly 1.0 at every vertex by construction -- that is
    what makes it a usable control, and it is why a uniform-white
    neutral frame is committed. Letting it into the collapse and
    stretch extremes would move every subject toward 1.0 by exactly the
    amount it is a tautology.
    """
    board = _load("arm-deformation-board.json")
    neutral = board["poses"]["neutral"]["sides"]["Left"]["upper"]
    assert neutral["min"] == pytest.approx(1.0)
    assert neutral["max"] == pytest.approx(1.0)

    only_rest = copy.deepcopy(board)
    only_rest["poses"] = {"neutral": board["poses"]["neutral"]}
    facts = ag.deformation_facts(only_rest)
    assert "worst_collapse_ratio" not in facts, (
        "a report containing nothing but the rest pose has measured no "
        "deformation, and must not report a perfect one")
    assert facts["flexion_poses_measured"] == 0


def test_a_bit_exact_mirror_over_an_asymmetric_surface_is_refused(worn):
    """Gate 6, and the conjunction it rests on.

    The armature mirrors to 0.000000000 mm at every arm joint while the
    two surface elbows sit 4 mm apart -- one mirrored placement cannot
    be correct for both sides. The skin is not symmetric either: 2,103
    upper-arm vertices on the Left against 1,929 on the Right, and at
    90 degrees the Left collapses to 0.32826 against the Right's
    0.53874, 21 points apart on a bit-identical skeleton.
    """
    facts = worn["arms_source"]
    assert facts["joint_mirror_residual_mm"] == pytest.approx(0.0, abs=1e-9)
    assert facts["surface_bilateral_difference_mm"] == pytest.approx(4.0)
    assert facts["surface_measurement_step_mm"] == pytest.approx(4.0)
    assert _verdicts(worn)["arm_sides_independently_measured"] == "FAIL"


def test_neither_half_of_the_mirror_test_convicts_alone(worn):
    """A symmetric character may have a symmetric rig.

    The gate fires on the CONJUNCTION. An exact mirror over a surface
    that is also symmetric is correct, and an asymmetric surface under
    a rig that was independently fitted is correct too. Convicting on
    either alone would refuse well-built avatars, and a gate that
    refuses good work gets switched off.
    """
    symmetric = copy.deepcopy(worn)
    symmetric["arms_source"]["surface_bilateral_difference_mm"] = 0.0
    assert _verdicts(symmetric)["arm_sides_independently_measured"] == "PASS"

    fitted = copy.deepcopy(worn)
    fitted["arms_source"]["joint_mirror_residual_mm"] = 6.0
    assert _verdicts(fitted)["arm_sides_independently_measured"] == "PASS"


def test_the_mirror_test_cannot_convict_on_its_own_measurement_noise(worn):
    """And the floor is the probe's own station spacing.

    A bilateral difference below the step at which the surface was
    sampled is not evidence of asymmetry; it is the grid. The same
    number bounds both halves, so the gate cannot convict a rig on
    noise the instrument produced.
    """
    noise = copy.deepcopy(worn)
    noise["arms_source"]["surface_bilateral_difference_mm"] = 3.99
    assert _verdicts(noise)["arm_sides_independently_measured"] == "PASS"


def test_unity_is_unmeasured_and_unmeasured_is_not_pass(worn):
    """Gate 7. The comparison has not been made, and the gate says so.

    The shipped Unity assemble report records no bone positions at all,
    so there is nothing to compare the verified Blender/FBX values
    against. UNMEASURED is the honest verdict and it is not a PASS --
    which is the entire reason this library has four verdicts.
    """
    row = next(r for r in ag.evaluate(worn)
               if r["gate"] == "arm_unity_bind_matches_blender")
    assert row["status"] == "UNMEASURED"
    assert row["missing"] == ["arms_unity.worst_bone_position_delta_mm"]

    measured = ag.facts(unity={"bones": {
        "LeftLowerArm": {"position_delta_mm": 0.000132},
        "RightLowerArm": {"position_delta_mm": -0.000101}}})
    assert measured["arms_unity"]["bones_compared"] == 2
    assert measured["arms_unity"]["worst_bone_position_delta_mm"] == (
        pytest.approx(0.000132))


# =====================================================================
# THE TWO GATES THAT REFUSE A REPORT RATHER THAN AN AVATAR
# =====================================================================

def test_a_static_geometry_report_is_refused_as_a_deformation_verdict(worn):
    """Gate 8. This is how the arms passed 43 gates while looking wrong.

    A REST-POSE MEASUREMENT CANNOT SEE A DEFORMATION DEFECT. No
    quantity of static geometry checks substitutes for one posed one,
    so a report with no flexion in it fails rather than staying silent.
    """
    assert _verdicts(worn)["arm_deformation_actually_posed"] == "PASS"

    static = copy.deepcopy(worn)
    static["arms_deformation"]["flexion_poses_measured"] = 0
    assert _verdicts(static)["arm_deformation_actually_posed"] == "FAIL"

    two = copy.deepcopy(worn)
    two["arms_deformation"]["flexion_poses_measured"] = 2
    assert _verdicts(two)["arm_deformation_actually_posed"] == "FAIL"
    assert ag.MIN_FLEXION_POSES == 3


def test_a_numeric_pass_without_matched_renders_is_refused(worn):
    """Gate 9, both halves.

    Frames are not enough: frames from cameras that moved between
    subjects are a before and an after of two different photographs.
    The board derives its cameras from the REST arm and holds them for
    every pose, pass and subject, which is what makes the pairs
    comparable at all.
    """
    assert worn["arms_deformation"]["matched_render_frames"] == 270
    assert worn["arms_deformation"]["render_cameras_matched"] is True
    assert _verdicts(worn)["arm_deformation_rendered"] == "PASS"

    for key, value in (("matched_render_frames", 0),
                       ("render_cameras_matched", False)):
        broken = copy.deepcopy(worn)
        broken["arms_deformation"][key] = value
        assert _verdicts(broken)["arm_deformation_rendered"] == "FAIL"


def test_a_board_with_no_renders_reports_zero_rather_than_nothing():
    """"We looked and found none" is not "we did not look".

    An absent document leaves its facts absent and the gate reads
    UNMEASURED. A document that IS supplied and contains no frames
    produces a 0 that FAILS, because that report made a claim.
    """
    board = _load("arm-deformation-board.json")
    stripped = copy.deepcopy(board)
    stripped["renders"] = []
    facts = ag.deformation_facts(stripped)
    assert facts["matched_render_frames"] == 0
    assert facts["render_cameras_matched"] is False

    absent = ag.facts(compare=_load("arm-profile-compare.json"))
    row = next(r for r in ag.evaluate(absent)
               if r["gate"] == "arm_deformation_rendered")
    assert row["status"] == "UNMEASURED"


# =====================================================================
# THE POSITIVE CONTROL
# =====================================================================

def _corrected_placeholder(worn):
    """SYNTHETIC. A stand-in until Phase 2 produces a real candidate.

    These are not measurements of anything. They are the facts a
    corrected arm would report, built by editing the worn candidate's
    own facts so that the structure under test is identical and only
    the values differ. WHEN THE CORRECTED CANDIDATE EXISTS, replace this
    function with its measured facts -- do not delete the test, and do
    not relax a gate to make the real candidate fit.
    """
    facts = copy.deepcopy(worn)
    source = facts["arms_source"]
    # the bone elbow now sits inside each side's own measured band,
    # independently: Left 216.0 +- 12.0, Right 212.0 +- 11.0
    source["elbow_disagreement_mm"] = 3.4
    source["elbow_tolerance_mm"] = 11.0
    source["elbow_disagreement_over_tolerance"] = 0.3091
    source["joint_mirror_residual_mm"] = 4.0
    source["generic_fraction_joints"] = 0
    source["joint_provenance"] = {name: ag.SOURCE_MEASURED
                                  for name in ag.GOVERNED_JOINTS}
    deform = facts["arms_deformation"]
    deform["hinge_proximal_of_elbow_band_mm"] = -2.5
    deform["worst_collapse_ratio"] = 0.86
    deform["worst_stretch_ratio"] = 1.14
    # the region percentiles and the hard counts the 2026-09-15 gates read
    deform["p01_collapse_ratio"] = 0.88
    deform["p99_stretch_ratio_to_90"] = 1.12
    deform["p99_stretch_ratio_full_flexion"] = 1.30
    deform["flipped_faces_over_rest"] = 0
    deform["torn_edges"] = 0
    deform["self_intersecting_pairs_over_rest"] = 0
    facts["arms_unity"] = {"bones_compared": 8,
                           "worst_bone_position_delta_mm": 0.000132,
                           # the corrective proof (2026-09-15): what Unity's own
                           # bake measured on 3.9.3 -- weights 1e-5, distance 0.0,
                           # skin 0.0609 mm -- rounded, and labelled synthetic like
                           # the rest of this placeholder
                           "corrective_animator_weight_mismatch": 0.00001,
                           "corrective_contact_distance_difference_mm": 0.0,
                           "corrective_skin_max_mm": 0.061,
                           "corrective_skin_p99_mm": 0.005}
    return facts


#: The three hard refusals (Gary, 2026-09-15): a board that predates the
#: fold / tear / crossing counts cannot answer them, and UNMEASURED is
#: the only honest reading of a count that was never taken.
HARD_GATES = ["arm_no_folded_faces", "arm_no_self_intersection", "arm_no_torn_edges"]
#: and the corrective proof, which a rig that declares no correctives
#: cannot answer either: UNMEASURED there is the honest reading
UNMEASURED_ON_OLD_EVIDENCE = sorted(HARD_GATES + ["arm_correctives_drive_in_unity"])


def test_the_gates_can_pass_a_corrected_arm(worn):
    """A gate that can only fail is not a gate.

    The old candidate must fail and the corrected candidate must pass.
    The first half is measured; this half is synthetic and labelled so.
    """
    verdicts = _verdicts(_corrected_placeholder(worn))
    assert set(verdicts.values()) == {"PASS"}, verdicts


def test_the_positive_control_is_marked_as_synthetic():
    """So it cannot quietly become the evidence that the arms are fixed.

    A placeholder that stops announcing itself is how a fixture turns
    into a claim. This asserts the label is still attached.
    """
    assert "SYNTHETIC" in _corrected_placeholder.__doc__
    assert "not measurements" in _corrected_placeholder.__doc__
    assert _corrected_placeholder.__name__.endswith("_placeholder")


# =====================================================================
# THE CORRECTED CANDIDATE -- MEASURED, NOT SYNTHETIC
# =====================================================================

CORRECTED = EVIDENCE / "corrected-4976a20e"

#: The candidate `lord_z_arm_joint_correction` produced from the worn
#: one: both elbow joints moved to the source's own elbow-waist section
#: centroid, independently per side, and the arm mass re-split along
#: the source centreline. Nothing else in the file changed.
CORRECTED_CANDIDATE = ("4976a20e258e2fbc8b8e08ed8ec09ce987d0ba60"
                       "4e325e18f3891cb8626d4ef2")


def _load_corrected(name):
    path = CORRECTED / name
    if not path.exists():                                # pragma: no cover
        pytest.skip("the committed corrected-candidate evidence is "
                    "missing: %s" % path)
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corrected():
    """The measured facts of the corrected candidate.

    Assembled here from the five committed instruments, the same way
    `worn` is, so the two fixtures differ in their SUBJECT and in
    nothing else. The rig document is the correction stage's own
    report, which records `joint_provenance` for exactly the two joints
    it placed and names the six it inherited unmeasured.
    """
    board = _load_corrected("arm-deformation.json")
    assert board["subject"]["sha256"] == CORRECTED_CANDIDATE
    assert board["cameras_from"]["subject"]["sha256"] == WORN_CANDIDATE, (
        "the AFTER board must have been rendered through the BEFORE "
        "board's cameras, or the pair is not matched")
    return ag.facts(
        compare=_load_corrected("arm-profile-compare.json"),
        board=board,
        landmarks=_load("source-arm-landmarks.json"),
        rig=_load_corrected("arm_joint_correction.json"),
        unity=_load_corrected("arm-unity-bind.json"),
        subject="second")


def test_the_corrected_candidate_hinges_at_the_elbow(worn, corrected):
    """The gate that encodes what Gary reported flips FAIL -> PASS.

    On the worn candidate the deformation centroid of every pure
    flexion pose sat 43.7-52.5 mm proximal of the elbow waist band, on
    both sides. On the corrected one it sits INSIDE the band in all
    three poses on both sides -- 11.4 to 13.8 mm past the band's
    proximal edge, which is negative intrusion.
    """
    assert _verdicts(worn)["arm_forearm_starts_at_the_elbow"] == "FAIL"
    assert _verdicts(corrected)["arm_forearm_starts_at_the_elbow"] == "PASS"
    hinges = corrected["arms_deformation"]["hinges"]
    for side in ("Left", "Right"):
        for pose in ag.HINGE_POSES:
            row = hinges[side][pose]
            lo, hi = row["elbow_band_mm"]
            assert lo <= row["hinge_along_mm"] <= hi, (side, pose, row)
    assert corrected["arms_deformation"]["hinge_proximal_of_elbow_band_mm"] < 0


def test_the_corrected_sides_are_no_longer_a_mirror(worn, corrected):
    """4.4786 mm of mirror residual over surfaces 4 mm apart: the two
    elbows were placed from two measurements, not one reflected."""
    assert _verdicts(worn)["arm_sides_independently_measured"] == "FAIL"
    assert _verdicts(corrected)["arm_sides_independently_measured"] == "PASS"
    assert corrected["arms_source"]["joint_mirror_residual_mm"] == pytest.approx(4.4786, abs=1e-3)


def test_unity_imported_the_corrected_skeleton(worn, corrected):
    """Gate 6 goes from UNMEASURED to PASS because the bridge now
    records bone positions and the comparison was made: eight bones,
    worst 0.0008 mm against the FBX bind Unity was handed."""
    assert _verdicts(worn)["arm_unity_bind_matches_blender"] == "UNMEASURED"
    assert _verdicts(corrected)["arm_unity_bind_matches_blender"] == "PASS"
    unity = corrected["arms_unity"]
    assert unity["bones_compared"] == 8
    assert unity["worst_bone_position_delta_mm"] < ag.BIND_TOLERANCE_MM


def test_the_corrected_candidate_does_not_pass_every_gate_and_says_so(corrected):
    """No gate was relaxed to fit the real candidate. These four still
    refuse it, for reasons recorded in FINDINGS section 14:

      * the elbow disagreement on the RIGHT is 12.09 mm against an
        11.0 mm tolerance -- the candidate-side profile detector reads
        the proximal member of a double waist (212) while the joint sits
        on the source landmark (224); the Left passes at 0.17;
      * six joints (shoulders, upper arms, hands) are still recorded
        as inherited without source provenance -- the stage only
        measured the two it placed;
      * the single-vertex collapse (0.389 at 120 degrees, inside the
        fold) and stretch (2.06 on a 75 degree forearm roll, the
        candy-wrapper twist now concentrated at the joint) exceed the
        heatmap bounds. Both are LBS limits of a localised hinge on a
        13 mm mesh and neither is the defect Gary reported.

    If any of these flips to PASS, this test must be updated with the
    measurement that did it -- not by loosening the gate.
    """
    verdicts = _verdicts(corrected)
    failed = sorted(name for name, status in verdicts.items()
                    if status == "FAIL")
    assert failed == [
        "arm_deformation_stretch",
        "arm_deformation_volume",
        "arm_elbow_agrees_with_source",
        "arm_joints_are_source_measured",
    ]
    # the 4976a20e board predates the fold / tear / crossing counts, so
    # the three hard refusals cannot read it -- UNMEASURED, not PASS
    assert sorted(name for name, status in verdicts.items() if status == "UNMEASURED") == UNMEASURED_ON_OLD_EVIDENCE
    source = corrected["arms_source"]
    assert source["sides"]["Left"]["disagreement_over_tolerance"] < 1.0
    assert source["sides"]["Right"]["disagreement_over_tolerance"] == pytest.approx(1.0988, abs=1e-3)
    assert source["generic_fraction_joints"] == 6
    assert source["joint_provenance"] == {"LeftLowerArm": ag.SOURCE_MEASURED,
                                          "RightLowerArm": ag.SOURCE_MEASURED}


def test_the_correction_improved_what_it_touched_and_nothing_else(worn, corrected):
    """The biceps stopped deforming, the shoulder did not change.

    The worst collapse moved from 0.328 (inside the biceps at 90
    degrees) to 0.389 (inside the elbow fold at 120), and the hinge
    centroids moved 55-65 mm distally. The `horizontal` and
    `shoulder_elevation` extremes are unchanged to the third decimal,
    because the stage did not touch the shoulder and this proves it.
    """
    assert corrected["arms_deformation"]["worst_collapse_ratio"] > worn["arms_deformation"]["worst_collapse_ratio"]
    for side in ("Left", "Right"):
        for pose in ag.HINGE_POSES:
            before = worn["arms_deformation"]["hinges"][side][pose]["hinge_along_mm"]
            after = corrected["arms_deformation"]["hinges"][side][pose]["hinge_along_mm"]
            assert 50.0 < after - before < 70.0, (side, pose, before, after)
    before_board = _load("arm-deformation-board.json")
    after_board = _load_corrected("arm-deformation.json")
    for pose in ("horizontal", "shoulder_elevation"):
        for side in ("Left", "Right"):
            b = before_board["poses"][pose]["sides"][side]["upper"]["min"]
            a = after_board["poses"][pose]["sides"][side]["upper"]["min"]
            assert a == pytest.approx(b, abs=0.005), (pose, side, b, a)


# =====================================================================
# THE AUTHORED CANDIDATE -- helper bones, twist, source-measured shoulders
# =====================================================================

AUTHORED = EVIDENCE / "corrected-c84108c4"
AUTHORED_CANDIDATE = ("c84108c4c4d094b0a60ee3870a08709bcd9b2834"
                      "c4e73fb7512d3b3ba2db1e11")


def _load_authored(name):
    path = AUTHORED / name
    if not path.exists():                                # pragma: no cover
        pytest.skip("the committed authored-candidate evidence is "
                    "missing: %s" % path)
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def authored():
    """`lord_z_arm_deformation` on the shoulder-corrected candidate."""
    board = _load_authored("arm-deformation.json")
    assert board["subject"]["sha256"] == AUTHORED_CANDIDATE
    assert board["cameras_from"]["subject"]["sha256"] == WORN_CANDIDATE
    assert board["helper_bones_present"]["Left"] == [
        "LeftElbowSupport", "LeftLowerArmTwist"]
    return ag.facts(
        compare=_load_authored("arm-profile-compare.json"),
        board=board,
        landmarks=_load("source-arm-landmarks.json"),
        rig=_load_authored("arm_deformation.json"),
        unity=_load_authored("arm-unity-bind.json"),
        subject="second")


def test_the_authored_candidate_agrees_with_its_own_elbow_band(authored):
    """Gate 1 under band semantics: the joint sits at the centre of the
    Left band to 0.09 mm and 5.9 mm from the centre of the Right's,
    which is flat over 52 mm."""
    src = authored["arms_source"]
    assert src["sides"]["Left"]["reading"].startswith("subject")
    assert src["sides"]["Left"]["disagreement_over_tolerance"] < 0.05
    assert src["sides"]["Right"]["disagreement_over_tolerance"] < 0.3
    assert _verdicts(authored)["arm_elbow_agrees_with_source"] == "PASS"


def test_unity_holds_the_helper_bones_too(authored):
    unity = authored["arms_unity"]
    assert unity["bones_compared"] == 12
    assert unity["worst_bone_position_delta_mm"] < ag.BIND_TOLERANCE_MM
    assert _verdicts(authored)["arm_unity_bind_matches_blender"] == "PASS"


def test_the_authored_candidate_names_its_four_refusals(authored):
    """No gate was relaxed. What still refuses, and why (FINDINGS 15):

      * gate 2: the rotation hinge reads 203.8 / 204.5-205.2 against
        bands starting at 206 / 210 -- the chord ruler projects the
        elbow ring's dense inner-crease vertices ~11 mm proximal; the
        joints sit at 218.1 / 224.1, inside both bands;
      * gate 3: the two UpperArm heads are `source_measured_not_applied`
        -- measured 59 mm from the humeral centre, not moved because the
        shoulder weights are not authored around that centre yet;
      * gates 4 and 5: 0.519 and 1.680, the fold at 120 degrees and the
        Left forearm on a 75 degree hand twist; 15.1 gives the
        arithmetic for why no blend narrower than the whole arm reaches
        1.30 / 0.70 at those angles.
    """
    verdicts = _verdicts(authored)
    failed = sorted(name for name, status in verdicts.items()
                    if status == "FAIL")
    assert failed == [
        "arm_deformation_stretch",
        "arm_deformation_volume",
        "arm_forearm_starts_at_the_elbow",
        "arm_joints_are_source_measured",
    ]
    assert sorted(name for name, status in verdicts.items() if status == "UNMEASURED") == UNMEASURED_ON_OLD_EVIDENCE
    hinges = authored["arms_deformation"]["hinges"]
    for side in ("Left", "Right"):
        for pose in ag.HINGE_POSES:
            row = hinges[side][pose]
            assert row["hinge_estimator"] == "rotation transition midpoint"
            assert 0 < row["proximal_of_band_mm"] < 6.0, (side, pose, row)
    src = authored["arms_source"]
    assert src["generic_fraction_joints"] == 2
    assert src["joint_provenance"]["LeftUpperArm"] == "source_measured_not_applied"
    assert src["joint_provenance"]["LeftHand"] == ag.APPROVED_PROTECTED
    assert src["joint_provenance"]["LeftShoulder"] == ag.SOURCE_MEASURED
    assert authored["arms_deformation"]["worst_collapse_ratio"] == pytest.approx(0.51884, abs=1e-4)
    assert authored["arms_deformation"]["worst_stretch_ratio"] == pytest.approx(1.6797, abs=1e-3)


def test_authoring_improved_every_flexion_extreme_over_the_joint_only_candidate(corrected, authored):
    """Both bounds move the right way at 45, 90 and 120 on both sides
    -- collapse up, stretch down -- and the shoulder poses are unchanged
    to the third decimal, because the stage did not touch them."""
    before = _load_corrected("arm-deformation.json")["poses"]
    after = _load_authored("arm-deformation.json")["poses"]
    for pose in ("flex45", "flex90", "flex120"):
        for side in ("Left", "Right"):
            b = before[pose]["sides"][side]
            a = after[pose]["sides"][side]
            b_lo = min(b["upper"]["min"], b["lower"]["min"])
            a_lo = min(a["upper"]["min"], a["lower"]["min"])
            b_hi = max(b["upper"]["max"], b["lower"]["max"])
            a_hi = max(a["upper"]["max"], a["lower"]["max"])
            assert a_hi < b_hi, (pose, side, b_hi, a_hi)
            assert a_lo > b_lo - 0.01, (pose, side, b_lo, a_lo)
    for pose in ("horizontal", "shoulder_elevation"):
        for side in ("Left", "Right"):
            assert after[pose]["sides"][side]["upper"]["min"] == pytest.approx(
                before[pose]["sides"][side]["upper"]["min"], abs=0.005)


# =====================================================================
# REGISTRATION
# =====================================================================

def test_the_arm_gates_are_resolvable_without_being_registered():
    """The `rigweights` pattern, for the `rigweights` reason.

    `tests/unit/motion/test_controls.py` asserts `len(gate_set.gates)
    == 43`, and a module that registered on import would make that
    number depend on who imported first. A count that depends on test
    ORDER is not a guard, so these nine join the resolvable VIEW and
    leave `GATE_LIBRARY` alone.
    """
    resolvable = library._resolvable_library()
    for name in ag.REGISTERED_GATE_NAMES:
        assert name in resolvable
        assert name not in library.GATE_LIBRARY
    assert len(ag.GATES) == 14
    assert len(ag.BY_NAME) == 14


def test_every_absolute_gate_explains_why_it_is_absolute():
    """An unscaled threshold is a claim about anatomy and must argue it.

    Four of the nine are absolute. Each one is absolute because its
    comparison is ALREADY scaled to the subject before it arrives -- an
    intrusion measured against the subject's own band, a count of
    joints, a count of poses, a round trip that should change nothing.
    """
    absolute = [gate for gate in ag.GATES if gate.absolute]
    assert sorted(gate.name for gate in absolute) == [
        "arm_correctives_drive_in_unity",
        "arm_deformation_actually_posed",
        "arm_forearm_starts_at_the_elbow",
        "arm_joints_are_source_measured",
        "arm_no_folded_faces",
        "arm_no_self_intersection",
        "arm_no_torn_edges",
        "arm_unity_bind_matches_blender",
    ]
    for gate in absolute:
        assert gate.absolute_why and len(gate.absolute_why) > 40


def test_every_gate_records_what_it_would_have_refused():
    """`fails_on` is the record of the build each gate was written for.

    Seven carry Lord Z's own measured values; the two that refuse a
    REPORT rather than an avatar carry the shape of report they refuse.
    A gate with no `fails_on` has never been shown to fire.
    """
    for gate in ag.GATES:
        assert gate.name == "arm_unity_bind_matches_blender" or gate.fails_on
