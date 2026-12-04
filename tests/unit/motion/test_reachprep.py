"""The reach preflight, and the four ways a reach run can be meaningless.

`reachprep` exists to say NOT YET. So the first thing these tests do is
try to make it say something green, in every way a hurried edit might:
by asking `_verdict` for a `PASS`, by driving every public function and
scanning what comes back, and by handing `preflight` a situation with
blockers in it. None of those may produce a word that reads as a reach
result.

The rest drive each precondition to FIRE, against the committed
measurements rather than against invented ones wherever the repository
holds them:

  * `docs/r14/evidence/z-blender-1/p0_inventory.json` is the
    5.0.0-pc-chainrepair skeleton -- joint separation 410.900mm,
    shoulder-to-wrist 572.115mm, LeftEye head 1.612702m;
  * `docs/r14/evidence/z-blender-1/verify_candidate.json` is the
    6.0.0-pc-armredesign candidate -- 340.0221mm and 494.9996mm;
  * `contracts/anatomy/lord-zyvrax.json` declares the coordinate system
    the anatomical axes resolve through, and the viewpoint;
  * `blender_scripts/authoring/motion/arm_sweep.py` holds the real
    `POSES` table, read by AST so this suite scores the table that
    actually runs.

WHY THE POSE TEST ASSERTS AN INVARIANT AND NOT TODAY'S ANSWER. Today all
four shoulder rows score BLOCKED. If the Lead resolves those axes
through the anatomy contract the way `FLEXION` already is, they should
score PERMITTED -- and a test pinned to today's answer would fail on the
fix. So the assertion is that the verdict follows the table's own
content, which is true before and after.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from factory.motion import envelope as env
from factory.motion import reachprep as rp

REPO = Path(__file__).resolve().parents[3]
EVIDENCE = REPO / "docs/r14/evidence/z-blender-1"
INVENTORY = EVIDENCE / "p0_inventory.json"
VERIFY = EVIDENCE / "verify_candidate.json"
ANATOMY = REPO / "contracts/anatomy/lord-zyvrax.json"
ARM_SWEEP = REPO / "blender_scripts/authoring/motion/arm_sweep.py"

#: The recorded lateral margin the whole argument turned on: 0.67838
#: achieved against 0.6754 required, over a 1.6127m eye height.
LATERAL_MARGIN_MM = 3.0

#: Blender axes, as `contracts/anatomy/lord-zyvrax.json` declares them.
ZYVRAX_AXES = {"up": "Z", "forward": "-Y",
               "side_sign": {"axis": "X", "left_is_positive": True}}


def _load(path):
    if not path.is_file():
        pytest.skip(f"{path.relative_to(REPO)} is not present in this "
                    f"checkout; the arithmetic tests below cover the "
                    f"same rules on fixtures")
    return json.loads(path.read_text(encoding="utf-8"))


def _row(drift, name):
    """One named row out of a drift report.

    By NAME, never by position: a differencing read is how a 70.878mm
    change was compared against a 3.0mm margin and nobody noticed.
    """
    found = [r for r in drift["rows"] if r["input"] == name]
    assert found, f"no drift row for {name!r}"
    return found[0]


def _real_poses():
    """The live `arm_sweep.POSES` table, by AST.

    Read rather than imported: `arm_sweep` manipulates `sys.path` and
    reaches for `bpy` at import time, and a unit suite that imported it
    would be testing the import machinery.
    """
    if not ARM_SWEEP.is_file():
        pytest.skip("arm_sweep.py is not present in this checkout")
    tree = ast.parse(ARM_SWEEP.read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "POSES"
                        for t in node.targets)):
            return ast.literal_eval(node.value)
    pytest.skip("arm_sweep.py declares no POSES table")


def _verdicts(payload):
    """Every verdict anywhere inside a returned structure."""
    found = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "verdict" and isinstance(value, str):
                found.append(value)
            found += _verdicts(value)
    elif isinstance(payload, list):
        for item in payload:
            found += _verdicts(item)
    return found


# --------------------------------------------------------------------
# The module may not emit a reach verdict
# --------------------------------------------------------------------

def test_the_vocabulary_shares_no_word_with_a_reach_result():
    assert not (rp.VERDICTS & rp.VERDICT_WORDS_REFUSED)
    assert "PASS" not in rp.VERDICTS
    assert "FAIL" not in rp.VERDICTS


@pytest.mark.parametrize("word", sorted(rp.VERDICT_WORDS_REFUSED))
def test_a_green_verdict_is_refused_at_runtime(word):
    with pytest.raises(ValueError) as excinfo:
        rp._verdict(word)
    assert "not a verdict this module may emit" in str(excinfo.value)


def test_every_public_result_carries_only_permitted_verdicts():
    """Drive every entry point and scan everything that comes back."""
    payloads = [
        rp.reach_inputs({"biacromial_mm": 410.9}),
        rp.viewpoint_denominator(rp.reach_inputs(
            {"eye_height_m": 1.612702}, viewpoint=[0, -0.106327, 1.613712])),
        rp.input_drift({"biacromial_mm": 410.9}, {"biacromial_mm": 340.0}),
        rp.evidence_currency({"biacromial_mm": 410.9},
                             {"biacromial_mm": 340.0},
                             cells=[{"cell": "x/lateral",
                                     "margin_mm": LATERAL_MARGIN_MM}]),
        rp.landmark_compatibility("shoulder_to_wrist_over_eye_height",
                                  profile_landmark=rp.ACROMION,
                                  measured_landmark=rp.JOINT),
        rp.anatomical_axes(ZYVRAX_AXES, "Left"),
        rp.anatomical_axes({}, "Left"),
        rp.pose_validity("overhead", [0, 0, 1.0], [0, 0.3, 1.0],
                         coordinate_system=ZYVRAX_AXES, side="Left"),
        rp.pose_validity("to_chest", None, None,
                         coordinate_system=ZYVRAX_AXES, side="Left"),
        rp.pose_axis_declaration("overhead", [("upper", "Z", 90.0)]),
        rp.binding_order_status({}),
        rp.binding_order_status({s: True for s in rp.BINDING_ORDER}),
        rp.detect_uniform_stretch({"upper_arm_mm": 100, "lower_arm_mm": 100},
                                  {"upper_arm_mm": 120, "lower_arm_mm": 120}),
        rp.classify_remedy({"kind": "rebalance_elbow"}),
        rp.ratio_readiness({}, {}),
        rp.preflight(),
    ]
    seen = set()
    for payload in payloads:
        for verdict in _verdicts(payload):
            seen.add(verdict)
            assert verdict in rp.VERDICTS, payload
    # The scan is only worth anything if it actually saw verdicts.
    assert len(seen) >= 5
    assert not (seen & rp.VERDICT_WORDS_REFUSED)


def test_every_returned_structure_is_stamped_not_a_verdict():
    for payload in (rp.binding_order_status({}),
                    rp.input_drift({}, {}),
                    rp.evidence_currency({}, {}),
                    rp.classify_remedy({}),
                    rp.ratio_readiness({}, {}),
                    rp.preflight()):
        assert payload["not_a_reach_verdict"] == rp.NOT_A_VERDICT


def test_the_operator_view_prints_no_green_word():
    rendered = "\n".join(rp.human(rp.preflight()))
    assert "PREPARATION, NOT A VERDICT" in rendered
    for word in ("PASS", "CERTIFIED", "HUMAN_TEST_READY"):
        assert word not in rendered


# --------------------------------------------------------------------
# Reach inputs and their digest
# --------------------------------------------------------------------

def test_the_digest_ignores_where_the_state_was_read_from():
    """Two identical bodies out of two files must digest identically, or
    the digest is a filename hash wearing a geometry hash's name."""
    left = rp.reach_inputs({"biacromial_mm": 340.0221}, source="a.json")
    right = rp.reach_inputs({"biacromial_mm": 340.0221}, source="b.json")
    assert left != right
    assert rp.reach_input_digest(left) == rp.reach_input_digest(right)


def test_the_digest_moves_on_a_micron_of_real_change():
    base = rp.reach_inputs({"shoulder_to_wrist_mm": 495.0})
    moved = rp.reach_inputs({"shoulder_to_wrist_mm": 495.001})
    assert rp.reach_input_digest(base) != rp.reach_input_digest(moved)


def test_the_viewpoint_is_carried_apart_from_the_eye_bone():
    inputs = rp.reach_inputs({"eye_height_m": 1.612702},
                             viewpoint=[0.0, -0.106327, 1.613712])
    assert inputs["eye_height_m"] == pytest.approx(1.612702)
    assert inputs["viewpoint_z_m"] == pytest.approx(1.613712)
    row = rp.viewpoint_denominator(inputs)
    assert row["verdict"] == rp.BLOCKED
    # 1.010mm: a third of the 3.0mm margin the argument turned on.
    assert row["delta_mm"] == pytest.approx(1.010, abs=1e-3)


def test_a_run_normalised_on_the_viewpoint_is_permitted():
    inputs = rp.reach_inputs({"eye_height_m": 1.612702},
                             viewpoint=[0.0, -0.106327, 1.613712],
                             denominator=rp.DENOM_VIEWPOINT)
    assert rp.viewpoint_denominator(inputs)["verdict"] == rp.PERMITTED


def test_one_missing_height_is_unmeasurable_and_never_permitted():
    row = rp.viewpoint_denominator(rp.reach_inputs({"eye_height_m": 1.6}))
    assert row["verdict"] == rp.UNMEASURABLE


# --------------------------------------------------------------------
# Currency: the drift the 3.0mm margin had to survive
# --------------------------------------------------------------------

def test_the_recorded_lateral_margin_is_refused_against_the_real_drift():
    """The lane's whole reason to exist, on the committed numbers."""
    before = rp.inputs_from_inventory(_load(INVENTORY))
    after = rp.inputs_from_verify_record(_load(VERIFY))

    assert before["biacromial_mm"] == pytest.approx(410.900, abs=1e-3)
    assert before["shoulder_to_wrist_mm"] == pytest.approx(572.115,
                                                           abs=1e-3)
    assert after["biacromial_mm"] == pytest.approx(340.0221, abs=1e-3)
    assert after["shoulder_to_wrist_mm"] == pytest.approx(494.9996,
                                                          abs=1e-3)

    currency = rp.evidence_currency(
        before, after,
        cells=[{"cell": "arm-span-convention/lateral",
                "margin_mm": LATERAL_MARGIN_MM}])
    assert currency["verdict"] == rp.REFUSED
    assert currency["digest_identical"] is False

    drift = currency["drift"]
    assert _row(drift, "biacromial_mm")["drift_mm"] == pytest.approx(
        70.878, abs=1e-3)
    assert _row(drift, "shoulder_to_wrist_mm")["drift_mm"] == (
        pytest.approx(77.115, abs=1e-3))

    cell = currency["cells"][0]
    assert cell["verdict"] == rp.REFUSED
    # 77.115 / 3.0. Reported so the two numbers cannot be read apart.
    assert cell["drift_over_margin"] == pytest.approx(
        drift["worst_drift_mm"] / LATERAL_MARGIN_MM, abs=1e-3)
    assert cell["drift_over_margin"] > 20.0


def test_identical_inputs_carry_a_cell_forward():
    inputs = rp.reach_inputs({"biacromial_mm": 340.0221,
                              "shoulder_to_wrist_mm": 494.9996})
    currency = rp.evidence_currency(
        inputs, dict(inputs),
        cells=[{"cell": "x/lateral", "margin_mm": LATERAL_MARGIN_MM}])
    assert currency["verdict"] == rp.PERMITTED
    assert currency["cells"][0]["verdict"] == rp.PERMITTED
    assert currency["drift"]["any_movement"] is False


def test_there_is_no_small_enough_branch():
    """A micron of movement refuses exactly as a metre does. If this ever
    passes, somebody has added the tolerance branch that lost two waves."""
    before = rp.reach_inputs({"shoulder_to_wrist_mm": 495.000})
    after = rp.reach_inputs({"shoulder_to_wrist_mm": 495.001})
    currency = rp.evidence_currency(
        before, after,
        cells=[{"cell": "x/lateral", "margin_mm": 1000.0}])
    assert currency["verdict"] == rp.REFUSED
    assert currency["cells"][0]["drift_over_margin"] < 0.001
    assert currency["cells"][0]["verdict"] == rp.REFUSED


def test_a_cell_with_no_recorded_margin_is_not_a_comfortable_cell():
    currency = rp.evidence_currency(
        rp.reach_inputs({"biacromial_mm": 410.9}),
        rp.reach_inputs({"biacromial_mm": 340.0}),
        cells=[{"cell": "x/forward"}])
    row = currency["cells"][0]
    assert row["drift_over_margin"] is None
    assert row["verdict"] == rp.REFUSED


def test_an_absent_input_is_not_an_input_that_held_still():
    drift = rp.input_drift(rp.reach_inputs({"biacromial_mm": 410.9}),
                           rp.reach_inputs({}))
    row = _row(drift, "biacromial_mm")
    assert row["comparable"] is False
    assert row["moved"] is False
    assert "biacromial_mm" in drift["not_comparable"]


# --------------------------------------------------------------------
# Landmarks
# --------------------------------------------------------------------

def test_an_acromion_band_against_a_joint_measurement_is_blocked():
    row = rp.landmark_compatibility(
        "shoulder_to_wrist_over_eye_height",
        profile_landmark=rp.ACROMION, measured_landmark=rp.JOINT)
    assert row["verdict"] == rp.BLOCKED
    assert row["landmark_sensitive"] is True
    assert "acromion-to-joint offset" in row["why"]


def test_a_declared_offset_makes_the_comparison_stated_rather_than_silent():
    row = rp.landmark_compatibility(
        "shoulder_to_wrist_over_eye_height",
        profile_landmark=rp.ACROMION, measured_landmark=rp.JOINT,
        offset_mm=76.0)
    assert row["verdict"] == rp.PERMITTED
    assert "MEASURED on this rig" in row["why"]


def test_the_same_landmark_on_both_sides_is_like_for_like():
    row = rp.landmark_compatibility(
        "shoulder_to_wrist_over_eye_height",
        profile_landmark=rp.JOINT, measured_landmark=rp.JOINT)
    assert row["verdict"] == rp.PERMITTED


# --------------------------------------------------------------------
# Anatomical axes, resolved from the contract and never guessed
# --------------------------------------------------------------------

def test_the_axes_come_from_the_avatars_own_contract():
    contract = _load(ANATOMY)
    axes = rp.anatomical_axes(contract["coordinate_system"], "Left")
    assert axes["verdict"] == rp.PERMITTED
    assert axes["superior"] == [2, 1.0]      # up: Z
    assert axes["anterior"] == [1, -1.0]     # forward: -Y
    assert axes["lateral"] == [0, 1.0]       # left is +X


def test_lateral_reverses_for_the_other_arm():
    left = rp.anatomical_axes(ZYVRAX_AXES, "Left")
    right = rp.anatomical_axes(ZYVRAX_AXES, "Right")
    assert left["lateral"] == [0, 1.0]
    assert right["lateral"] == [0, -1.0]
    assert left["medial"] == [0, -1.0]
    assert right["medial"] == [0, 1.0]


@pytest.mark.parametrize("missing", ["up", "forward", "side_sign"])
def test_an_undeclared_axis_fails_closed(missing):
    partial = {k: v for k, v in ZYVRAX_AXES.items() if k != missing}
    axes = rp.anatomical_axes(partial, "Left")
    assert axes["verdict"] == rp.BLOCKED
    assert missing in axes["missing"]


def test_an_unknown_side_is_blocked_because_lateral_depends_on_it():
    assert rp.anatomical_axes(ZYVRAX_AXES, "Both")["verdict"] == rp.BLOCKED


# --------------------------------------------------------------------
# Pose validity: the arm.overhead defect, in code
# --------------------------------------------------------------------

def test_an_overhead_pose_that_raises_the_wrist_zero_is_blocked():
    """`arm.overhead` measured: a rearward horizontal swing at shoulder
    height, 0.0mm of rise. A cell scored from it is not an overhead
    cell."""
    rest = [0.764944, -0.066888, 1.196239]
    posed = [0.100000, 0.640000, 1.196239]   # swung rearward, same Z
    row = rp.pose_validity("overhead", rest, posed,
                           coordinate_system=ZYVRAX_AXES, side="Left")
    assert row["verdict"] == rp.BLOCKED
    assert row["along_intent_mm"] == pytest.approx(0.0, abs=1e-6)
    assert "raises the wrist 0.0mm" in row["why"]


def test_a_pose_that_really_raises_the_wrist_is_permitted():
    row = rp.pose_validity("overhead", [0.7, 0.0, 1.2], [0.4, 0.0, 1.7],
                           coordinate_system=ZYVRAX_AXES, side="Left")
    assert row["verdict"] == rp.PERMITTED
    assert row["along_intent_mm"] == pytest.approx(500.0)
    assert row["intent_is_dominant"] is True
    assert "says nothing about whether the reach clears" in row["why"]


def test_a_pose_moving_mostly_sideways_is_not_an_overhead_pose():
    """Rises 10mm and travels 400mm laterally. It clears the presence
    floor and is still doing something else."""
    row = rp.pose_validity("overhead", [0.7, 0.0, 1.2], [1.1, 0.0, 1.21],
                           coordinate_system=ZYVRAX_AXES, side="Left")
    assert row["verdict"] == rp.BLOCKED
    assert row["intent_is_dominant"] is False


def test_forward_is_the_axis_the_contract_declares_not_plus_y():
    """Blender forward is -Y on this avatar. A pose that advances the
    wrist moves it NEGATIVE in Y, and a harness that assumed +Y would
    score the correct pose as backwards."""
    forward = rp.pose_validity("forward", [0.7, 0.0, 1.2],
                               [0.7, -0.30, 1.2],
                               coordinate_system=ZYVRAX_AXES, side="Left")
    backward = rp.pose_validity("forward", [0.7, 0.0, 1.2],
                                [0.7, 0.30, 1.2],
                                coordinate_system=ZYVRAX_AXES, side="Left")
    assert forward["verdict"] == rp.PERMITTED
    assert backward["verdict"] == rp.BLOCKED
    assert backward["along_intent_mm"] == pytest.approx(-300.0)


def test_cross_body_must_travel_toward_the_midline():
    inward = rp.pose_validity("cross_body", [0.7, 0.0, 1.2],
                              [-0.1, 0.0, 1.2],
                              coordinate_system=ZYVRAX_AXES, side="Left")
    outward = rp.pose_validity("cross_body", [0.7, 0.0, 1.2],
                               [1.2, 0.0, 1.2],
                               coordinate_system=ZYVRAX_AXES, side="Left")
    assert inward["verdict"] == rp.PERMITTED
    assert outward["verdict"] == rp.BLOCKED


def test_a_direction_nobody_sampled_is_unmeasurable_never_valid():
    row = rp.pose_validity("forward", None, None,
                           coordinate_system=ZYVRAX_AXES, side="Left")
    assert row["verdict"] == rp.UNMEASURABLE
    assert "Missing evidence is not a valid pose" in row["why"]


def test_to_chest_is_not_pose_derived_because_it_is_the_geometric_floor():
    row = rp.pose_validity("to_chest", [0, 0, 0], [0, 0, 1],
                           coordinate_system=ZYVRAX_AXES, side="Left")
    assert row["verdict"] == rp.NOT_POSE_DERIVED
    assert "geometric floor" in row["why"]


# --------------------------------------------------------------------
# Pose AXIS declaration, scored against the table that actually runs
# --------------------------------------------------------------------

def test_a_literal_local_axis_is_blocked_and_flexion_is_not():
    literal = rp.pose_axis_declaration("overhead", [("upper", "Z", 90.0)])
    resolved = rp.pose_axis_declaration(
        "overhead", [("upper", "FLEXION", 90.0)])
    assert literal["verdict"] == rp.BLOCKED
    assert "same defect `FLEXION` was introduced to cure" in literal["why"]
    assert resolved["verdict"] == rp.PERMITTED


def test_a_direction_that_strikes_no_pose_reports_the_rest_posture():
    """`arm.rest`, `arm.tpose` and `arm.lateral` all carry an empty pose
    list, so three sweep ids are one measurement wearing three labels."""
    row = rp.pose_axis_declaration("lateral", [])
    assert row["verdict"] == rp.BLOCKED
    assert "REST posture under another name" in row["why"]


def test_the_live_pose_table_is_scored_by_its_own_content():
    """An INVARIANT, not today's answer: if the Lead resolves the three
    shoulder rows through the anatomy contract the way `FLEXION` already
    is, this must keep passing and start reporting PERMITTED."""
    poses = _real_poses()
    for direction, sweep_id in (("forward", "arm.forward"),
                                ("overhead", "arm.overhead"),
                                ("cross_body", "arm.cross_body"),
                                ("lateral", "arm.lateral")):
        assert sweep_id in poses, sweep_id
        rows = list(poses[sweep_id])
        row = rp.pose_axis_declaration(direction, rows)
        literal = [r for r in rows if str(r[1]).upper() != "FLEXION"]
        expected = rp.BLOCKED if (literal or not rows) else rp.PERMITTED
        assert row["verdict"] == expected, (sweep_id, rows)


# --------------------------------------------------------------------
# Binding order
# --------------------------------------------------------------------

def test_reach_is_last_and_the_first_unmet_stage_is_named():
    status = rp.binding_order_status(
        {"anatomy": True, "topology": True})
    assert status["verdict"] == rp.BLOCKED
    assert status["first_unmet"] == "rig_weights"
    assert rp.BINDING_ORDER[-1] == "reach"


def test_reach_may_run_once_every_earlier_stage_has_cleared():
    cleared = {s: True for s in rp.BINDING_ORDER if s != "reach"}
    status = rp.binding_order_status(cleared)
    assert status["verdict"] == rp.PERMITTED
    assert status["first_unmet"] is None


def test_clearing_reach_itself_does_not_clear_the_stages_before_it():
    status = rp.binding_order_status({"reach": True})
    assert status["verdict"] == rp.BLOCKED
    assert status["first_unmet"] == "anatomy"


# --------------------------------------------------------------------
# The forbidden remedy, detected by measurement
# --------------------------------------------------------------------

def test_the_r12_redesign_is_a_uniform_shortening_and_is_not_refused():
    """Both segments scaled by 0.86520 -- the fix, not the defect. A
    detector that fired here would be refusing the correction."""
    before = {"upper_arm_mm": 314.663, "lower_arm_mm": 257.4515}
    after = {"upper_arm_mm": 272.2498, "lower_arm_mm": 222.7498}
    stretch = rp.detect_uniform_stretch(before, after)
    assert stretch["uniform"] is True
    assert stretch["lengthening"] is False
    assert stretch["scale"] == pytest.approx(0.86520, abs=1e-4)
    assert rp.classify_remedy(
        {"kind": "narrow_and_shorten", "before": before,
         "after": after})["verdict"] == rp.PERMITTED


def test_a_uniform_stretch_is_forbidden_however_it_is_named():
    """Renaming `c13_arm_length` does not evade the detector."""
    remedy = {"kind": "proportional_reach_recovery",
              "before": {"upper_arm_mm": 272.25, "lower_arm_mm": 222.75},
              "after": {"upper_arm_mm": 314.66, "lower_arm_mm": 257.45}}
    stretch = rp.detect_uniform_stretch(remedy["before"], remedy["after"])
    assert stretch["lengthening"] is True
    row = rp.classify_remedy(remedy)
    assert row["verdict"] == rp.FORBIDDEN
    assert "not from the name" in row["why"]


def test_the_forbidden_name_alone_is_refused_with_no_lengths_supplied():
    row = rp.classify_remedy({"kind": "c13_arm_length"})
    assert row["verdict"] == rp.FORBIDDEN
    assert "no segment lengths were supplied" in row["why"]


def test_redistributing_the_chain_is_not_a_uniform_scale():
    """Moving the elbow rebalances the two segments and leaves the chain
    the length it was. That is a different move and is not refused."""
    stretch = rp.detect_uniform_stretch(
        {"upper_arm_mm": 200.0, "lower_arm_mm": 300.0},
        {"upper_arm_mm": 275.0, "lower_arm_mm": 225.0})
    assert stretch["uniform"] is False
    assert stretch["lengthening"] is False


def test_a_missing_segment_length_computes_no_scale_factor():
    stretch = rp.detect_uniform_stretch(
        {"upper_arm_mm": 200.0}, {"upper_arm_mm": 300.0})
    assert stretch["scale"] is None
    assert stretch["lengthening"] is False


# --------------------------------------------------------------------
# What is arithmetic, and what is not
# --------------------------------------------------------------------

def test_every_direction_stays_unmeasurable_however_much_geometry_exists():
    """Reach is not arithmetic over segment lengths. `docs/r10` records
    why: the recorded 678.38mm lateral is an IK PROBE RESULT, not
    `joint_x + chain`."""
    facts = {"eye_height_m": 1.6127, "shoulder_to_wrist_mm": 494.9996,
             "biacromial_mm": 340.0221, "upper_arm_mm": 272.2498,
             "lower_arm_mm": 222.7498, "chain_mm": 494.9996,
             "crown_m": 1.74138, "elbow_fraction": 0.55}
    profiles = env.load_all(REPO)
    report = rp.ratio_readiness(env.avatar_ratios(facts), profiles)
    for direction, row in report["directions"].items():
        assert row["verdict"] == rp.UNMEASURABLE, direction
    assert set(report["ratios"]) == set(profiles)


def test_the_ratio_bands_are_reported_and_are_said_to_be_diagnostic():
    """The redesigned chain reads WITHIN one convention and BELOW the
    other. Neither is a reach verdict, and the report says so."""
    facts = {"eye_height_m": 1.6127, "shoulder_to_wrist_mm": 494.9996,
             "biacromial_mm": 340.0221, "chain_mm": 494.9996}
    profiles = env.load_all(REPO)
    report = rp.ratio_readiness(env.avatar_ratios(facts), profiles)
    key = "shoulder_to_wrist_over_eye_height"
    verdicts = {p: rows[key]["verdict"]
                for p, rows in report["ratios"].items() if key in rows}
    assert set(verdicts.values()) <= {"WITHIN", "ABOVE", "BELOW",
                                      "UNMEASURED", "NOT_DECLARED"}
    assert verdicts["arm-span-convention"] == "WITHIN"
    assert verdicts["segment-sum-convention"] == "BELOW"
    assert "not gates" in report["ratios_are_diagnostic"]


# --------------------------------------------------------------------
# Loaders, against the committed record
# --------------------------------------------------------------------

def test_the_inventory_loader_reproduces_the_pre_redesign_skeleton():
    inventory = _load(INVENTORY)
    inputs = rp.inputs_from_inventory(inventory)
    assert inputs["biacromial_mm"] == pytest.approx(410.900, abs=1e-3)
    assert inputs["shoulder_to_wrist_mm"] == pytest.approx(572.115,
                                                           abs=1e-3)
    assert inputs["eye_height_m"] == pytest.approx(1.612702, abs=1e-6)
    assert inputs["source"] == inventory["source"]


def test_the_chain_is_the_straight_line_and_not_the_sum_of_two_bones():
    """On this rig they differ. Summing quietly would make this loader
    disagree with the sweep about the same body."""
    inputs = rp.inputs_from_inventory(_load(INVENTORY))
    assert inputs["chain_mm"] != inputs["shoulder_to_wrist_mm"]
    assert inputs["chain_mm"] == pytest.approx(
        314.663 + 257.4515, abs=1e-3)


def test_both_sides_of_the_pre_redesign_skeleton_load_the_same():
    inventory = _load(INVENTORY)
    left = rp.inputs_from_inventory(inventory, side="Left")
    right = rp.inputs_from_inventory(inventory, side="Right")
    assert left["shoulder_to_wrist_mm"] == pytest.approx(
        right["shoulder_to_wrist_mm"], abs=1e-3)
    assert left["biacromial_mm"] == pytest.approx(right["biacromial_mm"])


def test_the_verify_loader_keeps_joint_separation_as_the_biacromial():
    record = _load(VERIFY)
    inputs = rp.inputs_from_verify_record(record)
    assert inputs["biacromial_mm"] == pytest.approx(
        record["joint_separation_mm"], abs=1e-3)
    assert inputs["elbow_fraction"] == pytest.approx(0.55)


# --------------------------------------------------------------------
# The preflight
# --------------------------------------------------------------------

def _r14_preflight():
    """The situation this lane was launched into, as far as it is
    knowable host-side."""
    return rp.preflight(
        cleared_stages={},
        current_inputs=rp.inputs_from_verify_record(
            _load(VERIFY), viewpoint=[0.0, -0.106327, 1.613712]),
        recorded_inputs=rp.inputs_from_inventory(_load(INVENTORY)),
        recorded_cells=[{"cell": "arm-span-convention/lateral",
                         "margin_mm": LATERAL_MARGIN_MM}],
        coordinate_system=_load(ANATOMY)["coordinate_system"],
        pose_table={d: list(_real_poses().get(f"arm.{d}", []))
                    for d in rp.DIRECTION_INTENT},
        landmarks={"shoulder_to_wrist_over_eye_height":
                   {"profile": rp.ACROMION, "measured": rp.JOINT}},
        wrist_samples=None)


def test_the_current_situation_is_blocked_on_every_precondition():
    report = _r14_preflight()
    assert report["verdict"] == rp.BLOCKED
    checks = {b["check"] for b in report["blockers"]}
    assert "binding_order" in checks
    assert "evidence_currency" in checks
    assert "landmark/shoulder_to_wrist_over_eye_height" in checks
    assert any(c.startswith("pose_axis/") for c in checks)
    assert any(c.startswith("pose_validity/") for c in checks)
    assert report["blocker_count"] == len(report["blockers"])


def test_ready_is_impossible_while_a_single_blocker_stands():
    report = _r14_preflight()
    assert report["blockers"]
    assert report["verdict"] != rp.READY


def test_a_fully_satisfied_situation_reaches_ready():
    """The only way READY is reachable, so what it costs is visible."""
    inputs = rp.reach_inputs(
        {"eye_height_m": 1.613712, "shoulder_to_wrist_mm": 495.0},
        viewpoint=[0.0, -0.106327, 1.613712],
        denominator=rp.DENOM_VIEWPOINT)
    report = rp.preflight(
        cleared_stages={s: True for s in rp.BINDING_ORDER},
        current_inputs=inputs,
        recorded_inputs=dict(inputs),
        recorded_cells=[{"cell": "x/lateral", "margin_mm": 3.0}],
        coordinate_system=ZYVRAX_AXES,
        pose_table={d: [("upper", "FLEXION", 90.0)]
                    for d in rp.DIRECTION_INTENT},
        landmarks={"shoulder_to_wrist_over_eye_height":
                   {"profile": rp.JOINT, "measured": rp.JOINT}},
        wrist_samples={
            "overhead": {"Left": {"rest": [0.7, 0, 1.2],
                                  "posed": [0.4, 0, 1.7]}},
            "forward": {"Left": {"rest": [0.7, 0, 1.2],
                                 "posed": [0.7, -0.4, 1.2]}},
            "cross_body": {"Left": {"rest": [0.7, 0, 1.2],
                                    "posed": [-0.1, 0, 1.2]}},
            "lateral": {"Left": {"rest": [0.3, 0, 1.2],
                                 "posed": [0.8, 0, 1.2]}}})
    assert report["blockers"] == []
    assert report["verdict"] == rp.READY
    assert "not a reach result" in report["what_ready_means"]


def test_ready_reverts_to_blocked_when_one_pose_stops_pointing_right():
    """A negative control on READY: break exactly one thing and it goes."""
    base = dict(
        cleared_stages={s: True for s in rp.BINDING_ORDER},
        coordinate_system=ZYVRAX_AXES,
        pose_table={d: [("upper", "FLEXION", 90.0)]
                    for d in rp.DIRECTION_INTENT},
        wrist_samples={
            "overhead": {"Left": {"rest": [0.7, 0, 1.2],
                                  "posed": [0.4, 0, 1.7]}},
            "forward": {"Left": {"rest": [0.7, 0, 1.2],
                                 "posed": [0.7, -0.4, 1.2]}},
            "cross_body": {"Left": {"rest": [0.7, 0, 1.2],
                                    "posed": [-0.1, 0, 1.2]}},
            "lateral": {"Left": {"rest": [0.3, 0, 1.2],
                                 "posed": [0.8, 0, 1.2]}}})
    assert rp.preflight(**base)["verdict"] == rp.READY

    broken = json.loads(json.dumps(base["wrist_samples"]))
    broken["overhead"]["Left"]["posed"] = [0.4, 0, 1.2]   # 0.0mm of rise
    report = rp.preflight(**{**base, "wrist_samples": broken})
    assert report["verdict"] == rp.BLOCKED
    assert [b["check"] for b in report["blockers"]] == [
        "pose_validity/overhead/Left"]
