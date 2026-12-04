"""Arms, four digits, and the web between Middle and Little.

Worn on a standalone Quest, Zyvrax's arms did not track, his hands did
not work, and Gary reported two webbed digits -- the LEFT MIDDLE and
the RIGHT PINKY. He had passed 49/49 humanoid slot parity, a clean
hierarchy, `avatar_is_human: true` and zero SDK alerts. Every one of
those compared NAMES. None asked what shape the rig was in.

`q10_hand_forensics` measured it, and the three findings below are the
answers. Two of my own predictions died here and the tests say so:

  * I expected decimation to have caused the webs. IT DID NOT. Every
    bridging face exists in the PC SOURCE, and Good has FEWER of them
    (14) than PC (21) purely because it has fewer faces at all. The
    merge and both decimation passes are exonerated.
  * I expected the two named digits to be two different faults. They
    are ONE: every bridging face and every cross-digit weight in all
    three builds is `Middle + Little`. Gary named one endpoint of the
    same web on each hand.

Because the defects live in the PC source, the LIVE PC AVATAR carries
all three of them too.
"""
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
QUEST = REPO / "builds" / "_work" / "lord-beeruz" / "0.6.0-quest"

#: Zyvrax has FOUR digits by design. No test here asks for a fifth.
DIGITS = ("Thumb", "Index", "Middle", "Little")


def _forensics() -> dict:
    path = QUEST / "q10_hand_forensics.json"
    if not path.is_file():
        pytest.skip("hand forensics have not been run here")
    return json.loads(path.read_text(encoding="utf-8"))


#: THE ONLY SURVIVING RECORD OF THE PUBLISHED POSE. `medium` and
#: `good` carried the A-pose when it was first measured, but they have
#: since been rebuilt from the corrected master and now read 0.0, so
#: they can no longer stand as evidence of it. `pc_frozen` reads the
#: frozen original directly and always will.
PUBLISHED = ("pc_frozen",)

#: Every build, for the defects that are NOT fixed yet. The
#: Middle-Little web is in all of them.
ALL_BUILDS = ("pc_frozen", "pc", "medium", "good")


def _builds(data, tags=ALL_BUILDS):
    for tag in tags:
        survey = data["surveys"].get(tag) or {}
        if "hands" in survey:
            yield tag, survey


# --- finding 1: the rest pose is an A-pose ---------------------------

def test_the_published_rig_was_an_a_pose():
    """MEASURED on everything that shipped: UpperArm -23.084 deg from
    horizontal, LowerArm -48.788, elbow bend 26.657, identical on both
    sides.

    `Assemble.cs` hands this pose to AvatarBuilder.BuildHumanAvatar as
    the muscle reference, and unlike the FBX importer that call runs no
    alignment step. A T-pose reference reads ~0.

    THIS IS THE NEGATIVE CONTROL and it must keep failing the way it
    always did. A gate that cannot show the defect is not a gate.
    """
    for tag, survey in _builds(_forensics(), PUBLISHED):
        for side, row in survey["arm_pose"].items():
            angle = row["upper_arm_from_horizontal_deg"]
            assert angle < -15.0, (tag, side, angle)


def test_the_a_pose_was_inherited_not_introduced():
    """Left and right are the SAME angle, and every Quest build carried
    it too when it was first measured (medium and good both read
    -23.084 before they were rebuilt). So no Quest stage made it, and
    the fix had to be applied upstream of all of them -- which is why
    it was done at source rather than in the Quest branch."""
    seen = set()
    for _, survey in _builds(_forensics(), PUBLISHED):
        for side, row in survey["arm_pose"].items():
            seen.add((side, row["upper_arm_from_horizontal_deg"]))
    assert seen, "no frozen-master survey"
    assert len({angle for _, angle in seen}) == 1, seen


def test_the_current_master_is_a_t_pose():
    """THE FIX. `c1_tpose` re-rests the rig and `c3_promote` makes it
    current, so `pc` -- which follows the pointer -- now reads 0.0 on
    both arms while `pc_frozen` still reads -23.084."""
    data = _forensics()
    current = data["surveys"].get("pc") or {}
    if "arm_pose" not in current:
        pytest.skip("no current-master survey in this report")
    for side, row in current["arm_pose"].items():
        angle = row["upper_arm_from_horizontal_deg"]
        assert abs(angle) < 0.5, (side, angle)


def test_the_correction_did_not_touch_the_frozen_master():
    """Succession, not overwriting. The original still measures the
    defect, which is what keeps it usable as evidence."""
    data = _forensics()
    frozen = data["surveys"].get("pc_frozen") or {}
    if "arm_pose" not in frozen:
        pytest.skip("no frozen-master survey in this report")
    for side, row in frozen["arm_pose"].items():
        assert row["upper_arm_from_horizontal_deg"] < -15.0, (side, row)


# --- finding 2: digit 1 is not an opposed thumb ----------------------

def test_digit_one_is_not_opposed_so_the_thumb_slot_is_wrong():
    """THE MEASUREMENT THAT SETTLES IT: digit 1 sits 0.027 deg from the
    mean direction of the other three -- while those three differ from
    EACH OTHER by 7.631 deg on average.

    Digit 1 is more parallel to the fingers than the fingers are to one
    another. It is not a thumb in any geometric sense, and Unity's
    Thumb muscles use a different rotation frame from the finger
    muscles. That is what "the hands do not work" is made of.
    """
    for tag, survey in _builds(_forensics()):
        for side, row in survey["thumb_opposition"].items():
            opposition = row["thumb_vs_mean_finger_deg"]
            spread = row["finger_spread_deg"]["mean"]
            assert opposition < spread, (
                tag, side, opposition, spread,
                "digit 1 is not opposed; it tracks the fingers")


# --- finding 3: one web, between Middle and Little -------------------

def test_the_only_webbed_pair_is_middle_and_little():
    """Gary named the left MIDDLE and the right PINKY. They are the two
    ends of the SAME web: no other digit pair bridges anywhere."""
    for tag, survey in _builds(_forensics()):
        for mesh, facts in survey["hands"].items():
            for pair in facts["bridging_faces"]:
                assert "Middle" in pair and "Little" in pair, (
                    tag, mesh, pair)
            for pair in facts["cross_digit_weights"]:
                assert "Middle" in pair and "Little" in pair, (
                    tag, mesh, pair)


def test_the_web_is_in_the_pc_source_not_made_by_decimation():
    """MY HYPOTHESIS WAS WRONG, AND THIS IS THE TEST THAT KILLS IT.

    PC carries 21 bridging faces and 42 cross-digit vertices. If
    collapse-decimation had welded the digits, PC would be clean and
    Good would be dirty. The opposite is true, so the merge and both
    decimation passes did not cause this.
    """
    data = _forensics()
    pc = data["verdict"]["pc"]
    assert pc["bridging_faces"] > 0
    assert pc["cross_digit_vertices"] > 0
    for tag in ("medium", "good"):
        derived = data["verdict"].get(tag)
        if derived:
            assert derived["bridging_faces"] <= pc["bridging_faces"], (
                tag, "a derivative INTRODUCED welds; re-open decimation")


def test_the_middle_little_gap_was_the_tightest_on_the_published_hand():
    """MEASURED on the frozen master: Right Middle-Little 2.350mm, Left
    4.110mm, while every other adjacent pair is 7.5-11mm. The right
    hand is the tighter one and carries more bridging faces (13 vs 8),
    which is why the defect presented differently on each hand.

    SCOPED TO THE FROZEN MASTER ON PURPOSE. This is not an invariant:
    the gap is measured between surviving labelled vertices, so both
    the T-pose correction and decimation move it (corrected PC reads
    1.89/2.69, Good reads 11.40/5.32). The stable evidence for the web
    is the bridging faces and cross-digit weights below, which appear
    on this pair and no other in every build.
    """
    for tag, survey in _builds(_forensics(), PUBLISHED):
        for mesh, facts in survey["hands"].items():
            gaps = facts["closest_approach_mm"]
            for side in ("Left", "Right"):
                web = gaps.get(f"{side}Little + {side}Middle")
                others = [v for k, v in gaps.items()
                          if k.startswith(side) and "Thumb" not in k
                          and not ("Little" in k and "Middle" in k)
                          and "Index" in k]
                if web is None or not others:
                    continue
                assert web < min(others), (tag, mesh, side, web, others)


def test_cross_digit_weights_are_strong_enough_to_drag():
    """A neighbouring digit holding up to 0.48 of a vertex is not
    numerical dust -- it is half of that vertex following the wrong
    finger."""
    strongest = 0.0
    for _, survey in _builds(_forensics()):
        for facts in survey["hands"].values():
            for row in facts["cross_digit_weights"].values():
                strongest = max(strongest, row["max_second_weight"])
    assert strongest > 0.25, strongest


def test_the_web_is_not_a_finger_crotch():
    """THE DISCRIMINATOR. Two adjacent fingers ARE legitimately
    continuous where they meet the palm, so a bridge sitting at 0.0
    would be anatomy and nothing to fix.

    MEASURED: these bridges run from 0.224 to 0.428 of the way UP the
    digits -- a band between roughly a quarter and half way along the
    finger, on both hands and in all three builds. Nothing joins the
    digits at the crotch and then stops. This is a sheet of geometry
    spanning their mid-sections, which is what a web is.
    """
    for tag, survey in _builds(_forensics()):
        for mesh, facts in survey["hands"].items():
            for pair, row in facts["bridging_faces"].items():
                span = row["span_along_digit"]
                assert span["min"] > 0.15, (
                    tag, mesh, pair, span,
                    "a bridge at the crotch would be normal anatomy")


# --- what is NOT the cause -------------------------------------------

def test_the_skeleton_is_mirror_perfect_so_the_asymmetry_is_mesh():
    """The rig was symmetrised to 0.0mm and still measures 0.0mm in
    every build. A left/right difference in the DEFECT therefore cannot
    come from the bones -- the source mesh is asymmetric where the
    skeleton is not (gaps 4.110 left vs 2.350 right)."""
    for tag, survey in _builds(_forensics()):
        assert survey["mirror_residual"]["worst_mm"] < 0.001, (
            tag, survey["mirror_residual"]["worst_mm"])


def test_the_rig_has_four_digits_and_no_ring_bone():
    """The four-digit design is deliberate. Any fix must keep it."""
    for tag, survey in _builds(_forensics()):
        assert not survey["missing_expected_bones"], (
            tag, survey["missing_expected_bones"])
        names = survey["arm_and_finger_bones"]
        assert not [n for n in names if "Ring" in n], tag


# --- the instrument itself -------------------------------------------

def test_the_palm_cannot_be_mistaken_for_a_web():
    """A vertex is labelled with a digit only when a DIGIT bone -- not
    the Hand -- is its strongest influence. Without that rule the palm,
    where every finger's weights overlap, would report as a web on
    every avatar ever measured."""
    source = (REPO / "blender_scripts" / "authoring" / "lb_quest"
              / "q10_hand_forensics.py").read_text(encoding="utf-8")
    assert "_digit_of(best_any[1]) is not None" in source
