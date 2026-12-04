"""Can a multi-axis thumb CMC survive Unity's Humanoid retargeter?

Z20 was briefed to answer that from source and from committed evidence,
BESIDE the multi-axis fixture rather than after it, because it is the
item most likely to invalidate everything above it.

THE ANSWER THESE TESTS PIN. Unity's Humanoid rig carries MUSCLES, not
per-bone rotations, and the measured muscle vocabulary is a closed list
of 95 names from a real Unity 2022.3.22f1 run. Across all 95 the thumb
owns exactly FOUR per side, and the digit vocabulary is exactly four
labels -- `1 Stretched`, `2 Stretched`, `3 Stretched`, `Spread`. NOT ONE
DIGIT MUSCLE IS A TWIST. The upper arm has `Left Arm Twist In-Out` and
the forearm has `Left Forearm Twist In-Out`; every digit on both hands
has nothing of the kind.

That is the whole finding, and it lands on two sibling lanes at once:

  * a 3-DOF CMC is one DOF wider than the retargeter can carry, because
    the CMC's slot (`ThumbProximal`) owns two of the four thumb muscles;
  * a ROLL about a thumb bone's own length is not a DOF Unity can drive
    AT ALL. It can exist only in the rest pose -- which is exactly what
    `contracts/hand-topology/lord-zyvrax.json` already requires in
    words, in orientation AND ROLL, and which nothing reads.

These tests are written in this repository's `..._still_...` idiom where
they assert a defect is PRESENT. That is deliberate. This lane may not
edit `unity/bridge/`, `contracts/` or `manifests/`, so a fix has to land
elsewhere, and when it does these must fail loudly enough that whoever
lands it also updates `docs/r14/ZYVRAX-HUMANOID-DOF-FEASIBILITY.md`
rather than leaving it describing a world that stopped existing.

WHAT IS MEASURED AND WHAT IS INFERRED, kept apart on purpose. The muscle
COUNT and the absence of a twist are measured -- they are read back off
a committed Unity run. Which of the three thumb bones OWNS which of the
four muscles is INFERRED from the canonical ordering, and the one Unity
call that would settle it is named in `test_the_bone_to_muscle_grouping_
is_inferred_from_ordering_and_not_measured`.
"""
import json
from pathlib import Path

import cshelpers

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"
HAND_SWEEP = (REPO / "docs" / "r14" / "evidence" / "z15-unity-motion"
              / "hand-sweep.json")
PARITY = (REPO / "docs" / "r14" / "evidence" / "unity-humanoid-parity"
          / "parity.json")
MANIFEST = REPO / "manifests" / "lord-zyvrax.json"
HAND_CONTRACT = REPO / "contracts" / "hands" / "lord-zyvrax.json"
TOPOLOGY = REPO / "contracts" / "hand-topology" / "lord-zyvrax.json"
REPORT = REPO / "docs" / "r14" / "ZYVRAX-HUMANOID-DOF-FEASIBILITY.md"

#: The four digit groups this rig has. Ring is absent BY DESIGN and is
#: declared absent in three places; see `parity.json#/four_digit_anatomy`.
FOUR_DIGITS = ("Thumb", "Index", "Middle", "Little")

#: Every word in Unity's own muscle vocabulary that names a rotation
#: about a bone's OWN LENGTH. Taken from the measured 95, not invented:
#: `Twist` is the only one Unity uses for a limb, and the other three
#: are here so a Unity that renamed the concept cannot slip past.
ROLL_WORDS = ("Twist", "Roll", "Turn", "Tilt")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _muscle_names():
    """The 95 names as a REAL Unity run reported them.

    Read from the committed evidence rather than restated here, so this
    file cannot drift away from what was measured.
    """
    sweep = _json(HAND_SWEEP)
    names = sweep["muscle_names"]
    assert sweep["muscle_count"] == len(names) == 95
    assert sweep["unity_version"] == "2022.3.22f1"
    return names


# --------------------------------------------------------------------
# 1. What the retargeter can express at the thumb
# --------------------------------------------------------------------

def test_the_thumb_owns_exactly_four_muscles_per_side():
    """Unity's whole vocabulary for one thumb, measured.

    Four scalars per side and no fifth. A rig may hold any per-bone
    rotation it likes in Blender; these four are all the retargeter can
    express, so they are the budget a multi-axis CMC has to fit inside.
    """
    names = _muscle_names()
    left = [n for n in names if n.startswith("Left Thumb")]
    right = [n for n in names if n.startswith("Right Thumb")]
    assert left == [
        "Left Thumb 1 Stretched",
        "Left Thumb Spread",
        "Left Thumb 2 Stretched",
        "Left Thumb 3 Stretched",
    ]
    assert right == [n.replace("Left", "Right", 1) for n in left]
    assert len(left) == len(right) == 4


def test_no_digit_muscle_anywhere_is_a_roll():
    """THE FINDING. Zero of the 40 digit muscles rotates a bone about
    its own length.

    The negative control is in the same list: the upper arm and the
    forearm each DO have a twist muscle, so the scan is capable of
    finding one. It finds none on any digit, on either hand.

    Consequence, and it is why this test is the load-bearing one: a
    thumb roll is not something an animation, a gesture or a finger
    tracker can drive. It can only be baked into the rest pose.
    """
    names = _muscle_names()
    digits = [n for n in names
              if any(d in n for d in FOUR_DIGITS + ("Ring",))]
    assert len(digits) == 40, digits

    rolls = [n for n in digits if any(w in n for w in ROLL_WORDS)]
    assert rolls == [], f"a digit roll muscle appeared: {rolls}"

    # The control: the scan CAN see a roll where Unity defines one.
    limb_rolls = [n for n in names if any(w in n for w in ROLL_WORDS)]
    assert "Left Arm Twist In-Out" in limb_rolls
    assert "Left Forearm Twist In-Out" in limb_rolls
    assert len(limb_rolls) >= 8


def test_the_digit_vocabulary_is_four_labels_and_only_one_is_not_a_bend():
    """Stripped of side and digit, every digit muscle is one of four
    labels -- and three of them are flexion. `Spread` is the ONLY
    out-of-plane freedom Unity gives a digit, and there is exactly one
    of it per digit, not one per bone."""
    names = _muscle_names()
    labels = {" ".join(n.split()[2:]) for n in names
              if any(d in n for d in FOUR_DIGITS + ("Ring",))}
    assert labels == {"1 Stretched", "2 Stretched", "3 Stretched",
                      "Spread"}
    spreads = [n for n in names if n.endswith("Thumb Spread")]
    assert len(spreads) == 2, spreads


def test_unity_defines_exactly_three_thumb_slots_and_the_run_saw_them_all():
    """55 humanoid slots exist; the probe enumerated every one.

    `MotionProbe.cs:55-57` walks `Range(0, HumanBodyBones.LastBone)`, so
    the mapped list plus the empty list IS the complete slot inventory.
    49 + 6 = 55, and across all 55 exactly three per side are thumb
    slots. A fourth thumb bone -- a separate metacarpal, say -- has
    nowhere to go.
    """
    code = cshelpers.code_only(BRIDGE / "MotionProbe.cs")
    assert "Enumerable.Range(0, (int)HumanBodyBones.LastBone)" in code

    humanoid = _json(HAND_SWEEP)["humanoid"]
    slots = [m["slot"] for m in humanoid["mapped"]]
    empty = list(humanoid["empty_slots"])
    assert humanoid["mapped_count"] == len(slots) == 49
    assert humanoid["empty_count"] == len(empty) == 6
    assert len(slots) + len(empty) == 55

    every = set(slots) | set(empty)
    thumbs = sorted(s for s in every if "Thumb" in s)
    assert thumbs == [
        "LeftThumbDistal", "LeftThumbIntermediate", "LeftThumbProximal",
        "RightThumbDistal", "RightThumbIntermediate",
        "RightThumbProximal",
    ]
    # And they are a chain, not siblings: Proximal parents the rest.
    paths = {m["slot"]: m["path"] for m in humanoid["mapped"]}
    assert paths["LeftThumbIntermediate"].endswith(
        "LeftHand/LeftThumbProximal/LeftThumbIntermediate")
    assert paths["LeftThumbDistal"].endswith(
        "LeftThumbProximal/LeftThumbIntermediate/LeftThumbDistal")


def test_a_fourth_thumb_bone_would_have_no_humanoid_slot():
    """The manifest maps three thumb bones per side and the hand
    contract counts 24 digit slots -- 4 digits x 3 bones x 2 hands.

    This is the number `z20-cmc-multiaxis` has to design against. Its
    fixture may model a CMC, an MCP and an IP; it may not model a
    metacarpal AND a proximal phalanx as two separately DRIVEN bones,
    because the retargeter has three slots and would leave the fourth
    unmapped and therefore motionless.
    """
    rig = _json(MANIFEST)["rig"]
    thumb = [p for p in rig["human_bones"] if "Thumb" in p["human"]]
    assert len(thumb) == 6
    assert {p["human"] for p in thumb} == {
        f"{side}Thumb{part}"
        for side in ("Left", "Right")
        for part in ("Proximal", "Intermediate", "Distal")
    }
    # Every slot maps to a transform of the same name; no rename hides
    # a fourth segment inside the chain.
    assert all(p["human"] == p["bone"] for p in thumb)

    unity_humanoid = _json(HAND_CONTRACT)["unity_humanoid"]
    assert unity_humanoid["finger_slots_filled"] == 24
    assert unity_humanoid["ring_slots_filled"] == 0
    assert unity_humanoid["expected_unmapped_ring_slots"] == 6


def test_the_bone_to_muscle_grouping_is_inferred_from_ordering_and_not_measured():
    """HONESTY GATE. Four muscles are measured; WHICH BONE OWNS WHICH is
    not.

    The canonical ordering puts `1 Stretched` and `Spread` adjacent and
    ahead of `2 Stretched` and `3 Stretched`, which is a (2, 1, 1) split
    across three bones and gives the CMC two DOFs. Nothing in this
    repository measures that. The one call that settles it is
    `HumanTrait.MuscleFromBone((int)HumanBodyBones.LeftThumbProximal, d)`
    for d in 0..2, and it needs a Unity run this lane does not hold.

    This test exists so the inference cannot quietly become a fact: the
    report must keep saying it is inferred until a run says otherwise.
    """
    names = _muscle_names()
    block = [n for n in names if n.startswith("Left Thumb")]
    assert block.index("Left Thumb Spread") == 1, (
        "Spread is no longer adjacent to `1 Stretched`, so the (2,1,1) "
        "reading of the ordering no longer holds and the report's "
        "inference has to be re-derived")

    text = REPORT.read_text(encoding="utf-8")
    assert "MuscleFromBone" in text
    assert "INFERRED" in text


# --------------------------------------------------------------------
# 2. Rest pose versus driven DOF
# --------------------------------------------------------------------

def test_the_rest_pose_is_the_muscle_reference_and_is_handed_over_whole():
    """`Assemble.cs` captures every transform in its imported REST pose
    into `HumanDescription.skeleton` and calls
    `AvatarBuilder.BuildHumanAvatar`, which runs no T-pose enforcement
    of its own.

    This is the mechanism the whole rest-pose-bake route depends on, and
    it is measured rather than assumed: `RigPose.cs:24-25` records two
    real rest poses and the neutral each produced.
    """
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    assert "AvatarBuilder.BuildHumanAvatar(root," in code
    assert "skeleton = skeleton," in code
    assert "hasTranslationDoF = false," in code

    header = (BRIDGE / "RigPose.cs").read_text(encoding="utf-8")
    assert "rest -23.084 deg  ->  neutral -57.194" in header
    assert "rest   0.000 deg  ->  neutral -37.192" in header


def test_no_bone_ships_an_authored_muscle_limit():
    """A bone ships `useDefaultValues = true` unless the manifest authors it.

    UPDATED (fist-fix, 2026-09-30). This used to assert that `Assemble.cs`
    never mentions `limit.min` / `GetMuscleDefaultMin`. `rig.human_limits`
    (`AuthoredLimit`) made that false and the test had been failing at HEAD.
    The invariant that still matters for THIS lane is unchanged in spirit:
    nothing authors a range implicitly. The default is `true`, the only
    exit is an explicit manifest entry, and every entry in every manifest
    is checked by `test_authored_limits_declared.py`.
    """
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    assert "bone.limit.useDefaultValues = true;" in code
    assert "AuthoredLimit(rig, pair.human" in code
    assert "rig.human_limits == null) return null;" in code


def test_the_rest_pose_roll_requirement_is_prose_with_no_reader():
    """The contracts already require the opposition axis baked into the
    rest pose "in orientation and roll", in four places, and NOTHING
    reads any of them.

    That requirement is correct -- this lane's measurement says roll can
    live nowhere else. It is also decorative: no `.py` and no `.cs` in
    this repository mentions the key.
    """
    unity_humanoid = _json(HAND_CONTRACT)["unity_humanoid"]
    assert unity_humanoid["opposition_in_rest_pose"] is True
    assert "muscle reference" in unity_humanoid[
        "opposition_in_rest_pose_why"]

    thumb_features = [f for f in _json(TOPOLOGY)["features"]
                      if f.get("region") == "thumb"]
    baked = [r for f in thumb_features for r in f.get("requirements", [])
             if "BAKED INTO THE REST POSE" in r]
    assert len(baked) == 1, baked
    assert "in orientation and roll" in baked[0]

    searched, hits = [], []
    for folder in ("factory", "blender_scripts", "unity", "tests"):
        for path in (REPO / folder).rglob("*"):
            if path.suffix in (".py", ".cs") and path.is_file():
                if path.resolve() == Path(__file__).resolve():
                    continue
                searched.append(path)
                if "opposition_in_rest_pose" in path.read_text(
                        encoding="utf-8", errors="replace"):
                    hits.append(str(path.relative_to(REPO)))
    assert searched, "the search found no files, so it proves nothing"
    assert hits == [], f"a reader appeared: {hits}"


# --------------------------------------------------------------------
# 3. What the existing instrument can and cannot see
# --------------------------------------------------------------------

def test_the_one_sided_spread_has_been_given_its_other_direction():
    """REPAIRED 2026-09-05, by the Lead, as item 3 of this lane's own run.

    It was a ONE-SIDED INSTRUMENT and it was the one that mattered here.
    `hand.thumb_spread_out` drives `Thumb Spread` to +1 with nothing
    else, and measured the thumb tip moving 8.09 mm AWAY from the index.
    No step drove it to -1 on its own: `hand.opposition` drives -1 but
    also half-curls all three thumb stretch muscles, so its 87.61 mm
    could not be attributed to the spread.

    **So the direction that WOULD be opposition had never been measured
    in isolation, and the campaign's one Unity opposition number was
    confounded.** This lane called the fix a one-line change it did not
    own; the Lead made it while running the four Unity items this lane
    specified.

    The docstring above is kept in the past tense rather than deleted:
    the confounding is why every earlier Unity opposition figure must be
    read with care, and that outlives the fix.
    """
    code = cshelpers.code_only(BRIDGE / "MotionProbe.cs")
    spread_steps = [line for line in code.splitlines()
                    if 'MuscleContains = "Thumb Spread"' in line]
    assert len(spread_steps) == 3, spread_steps
    assert 'Sweep = "hand.thumb_spread_out"' in code
    assert 'Sweep = "hand.thumb_spread_in"' in code, (
        "the negative control has been removed again; the opposition "
        "direction would go back to being measurable only confounded")

    poses = {p["sweep"]: p for p in _json(HAND_SWEEP)["poses"]}
    assert poses["hand.thumb_spread_out"]["muscles_driven"] == 2
    assert poses["hand.opposition"]["muscles_driven"] == 8

    rest = poses["unity.rest"]["thumb_index_tip_left_m"]
    out = poses["hand.thumb_spread_out"]["thumb_index_tip_left_m"]
    assert rest == 0.10313 and out == 0.11122
    assert round((out - rest) * 1000, 2) == 8.09


def test_the_unity_tip_distance_is_not_the_pinch_gap():
    """A CONTROL AGAINST THE FAILURE THIS CAMPAIGN KEEPS MAKING.

    `thumb_index_tip_left_m` is a distance between two Distal BONE
    TRANSFORMS and touches no mesh. The 5 mm gate is a pad-to-pad
    SURFACE distance measured in Blender. The evidence says so itself,
    and the report must not quote one as the other.

    The best the retargeter achieved over 17 driven poses is 74.72 mm of
    bone-transform separation, from 103.13 mm at rest. That is a
    statement about whether the retargeter can drive them together at
    all. It is not a pinch result and it may never be scored against 5.
    """
    sweep = _json(HAND_SWEEP)
    definition = sweep["metric_definitions"]["thumb_index_tip_left_m"]
    assert "BONE TRANSFORMS" in definition
    assert "THIS IS NOT pad_gap_mm" in definition

    left = [p["thumb_index_tip_left_m"] for p in sweep["poses"]]
    right = [p["thumb_index_tip_right_m"] for p in sweep["poses"]]
    assert len(left) == 17
    assert left == right, "the two hands stopped agreeing"
    assert min(left) == 0.07472
    assert max(left) == 0.15828

    text = REPORT.read_text(encoding="utf-8")
    assert "74.72" in text
    assert "is not the pinch gap" in text.lower()


def test_the_measured_run_is_the_older_lineage_and_the_report_says_so():
    """PROVENANCE. Every number this report quotes off `hand-sweep.json`
    was measured on the 5.0.0-pc-chainrepair lineage, NOT the 8.4.0
    thumb candidate.

    The DOF vocabulary is a property of Unity and carries across. The
    tip distances are properties of that geometry and do not. The report
    has to keep those apart, so this test refuses a report that quotes
    the lineage's numbers without naming the lineage.
    """
    subject = _json(HAND_SWEEP)["subject"]
    assert subject["avatar_id"] == "lord-zyvrax"
    assert "5.0.0-pc-chainrepair" in subject["lineage_note"]
    assert "NOT the 8.4.0" in subject["lineage_note"]
    assert "5.0.0-pc-chainrepair" in _json(PARITY)["subject"][
        "lineage_note"]

    text = REPORT.read_text(encoding="utf-8")
    assert "5.0.0-pc-chainrepair" in text


def test_the_report_answers_the_question_it_was_briefed_to_answer():
    """The brief demands ONE plain statement of three, plus the exact
    Unity run for anything left open. A report that described the
    problem and stopped would be THIN."""
    text = REPORT.read_text(encoding="utf-8")
    assert "## The answer" in text
    # It must commit to representable / not representable, and it must
    # name the run that settles what it could not.
    assert "CANNOT be represented as three independently driven DOFs" \
        in text
    assert "GetMuscleDefaultMin" in text
    assert "the Lead holds that lease" in text
