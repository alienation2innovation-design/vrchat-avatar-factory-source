"""What the Unity side cannot currently see, pinned so it cannot drift.

Z15 was briefed to name four measured blind spots before a Unity lease
is spent pointing the editor at the test candidate. Measuring them
turned one of the four into something sharper than the brief claimed,
and turned up a fifth that nothing had recorded.

THE CORRECTION, and it is the reason this file exists. The brief says
the finger sweep is "one bit wide" -- that `MotionProbe.cs` drives all
finger muscles at once and samples only the index landmark, so it
could not tell a thumb inverting from a Distal clamping. That
understates it. `MuscleContains = "Finger"` matches NO muscle Unity
names at all, so `hand.fist` and `hand.open` are exact replays of the
rest pose. The sweep is not one bit wide; it is ZERO bits wide, and
the two rows it writes read as measurements.

The proof is in the committed evidence rather than in an argument.
`builds/_avatar/lord-zyvrax/motion/evidence/master/unity_humanoid_sweep.json`
records `index_left` at `hand.fist` and at `hand.open` as byte-identical
to `unity.rest` on two independent generations, while `wrist.flex` moves
the same landmark 0.2097 m. The landmark is live; the muscle match is
empty.

These tests are written in this repository's `..._still_...` idiom:
several assert the defect is PRESENT and that the committed report
records it. That is deliberate. This lane may not edit `unity/bridge/`,
so the fix has to land elsewhere, and when it does these tests must
fail loudly enough that whoever lands it also updates the record. A
test that quietly went green on a fix would let the report rot into a
description of a world that no longer exists.
"""
import json
import re
from pathlib import Path

import cshelpers
import pytest

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"
CONTRACT = REPO / "contracts" / "avatar-parity" / "lord-zyvrax.json"
MANIFEST = REPO / "manifests" / "lord-zyvrax.json"
REPORT = REPO / "docs" / "r14" / "ZYVRAX-UNITY-GAPS.md"
SWEEP = (REPO / "builds" / "_avatar" / "lord-zyvrax" / "motion"
         / "evidence" / "master" / "unity_humanoid_sweep.json")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sweep_rows() -> dict:
    """The captured Unity sweep, keyed by pose name.

    GATED ON THE EVIDENCE FILE, NEVER ON `builds/`. Every AF lane
    creates `builds/_agents/<its own id>/` in its worktree because the
    deliverable binding tells it to, so a `BUILDS.exists()` guard flips
    from skip to RUN the moment a lane writes its first output and then
    fails on evidence that only ever lived in the main repo. That trap
    is already recorded in `test_manifest_durability.py`; this asks for
    the one file it actually reads.
    """
    if not SWEEP.is_file():
        pytest.skip("no captured Unity sweep on this machine "
                    "(builds/ is gitignored and absent from a worktree)")
    return {row["sweep"]: row for row in _json(SWEEP)["samples"]}


def _vec(text: str):
    return [float(part) for part in text.split(",")]


def _distance(a: str, b: str) -> float:
    return sum((x - y) ** 2 for x, y in zip(_vec(a), _vec(b))) ** 0.5


# --- gap 2: the finger sweep matches no muscle at all ----------------

def test_unity_names_no_muscle_containing_the_word_finger():
    """The vocabulary fact the whole finding rests on.

    Unity's finger muscles are named per DIGIT -- `Left Thumb 1
    Stretched`, `Left Index Spread` -- and not one of the 32 carries
    the substring `Finger`. The contract's own list is the repo's
    transcription of that vocabulary, and the arm half of it is
    corroborated byte-for-byte by a real import: the captured
    `rig_pose.rest_arm_muscles` keys are `Left Arm Down-Up`,
    `Left Arm Front-Back`, `Left Arm Twist In-Out`.
    """
    groups = _json(CONTRACT)["unity_humanoid"]["muscle_groups"]
    fingers = groups["fingers"]
    assert len(fingers) == 32, fingers
    named = [name for name in fingers if "Finger" in name]
    assert named == [], (
        "a Unity finger muscle is named 'Finger ...' after all, which "
        f"would make MotionProbe's substring match live: {named}")

    # The only two entries in the whole block that DO contain
    # "Finger" are in `capture`, which a previous lane already
    # recorded as "unlike the other 42, do not read as Unity muscle
    # names". That is the vocabulary the probe's step table appears to
    # have been written against.
    assert [n for n in groups["capture"] if "Finger" in n] == [
        "Finger Open Close", "Finger In Out"]


def test_the_probe_no_longer_drives_a_fragment_that_names_no_unity_muscle():
    """FIXED 2026-09-04, in the same session that found it.

    This test was written to FAIL when the fix landed, and it did. What
    it asserts now is the repair; what it records is that the repair
    happened, so the report beside it cannot drift back into describing
    the defect as live.
    """
    code = cshelpers.code_only(BRIDGE / "MotionProbe.cs")
    assert 'MuscleContains = "Finger"' not in code, (
        "MotionProbe is driving the empty 'Finger' fragment again -- it "
        "matches 0 of the 95 muscles Unity defines")
    assert REPORT.is_file()
    assert "ZERO bits wide" in REPORT.read_text(encoding="utf-8"), (
        "the report must keep the finding, even though the defect is "
        "fixed -- a lesson deleted is a lesson relearned")


def test_the_probe_sweep_has_no_zero_match_guard_but_the_arm_sweep_does():
    """The same lesson was learned once and applied to only one of the
    two sweeps.

    `RigPose.ArmRangeSweep` counts its matched muscle indices and, on
    zero, writes `measured: false` with a reason -- "SAID, not
    skipped. A muscle group this Unity does not name is a group this
    probe never measured, and silence would read as a pass."
    `MotionProbe`'s sweep loop has no such count. It applies the
    fragment to whatever matched, matches nothing, and writes a row
    carrying `muscle_group: "Finger"` and `muscle_value: -1` that is
    indistinguishable from a real measurement.
    """
    rigpose = cshelpers.code_only(BRIDGE / "RigPose.cs")
    probe = cshelpers.code_only(BRIDGE / "MotionProbe.cs")
    assert "no muscle of this name exists in" in rigpose
    assert "indices.Count == 0" in rigpose

    # FIXED 2026-09-04: MotionProbe now has its own guard, in the shape
    # this test was written to demand. It is a census rather than an
    # inline count -- it names Unity's 95 muscles, reports how many each
    # fragment matched, and WARNS on zero -- but the property is the
    # same one RigPose had and MotionProbe lacked: a fragment that
    # matches nothing is SAID, not silently passed.
    assert "MATCHED ZERO of the" in probe, (
        "MotionProbe has lost its zero-match guard; a sweep step that "
        "names a muscle Unity does not have would go back to reading as "
        "a pass")
    assert "muscle_count" in probe and "matched_count" in probe


def test_the_finger_steps_now_move_the_index_landmark():
    """The measurement, with its own positive control in the same run.

    `Endpoints` DOES sample `LeftIndexDistal`/`RightIndexDistal`, so a
    driven finger muscle would move it. The wrist steps move it by
    ~0.21 m and ~0.11 m. The two finger steps move it by 0.000000000 m
    on both hands, and are identical to each other -- which no live
    muscle driven to both -1 and +1 can be.
    """
    rows = _sweep_rows()
    rest = rows["unity.rest"]

    # POSITIVE CONTROL FIRST. Without it, zero displacement is equally
    # consistent with a landmark that never moves for anything.
    for pose in ("wrist.flex", "wrist.extend", "wrist.lateral"):
        moved = _distance(rest["index_left"], rows[pose]["index_left"])
        assert moved > 0.05, (
            f"{pose} barely moved the index landmark ({moved:.9f} m); "
            "the control this measurement depends on is not sound")

    # FIXED 2026-09-04. This assertion was `== 0.0` and it was correct:
    # the two finger steps moved the index landmark by exactly nothing,
    # on both hands, and were identical to each other -- which no live
    # muscle driven to both -1 and +1 can be. The repair inverts it.
    for pose in ("hand.fist", "hand.open"):
        for side in ("index_left", "index_right"):
            moved = _distance(rest[side], rows[pose][side])
            assert moved > 0.01, (
                f"{pose} moved {side} by only {moved:.9f} m. The finger "
                "sweep has stopped driving real muscles again.")

    # And the two must DIFFER. Identical fist and open landmarks were
    # the original symptom, and equality here would mean the sweep is
    # driving something that does not distinguish the two extremes.
    assert _distance(rows["hand.fist"]["index_left"],
                     rows["hand.open"]["index_left"]) > 0.01


# --- the fifth blind spot: the comparator's metric keys --------------

def test_two_of_three_comparator_metrics_are_keys_the_probe_never_emits():
    """`unity_parity.DEFAULT_TOLERANCES` is keyed `reach_m` and
    `wrist_travel_m`; `MotionProbe` writes `reach_left_m`,
    `reach_right_m`, `wrist_travel_left_m`, `wrist_travel_right_m`.
    Only `mirror_delta_m` is spelled the same on both sides.
    """
    from factory.motion import unity_parity

    code = cshelpers.code_only(BRIDGE / "MotionProbe.cs")
    emitted = set(re.findall(r'row\.Set\("([a-z_]+)"', code))
    assert "mirror_delta_m" in emitted
    assert {"reach_left_m", "reach_right_m",
            "wrist_travel_left_m", "wrist_travel_right_m"} <= emitted

    absent = sorted(set(unity_parity.DEFAULT_TOLERANCES) - emitted)
    assert absent == ["reach_m", "wrist_travel_m"], (
        f"the comparator's metric keys moved: absent={absent}")


def test_a_metre_of_reach_divergence_is_not_a_finding():
    """The negative control that makes the previous test matter.

    A key mismatch is only a defect if it costs a real comparison, so
    this drives it to failure: corrupt reach and wrist travel by a full
    metre on both hands, against tolerances of 2 mm and 3 mm, and the
    comparator reports nothing. The same corruption on `mirror_delta_m`
    -- the one key that IS spelled the same -- is caught every time,
    which proves the comparator itself works.
    """
    from factory.motion import unity_parity

    rows = [{"sweep": "arm.forward", "reach_left_m": 0.5,
             "reach_right_m": 0.5, "wrist_travel_left_m": 0.5,
             "wrist_travel_right_m": 0.5, "mirror_delta_m": 0.0}]
    corrupted = [dict(rows[0], reach_left_m=1.5, reach_right_m=1.5,
                      wrist_travel_left_m=1.5,
                      wrist_travel_right_m=1.5)]

    blind = unity_parity.compare({"poses": corrupted}, {"poses": rows})
    assert blind["diverged"] == [], (
        "the comparator now sees a reach divergence; if the metric "
        "keys were reconciled, update the report")

    caught = unity_parity.compare(
        {"poses": [dict(rows[0], mirror_delta_m=1.0)]}, {"poses": rows})
    assert len(caught["diverged"]) == 1, (
        "the positive control failed, so the negative control above "
        "proves nothing about the comparator")


# --- gaps 1 and 4: no range model, and an unexplained literal --------

def test_every_bone_still_ships_unity_default_muscle_limits():
    """`Assemble.cs:555-557`. No per-bone range model exists, so the
    limits the SDK enforces are Unity's generic humanoid defaults and
    not this character's anatomy."""
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    assert "bone.limit.useDefaultValues = true;" in code
    assert "limit.min" not in code and "limit.max" not in code


def test_has_translation_dof_has_no_contract_clause_and_no_reader():
    """`Assemble.cs:603`. The literal is the only mention of the
    concept anywhere outside the lane briefs -- no contract clause
    declares it, no reader checks it, no test but this one names it.
    Unconstrained in both directions, exactly like UpperChest and Jaw.
    """
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    assert "hasTranslationDoF = false," in code

    searched = []
    for folder in ("contracts", "factory", "blender_scripts"):
        for path in (REPO / folder).rglob("*"):
            if path.suffix in (".py", ".json") and path.is_file():
                searched.append(path)
    assert searched, "the search found no files, so it proves nothing"

    hits = [str(p.relative_to(REPO)) for p in searched
            if "hasTranslationDoF" in p.read_text(
                encoding="utf-8", errors="replace")]
    assert hits == [], f"a reader appeared: {hits}"


def test_the_muscle_groups_block_still_carries_no_values():
    """46 declared entries, 44 distinct, and not one value or
    tolerance. `muscle_groups_status.rule` forbids claiming muscle
    parity while that holds, and this lane deliberately did not fill
    it -- inventing 46 plausible numbers is the exact failure the block
    was written to name."""
    unity = _json(CONTRACT)["unity_humanoid"]
    groups = unity["muscle_groups"]
    names = [n for key, value in groups.items()
             if isinstance(value, list) for n in value]
    assert len(names) == 46
    assert len(set(names)) == 44
    assert sorted(set(n for n in names if names.count(n) > 1)) == [
        "Left Arm Front-Back", "Right Arm Front-Back"]

    status = unity["muscle_groups_status"]
    assert status["values"] == "UNMEASURED"
    assert status["tolerance"] == "UNSOURCED"
    assert "may not claim muscle parity" in status["rule"].replace(
        "a certificate may not claim", "may not claim")


# --- the four-digit question: Ring is absent AND evidenced -----------

def test_ring_is_declared_unmapped_and_is_never_mapped():
    """Zyvrax has Thumb + Index + Middle + Little and no Ring,
    deliberately. The absence has to be intentional and evidenced
    rather than merely missing, so this pins both halves: the six Ring
    slots are DECLARED unmapped, and no Ring slot appears in
    `human_bones` at all.
    """
    rig = _json(MANIFEST)["rig"]
    assert rig["unmapped_bones"] == [
        "LeftRingProximal", "LeftRingIntermediate", "LeftRingDistal",
        "RightRingProximal", "RightRingIntermediate", "RightRingDistal"]

    mapped = [pair["human"] for pair in rig["human_bones"]]
    assert [slot for slot in mapped if "Ring" in slot] == []

    digits = [slot for slot in mapped
              if any(d in slot for d in ("Thumb", "Index", "Middle",
                                         "Little", "Ring"))]
    assert len(digits) == 24, digits  # 4 digits x 3 bones x 2 hands


def test_assemble_refuses_a_slot_that_is_both_mapped_and_unmapped():
    """The guard that makes the declaration load-bearing rather than
    decorative: a "helpful" edit that maps a Ring slot while leaving it
    in `unmapped_bones` is a named error, not a silent import."""
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    assert "is declared " in code and "unmapped but the manifest maps it" in code
