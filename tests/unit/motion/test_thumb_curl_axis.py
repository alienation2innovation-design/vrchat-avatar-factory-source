"""The Thumb's CURL axis: declared, derived, and driven to failure.

WHAT THIS FILE IS FOR. `fist` and `point` are two of the ten poses in
Gary's review matrix, and both drive a CURL channel on the Thumb.
`poseproof.CONTRACT_AXES['CURL']` cites `digit_axis.elect_closing_axis`
-- A FUNCTION, NOT A CONTRACT KEY -- so which of that function's two
objectives produced the axis belongs to whoever built the `digit_axes`
mapping, and nothing in the tree asserts it. Measured on the shipped
master the two candidates are 56.391 degrees apart and put the thumb
tip 86.971 mm apart at the 90 degrees those poses drive. Two of the
sixteen panels Gary judges the hand on are produced by that choice.

HOW IT IS WRITTEN SO IT CAN ONLY PASS FOR THE RIGHT REASON.

  * THE RIG IS THE MEASURED ONE. `tests/fixtures/motion/
    lord-zyvrax-hand-rest.json`, whose armature-space frames are
    RECOVERED from the dump and then checked against a quantity the
    dump records independently -- each bone's `direction`. No
    synthetic skeleton stands in for it anywhere here.
  * THE FIXTURE CARRIES TWO STATES AND ONLY ONE IS AUTHORED AGAINST.
    `master` measures a 49.3406 mm thumb, which is the anatomy
    contract's CURRENT 49.34; `c15_solved` measures 112.0 mm, which is
    the WITHDRAWN 1.7.0-pc-wave3. `test_the_withdrawn_lineage_is_a
    _different_hand` measures the difference rather than asserting it.
  * EVERY CLAIM IS DRIVEN TO FAILURE. The declared objective is not
    merely asserted to be reasonable: the rival objective is elected
    beside it and swept, and the discriminator is whether a rotation
    about each hinge can EVER bring the thumb pad to the Index pad.
  * THE PROPOSAL IS READ OUT OF THE COMMITTED REPORT. `builds/` is
    gitignored and largely invisible from a worktree, so
    `docs/r14/ZYVRAX-THUMB-CURL-AXIS.md` carries the patches and this
    file re-applies them, exactly as `test_opposition_axis.py` does
    for lane z11 rather than inventing a second mechanism.
  * IT PASSES BEFORE AND AFTER THE LEAD APPLIES THE PROPOSAL. The
    applier short-circuits when every added line is already present,
    so these assertions measure the LIVE tree either way.

WHAT THIS FILE DOES NOT CLAIM. Nothing about whether this hand
opposes: it does not. `opposability_evidence.opposable` is false with a
measurement behind it and this file asserts that it stays false. It
tunes no threshold, relaxes no gate, and approves no picture.
"""
from __future__ import annotations

import json
import math
import re
import sys
import types
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod
from factory.motion import digit_axis as da
from factory.motion import poseexec as px
from factory.motion import poseproof as pp

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT = REPO_ROOT / "docs" / "r14" / "ZYVRAX-THUMB-CURL-AXIS.md"
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "lord-zyvrax-hand-rest.json")
SCHEMA = REPO_ROOT / "schema" / "af-anatomy-contract-1.schema.json"
ANATOMY = REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json"
POSEPROOF = REPO_ROOT / "factory" / "motion" / "poseproof.py"
POSEEXEC = REPO_ROOT / "factory" / "motion" / "poseexec.py"

AVATAR = "lord-zyvrax"
SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")
ARM_CHAIN_DISTAL_FIRST = ("Hand", "LowerArm", "UpperArm", "Shoulder")

CURL_KEY = "hands.digits[].curl_axis"
OPPOSE_KEY = "hands.digits[].opposition_axis"
MM = 1000.0

#: MEASURED on the master rest state, both sides, and quoted in
#: `docs/r14/ZYVRAX-THUMB-CURL-AXIS.md`. These are AGREEMENT BOUNDS on
#: numbers this file re-derives, not thresholds any verdict reads.
CANDIDATES_APART_DEG = 56.391
CANDIDATES_APART_TOL_DEG = 0.002
FIST_TIP_SEPARATION_MM = 86.971
FIST_TIP_SEPARATION_TOL_MM = 0.001

#: The recovery agrees with the dump's independently recorded bone
#: directions to well under this; it gates nothing. Same bound
#: `test_pose_executability.py` uses, for the same reason.
FRAME_RECOVERY_TOL_DEG = 0.01

#: Two derivations that name the same target, pivot, reach and
#: function must produce the SAME hinge. This is a float-agreement
#: bound on an identity, not a tolerance on a design choice: measured,
#: the two agree to 0.0 degrees exactly on both sides.
IDENTICAL_HINGE_TOL_DEG = 1.0e-9

#: A rotation axis is a pseudo-vector, so reflect_X(Right) must equal
#: MINUS Left. Measured worst case over both states and both
#: candidates is 0.0013 degrees, from the fixture's 1e-6 rounding.
MIRROR_TOL_DEG = 0.01


# =====================================================================
# The rig, RECOVERED from the measured fixture
# =====================================================================

def _document() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _parent_space_frame(record) -> tuple:
    """`Bone.x_axis`/`z_axis` are the bone's frame in its PARENT's
    space, as the fixture's own `reading` field states. `y = z x x`
    completes the right-handed triple."""
    x = tuple(record["x_axis"])
    z = tuple(record["z_axis"])
    return (x, da.cross(z, x), z)


def _armature_frames(bones: dict, side: str) -> dict:
    """Armature-space rest frames for one arm and one hand.

    The hand's roll is solved from the requirement that its frame carry
    each digit's parent-space direction onto that digit's known
    armature-space direction: four digits, one unknown, so the answer
    is over-determined. The arm chain is then solved upward from the
    hand. Every recovered frame is checked against the dump's own
    `direction` in `test_the_rig_is_read_not_fitted`, which is what
    makes this a reading of the rig rather than a fit to it.
    """
    direction = tuple(bones[side + "Hand"]["direction"])
    estimates = [
        da.solve_parent_roll(
            direction,
            _parent_space_frame(bones[side + digit + "Proximal"])[1],
            tuple(bones[side + digit + "Proximal"]["direction"]))
        for digit in DIGITS]
    frames = {side + "Hand": da.frame_from_roll(
        direction, sum(estimates) / len(estimates))}
    for digit in DIGITS:
        parent = side + "Hand"
        for joint in JOINTS:
            name = side + digit + joint
            frames[name] = da.mat_mul(frames[parent],
                                      _parent_space_frame(bones[name]))
            parent = name
    chain = [side + part for part in ARM_CHAIN_DISTAL_FIRST]
    for child, parent in zip(chain, chain[1:]):
        frames[parent] = da.mat_mul(
            frames[child],
            da.mat_transpose(_parent_space_frame(bones[child])))
    return frames


def _rig(state: str = "master", side: str = "Left"):
    bones = _document()["states"][state]["bones"]
    frames = _armature_frames(bones, side)
    return px.rig_from_bone_table({
        name: {"head": bones[name]["head_local"],
               "tail": bones[name]["tail_local"],
               "frame": frame,
               "parent": bones[name].get("parent")}
        for name, frame in frames.items()})


def _digit_rest(rig, side: str, digit: str):
    return da.DigitRest(
        digit, tuple(rig.bones[side + digit + joint] for joint in JOINTS))


def _palm_normal(rig, side: str):
    hand = rig.bones[side + "Hand"]
    return da.palm_normal(rig.bones[side + "IndexProximal"].head,
                          rig.bones[side + "LittleProximal"].head,
                          hand.head, hand.tail)


def _point(rig, side: str, template: str):
    """Resolve a contract point template such as
    `{side}IndexDistal.tail` against the rig."""
    bone, end = template.format(side=side).split(".")
    return getattr(rig.bones[bone], end)


def _line_angle(a, b) -> float:
    """The angle between two HINGE LINES, folded into [0, 90].

    A hinge is a LINE, not an arrow: 179 degrees apart is 1 degree
    apart, and comparing raw `angle_between` would report two axes as
    wildly different when they describe the same plane of rotation.
    """
    deg = math.degrees(da.angle_between(a, b))
    return min(deg, 180.0 - deg)


def _tip_after(rig, side: str, axis, degrees: float):
    """Where the thumb tip lands after a rigid rotation about `axis`
    through the proximal head.

    THE SAME MOTION `poseexec` APPLIES, not a model of it:
    `role_bone` resolves `digit:Thumb` to the PROXIMAL joint, and
    `apply_motions` rotates that bone and its whole subtree about an
    axis through the pivot bone's HEAD.

    Positions only. `acos((trace - 1) / 2)` is catastrophically
    ill-conditioned at zero -- the recovered frames sit off SO(3) by
    1.65e-6 because the fixture rounds to 1e-6, and that estimator
    turns the rounding into 0.104 degrees on a bone that did not move
    -- so no rotation angle is ever recovered from a matrix here.
    """
    thumb = _digit_rest(rig, side, "Thumb")
    pivot = thumb.proximal.head
    rotation = da.rotation_about(axis, math.radians(degrees))
    return da.add(pivot,
                  da.mat_apply(rotation, da.sub(thumb.tip.tail, pivot)))


def _min_gap_mm(rig, side: str, axis, target, step: float = 0.05) -> tuple:
    """The nearest a single rotation about `axis` brings the thumb tip
    to `target`, swept over the whole circle.

    THE DISCRIMINATOR THAT DOES NOT DEPEND ON TASTE. "Which hinge looks
    more like a thumb" is an opinion; "can a rotation about this hinge
    ever bring the thumb pad to the Index pad" is a measurement, and
    the two candidates answer it 23.5 mm apart.

    It is a SWEEP OF THE REST POSE, not a solve and not a pinch
    result: it says what one hinge admits, and the thumb solver's job
    under ruling 5 is a different question with a different answer.
    """
    best = (float("inf"), None)
    steps = int(round(360.0 / step))
    for index in range(-steps // 2, steps // 2 + 1):
        degrees = index * step
        gap = da.length(da.sub(_tip_after(rig, side, axis, degrees), target))
        if gap < best[0]:
            best = (gap, degrees)
    return best[0] * MM, best[1]


# =====================================================================
# The proposal, read out of the COMMITTED report
# =====================================================================

def _diff_blocks(text: str) -> dict:
    """Every ```diff block in the report, keyed by the path it edits.

    The key is taken from the diff's own `+++ b/<path>` line rather
    than from the prose around it, so a heading that drifts from the
    patch under it cannot silently rename a target.
    """
    out = {}
    for body in re.findall(r"```diff\n(.*?)```", text, re.S):
        target = re.search(r"^\+\+\+ b/(\S+)", body, re.M)
        assert target, "a diff block carries no +++ header"
        path = target.group(1)
        assert path not in out, f"two diff blocks edit {path}"
        out[path] = body
    return out


def _already_applied(original: str, diff: str) -> bool:
    """Is every line this diff ADDS already present, in order?

    Re-applying an applied patch fails on context -- correctly, since
    `_apply_unified` refuses rather than resyncing -- and that failure
    would read as the patch being broken rather than as it having
    landed. So this file short-circuits: once the additions are there,
    the live artefact IS the patched artefact and is returned
    unchanged, and every assertion below then measures the live tree.

    Deliberately not a hash. A hash goes stale the moment anybody
    touches an unrelated line, and these tests would then fail for a
    reason with nothing to do with the axis.
    """
    added = [line[1:] for line in diff.split("\n")
             if line.startswith("+") and not line.startswith("+++")]
    if not added:
        return False
    src = original.split("\n")
    cursor = 0
    for want in added:
        while cursor < len(src) and src[cursor] != want:
            cursor += 1
        if cursor >= len(src):
            return False
        cursor += 1
    return True


def _apply_unified(original: str, diff: str) -> str:
    """Apply a unified diff. Small on purpose, and strict.

    It refuses on a context mismatch rather than resyncing, because a
    patch that applies "near enough" to a file it was not cut against
    is how a stale proposal lands looking healthy.
    """
    if _already_applied(original, diff):
        return original
    src = original.split("\n")
    out = []
    cursor = 0
    lines = diff.split("\n")
    index = 0
    saw_hunk = False
    while index < len(lines):
        header = re.match(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@",
                          lines[index])
        if not header:
            index += 1
            continue
        saw_hunk = True
        start = int(header.group(1)) - 1
        count = int(header.group(2) or "1")
        out.extend(src[cursor:start])
        cursor = start
        index += 1
        consumed = 0
        while index < len(lines) and consumed < count:
            entry = lines[index]
            if entry.startswith("@@"):
                break
            if entry.startswith("+"):
                out.append(entry[1:])
            elif entry.startswith("-"):
                assert src[cursor] == entry[1:], (
                    "context mismatch at source line %d:\n"
                    "  patch removes %r\n  file has     %r"
                    % (cursor + 1, entry[1:], src[cursor]))
                cursor += 1
                consumed += 1
            elif entry.startswith(" ") or entry == "":
                have = entry[1:] if entry.startswith(" ") else ""
                assert src[cursor] == have, (
                    "context mismatch at source line %d:\n"
                    "  patch expects %r\n  file has      %r"
                    % (cursor + 1, have, src[cursor]))
                out.append(src[cursor])
                cursor += 1
                consumed += 1
            else:
                break
            index += 1
    assert saw_hunk, "the diff carries no hunk"
    out.extend(src[cursor:])
    return "\n".join(out)


@pytest.fixture(scope="module")
def patches() -> dict:
    assert REPORT.is_file(), f"the lane report is missing: {REPORT}"
    blocks = _diff_blocks(REPORT.read_text(encoding="utf-8"))
    for required in ("schema/af-anatomy-contract-1.schema.json",
                     "contracts/anatomy/lord-zyvrax.json",
                     "factory/motion/poseproof.py",
                     "factory/motion/poseexec.py"):
        assert required in blocks, required
    return blocks


@pytest.fixture(scope="module")
def patched_schema(patches) -> dict:
    return json.loads(_apply_unified(
        SCHEMA.read_text(encoding="utf-8"),
        patches["schema/af-anatomy-contract-1.schema.json"]))


@pytest.fixture(scope="module")
def patched_contract(patches) -> dict:
    return json.loads(_apply_unified(
        ANATOMY.read_text(encoding="utf-8"),
        patches["contracts/anatomy/lord-zyvrax.json"]))


@pytest.fixture(scope="module")
def patched_poseproof(patches):
    """The proposed resolver, executed as its own module object.

    Registered in `sys.modules` under a private name because
    `@dataclass` resolves its own module out of there while the class
    body is still executing, and removed again so it can never shadow
    the real `factory.motion.poseproof` for anything else in the suite.
    """
    text = _apply_unified(POSEPROOF.read_text(encoding="utf-8"),
                          patches["factory/motion/poseproof.py"])
    name = "_z14_proposed_poseproof"
    module = types.ModuleType(name)
    module.__file__ = str(POSEPROOF)
    sys.modules[name] = module
    try:
        exec(compile(text, str(POSEPROOF), "exec"), module.__dict__)
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def patched_poseexec(patches, patched_poseproof):
    """The proposed executor, bound to the proposed resolver.

    `poseexec` holds `poseproof` as the module-level name `pp`, so
    rebinding that one name is what makes this pair the proposal rather
    than the proposal half-wired to the shipped resolver.
    """
    text = _apply_unified(POSEEXEC.read_text(encoding="utf-8"),
                          patches["factory/motion/poseexec.py"])
    name = "_z14_proposed_poseexec"
    module = types.ModuleType(name)
    module.__file__ = str(POSEEXEC)
    sys.modules[name] = module
    try:
        exec(compile(text, str(POSEEXEC), "exec"), module.__dict__)
        module.pp = patched_poseproof
        yield module
    finally:
        sys.modules.pop(name, None)


def _thumb(contract: dict) -> dict:
    for digit in contract["hands"]["digits"]:
        if digit["name"] == "Thumb":
            return digit
    raise AssertionError("no Thumb digit in the contract")


def _spec(contract: dict, name: str) -> dict:
    for digit in contract["hands"]["digits"]:
        if digit["name"] == name:
            return digit
    raise AssertionError(f"no {name} digit in the contract")


def _elect(rig, side: str, block: dict, normal=None):
    """Elect one digit's axis exactly as a `curl_axis` block declares.

    The objective is READ, never chosen here: `palm-plane-flexion`
    passes the palm normal, `tip-to-target` withholds it. That is the
    whole content of the declaration.
    """
    digit = block["derivation"]["pivot"].format(side=side).split(".")[0]
    digit = digit[len(side):-len("Proximal")]
    wants_normal = block["objective"] == "palm-plane-flexion"
    return da.elect_closing_axis(
        _digit_rest(rig, side, digit),
        _point(rig, side, block["target"]["point"]),
        normal=normal if wants_normal else None)


# =====================================================================
# 0. The rig this file measures on is READ, not fitted
# =====================================================================

def test_the_rig_is_read_not_fitted():
    """Every recovered frame's second column -- the head-to-tail
    direction, Blender's convention -- must equal the bone's
    armature-space `direction`, which the dump records separately. If
    the recovery were a fit, this is the check it would fail."""
    document = _document()
    for state in document["states"]:
        bones = document["states"][state]["bones"]
        for side in SIDES:
            for name, frame in _armature_frames(bones, side).items():
                want = da.unit(da.sub(bones[name]["tail_local"],
                                      bones[name]["head_local"]))
                error = math.degrees(da.angle_between(want, frame[1]))
                assert error < FRAME_RECOVERY_TOL_DEG, (
                    f"{state}/{side}/{name}: recovered frame is "
                    f"{error} degrees off the dumped direction")


def test_the_withdrawn_lineage_is_a_different_hand():
    """MEASURED, NOT ASSERTED. The fixture carries two states and only
    one may be authored against.

    `master` is the 0.9.0 repaired PC master and measures a 49.3406 mm
    thumb, which is the anatomy contract's CURRENT 49.34.
    `c15_solved` is the withdrawn 1.7.0-pc-wave3 and measures 112.0.
    Reading the withdrawn figure as an authoring target puts the
    required 5 mm pinch out of reach by 38.93 mm.

    `docs/r14/LEAD-NOTE-OPPOSITION-AXIS.md` calls the contract's 49.34
    "a pre-c13 number on the campaign's stale list" and cites 111.9999
    as the measurement. On the committed fixture that is the wrong way
    round, and this test is where that is on the record.
    """
    lengths = {}
    for state in ("master", "c15_solved"):
        rig = _rig(state, "Left")
        thumb = _digit_rest(rig, "Left", "Thumb")
        lengths[state] = da.length(
            da.sub(thumb.tip.tail, thumb.proximal.head)) * MM
    assert lengths["master"] == pytest.approx(49.3406, abs=1e-3)
    assert lengths["c15_solved"] == pytest.approx(112.0, abs=1e-2)

    contract = contracts_mod.load_anatomy(REPO_ROOT, AVATAR)
    declared = _thumb(contract.data)["opposability_evidence"]["lengths_mm"]
    assert declared["Thumb"] == pytest.approx(lengths["master"], abs=0.01), (
        "the anatomy contract's 49.34 agrees with the MASTER, so it is "
        "current; it is the 111.9999 that belongs to the withdrawn "
        "lineage")


# =====================================================================
# 1. The defect, measured on the tree as it stands
# =====================================================================

def test_the_two_candidate_thumb_hinges_are_56_degrees_apart():
    """`digit_axis.elect_closing_axis` offers two objectives and the
    contract, before this proposal, named neither for the Thumb.

    The palm-plane objective is the fingers'; the aim objective is the
    one `opposition_axis` declares. On this rig they are 56.391 degrees
    apart, and `fist` and `point` both drive one of them.
    """
    for side in SIDES:
        rig = _rig("master", side)
        thumb = _digit_rest(rig, side, "Thumb")
        palm_plane = da.elect_closing_axis(
            thumb, rig.bones[side + "Hand"].head,
            normal=_palm_normal(rig, side))
        aimed = da.elect_closing_axis(
            thumb, rig.bones[side + "IndexDistal"].tail, normal=None)
        assert palm_plane.basis == "palm-plane-flexion"
        assert aimed.basis == "tip-to-target"
        apart = _line_angle(palm_plane.axis, aimed.axis)
        assert apart == pytest.approx(CANDIDATES_APART_DEG,
                                      abs=CANDIDATES_APART_TOL_DEG), (
            f"{side}: candidates {apart} degrees apart")


def test_the_undeclared_choice_moves_the_fist_thumb_87_mm():
    """WHAT IT COSTS GARY. `fist` and `point` drive the Thumb 90
    degrees. The TRAVEL is identical under either candidate -- both
    hinges are perpendicular to the thumb's reach, so the tip sweeps
    the same 69.778 mm circle -- and the DIRECTION is not: the two
    frames put the thumb tip 86.971 mm apart, which is 1.76 thumb
    lengths on a 49.341 mm thumb.

    That is why "the pose is EXECUTABLE" was never the answer. The
    armature moved either way.
    """
    for side in SIDES:
        rig = _rig("master", side)
        thumb = _digit_rest(rig, side, "Thumb")
        palm_plane = da.elect_closing_axis(
            thumb, rig.bones[side + "Hand"].head,
            normal=_palm_normal(rig, side))
        aimed = da.elect_closing_axis(
            thumb, rig.bones[side + "IndexDistal"].tail, normal=None)
        under_palm = _tip_after(rig, side, palm_plane.axis, 90.0)
        under_aim = _tip_after(rig, side, aimed.axis, 90.0)
        rest = thumb.tip.tail

        travel_palm = da.length(da.sub(under_palm, rest)) * MM
        travel_aim = da.length(da.sub(under_aim, rest)) * MM
        assert travel_palm == pytest.approx(travel_aim, abs=1e-6), (
            "the two candidates differ in DIRECTION, not in how far "
            "the tip travels; if these ever diverge the claim above "
            "is wrong")

        apart = da.length(da.sub(under_palm, under_aim)) * MM
        assert apart == pytest.approx(FIST_TIP_SEPARATION_MM,
                                      abs=FIST_TIP_SEPARATION_TOL_MM), (
            f"{side}: the two `fist` thumbs land {apart} mm apart")


def test_curl_cites_a_function_until_the_proposal_lands():
    """The defect in one line, and the fix in the same line.

    Before the proposal `CONTRACT_AXES['CURL']['cite']` names a
    FUNCTION, so an absent axis refuses but a PRESENT one is never
    checked. After it, the cite is a contract key and the objective is
    asserted. Either state is legitimate here; a third one is not.
    """
    assert pp.CONTRACT_AXES["CURL"]["cite"] in (
        "digit_axis.elect_closing_axis", CURL_KEY)
    assert pp.CONTRACT_AXES["OPPOSE"]["cite"] == OPPOSE_KEY


# =====================================================================
# 2. The declaration, and why it is the one it is
# =====================================================================

def test_the_declaration_is_a_target_and_a_derivation_never_a_vector(
        patched_contract):
    """A rotation axis is a PSEUDO-VECTOR, so a vector typed once and
    mirrored componentwise curls one thumb across the palm and the
    other away from it. The declaration therefore carries a target and
    a derivation and no components at all -- the shape
    `opposition_axis` already landed, deliberately not a second one.
    """
    for name in DIGITS:
        block = _spec(patched_contract, name)["curl_axis"]
        assert block["kind"] == "derived"
        assert block["objective"] in ("palm-plane-flexion", "tip-to-target")
        assert block["objective"] == block["derivation"]["required_basis"], (
            f"{name}: the objective ASKED FOR and the basis the "
            f"elector must REPORT are two halves of one statement and "
            f"a declaration whose halves disagree can never resolve")
        assert block["derivation"]["function"] == (
            "factory.motion.digit_axis.elect_closing_axis")
        assert block["falsified_by"], name

        # NO COMPONENTS ANYWHERE, at any depth. A `kind` enum that only
        # admits "derived" is a promise; this is the check. Prose may
        # quote a measurement -- the blocks cite 56.391 and 3.209 --
        # but no value in the tree may BE a vector.
        def _no_triples(node, path=()):
            if isinstance(node, dict):
                for key, value in node.items():
                    _no_triples(value, path + (key,))
            elif isinstance(node, (list, tuple)):
                numeric = [v for v in node if isinstance(v, (int, float))]
                assert len(numeric) != 3 or len(node) != 3, (
                    f"{name}: {'.'.join(path)} holds a 3-vector, and a "
                    f"rotation axis typed into a contract is the exact "
                    f"failure `kind: derived` exists to prevent")
                for index, value in enumerate(node):
                    _no_triples(value, path + (str(index),))

        _no_triples(block)


def test_the_thumb_curl_axis_and_the_opposition_axis_are_one_hinge(
        patched_contract):
    """THE CONSTRAINT THAT DECIDES THIS LANE.

    `opposition_axis` is a transitive input to every one of ruling 5's
    steps 3, 4, 5 and 6 -- found by mutating the dependency graph, so
    no ordering exists in which any later step precedes it. A curl
    declaration that differed from it would be a second and earlier
    authority over the same thumb, which is the same defect twice.

    Same target, same pivot, same reach, same function, same withheld
    normal. The two blocks are declared SEPARATELY so that their
    agreement is falsifiable; sharing one key would make it
    unfalsifiable by construction.
    """
    thumb = _thumb(patched_contract)
    curl = thumb["curl_axis"]
    oppose = thumb["opposition_axis"]
    assert curl["objective"] == "tip-to-target"
    assert curl["target"]["point"] == oppose["target"]["point"]
    assert curl["target"]["point"] == "{side}IndexDistal.tail"
    for key in ("function", "required_basis", "pivot", "reach"):
        assert curl["derivation"][key] == oppose["derivation"][key], key

    for side in SIDES:
        rig = _rig("master", side)
        normal = _palm_normal(rig, side)
        elected_curl = _elect(rig, side, curl, normal)
        elected_oppose = da.elect_closing_axis(
            _digit_rest(rig, side, "Thumb"),
            _point(rig, side, oppose["target"]["point"]), normal=None)
        assert elected_curl.basis == "tip-to-target"
        apart = math.degrees(
            da.angle_between(elected_curl.axis, elected_oppose.axis))
        assert apart < IDENTICAL_HINGE_TOL_DEG, (
            f"{side}: the two declarations derive hinges {apart} "
            f"degrees apart; they name one derivation and must "
            f"produce one hinge")


def test_the_declared_thumb_hinge_is_not_the_fingers_hinge(
        patched_contract):
    """Ruling 4 makes this a FUNCTIONAL opposable thumb, and a thumb
    that curls in the fingers' plane cannot oppose.

    The three fingers are declared under the palm-plane objective and
    stay within the master's own 5.8 degree spread of each other; the
    thumb is declared 56.391 degrees away from all of them. If that
    ever collapses, the thumb has quietly rejoined the paw.
    """
    for side in SIDES:
        rig = _rig("master", side)
        normal = _palm_normal(rig, side)
        elected = {name: _elect(rig, side,
                                _spec(patched_contract, name)["curl_axis"],
                                normal)
                   for name in DIGITS}
        for name in ("Index", "Middle", "Little"):
            assert elected[name].basis == "palm-plane-flexion", name
            apart = _line_angle(elected["Thumb"].axis, elected[name].axis)
            assert apart > 45.0, (
                f"{side}: the declared Thumb hinge is only {apart} "
                f"degrees from {name}'s; a thumb that curls in the "
                f"fingers' plane cannot oppose")

        fingers = [elected[n].axis for n in ("Index", "Middle", "Little")]
        spread = max(_line_angle(a, b) for a in fingers for b in fingers)
        assert spread < 10.0, (
            f"{side}: the three fingers spread {spread} degrees; they "
            f"must curl alongside each other, not converge -- aiming "
            f"them instead spreads them 76.6")


def test_only_the_declared_objective_can_reach_the_index_pad(
        patched_contract):
    """THE FALSIFIER THAT DOES NOT DEPEND ON TASTE.

    Swept over the whole circle on the rest pose, a rotation about the
    declared hinge brings the thumb pad to within 3.209 mm of the Index
    pad -- the geometric floor, which is the difference between the
    thumb's 49.341 mm reach and the 46.132 mm to the target. About the
    fingers' palm-plane hinge the nearest approach is 26.703 mm, and no
    angle does better.

    So the undeclared choice was not merely a direction: under it the
    5 mm pinch ruling 4 requires is UNREACHABLE about that hinge by
    21.70 mm, at any amplitude whatsoever.

    THIS IS NOT A PINCH RESULT. It is the reach one rigid hinge admits
    on the rest pose. The shipped master's `pinch` separates the two
    tips by 12.56 mm and that is the thumb solver's, not this key's.
    """
    thumb = _thumb(patched_contract)
    for side in SIDES:
        rig = _rig("master", side)
        normal = _palm_normal(rig, side)
        target = rig.bones[side + "IndexDistal"].tail
        chain = _digit_rest(rig, side, "Thumb")

        declared_gap, at_deg = _min_gap_mm(
            rig, side, _elect(rig, side, thumb["curl_axis"], normal).axis,
            target)
        palm_gap, _ = _min_gap_mm(
            rig, side,
            da.elect_closing_axis(chain, rig.bones[side + "Hand"].head,
                                  normal=normal).axis,
            target)
        floor = abs(da.length(da.sub(chain.tip.tail, chain.proximal.head))
                    - da.length(da.sub(target, chain.proximal.head))) * MM

        assert declared_gap == pytest.approx(floor, abs=0.01), (
            f"{side}: the declared hinge reaches {declared_gap} mm, "
            f"against a geometric floor of {floor} mm")
        assert declared_gap < 5.0, (
            f"{side}: {declared_gap} mm -- and this is REACH, not a "
            f"solved pinch")
        assert palm_gap > 25.0, (
            f"{side}: the palm-plane hinge reaches {palm_gap} mm")
        assert palm_gap - declared_gap > 20.0, (
            f"{side}: the two objectives are only "
            f"{palm_gap - declared_gap} mm apart on reach; the "
            f"discriminator has stopped discriminating")
        assert at_deg == pytest.approx(
            _elect(rig, side, thumb["curl_axis"], normal).angle_deg,
            abs=0.1), (
            "the nearest approach must land at the elected AIM angle; "
            "anywhere else means the sweep and the elector disagree")


def test_the_chain_bend_plane_is_noise_and_is_refused(patched_contract):
    """THE THIRD CANDIDATE, MEASURED AND REJECTED.

    `digit_axis._chain_normal` -- the `chain-bend-plane` fallback -- is
    the obvious "use the digit's own bend plane" answer, and on this
    thumb it is unusable: consecutive bones are colinear to 0.0021
    degrees, so its raw magnitude is 3.66e-05 and its DIRECTION is
    decided entirely by the fixture's 1e-6 rounding. On the
    `c15_solved` state its two sides then fail the mirror rule by
    53.7 degrees, which a real hinge cannot do.

    The declaration's `required_basis` refuses it by construction, and
    this is the measurement behind that refusal.
    """
    for side in SIDES:
        rig = _rig("master", side)
        raw = da._chain_normal(_digit_rest(rig, side, "Thumb"))
        assert da.length(raw) < 1.0e-4, (
            f"{side}: chain normal magnitude {da.length(raw)}")

    left = da.unit(da._chain_normal(
        _digit_rest(_rig("c15_solved", "Left"), "Left", "Thumb")))
    right = da.unit(da._chain_normal(
        _digit_rest(_rig("c15_solved", "Right"), "Right", "Thumb")))
    reflected = (-right[0], right[1], right[2])
    mirror_error = math.degrees(
        da.angle_between(reflected, tuple(-v for v in left)))
    assert mirror_error > 10.0, (
        "the chain-bend-plane candidate is being rejected BECAUSE it "
        "fails the mirror rule; if it started passing, this test is "
        "citing evidence that no longer exists")

    assert _thumb(patched_contract)["curl_axis"][
        "derivation"]["required_basis"] != "chain-bend-plane"


def test_the_alternative_aim_targets_buy_nothing(patched_contract):
    """WHY THE INDEX PAD AND NOT SOMETHING ELSE.

    Every "fold across the palm" target elects a hinge in one family:
    the Middle tip is 5.76 degrees from the declared one, the Middle
    knuckle 8.63, the palm bone's tail 13.14. Near enough to buy
    nothing, far enough to be a second source of truth -- and the
    Index pad is already the referent `thumb_pinch_gap_mm` measures
    against.

    The palm ORIGIN is a different matter and is the one alternative
    that is measurably wrong: 57.18 degrees away, as far as the
    fingers' own hinge, and on this rig `{side}Hand.head` is the WRIST,
    167.079 mm from a 49.341 mm thumb's tip.
    """
    thumb = _thumb(patched_contract)
    for side in SIDES:
        rig = _rig("master", side)
        chain = _digit_rest(rig, side, "Thumb")
        declared = _elect(rig, side, thumb["curl_axis"],
                          _palm_normal(rig, side)).axis
        family = {
            "MiddleDistal.tail": rig.bones[side + "MiddleDistal"].tail,
            "MiddleProximal.head": rig.bones[side + "MiddleProximal"].head,
            "Hand.tail": rig.bones[side + "Hand"].tail,
        }
        for label, target in family.items():
            apart = _line_angle(
                declared,
                da.elect_closing_axis(chain, target, normal=None).axis)
            assert apart < 15.0, (
                f"{side}/{label}: {apart} degrees from the declared "
                f"hinge -- the aim family has stopped being a family")

        palm_origin = da.elect_closing_axis(
            chain, rig.bones[side + "Hand"].head, normal=None)
        assert _line_angle(declared, palm_origin.axis) > 45.0
        assert palm_origin.angle_deg > 90.0, (
            "aiming at the palm ORIGIN is a reversal on this rig, not "
            "a curl: the wrist is behind the thumb")
        assert da.length(da.sub(chain.tip.tail,
                                rig.bones[side + "Hand"].head)) * MM > 150.0


def test_the_declared_hinge_mirrors_as_a_pseudovector(patched_contract):
    """reflect_X(Right) must equal MINUS Left. It is the property that
    makes a stored vector illegal, and it must hold for the thing the
    declaration actually derives, not merely for the prose about it."""
    thumb = _thumb(patched_contract)
    axes = {}
    for side in SIDES:
        rig = _rig("master", side)
        axes[side] = _elect(rig, side, thumb["curl_axis"],
                            _palm_normal(rig, side)).axis
    reflected = (-axes["Right"][0], axes["Right"][1], axes["Right"][2])
    against_minus = math.degrees(
        da.angle_between(reflected, tuple(-v for v in axes["Left"])))
    against_plus = math.degrees(da.angle_between(reflected, axes["Left"]))
    assert against_minus < MIRROR_TOL_DEG, against_minus
    assert against_plus > 180.0 - MIRROR_TOL_DEG, (
        "reflect_X(Right) must equal MINUS Left, not Left; if it "
        "equalled Left the hinge would be an ordinary vector and a "
        "componentwise mirror would be safe")


# =====================================================================
# 3. The shape fix, and the refusal it preserves
# =====================================================================

def test_one_digit_axes_mapping_serves_both_curl_and_oppose(
        patched_poseproof, patched_contract):
    """THE SECOND HALF OF THE DEFECT.

    `fist` expands `digit:*` over ALL FOUR digits including the Thumb,
    so one `digit_axes` mapping has to serve `fist` and `opposition` on
    the same hand. It could not: the resolver took a CURL axis as a
    bare vector and an OPPOSE axis as a dict, so the dict form raised
    an uncaught `ValueError` inside CURL -- `tuple(float(v) for v in
    vector)` iterating a dict's KEYS -- and the bare form left OPPOSE
    with no basis to assert.

    One shape now: `{"axis": ..., "basis": ClosingAxis.basis}`, which
    is the pair the elector already returns.
    """
    rig = _rig("master", "Left")
    normal = _palm_normal(rig, "Left")
    thumb = _thumb(patched_contract)
    elected = _elect(rig, "Left", thumb["curl_axis"], normal)
    entry = {"axis": elected.axis, "basis": elected.basis}
    digit_axes = {"digit:Thumb": entry}
    curl_axes = {"digit:Thumb": thumb["curl_axis"]}
    oppose_axes = {"digit:Thumb": thumb["opposition_axis"]}

    curl = patched_poseproof.resolve_axis(
        patched_poseproof.Channel("digit:Thumb", "CURL", 90.0), "Left",
        curl_axes=curl_axes, digit_axes=digit_axes)
    assert curl["resolved"] is True
    assert curl["declared_by"] == CURL_KEY
    assert curl["objective"] == "tip-to-target"

    oppose = patched_poseproof.resolve_axis(
        patched_poseproof.Channel("digit:Thumb", "OPPOSE", 60.0), "Left",
        curl_axes=curl_axes, digit_axes=digit_axes,
        opposition_axes=oppose_axes)
    assert oppose["resolved"] is True
    assert oppose["declared_by"] == OPPOSE_KEY
    assert oppose["axis_vector"] == pytest.approx(curl["axis_vector"]), (
        "one thumb, one hinge: the two channels differ in amplitude "
        "and in nothing else")


@pytest.mark.parametrize("axis_name,degrees", [("CURL", 90.0),
                                               ("OPPOSE", 60.0)])
def test_a_bare_vector_is_refused_by_both_branches(
        patched_poseproof, patched_contract, axis_name, degrees):
    """PRESERVE THE REFUSAL -- the property that made this findable.

    A branch that SKIPS was the failure mode: passing a bare vector to
    OPPOSE left the `required_basis` assertion the opposition contract
    calls "an assertion, not a hope" silently unfired, and a skipped
    assertion is indistinguishable from a satisfied one in every
    artefact downstream. Both branches now refuse it.
    """
    rig = _rig("master", "Left")
    thumb = _thumb(patched_contract)
    elected = _elect(rig, "Left", thumb["curl_axis"],
                     _palm_normal(rig, "Left"))
    answer = patched_poseproof.resolve_axis(
        patched_poseproof.Channel("digit:Thumb", axis_name, degrees),
        "Left",
        curl_axes={"digit:Thumb": thumb["curl_axis"]},
        digit_axes={"digit:Thumb": elected.axis},
        opposition_axes={"digit:Thumb": thumb["opposition_axis"]})
    assert answer["resolved"] is False
    assert "carries no basis" in answer["why"]


@pytest.mark.parametrize("axis_name,degrees", [("CURL", 90.0),
                                               ("OPPOSE", 60.0)])
def test_a_wrong_basis_is_refused_by_both_branches(
        patched_poseproof, patched_contract, axis_name, degrees):
    """`palm-plane-flexion` and `chain-bend-plane` both mean the aim
    objective did not apply, and an axis produced under a different
    objective must not be driven under this declaration."""
    rig = _rig("master", "Left")
    thumb = _thumb(patched_contract)
    elected = _elect(rig, "Left", thumb["curl_axis"],
                     _palm_normal(rig, "Left"))
    answer = patched_poseproof.resolve_axis(
        patched_poseproof.Channel("digit:Thumb", axis_name, degrees),
        "Left",
        curl_axes={"digit:Thumb": thumb["curl_axis"]},
        digit_axes={"digit:Thumb": {"axis": elected.axis,
                                    "basis": "palm-plane-flexion"}},
        opposition_axes={"digit:Thumb": thumb["opposition_axis"]})
    assert answer["resolved"] is False
    assert "tip-to-target" in answer["why"]


def test_the_dict_form_no_longer_raises_inside_curl(patched_poseproof):
    """CONTROL, IN THE EXACT SHAPE THAT USED TO EXPLODE.

    `tests/unit/motion/test_pose_executability.py` pinned this with
    `pytest.raises(ValueError)`, on a hand where `fist` expands over
    the Thumb. A resolver designed to refuse rather than guess must not
    raise on a shape its sibling branch demands.
    """
    declared = {"objective": "palm-plane-flexion",
                "derivation": {"required_basis": "palm-plane-flexion"}}
    answer = patched_poseproof.resolve_axis(
        patched_poseproof.Channel("digit:Thumb", "CURL", 90.0), "Left",
        curl_axes={"digit:Thumb": declared},
        digit_axes={"digit:Thumb": {"axis": (1.0, 2.0, 3.0),
                                    "basis": "palm-plane-flexion"}})
    assert answer["resolved"] is True
    assert answer["axis_vector"] == pytest.approx(
        list(da.unit((1.0, 2.0, 3.0))))


def test_an_undeclared_curl_axis_still_refuses(patched_poseproof):
    """CONTROL. The whole point of citing a contract key is that a
    digit nobody declared refuses, exactly as `arms_down` refuses on
    its undeclared abduction axis. A default here would be the choice
    this lane exists to remove.
    """
    nothing = patched_poseproof.resolve_axis(
        patched_poseproof.Channel("digit:Thumb", "CURL", 90.0), "Left",
        digit_axes={"digit:Thumb": {"axis": (0.0, 0.0, 1.0),
                                    "basis": "tip-to-target"}})
    assert nothing["resolved"] is False
    assert "no curl axis is declared" in nothing["why"]
    assert nothing["cite"] == CURL_KEY

    declared_only = patched_poseproof.resolve_axis(
        patched_poseproof.Channel("digit:Thumb", "CURL", 90.0), "Left",
        curl_axes={"digit:Thumb": {
            "objective": "tip-to-target",
            "derivation": {"required_basis": "tip-to-target"}}})
    assert declared_only["resolved"] is False
    assert "none was elected" in declared_only["why"]


def test_the_executor_reads_the_declaration_off_the_contract(
        patched_poseexec, patched_contract):
    """THE DECLARATION IS NOT THE CALLER'S TO SUPPLY.

    `poseproof` deliberately holds no contract; `poseexec` does. So
    `execute_pose` fetches `hands.digits[].curl_axis` itself and no
    caller has to remember to, which is what keeps every existing call
    site honest instead of merely updated.

    A digit with no block is OMITTED, never defaulted.
    """
    contract = contracts_mod.load_anatomy(REPO_ROOT, AVATAR)
    axes = patched_poseexec.curl_axes_from(contract, list(DIGITS))
    if "curl_axis" in _thumb(contract.data):
        assert set(axes) == {"digit:" + name for name in DIGITS}
        assert axes["digit:Thumb"]["objective"] == "tip-to-target"
    else:
        assert axes == {}, (
            "the shipped contract carries no curl_axis yet, so the "
            "executor must supply nothing rather than invent a default")


# =====================================================================
# 4. The ordering hazard, measured
# =====================================================================

def test_the_schema_must_land_before_the_contract(patches, patched_contract):
    """`$defs.digit` has `additionalProperties: false`, so the CONTRACT
    CANNOT LOAD until the schema is widened.

    Applied in the wrong order the contract is rejected four times over
    -- once per digit -- and every gate that loads the anatomy dies with
    it. This is why the two are separate files in the proposal and why
    the apply order is not advisory.
    """
    jsonschema = pytest.importorskip("jsonschema")
    old = json.loads(SCHEMA.read_text(encoding="utf-8"))
    new = json.loads(_apply_unified(
        SCHEMA.read_text(encoding="utf-8"),
        patches["schema/af-anatomy-contract-1.schema.json"]))
    live = json.loads(ANATOMY.read_text(encoding="utf-8"))

    def errors(schema, document):
        return list(jsonschema.Draft202012Validator(schema)
                    .iter_errors(document))

    assert errors(new, patched_contract) == []
    assert errors(new, live) == [], (
        "widening the schema must not invalidate the contract that is "
        "shipped today; the key is optional")
    if "curl_axis" not in _thumb(live):
        wrong_order = errors(old, patched_contract)
        assert len(wrong_order) == len(DIGITS), (
            "the whole hazard is that additionalProperties refuses "
            "curl_axis once per digit; if it stopped doing that the "
            "schema has been loosened")
        assert all("curl_axis" in error.message for error in wrong_order)


# =====================================================================
# 5. What this lane refuses to claim
# =====================================================================

def test_declaring_the_axis_does_not_make_the_thumb_oppose(
        patched_contract):
    """THE CONTROL THAT MATTERS MOST.

    The derivation is WELL DEFINED on the very hand the contract says
    cannot oppose -- it neither refuses nor falls back -- because the
    thumb BASE is offset across the palm even where the thumb
    DIRECTION is not. So a clean axis is not evidence of a working
    thumb, and `opposability_evidence` stays exactly as measured.
    """
    thumb = _thumb(patched_contract)
    evidence = thumb["opposability_evidence"]
    assert evidence["opposable"] is False
    assert evidence["angle_deg"] is None
    assert evidence["measured_by"] == (
        "blender_scripts/authoring/lb_quest/q10_hand_forensics.py")

    live = json.loads(ANATOMY.read_text(encoding="utf-8"))
    assert _thumb(live)["opposability_evidence"] == evidence, (
        "the measurement records what the SHIPPED master does and the "
        "declaration records what an authored thumb is built against; "
        "overwriting the first with the second would destroy the "
        "evidence that the work is needed")

    for side in SIDES:
        rig = _rig("master", side)
        elected = _elect(rig, side, thumb["curl_axis"],
                         _palm_normal(rig, side))
        assert elected.basis == "tip-to-target", (
            f"{side}: the elector does not refuse on this hand, which "
            f"is precisely why a clean axis proves nothing about it")


def test_the_amplitude_is_not_this_lanes(patched_contract):
    """`fist` and `point` drive 90 degrees while the thumb's aim is
    39.861, so the declared hinge carries the tip 50.139 degrees PAST
    the Index pad. That is the pose table's amplitude, it is shared
    with the three fingers, and nothing here tuned it.

    Recorded so that a later reader does not mistake the overshoot for
    a defect in the declaration.
    """
    assert pp.POSE_SPECS["fist"].channels[0].degrees == 90.0
    assert pp.POSE_SPECS["point"].channels[0].degrees == 90.0
    thumb = _thumb(patched_contract)
    for side in SIDES:
        rig = _rig("master", side)
        aim = _elect(rig, side, thumb["curl_axis"],
                     _palm_normal(rig, side)).angle_deg
        assert 90.0 - aim == pytest.approx(50.139, abs=0.01), (
            f"{side}: overshoot {90.0 - aim} degrees")


def test_this_lane_proves_nothing_about_skin_or_a_headset():
    """Every number in this file is a rest-pose derivation on a
    committed fixture. It says which way the thumb closes. It says
    nothing about vertices, nothing about a render, and nothing about
    whether Gary should put a headset on."""
    report = json.loads(
        (REPO_ROOT / "builds" / "_agents" / "z14-thumb-curl-axis"
         / "measurements.json").read_text(encoding="utf-8")
    ) if (REPO_ROOT / "builds" / "_agents" / "z14-thumb-curl-axis"
          / "measurements.json").is_file() else None
    if report is not None:
        assert report["authored_against"] == "master"
    text = REPORT.read_text(encoding="utf-8")
    assert "human-test" not in text.lower()
    assert "Gary is the visual gate" in text
