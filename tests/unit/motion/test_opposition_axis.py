"""No contract declares the axis a thumb opposes along, so two of
Gary's ten review poses cannot render at all.

`pinch` and `opposition` are `BLOCKED_CONTRACT` in
`factory/motion/poseproof.py` -- not hard, not unmeasured, but
UNRENDERABLE -- and the refusal cites one missing key by name:
`hands.digits[].opposition_axis`. Four of the 30 deformation-harness
cells per leg are lost.

This file holds the two controls the lane brief demands, and it is
written so neither can pass for the wrong reason.

  * THE BLOCK IS DEMONSTRATED THROUGH THE REAL RESOLVER, not asserted.
    `resolve_axis` is called with the real `pinch` and `opposition`
    specs and must refuse, citing that key. The same channels are then
    driven through the PROPOSED resolver and must resolve. The pair is
    the proof; neither half alone is one.

  * THE MASTER'S `opposable: false` MUST SURVIVE. The contract MEASURES
    the shipped rig, whose thumb genuinely does not oppose; Gary's
    ruling 4 INSTRUCTS US TO BUILD ONE. Both are true, and overwriting
    the measurement with the ruling would destroy the evidence that the
    work is needed. The patch is checked to be a pure insertion that
    leaves `opposability_evidence` byte-identical.

  * THE DERIVATION IS WELL DEFINED ON A HAND THAT CANNOT OPPOSE, and
    that is the finding that decides how the declaration is worded. On
    the committed `master` rest state -- `thumb_opposition_deg` 0.00008,
    the thumb lying in the finger plane -- `elect_closing_axis` still
    returns a clean `tip-to-target` axis. A declared axis is a
    RENDERABLE POSE, not a working thumb, so declaring it must not be
    allowed to close a gate. Every opposition gate is re-evaluated
    after the patch and must still refuse.

THE PATCHES ARE READ OUT OF THE COMMITTED REPORT. `builds/` is
gitignored and invisible to a lane worktree, so the patch files do not
survive integration; `docs/r14/ZYVRAX-OPPOSITION-AXIS.md` carries them
verbatim and this file applies them from there. That is deliberate: it
makes the document's copy the one under test, so it cannot rot into
something that no longer applies.

NOTHING HERE HAS A TUNEABLE THRESHOLD. The tolerances are numerical
(1e-9 on a unit vector, 2e-5 against a fixture that rounds) and no
gate, limit or band is touched -- which `test_the_patches_remove_no
_number` asserts over the diff text itself.
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
import types
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod
from factory.motion import digit_axis as da
from factory.motion import hand as hand_mod
from factory.motion import poseproof

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT = REPO_ROOT / "docs" / "r14" / "ZYVRAX-OPPOSITION-AXIS.md"
ANATOMY = REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json"
SCHEMA = REPO_ROOT / "schema" / "af-anatomy-contract-1.schema.json"
POSEPROOF = REPO_ROOT / "factory" / "motion" / "poseproof.py"
FIXTURE = (REPO_ROOT / "tests" / "fixtures" / "motion"
           / "lord-zyvrax-hand-rest.json")

SIDES = ("Left", "Right")
JOINTS = ("Proximal", "Intermediate", "Distal")
BLOCKED_POSES = ("pinch", "opposition")

#: The key the refusal names, and the key this lane adds.
CONTRACT_KEY = "hands.digits[].opposition_axis"

#: Numerical only. The fixture rounds bone positions, so two sides that
#: are exact mirrors in the blend land ~1e-5 apart once summed here.
MIRROR_TOL = 2.0e-5
UNIT_TOL = 1.0e-9


# ---------------------------------------------------------------------
# Reading the proposed patches back out of the committed report
# ---------------------------------------------------------------------

def _curl_axes(digits) -> dict:
    """`hands.digits[].curl_axis` for each digit, READ FROM THE SHIPPED
    CONTRACT rather than typed here.

    Lane z14 made CURL resolve through that key, so a caller has to
    supply the declaration alongside the elected axis exactly as OPPOSE
    already did. Reading it means this test cannot pass against a
    declaration the tree does not actually carry.
    """
    contract = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    return {"digit:" + name: contract.digit_spec(name)["curl_axis"]
            for name in digits}


def _diff_blocks(text: str) -> dict:
    """Every ```diff fence in the report, keyed by the file it edits."""
    out = {}
    for body in re.findall(r"```diff\n(.*?)\n```", text, re.DOTALL):
        target = None
        for line in body.splitlines():
            if line.startswith("+++ b/"):
                target = line[len("+++ b/"):].strip()
                break
        assert target, "a diff block names no +++ b/ target"
        assert target not in out, f"two diff blocks edit {target}"
        out[target] = body
    return out


def _already_applied(original: str, diff: str) -> bool:
    """Is every line this diff ADDS already present, in order?

    THE LEAD APPLIED ALL THREE PATCHES ON 2026-09-04, and these
    fixtures exist to apply them to the live files. Re-applying an
    applied patch fails on context -- correctly, since _apply_unified
    refuses rather than resyncing -- and that failure would read as the
    patch being broken rather than as it having landed.

    So the fixtures short-circuit: if the additions are already there,
    the live artefact IS the patched artefact and is returned
    unchanged. Every assertion below then measures the LIVE tree,
    which is what they were always about.

    Deliberately not a hash check. A hash would go stale the moment
    anybody touched an unrelated line of the contract, and these tests
    would then fail for a reason that has nothing to do with the axis.
    """
    added = [ln[1:] for ln in diff.split("\n")
             if ln.startswith("+") and not ln.startswith("+++")]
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
        line = lines[index]
        header = re.match(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", line)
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
    return _diff_blocks(REPORT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def patched_contract(patches) -> dict:
    text = _apply_unified(
        ANATOMY.read_text(encoding="utf-8"),
        patches["contracts/anatomy/lord-zyvrax.json"])
    return json.loads(text)


@pytest.fixture(scope="module")
def patched_schema(patches) -> dict:
    text = _apply_unified(
        SCHEMA.read_text(encoding="utf-8"),
        patches["schema/af-anatomy-contract-1.schema.json"])
    return json.loads(text)


@pytest.fixture(scope="module")
def declaration(patched_contract) -> dict:
    return _thumb(patched_contract)["opposition_axis"]


@pytest.fixture(scope="module")
def patched_poseproof(patches):
    """The proposed resolver, executed as its own module object.

    Imported under a private name so it cannot shadow the real
    `factory.motion.poseproof` for anything else in the suite.
    """
    text = _apply_unified(
        POSEPROOF.read_text(encoding="utf-8"),
        patches["factory/motion/poseproof.py"])
    name = "_z11_proposed_poseproof"
    module = types.ModuleType(name)
    module.__file__ = str(POSEPROOF)
    # `@dataclass` resolves its own module out of `sys.modules`, so a
    # module object that is not registered there raises while the class
    # body is still executing. Registered under a private name, and
    # removed again, so it can never shadow the real module.
    sys.modules[name] = module
    try:
        exec(compile(text, str(POSEPROOF), "exec"), module.__dict__)
        yield module
    finally:
        sys.modules.pop(name, None)


def _thumb(contract: dict) -> dict:
    for digit in contract["hands"]["digits"]:
        if digit["name"] == "Thumb":
            return digit
    raise AssertionError("no Thumb digit in the contract")


# ---------------------------------------------------------------------
# Rest geometry, from the committed fixture
# ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def rest() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _bones(state: dict, side: str) -> dict:
    """Side-stripped bones in the shape `hand.palm_frame` wants."""
    out = {}
    for name, bone in state["bones"].items():
        if name.startswith(side):
            out[name[len(side):]] = {
                "head": bone["head_local"],
                "tail": bone["tail_local"],
                "direction": bone["direction"],
            }
    return out


def _digit_chain(bones: dict, side: str, name: str) -> da.DigitRest:
    chain = []
    for joint in JOINTS:
        bone = bones[name + joint]
        direction = da.unit(da.sub(tuple(bone["tail"]), tuple(bone["head"])))
        chain.append(da.BoneRest(
            name=side + name + joint,
            head=tuple(bone["head"]),
            tail=tuple(bone["tail"]),
            frame=da.roll_reference_frame(direction)))
    return da.DigitRest(name=name, bones=tuple(chain))


def _target_point(bones: dict, side: str, declared: dict) -> tuple:
    """Resolve the contract's declared target template to a point."""
    point = declared["target"]["point"]
    assert point.startswith("{side}") and point.endswith(".tail"), point
    bone = point[len("{side}"):-len(".tail")]
    return tuple(bones[bone]["tail"])


def _elect(state: dict, side: str, declared: dict):
    bones = _bones(state, side)
    return (bones,
            da.elect_closing_axis(_digit_chain(bones, side, "Thumb"),
                                  _target_point(bones, side, declared)))


# =====================================================================
# 1. The gap, on the tree as it stands
# =====================================================================

def test_exactly_one_anatomy_contract_declares_an_opposition_axis():
    """INVERTED: the Lead applied the three patches on 2026-09-04.

    This asserted that NO contract declared an axis -- the lane's
    premise, and true until the patches landed. The property worth
    keeping is not the absence; it is the BLAST RADIUS. Gary's ruling
    is about Zyvrax, and the same mandate that produced a one-field
    archetype repoint rather than a new archetype applies here: exactly
    one character gains the declaration, and Kairo and Gumbo are
    untouched.
    """
    found = []
    for path in sorted((REPO_ROOT / "contracts" / "anatomy").glob("*.json")):
        contract = json.loads(path.read_text(encoding="utf-8"))
        for digit in contract.get("hands", {}).get("digits", []):
            if "opposition_axis" in digit:
                found.append(f"{path.stem}:{digit['name']}")
    assert found == ["lord-zyvrax:Thumb"], (
        "the opposition axis must be declared on Zyvrax's Thumb and "
        f"nowhere else; found {found}")


def test_the_oppose_channel_refuses_today_through_the_real_resolver():
    """CONTROL 1, the half that fails today. Real code path."""
    channel = poseproof.Channel("digit:Thumb", "OPPOSE", 45.0)
    for side in SIDES:
        answer = poseproof.resolve_axis(channel, side)
        assert answer["resolved"] is False
        assert answer["cite"] == CONTRACT_KEY
        assert "axis_vector" not in answer, (
            "a refusal must not carry a fallback axis")


def test_pinch_and_opposition_are_blocked_on_this_one_key():
    """And they are Gary's poses, not this file's invention."""
    for pose in BLOCKED_POSES:
        spec = poseproof.POSE_SPECS[pose]
        resolution = poseproof.resolve_spec(
            spec, "Left", digits=["Thumb", "Index", "Middle", "Little"])
        assert resolution["refused"] is True
        assert resolution["applicable"] is False
        cites = {entry["cite"] for entry in resolution["unresolved"]}
        assert CONTRACT_KEY in cites, cites


def test_the_declaration_is_what_poseproof_says_it_wants():
    """The key this lane adds is the key the refusal names."""
    assert poseproof.CONTRACT_AXES["OPPOSE"]["cite"] == CONTRACT_KEY


# =====================================================================
# 2. The proposed change, and the sequencing it forces
# =====================================================================

def test_the_report_carries_all_three_patches(patches):
    assert set(patches) == {
        "contracts/anatomy/lord-zyvrax.json",
        "schema/af-anatomy-contract-1.schema.json",
        "factory/motion/poseproof.py",
    }, sorted(patches)


def test_the_contract_patch_alone_is_refused_by_the_schema(
        tmp_path, patched_contract):
    """SEQUENCING CONTROL. Contract-without-schema is an OUTAGE.

    `$defs.digit` is `additionalProperties: false`, so declaring the key
    without widening the schema makes every Lord Zyvrax contract load
    RAISE. The three patches are not independently applicable and this
    is the test that says so.
    """
    # STILL DEMONSTRATED, from the other side. The patches are applied
    # now, so the schema can no longer be taken unpatched off disk --
    # it is patched. The constraint is reproduced by NARROWING the live
    # schema back: strip the widening and the live contract stops
    # loading. That is the same fact, and it stays provable after the
    # sequencing it describes has already happened.
    live_schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    digit_def = live_schema["$defs"]["digit"]
    assert digit_def.get("additionalProperties") is False, (
        "the sequencing hazard depended on additionalProperties:false; "
        "if that changed, this control no longer means anything")
    assert "opposition_axis" in digit_def["properties"], (
        "the schema widening is not applied, so the live contract "
        "cannot be loading -- check patch order")
    digit_def["properties"].pop("opposition_axis")

    root = tmp_path / "contract-only"
    (root / "contracts" / "anatomy").mkdir(parents=True)
    (root / "schema").mkdir(parents=True)
    (root / "contracts" / "anatomy" / "lord-zyvrax.json").write_text(
        json.dumps(patched_contract), encoding="utf-8")
    (root / "schema" / SCHEMA.name).write_text(
        json.dumps(live_schema), encoding="utf-8")

    with pytest.raises(Exception) as caught:
        contracts_mod.load_anatomy(str(root), "lord-zyvrax")
    assert SCHEMA.name in str(caught.value), str(caught.value)


def test_the_contract_and_schema_patches_together_load(
        tmp_path, patched_contract, patched_schema):
    root = tmp_path / "both"
    (root / "contracts" / "anatomy").mkdir(parents=True)
    (root / "schema").mkdir(parents=True)
    (root / "contracts" / "anatomy" / "lord-zyvrax.json").write_text(
        json.dumps(patched_contract), encoding="utf-8")
    (root / "schema" / SCHEMA.name).write_text(
        json.dumps(patched_schema), encoding="utf-8")

    loaded = contracts_mod.load_anatomy(str(root), "lord-zyvrax")
    assert loaded is not None


def test_the_schema_admits_no_literal_axis(patched_schema):
    """A typed vector is the failure the key exists to prevent, so the
    schema gives `kind` exactly one legal value."""
    prop = (patched_schema["$defs"]["digit"]["properties"]
            ["opposition_axis"])
    assert prop["properties"]["kind"]["enum"] == ["derived"]
    assert prop["additionalProperties"] is False
    assert "falsified_by" in prop["required"], (
        "a declaration that cannot be falsified is not an instrument")
    assert (prop["properties"]["derivation"]["properties"]
            ["required_basis"]["enum"] == ["tip-to-target"])


def test_the_declaration_carries_no_vector_and_no_sign(declaration):
    """It declares a TARGET and a derivation. Nothing numeric."""
    assert declaration["kind"] == "derived"
    assert declaration["derivation"]["required_basis"] == "tip-to-target"
    assert declaration["target"]["point"] == "{side}IndexDistal.tail"
    assert declaration["derivation"]["pivot"] == "{side}ThumbProximal.head"
    assert declaration["derivation"]["reach"] == "{side}ThumbDistal.tail"

    def numbers(node):
        if isinstance(node, bool):
            return []
        if isinstance(node, (int, float)):
            return [node]
        if isinstance(node, dict):
            return [n for key, value in node.items()
                    if key != "derivation_exercised_on"
                    for n in numbers(value)]
        if isinstance(node, list):
            return [n for value in node for n in numbers(value)]
        return []

    assert numbers(declaration) == [], (
        "the declaration outside its recorded evidence must contain no "
        "number at all -- a component or an angle here would be an axis "
        "authored by whoever typed it")


# =====================================================================
# 3. CONTROL 2 -- the master's measurement survives
# =====================================================================

def test_the_masters_opposability_evidence_survives_byte_for_byte(
        patched_contract):
    """The contract MEASURES the master; the ruling INSTRUCTS US TO
    BUILD one. Both are true, and the measurement is not overwritten."""
    before = _thumb(json.loads(ANATOMY.read_text(encoding="utf-8")))
    after = _thumb(patched_contract)

    assert "opposability_evidence" in after
    assert after["opposability_evidence"] == before["opposability_evidence"]
    assert after["opposability_evidence"]["opposable"] is False
    assert after["opposability_evidence"]["angle_deg"] is None
    assert after["opposability_evidence"]["lengths_mm"] == {
        "Thumb": 49.34, "Index": 42.7, "Middle": 57.9, "Little": 49.34}


def test_the_patch_only_adds_and_the_paw_exception_is_untouched(
        patches, patched_contract):
    """A pure insertion. It edits nothing and deletes nothing."""
    diff = patches["contracts/anatomy/lord-zyvrax.json"]
    removed = [line for line in diff.split("\n")
               if line.startswith("-") and not line.startswith("---")]
    assert removed == [], removed

    # The patch is applied, so `patched_contract` and the live contract
    # are the same document. The claim still holds and is still worth
    # asserting: the declaration is a PURE INSERTION, so removing the
    # one key must give back a contract identical to the pre-patch one
    # in every other respect -- and in particular the paw exception,
    # which records why the thumb was believed non-opposable, must
    # survive untouched. Gary's ruling builds a thumb; it does not
    # rewrite the measurement that said there wasn't one.
    live = json.loads(ANATOMY.read_text(encoding="utf-8"))
    assert patched_contract["exceptions"] == live["exceptions"]
    assert patched_contract["exceptions"][0]["id"] == "four-digit-paw"

    stripped = copy.deepcopy(live)
    removed_key = _thumb(stripped).pop("opposition_axis", None)
    assert removed_key is not None, (
        "the live contract carries no opposition_axis; the patch is not "
        "applied and this test is measuring nothing")
    assert "opposability_evidence" in _thumb(live), (
        "the master's recorded opposable=false must survive the change")


def test_the_patches_remove_no_number(patches):
    """NOTHING WAS TUNED. No line carrying a digit is deleted by any of
    the three patches, so no threshold, band or limit can have moved."""
    offenders = []
    for target, diff in patches.items():
        for line in diff.split("\n"):
            if line.startswith("-") and not line.startswith("---"):
                if any(char.isdigit() for char in line):
                    offenders.append((target, line))
    assert offenders == [], offenders


# =====================================================================
# 4. The derivation, driven on the committed rest states
# =====================================================================

@pytest.mark.parametrize("state_name", ["master", "c15_solved"])
def test_the_declared_target_elects_a_tip_to_target_axis(
        rest, declaration, state_name):
    """The aim objective applies on both states: no fallback, no
    degeneracy, and a genuine sweep rather than noise."""
    state = rest["states"][state_name]
    for side in SIDES:
        _, elected = _elect(state, side, declaration)
        assert elected.basis == declaration["derivation"]["required_basis"]
        assert abs(da.length(elected.axis) - 1.0) < UNIT_TOL
        assert elected.angle_deg > 1.0, (
            "a sub-degree aim would be noise, not an axis")


def test_the_master_elects_an_axis_although_it_cannot_oppose(
        rest, declaration):
    """THE HEADLINE CONTROL.

    On the shipped master the thumb lies in the finger plane to eight
    ten-thousandths of a degree and its base sits DISTAL of the knuckle
    row -- which is what `opposable: false` means -- and the derivation
    still returns a clean `tip-to-target` axis.

    So DECLARING THE AXIS DOES NOT MAKE THE HAND OPPOSE. It makes the
    pose renderable. The gate must stay red, and the next test proves it
    does.
    """
    state = rest["states"]["master"]
    for side in SIDES:
        bones, elected = _elect(state, side, declaration)
        facts = hand_mod.measure_opposition(bones)

        assert facts["thumb_opposition_deg"] < 0.001, facts
        assert facts["thumb_base_proximal_fraction"] > 0.0, (
            "the master's thumb base is DISTAL of the knuckle row; that "
            "is the paw signature and it must not have moved")
        assert elected.basis == "tip-to-target"
        assert abs(da.length(elected.axis) - 1.0) < UNIT_TOL


def test_a_true_paw_still_elects_a_confident_axis(declaration):
    """The same, on a synthetic thumb EXACTLY parallel to the fingers.

    It is well defined because the thumb BASE is offset across the palm
    even when the thumb DIRECTION is parallel, so the two vectors being
    crossed are never colinear. A derivation that cannot fail to
    produce an axis is not evidence that a thumb opposes.
    """
    direction = (1.0, 0.0, 0.0)
    head = (0.0, 0.020, 0.0)
    chain = []
    for joint in JOINTS:
        tail = da.add(head, da.scale(direction, 0.037))
        chain.append(da.BoneRest(name="Thumb" + joint, head=head, tail=tail,
                                 frame=da.roll_reference_frame(direction)))
        head = tail
    paw = da.DigitRest(name="Thumb", bones=tuple(chain))

    elected = da.elect_closing_axis(paw, (0.111, 0.0, 0.0))
    assert elected.basis == declaration["derivation"]["required_basis"]
    assert abs(da.length(elected.axis) - 1.0) < UNIT_TOL


def test_every_opposition_gate_still_refuses_the_master(
        rest, patched_contract):
    """NO GATE WAS TUNED. The master is re-evaluated through the real
    `hand.evaluate_opposition` after the patch and still fails."""
    state = rest["states"]["master"]
    for side in SIDES:
        facts = hand_mod.measure_opposition(_bones(state, side))
        verdict = hand_mod.evaluate_opposition(facts)
        failed = {name for name, row in verdict.items()
                  if isinstance(row, dict) and row.get("status") == "FAIL"}
        assert "thumb_opposition" in failed, verdict
        assert "thumb_base_proximal" in failed, verdict


def test_the_derived_axis_is_not_in_the_finger_flexion_plane(
        rest, declaration):
    """A declared falsifier, exercised.

    Two parallel bend planes never intersect, so the tips sweep
    trajectories that never meet. The bound is `thumb_flexion_plane`'s
    own 45 degrees, reused unchanged and not authored here.
    """
    bound = 45.0
    for state_name in ("master", "c15_solved"):
        state = rest["states"][state_name]
        for side in SIDES:
            bones, elected = _elect(state, side, declaration)
            frame = hand_mod.palm_frame(bones)
            normal = da.palm_normal(
                tuple(bones["IndexProximal"]["head"]),
                tuple(bones["LittleProximal"]["head"]),
                tuple(bones["Hand"]["head"]), tuple(bones["Hand"]["tail"]))
            finger = da.elect_closing_axis(
                _digit_chain(bones, side, "Index"),
                tuple(frame["knuckle_centroid"]), normal=normal)
            between = math.degrees(
                da.angle_between(elected.axis, finger.axis))
            between = min(between, 180.0 - between)
            assert between >= bound, (state_name, side, between)


# =====================================================================
# 5. Why the declaration may not be a vector
# =====================================================================

@pytest.mark.parametrize("state_name", ["master", "c15_solved"])
def test_the_axis_is_a_pseudovector_so_a_componentwise_mirror_is_wrong(
        rest, declaration, state_name):
    """reflect_X(axis_Right) == -axis_Left, and NOT +axis_Left.

    A rotation reflects to a rotation about the reflected axis by the
    OPPOSITE angle. A vector typed once into the contract and mirrored
    componentwise drives one thumb across the palm and the other away
    from it -- the eyelid failure, on a hand.
    """
    state = rest["states"][state_name]
    _, left = _elect(state, "Left", declaration)
    _, right = _elect(state, "Right", declaration)
    reflected = (-right.axis[0], right.axis[1], right.axis[2])

    negated = [abs(reflected[i] + left.axis[i]) for i in range(3)]
    assert max(negated) < MIRROR_TOL, (reflected, left.axis)

    same = [abs(reflected[i] - left.axis[i]) for i in range(3)]
    assert max(same) > MIRROR_TOL, (
        "if a componentwise mirror also worked, this control would be "
        "proving nothing")


@pytest.mark.parametrize("state_name", ["master", "c15_solved"])
def test_toward_index_is_minus_S_on_the_left_hand_only(rest, state_name):
    """`contracts/hand-topology/lord-zyvrax.json` states that approach
    is toward Index, "which in this frame is -S", and that "'+S is
    radial / toward Index' is FALSE".

    MEASURED, THAT IS TRUE ON THE LEFT HAND ONLY. `palm_frame` flips
    both N and S when the wrist falls on the wrong side of the palm
    normal, and the flip fires on one side and not the other. A
    declaration written as a signed component of this frame is wrong on
    exactly one hand -- which is why the axis is declared as a TARGET.

    Reported, not fixed: the topology contract is not this lane's.
    """
    state = rest["states"][state_name]
    projected = {}
    for side in SIDES:
        bones = _bones(state, side)
        frame = hand_mod.palm_frame(bones)
        across = da.sub(tuple(bones["IndexProximal"]["head"]),
                        tuple(bones["LittleProximal"]["head"]))
        projected[side] = da.dot(across, tuple(frame["S"]))

    assert projected["Left"] < 0.0, projected
    assert projected["Right"] > 0.0, projected


# =====================================================================
# 6. CONTROL 1, the other half -- the proposed resolver
# =====================================================================

def test_the_proposed_resolver_resolves_the_blocked_poses(
        patched_poseproof, rest, declaration):
    """The same channels, the same specs, the only difference being the
    declaration. This is what makes the refusal above a control rather
    than an observation."""
    state = rest["states"]["master"]
    digits = ["Thumb", "Index", "Middle", "Little"]

    for pose in BLOCKED_POSES:
        for side in SIDES:
            bones, elected = _elect(state, side, declaration)
            # `pinch` also drives an Index CURL, which since lane
            # z14 resolves through hands.digits[].curl_axis and
            # carries the basis it was elected under. The Index entry
            # is still this thumb's vector -- nothing here measures
            # the Index -- but it is now labelled with the objective
            # its declaration requires, because an unlabelled axis is
            # refused rather than waved through.
            resolution = patched_poseproof.resolve_spec(
                patched_poseproof.POSE_SPECS[pose], side,
                digits=digits,
                curl_axes=_curl_axes(digits),
                digit_axes={"digit:Thumb": {"axis": elected.axis,
                                            "basis": elected.basis},
                            "digit:Index": {
                                "axis": elected.axis,
                                "basis": "palm-plane-flexion"}},
                opposition_axes={"digit:Thumb": declaration})
            oppose = [entry for entry in resolution["channels"]
                      if entry["axis"] == "OPPOSE"]
            assert oppose, (pose, side, resolution["unresolved"])
            assert oppose[0]["resolved"] is True
            assert oppose[0]["target"] == declaration["target"]["point"]
            assert oppose[0]["declared_by"] == CONTRACT_KEY


def test_the_proposed_resolver_still_refuses_an_undeclared_axis(
        patched_poseproof, rest, declaration):
    """NEGATIVE CONTROL, and the important one.

    Supplying the elected VECTOR with no DECLARATION is exactly the
    failure the contract key exists to prevent -- an axis chosen by
    whoever typed the table. It must refuse even though the geometry is
    perfectly good.
    """
    bones, elected = _elect(rest["states"]["master"], "Left", declaration)
    channel = patched_poseproof.Channel("digit:Thumb", "OPPOSE", 45.0)

    answer = patched_poseproof.resolve_axis(
        channel, "Left", digit_axes={"digit:Thumb": elected.axis})
    assert answer["resolved"] is False
    assert answer["cite"] == CONTRACT_KEY
    assert "axis_vector" not in answer


def test_the_proposed_resolver_refuses_a_wrong_basis(
        patched_poseproof, rest, declaration):
    """`palm-plane-flexion` and `chain-bend-plane` both mean the AIM
    objective did not apply. An axis elected under the fingers'
    objective must not be driven under this declaration."""
    bones, elected = _elect(rest["states"]["master"], "Left", declaration)
    channel = patched_poseproof.Channel("digit:Thumb", "OPPOSE", 45.0)

    answer = patched_poseproof.resolve_axis(
        channel, "Left",
        digit_axes={"digit:Thumb": {"axis": elected.axis,
                                    "basis": "palm-plane-flexion"}},
        opposition_axes={"digit:Thumb": declaration})
    assert answer["resolved"] is False
    assert "basis" in answer["why"]

    good = patched_poseproof.resolve_axis(
        channel, "Left",
        digit_axes={"digit:Thumb": {"axis": elected.axis,
                                    "basis": "tip-to-target"}},
        opposition_axes={"digit:Thumb": declaration})
    assert good["resolved"] is True


def test_the_proposed_resolver_leaves_abduction_blocked(patched_poseproof):
    """`arms_down` is blocked on a DIFFERENT undeclared axis and is not
    this lane's. Two of the four blocked poses clear; two do not."""
    channel = patched_poseproof.Channel("upper", "ABDUCTION", 60.0)
    answer = patched_poseproof.resolve_axis(channel, "Left")
    assert answer["resolved"] is False
    assert answer["cite"] == "arm_chains[].abduction_axis"


# =====================================================================
# 7. The brief's staleness claim, corrected by measurement
# =====================================================================

def test_the_contract_lengths_are_the_masters_own_measurement(rest):
    """THE BRIEF IS WRONG ON THIS POINT, and it matters.

    The brief and `docs/r14/LEAD-NOTE-OPPOSITION-AXIS.md` both say the
    paw exception's premise is "false by measurement", because the
    contract records Thumb and Little both at 49.34 mm while "measured,
    the thumb is 111.9999 mm and the little 57.2321 mm, ratio 1.957".

    Measured here: the contract's four numbers ARE the `master` state,
    to the fixture's own rounding. The 1.957 ratio is the OTHER state,
    `c15_solved` -- the withdrawn 1.7.0-pc-wave3 lineage.

    So what is stale is the SUBJECT, not the arithmetic. Nothing is
    retracted by being superseded, and the contract measured the master
    correctly -- which makes NOT overwriting it more important, not
    less.
    """
    recorded = _thumb(json.loads(ANATOMY.read_text(encoding="utf-8")))
    lengths = recorded["opposability_evidence"]["lengths_mm"]

    def chain_mm(state, side, digit):
        return sum(state["bones"][side + digit + joint]["length_mm"]
                   for joint in JOINTS)

    master = rest["states"]["master"]
    for digit, quoted in lengths.items():
        measured = chain_mm(master, "Left", digit)
        assert abs(measured - quoted) < 0.01, (digit, quoted, measured)

    other = rest["states"]["c15_solved"]
    ratio = (chain_mm(other, "Left", "Thumb")
             / chain_mm(other, "Left", "Little"))
    assert ratio > 1.9, ratio

    master_ratio = (chain_mm(master, "Left", "Thumb")
                    / chain_mm(master, "Left", "Little"))
    assert abs(master_ratio - 1.0) < 0.001, master_ratio


def test_the_paw_claim_that_survives_is_the_coplanarity(rest):
    """And the length argument was never the load-bearing half.

    The contract's `why` makes two claims: the digits are equal in
    length, AND "here the four digits lie parallel". The second is
    measurably true on the master at 0.00008 degrees, is independent of
    every length, and survives the supersession intact.

    Retiring the length argument therefore does NOT retire the paw
    measurement.
    """
    state = rest["states"]["master"]
    for side in SIDES:
        facts = hand_mod.measure_opposition(_bones(state, side))
        assert facts["thumb_opposition_deg"] < 0.001, facts
        # And it is not merely small in absolute terms: the thumb is
        # LESS out of the palm plane than the fingers are (measured
        # margin 1.9e-05 against a gate that wants 4.0), so it is not
        # set across the palm at all. That is the coplanarity claim,
        # and it needs no length to stand up.
        assert facts["thumb_opposition_margin_ratio"] < 1.0, facts
        assert (facts["thumb_opposition_deg"]
                < facts["worst_finger_out_of_plane_deg"]), facts
