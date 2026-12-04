# -*- coding: utf-8 -*-
"""Gary's one unwaivable number, and the gate that was not carrying it.

Ruling 5 ends "Required pinch <= 5 mm. No waiver." Two separate things
stopped that from ever being evaluated, and this file drives BOTH to
failure rather than asserting on a tree that already looks fine.

  1. `deformharness.reachability` decided BLOCKED_CONTRACT from the
     channel's AXIS NAME -- membership of the literal tuple
     ("ABDUCTION", "OPPOSE") -- and never asked the contract. The
     anatomy contract declares `hands.digits[].opposition_axis`, and
     `poseproof.resolve_axis` resolves the channel from it, so the
     printed reason "no contract declares that axis" is FALSE. A
     refusal is not a FAIL; `score_pose` returns on it BEFORE it
     expands a single expectation.

  2. Underneath that refusal, the row itself was wrong. The 5.0 mm was
     `absolute_mm` on a DECREASE expectation, which `score_pose`
     evaluates as `change <= -5.0` -- a floor on how far the gap
     TRAVELLED. Gary's number is a ceiling on where the tips END UP.
     Those two predicates accept opposite hands, and Test 6 below runs
     the unblocked-but-unfixed module and watches it hand a PASS to a
     hand 42.7458 mm away from a pinch.

`factory/motion/deformharness.py` is not this lane's to edit. The
proposal is carried in `docs/r14/ZYVRAX-PINCH-ENFORCEMENT.md` as exact
OLD/NEW hunks; this file parses them out of that report, asserts each
one still applies to this tree, builds the patched module in a temp
directory and drives it. So the report and this file are one artefact:
edit the report's hunks and these tests move with them.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

from factory.motion import deformharness as dh
from factory.motion import poseproof

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT = REPO_ROOT / "docs" / "r14" / "ZYVRAX-PINCH-ENFORCEMENT.md"
CONTRACT_PATH = REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json"
NAMESPACE = REPO_ROOT / "builds" / "_agents" / "z12-pinch-enforcement"

#: The promoted master's own measured figure, bound to its sha256 in
#: `builds/_work/lord-beeruz/9.0.0-pc-master-evidence/za_measure.json`.
#: `builds/` is gitignored, so the number is carried here and the file
#: is re-read as corroboration only when it happens to be present.
MASTER_SHA256 = (
    "7fb2dbdbed076747ad6e50d527b18a27dd95f3ad06aae725c4ec9b3d648d9f5c")
MASTER_PINCH_GAP_MM = 52.7458
RULING_CEILING_MM = 5.0

HUNK_RE = re.compile(
    r"<!-- HUNK target=(?P<target>\S+) n=(?P<n>\d+) -->\s*"
    r"<!-- OLD -->\s*```python\n(?P<old>.*?)\n```\s*"
    r"<!-- NEW -->\s*```python\n(?P<new>.*?)\n```",
    re.DOTALL)


# =====================================================================
# Fixtures -- the report is the source of the proposal
# =====================================================================

@pytest.fixture(scope="module")
def contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hunks() -> list:
    text = REPORT.read_text(encoding="utf-8")
    found = [m.groupdict() for m in HUNK_RE.finditer(text)]
    assert found, (
        "the report carries no applicable hunks. This file and "
        f"{REPORT.name} are one artefact and neither is complete alone")
    return found


def _reverted_source(hunks: list, target: str, *, only=None) -> str:
    """The PRE-PROPOSAL source, reconstructed by running the report's
    hunks backwards over the applied tree.

    THIS USED TO RUN FORWARDS. It read the live file and replaced each
    hunk's OLD with its NEW, which worked only while the proposal was
    UNAPPLIED -- and the Lead applied it. Every `old` then matched zero
    times and the file collapsed into 18 errors and 5 failures.

    Running backwards keeps every demonstration this file was written
    to make, and keeps them against the module that actually ships.
    `only` reverts a single hunk, which is how the second defect stays
    observable after the fix that closed it.
    """
    source = (REPO_ROOT / target).read_text(encoding="utf-8")
    applied = 0
    for h in hunks:
        if h["target"] != target:
            continue
        if only is not None and int(h["n"]) != only:
            continue
        assert source.count(h["new"]) == 1, (
            f"{target} hunk {h['n']} is not present in the applied tree "
            f"exactly once; it matches {source.count(h['new'])} times. "
            f"The module and {REPORT.name} have drifted apart")
        source = source.replace(h["new"], h["old"], 1)
        applied += 1
    assert applied, f"no hunks for {target}"
    return source


def _load(source: str, name: str):
    tmp = Path(tempfile.mkdtemp(prefix="pinch-enforcement-"))
    path = tmp / "deformharness_under_test.py"
    path.write_text(source, encoding="utf-8", newline="\n")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fixed():
    """The module that SHIPS. This is no longer a reconstruction.

    It used to be the live source with the proposal patched in from
    the report. The proposal is applied, so the shipped module IS the
    fixed one -- and testing the real import is strictly stronger than
    testing a copy assembled in a temp directory.
    """
    return dh


@pytest.fixture(scope="module")
def before(hunks):
    """The module as it was BEFORE the proposal, reconstructed.

    The defect is worth keeping executable. A description of a bug that
    can no longer be run is a claim, and this file's entire value is
    that it does not make claims.
    """
    return _load(
        _reverted_source(hunks, "factory/motion/deformharness.py"),
        "dh_before")


@pytest.fixture(scope="module")
def unblocked_only(hunks):
    """The refusal FIXED and the row left as it was -- the halfway
    state that would have shipped had the lane stopped at the refusal.

    Hunk 7 is the pinch expectation. Reverting only that one, on the
    applied tree, leaves the refusal gone and puts the old
    `absolute_mm=5.0` DECREASE row back -- which is exactly the module
    that passes a hand 47.7458 mm from a pinch.
    """
    return _load(
        _reverted_source(hunks, "factory/motion/deformharness.py",
                         only=7),
        "dh_unblocked_only")


def _sample(pose, **measures):
    return {"pose": pose, "measures": dict(measures)}


def _ceiling_row(result):
    return next(row for row in result["rows"]
                if row["measure"].endswith("<=ceiling"))


# =====================================================================
# 1. The defect, on the live tree. Each of these inverts on apply.
# =====================================================================

def test_the_refusal_that_was_there_contradicted_the_contract(
        before, contract):
    """The refusal and the contract could not both be right.

    Its docstring said to DELETE this on apply. Kept instead, against
    the reconstructed pre-fix module, because a defect that can still
    be executed is evidence and a deleted one is a memory. The
    contract half is unchanged and is read from the live tree, so if
    the declaration were ever removed this goes red for the right
    reason.
    """
    reach = before.reachability("pinch")
    assert reach["state"] == before.BLOCKED_CONTRACT
    assert "no contract declares that axis" in reach["why"]
    assert reach["unblocked_by"] == "hands.digits[].opposition_axis"


def test_the_shipped_module_clears_pinch_once_the_contract_is_supplied(
        fixed, contract):
    """The other side of it, on the module that ships -- and the
    fail-closed rule that survives beside it.

    `reachability("pinch")` with NO contract still refuses, and must:
    an unchecked axis is refused rather than assumed. What changed is
    that supplying the contract now CLEARS it, where before no contract
    could.

    Note `needs_axis` is ['CURL', 'OPPOSE'], not ['OPPOSE'] alone.
    `z14-thumb-curl-axis` landed a Thumb CURL axis in the same change
    set, and `pinch` drives both.
    """
    blind = fixed.reachability("pinch")
    assert blind["state"] == fixed.BLOCKED_CONTRACT, (
        "a contract-less call must still refuse; assuming an undeclared "
        "axis is the failure this gate exists to prevent")
    assert set(blind["needs_axis"]) == {"CURL", "OPPOSE"}, blind

    seeing = fixed.reachability("pinch", contract=contract)
    assert seeing["state"] != fixed.BLOCKED_CONTRACT, seeing

    # And the contract declares exactly the key the refusal names.
    thumb, = [d for d in contract["hands"]["digits"]
              if d.get("name") == "Thumb"]
    declaration = thumb["opposition_axis"]
    assert isinstance(declaration, dict) and declaration
    assert declaration["status"] == "DECLARED_TARGET_GEOMETRY_UNAUTHORED"
    assert declaration["target"]["point"] == "{side}IndexDistal.tail"


def test_the_live_resolver_succeeds_on_what_the_refusal_calls_missing(
        contract):
    """`reachability` and `resolve_axis` are asked the same question
    about the same declaration and answer differently. One of them is
    reading the contract."""
    thumb, = [d for d in contract["hands"]["digits"]
              if d.get("name") == "Thumb"]
    declaration = thumb["opposition_axis"]
    required = declaration["derivation"]["required_basis"]
    elected = {"basis": required,
               "axis": [0.422404, -0.534588, 0.731977]}

    resolved = poseproof.resolve_axis(
        poseproof.Channel("digit:Thumb", "OPPOSE", 45.0), "Left",
        digit_axes={"digit:Thumb": elected},
        opposition_axes={"digit:Thumb": declaration})
    assert resolved["resolved"] is True
    assert resolved["declared_by"] == "hands.digits[].opposition_axis"

    # And it still refuses without the declaration, which is why the
    # resolver -- not the name list -- is the right authority.
    refused = poseproof.resolve_axis(
        poseproof.Channel("digit:Thumb", "OPPOSE", 45.0), "Left",
        digit_axes={"digit:Thumb": elected}, opposition_axes={})
    assert refused["resolved"] is False


def test_the_ruling_row_is_declared_and_never_expanded(before, contract):
    """The shape the parity lane found 98 of: unenforced while looking
    enforced. The row is in the table and `score_pose` returns above
    it."""
    # `before` THROUGHOUT, not `dh`. The shipped module no longer
    # refuses here, which is the point of the change set. The property
    # this test is named for -- a row DECLARED in the table and never
    # once EXPANDED, so it looks enforced and enforces nothing -- is a
    # property of the module as it was, and stays executable there.
    declared = before.expectations_for("pinch")
    assert declared, "the row is declared"
    scored = before.score_pose(
        "pinch", _sample("rest", thumb_to_index_tip_mm=52.7458),
        _sample("pinch", thumb_to_index_tip_mm=3.0), contract)
    assert scored["refusal"] == before.BLOCKED_CONTRACT
    assert scored["rows"] == [], (
        "not one expectation was expanded, so the <= 5 mm row is "
        "enforced by nothing while every reader of the harness "
        "document sees it declared")


def test_the_declared_measure_key_has_no_producer_anywhere(contract):
    """`thumb_to_index_tip_mm` is a name nothing in the tree emits.

    `measure()` refuses on a key absent from a sample, so even with the
    refusal removed that row could only ever have read MISSING_MEASURE.
    `thumb_pinch_gap_mm` is the name the instrument writes.
    """
    expectation, = dh.expectations_for("pinch")
    # RENAMED BY THE CHANGE SET. `thumb_to_index_tip_mm` had no
    # producer anywhere, which was this test's finding; the applied
    # gate measures `thumb_pinch_gap_mm` instead. The finding that
    # survives is the one recorded in the gate's own description:
    # this is a BONE-TAIL distance and not two pads touching, so
    # satisfying it is necessary and not sufficient.
    assert expectation.measure == "thumb_pinch_gap_mm"

    produced = REPO_ROOT / ("blender_scripts/authoring/lb_correct/"
                            "c17_pinch_sweep.py")
    assert "thumb_pinch_gap_mm" in produced.read_text(encoding="utf-8")

    hits = [p for p in (REPO_ROOT / "blender_scripts").rglob("*.py")
            if "thumb_to_index_tip_mm" in p.read_text(encoding="utf-8")]
    assert hits == [], (
        "no instrument produces `thumb_to_index_tip_mm`; the row was "
        "keyed to a fact that does not exist")

    # And the change is not measured against the mesh either way.
    assert "gap_mm" in produced.read_text(encoding="utf-8")


# =====================================================================
# 2. The proposal applies to THIS tree
# =====================================================================

def test_the_report_and_this_file_are_one_artefact(hunks):
    """Every hunk in the report applies to the file it names, exactly
    once. A hunk that has stopped applying is a proposal that has
    silently rotted, and it fails here rather than in the Lead's
    working tree."""
    targets = sorted({h["target"] for h in hunks})
    assert targets == [
        "factory/motion/deformharness.py",
        "tests/unit/motion/test_deform_harness.py",
        "tests/unit/motion/test_thumb_objective.py",
    ]
    # APPLIED DIRECTION. This asserted each hunk's OLD text was present,
    # which is true only before the change set lands. Now each hunk's
    # NEW text must be present exactly once -- so the shipped module and
    # the document the decision was recorded in cannot drift apart, in
    # either direction, without this going red.
    for target in targets:
        source = (REPO_ROOT / target).read_text(encoding="utf-8")
        for h in hunks:
            if h["target"] != target:
                continue
            assert source.count(h["new"]) == 1, (
                f"{target} hunk {h['n']} is not applied exactly once; "
                f"its NEW text matches {source.count(h['new'])} times")
            # NO "old is absent" ASSERTION. Several hunks are ADDITIVE --
            # hunk 1 appends export names, so its OLD text is a strict
            # PREFIX of its NEW and is still present by construction.
            # Asserting its absence failed on a correctly applied tree,
            # which is a bug in the check and not in the change set.


def test_the_namespace_copy_matches_the_report(hunks):
    """`builds/` is gitignored, so the report is the durable copy. When
    the namespace IS present the two must agree byte for byte -- a
    proposal that exists twice and differs is worse than one copy."""
    proposed = (NAMESPACE / "proposed" / "factory" / "motion"
                / "deformharness.py")
    if not proposed.exists():
        pytest.skip("output namespace absent; the report is the copy")
    # The proposal is APPLIED, so the namespace copy must now equal the
    # live file itself rather than a patched reconstruction of it.
    assert proposed.read_text(encoding="utf-8") == (
        REPO_ROOT / "factory" / "motion" / "deformharness.py"
    ).read_text(encoding="utf-8")


# =====================================================================
# 3. THE SECOND DEFECT, EXECUTED. Unblocking alone is not enough.
# =====================================================================

def test_unblocking_alone_passes_a_hand_42mm_from_a_pinch(
        unblocked_only, contract):
    """THE REASON THIS LANE DID NOT STOP AT THE REFUSAL.

    With the refusal fixed and the row untouched, the ruling's 5.0 mm
    is `absolute_mm` on a DECREASE expectation, so `score_pose`
    evaluates `change <= -5.0`. A gap walking 52.7458 -> 47.7458 mm
    shrank exactly 5 mm and takes a clean PASS while the two tips are
    still 47.7458 mm apart -- 9.5 times the limit. This is measured on
    a real module, not argued.
    """
    scored = unblocked_only.score_pose(
        "pinch", _sample("rest", thumb_to_index_tip_mm=52.7458),
        _sample("pinch", thumb_to_index_tip_mm=47.7458), contract)
    assert scored["refusal"] is None, "the refusal is gone"
    assert scored["verdict"] == unblocked_only.PASS
    row, = scored["rows"]
    assert row["verdict"] == unblocked_only.PASS
    assert row["floor_mm"] == 5.0
    assert row["change_mm"] == -5.0


def test_unblocking_alone_fails_a_hand_that_is_already_pinching(
        unblocked_only, contract):
    """The same error in the other direction, which is how you can tell
    it is an error and not a strict reading. A hand pinching at 4.0 ->
    3.0 mm satisfies Gary's ruling outright and FAILS the floor,
    because it only had 1 mm of travel left to give."""
    scored = unblocked_only.score_pose(
        "pinch", _sample("rest", thumb_to_index_tip_mm=4.0),
        _sample("pinch", thumb_to_index_tip_mm=3.0), contract)
    assert scored["verdict"] == unblocked_only.FAIL


# =====================================================================
# 4. The full proposal: the gate can FAIL
# =====================================================================

def test_the_full_proposal_fails_both_hands_the_floor_misjudged(
        fixed, contract):
    def score(rest_mm, posed_mm):
        return fixed.score_pose(
            "pinch", _sample("rest", thumb_pinch_gap_mm=rest_mm),
            _sample("pinch", thumb_pinch_gap_mm=posed_mm), contract)

    over = score(52.7458, 47.7458)
    assert over["refusal"] is None
    assert over["verdict"] == fixed.FAIL
    assert _ceiling_row(over)["verdict"] == fixed.FAIL
    assert _ceiling_row(over)["posed_mm"] == 47.7458

    # ... and the hand that was already pinching is no longer failed
    # on the ceiling. It is still not certified: see the bone-tail
    # test below for why this pose cannot PASS yet.
    inside = score(4.0, 3.0)
    assert _ceiling_row(inside)["verdict"] == fixed.PASS


def test_the_boundary_lands_on_opposite_sides_of_five_millimetres(
        fixed, contract):
    """Swept to a tenth of a micron. 5.0000 passes, 5.0001 fails."""
    def ceiling(posed_mm):
        return _ceiling_row(fixed.score_pose(
            "pinch", _sample("rest", thumb_pinch_gap_mm=60.0),
            _sample("pinch", thumb_pinch_gap_mm=posed_mm),
            contract))["verdict"]

    assert ceiling(4.9990) == fixed.PASS
    assert ceiling(4.9999) == fixed.PASS
    assert ceiling(5.0000) == fixed.PASS
    assert ceiling(5.0001) == fixed.FAIL
    assert ceiling(5.0010) == fixed.FAIL


def test_the_ruling_is_not_scaled_by_anything(fixed):
    """A ruling is not a ratio of the avatar's own body. It is 5.0 mm
    on a large hand and on a small one, and this module may not move
    it."""
    expectation, = fixed.expectations_for("pinch")
    assert expectation.ceiling_mm == RULING_CEILING_MM
    assert expectation.unwaivable is True
    assert expectation.reference is None
    assert expectation.floor_ratio is None
    assert "NO WAIVER" in expectation.ceiling_why.upper()
    assert expectation.cite.startswith("docs/r14/ZYVRAX-RULINGS")


# =====================================================================
# 5. THE NEGATIVE CONTROLS. It must still refuse when it should.
# =====================================================================

def test_removing_the_declaration_re_blocks_the_pose(fixed, contract):
    """A gate that stops refusing by never refusing is worse than the
    defect. Take the declaration away and the refusal returns."""
    stripped = copy.deepcopy(contract)
    for digit in stripped["hands"]["digits"]:
        digit.pop("opposition_axis", None)
    reach = fixed.reachability("pinch", contract=stripped)
    assert reach["state"] == fixed.BLOCKED_CONTRACT
    assert reach["axes"]["OPPOSE"]["verdict"] == fixed.AXIS_UNDECLARED

    scored = fixed.score_pose(
        "pinch", _sample("rest", thumb_pinch_gap_mm=52.7458),
        _sample("pinch", thumb_pinch_gap_mm=52.7458), stripped)
    assert scored["refusal"] == fixed.BLOCKED_CONTRACT
    assert scored["rows"] == []


@pytest.mark.parametrize("value", [None, {}])
def test_a_key_present_with_no_declaration_is_still_absent(
        fixed, contract, value):
    """THE TRAP THIS AVATAR ACTUALLY CONTAINS. Both arm chains carry
    `"abduction_axis": null`. A membership test would read that as a
    declaration and unblock the pose on a null."""
    nulled = copy.deepcopy(contract)
    for digit in nulled["hands"]["digits"]:
        if "opposition_axis" in digit:
            digit["opposition_axis"] = value
    assert fixed.reachability("pinch", contract=nulled)["state"] == \
        fixed.BLOCKED_CONTRACT


def test_abduction_stays_blocked_because_it_is_genuinely_undeclared(
        fixed, contract):
    """The other half of the same control, on the live contract. The
    fix must not unblock a pose whose axis really is missing."""
    reach = fixed.reachability("arms_down", contract=contract)
    assert reach["state"] == fixed.BLOCKED_CONTRACT
    assert reach["needs_axis"] == ["ABDUCTION"]
    assert reach["unblocked_by"] == "arm_chains[].abduction_axis"
    assert "null or empty" in reach["axes"]["ABDUCTION"]["why"]

    # It is the DECLARATION that gates it, not the name: declare one
    # and the same pose becomes strikeable.
    declared = copy.deepcopy(contract)
    for chain in declared["arm_chains"]:
        chain["abduction_axis"] = {"local_axis": "X",
                                   "positive_is_abduction": True}
    assert fixed.reachability("arms_down", contract=declared)["state"] \
        == fixed.STRIKEABLE


def test_a_contract_less_call_refuses_rather_than_assuming(fixed):
    """`factory/packet/driver.py` calls with no contract. It must keep
    refusing -- and the reason it prints must stop asserting a fact
    about a contract it never saw."""
    reach = fixed.reachability("pinch")
    assert reach["state"] == fixed.BLOCKED_CONTRACT
    assert reach["contract_seen"] is False
    assert reach["axes"]["OPPOSE"]["verdict"] == \
        fixed.AXIS_UNKNOWN_NO_CONTRACT
    assert "no contract declares that axis" not in reach["why"]
    assert "UNKNOWN" in reach["why"]


def test_the_contract_less_assumption_fails_closed_on_a_new_axis(fixed):
    """The one assumption a contract-less call makes is a short dated
    allowlist, so an axis added tomorrow blocks instead of passing.
    The literal it replaces failed OPEN in exactly that way."""
    assert fixed.ASSUMED_DECLARED_WITHOUT_CONTRACT == ("FLEXION",)
    # CURL JOINED THIS SET WITHOUT THIS MODULE BEING EDITED. The set is
    # DERIVED from the contract's citations, and `z14-thumb-curl-axis`
    # declared `hands.digits[].curl_axis` in the same change set -- so
    # the gate picked it up on its own. That is the design working, and
    # asserting the pre-curl set would have hidden it.
    assert set(fixed.CONTRACT_GATED_AXES) == {
        "CURL",
        "ABDUCTION", "FLEXION", "OPPOSE"}
    for axis in fixed.CONTRACT_GATED_AXES:
        verdict = fixed.axis_declaration(axis, None)["verdict"]
        if axis in fixed.ASSUMED_DECLARED_WITHOUT_CONTRACT:
            assert verdict == fixed.AXIS_DECLARED
        else:
            assert verdict == fixed.AXIS_UNKNOWN_NO_CONTRACT


def test_the_gated_set_is_derived_from_the_citations(fixed):
    """It is not a second list that can disagree with the first. CURL
    is absent because its cite is a FUNCTION, not a contract field."""
    assert fixed.contract_axis_path("OPPOSE") == (
        ["hands", "digits"], "opposition_axis")
    assert fixed.contract_axis_path("ABDUCTION") == (
        ["arm_chains"], "abduction_axis")
    assert fixed.contract_axis_path("CURL") == (
        ["hands", "digits"], "curl_axis"), (
        "CURL is gated now: z14-thumb-curl-axis declared "
        "hands.digits[].curl_axis, and this path is derived from the "
        "contract rather than hard-coded here")
    # WAS `"CURL" not in ...`. It is in now, and this test is named
    # for the reason: the set is DERIVED FROM THE CITATIONS, so a new
    # declaration lands in it without this module being touched. The
    # invariant below -- every gated axis cites what poseproof cites
    # -- is what actually holds the derivation honest, and it now
    # covers CURL too.
    assert "CURL" in fixed.CONTRACT_GATED_AXES
    for axis in fixed.CONTRACT_GATED_AXES:
        assert poseproof.CONTRACT_AXES[axis]["cite"] == \
            fixed.axis_declaration(axis, None)["cite"]


# =====================================================================
# 6. Absence is still not a pass
# =====================================================================

def test_a_missing_measurement_is_unmeasurable_and_never_a_pass(
        fixed, contract):
    scored = fixed.score_pose(
        "pinch", _sample("rest"), _sample("pinch"), contract)
    assert scored["verdict"] == fixed.UNMEASURABLE
    assert _ceiling_row(scored)["verdict"] == fixed.UNMEASURABLE
    assert "absence is not a pass" in _ceiling_row(scored)["posed_mm"]


def test_a_ruling_breach_outranks_an_unmeasured_row_beside_it(
        fixed, contract):
    """`score_pose` reports UNMEASURABLE ahead of FAIL, which is right
    for a floor and would be a waiver here. A measured breach is
    knowledge; an absence beside it does not withdraw it."""
    scored = fixed.score_pose(
        "pinch", _sample("rest"),
        _sample("pinch", thumb_pinch_gap_mm=47.7458), contract)
    assert scored["verdict"] == fixed.FAIL
    assert "NO WAIVER" in scored["why"]
    kinds = {row["measure"]: row["verdict"] for row in scored["rows"]}
    assert kinds["thumb_pinch_gap_mm"] == fixed.UNMEASURABLE
    assert kinds["thumb_pinch_gap_mm<=ceiling"] == fixed.FAIL


def test_the_pose_can_fail_and_cannot_yet_pass(fixed, contract):
    """Stated plainly rather than left to be discovered. The movement
    floor is UNCALIBRATED by declaration -- no measured pinch
    trajectory exists -- so a hand inside the ceiling scores
    UNMEASURABLE, not PASS. Satisfying a bone-tail gap is necessary
    and not sufficient."""
    inside = fixed.score_pose(
        "pinch", _sample("rest", thumb_pinch_gap_mm=52.7458),
        _sample("pinch", thumb_pinch_gap_mm=3.0), contract)
    assert inside["verdict"] == fixed.UNMEASURABLE
    assert inside["verdict"] != fixed.PASS
    floor_row = next(row for row in inside["rows"]
                     if row["measure"] == "thumb_pinch_gap_mm")
    assert "UNCALIBRATED_FLOOR" in floor_row["floor_mm"]


# =====================================================================
# 7. What the number is NOT
# =====================================================================

def test_the_gate_records_that_a_bone_tail_gap_is_not_two_pads(fixed):
    """The limitation is in the module, beside the gate, not only in a
    report. And it names the surfaces a later lane must measure."""
    record = fixed.PINCH_MEASUREMENT
    assert record["fact"] == "thumb_pinch_gap_mm"
    assert "BONE TAIL" in record["is"].upper()
    assert record["is_not"] == "two pads touching"
    assert "NOT SUFFICIENT" in record["sufficiency"].upper()

    later = record["must_later_be_measured_on"]
    assert "thumb_distal_pad" in later["surface_a"]
    assert "index_distal_pad" in later["surface_b"]
    assert "ZYVRAX-THUMB-PREP" in later["spec"]

    # It is recorded, not acted on: the measurement is NOT switched to
    # the pads here. That geometry does not exist.
    expectation, = fixed.expectations_for("pinch")
    assert expectation.measure == "thumb_pinch_gap_mm"


def test_the_table_next_door_is_blind_and_is_not_reused(fixed):
    """`deform_checks.classify_value` is a ceiling on badness with no
    floor anywhere, so an unbound thumb that does not move at all
    scores a perfect card. Measured here so that reusing it would be a
    visible choice, and asserted absent from the enforcement path."""
    sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
    try:
        from builder.v2 import deform_checks
    finally:
        sys.path.pop(0)

    for name in ("max_edge_stretch", "min_edge_compression",
                 "min_face_area_ratio"):
        assert deform_checks.classify_value(name, 1.0) == "PASS"
    assert deform_checks.classify_metrics(
        {"max_edge_stretch": 1.0, "min_edge_compression": 1.0,
         "min_face_area_ratio": 1.0})["overall"] == "PASS"

    source = Path(fixed.__file__).read_text(encoding="utf-8")
    assert "classify_value" not in source
    assert "classify_metrics" not in source


# =====================================================================
# 8. And the answer Gary actually asked for
# =====================================================================

def test_the_shipped_master_fails_the_newly_live_gate(fixed, contract):
    """STATED PLAINLY, AND IT IS A RED. The promoted master measures
    52.7458 mm against a 5.0 mm ceiling: 47.7458 mm over, 10.5 times
    the limit. That is the correct answer and the threshold is not
    moved to accommodate it."""
    scored = fixed.score_pose(
        "pinch", _sample("rest", thumb_pinch_gap_mm=MASTER_PINCH_GAP_MM),
        _sample("pinch", thumb_pinch_gap_mm=MASTER_PINCH_GAP_MM),
        contract)
    assert scored["verdict"] == fixed.FAIL
    row = _ceiling_row(scored)
    assert row["posed_mm"] == MASTER_PINCH_GAP_MM
    assert row["ceiling_mm"] == RULING_CEILING_MM
    assert round(MASTER_PINCH_GAP_MM - RULING_CEILING_MM, 4) == 47.7458


def test_the_master_figure_is_bound_to_the_master_sha(contract):
    """Corroboration, when `builds/` is present: the 52.7458 above is
    not a number remembered from a report. It is keyed to the promoted
    master's own sha256 in the evidence file, and the pointer names
    that same sha256."""
    evidence = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
                / "9.0.0-pc-master-evidence" / "za_measure.json")
    pointer = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
               / "CURRENT-PC-MASTER.json")
    if not (evidence.exists() and pointer.exists()):
        pytest.skip("builds/ is gitignored and absent from this tree")

    current = json.loads(pointer.read_text(encoding="utf-8"))
    assert current["current_sha256"] == MASTER_SHA256

    builds = json.loads(evidence.read_text(encoding="utf-8"))["builds"]
    matching = [row for row in builds.values()
                if row.get("sha256") == MASTER_SHA256]
    assert len(matching) == 1
    assert matching[0]["thumb_pinch_gap_mm"] == MASTER_PINCH_GAP_MM
