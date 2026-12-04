"""zh5: the five-digit change list, checked against the tree it describes.

WHAT THIS MODULE IS FOR. zh5 delivers a PROPOSAL -- an ordered,
anchored change list for taking Lord Zyvrax to five digits -- and
applies none of it. `contracts/`, `manifests/`, `schema/` and
`blender_scripts/` are outside this lane's owned paths, and `factory/`
is outside them too. So the thing that can go wrong is not a bad edit;
it is a change list that quietly stops matching the repository. These
tests are what notice.

THE MODULE IS A SNAPSHOT OF A PREMISE, AND SAYS SO. Several assertions
below pin a DEFECT in place -- the v2 core's binding to one avatar's
name, the three validators that refuse five outright. When someone
applies Phase A or Phase B those assertions fail, and that is correct:
the change list describes the tree at
ead351d29bb1f7bcfeb2ad8eb9ba0adcaa2c7b02, and a change list whose
premise has moved must be re-derived rather than trusted. Every failure
here says which.

WHAT IS NEW HERE, AND IT IS SMALL BUT IT IS THE POINT.
`test_kairo_and_gumbo_are_four_in_their_own_contracts` reads Kairo's
and Gumbo's anatomy contracts. Both cite
`tests/unit/motion/test_four_digit_invariant.py` BY PATH, in their own
contracts, as the enforcement of their four-digit count, and every
`load_anatomy` call in that module passes `lord-zyvrax`. Their cited
enforcement has never read their contracts. That is asserted here as a
measured fact, not repeated as a claim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_AF = REPO_ROOT / "tools" / "af"
if str(TOOLS_AF) not in sys.path:
    sys.path.insert(0, str(TOOLS_AF))

import zh5_digit_downstream as zh5                          # noqa: E402

#: Paths zh5 owns. Everything the change list touches must be OUTSIDE
#: this set: the deliverable is a proposal, and a lane that could apply
#: its own proposal would have no reason to write one.
OWNED = (
    "builds/_agents/zh5-five-digit-downstream/",
    "docs/r14/ZH5-DIGIT-MAPPING-REPORT.md",
    "docs/r14/evidence/zh5-five-digit-downstream/",
    "tests/unit/motion/test_zh5_digit_downstream.py",
    "tools/af/zh5_digit_downstream.py",
)


@pytest.fixture(scope="module")
def evidence():
    """Built once. It runs three pytest subprocesses in scratch trees."""
    return zh5.build_evidence(REPO_ROOT)


# =====================================================================
# The change list matches the tree it was written against
# =====================================================================

def test_every_anchor_resolves_exactly_once():
    """Zero matches describes a repo that does not exist; two apply wrong.

    This is the load-bearing assertion of the whole lane. An anchored
    hunk is only a deliverable if it can be located, and "it looked
    right" is not a location.
    """
    rows = zh5.verify_anchors(REPO_ROOT)
    bad = [(r["id"], r["path"], r["occurrences"]) for r in rows
           if not r["ok"]]
    assert bad == [], bad
    assert len(rows) == len(zh5.PROPOSALS)


def test_the_order_never_puts_a_dependant_first():
    """The brief's acceptance, asserted on the graph rather than in prose.

    Two orderings, and the second is the load-bearing one: a dependency
    must land in the SAME commit or an EARLIER one. Same-commit is how
    atomicity is expressed, which is why there is no pairwise
    `atomic_with` here -- the first version of this list carried one
    and it was asymmetric in seven places, leaving the commit boundary
    undefined exactly where a symmetric refusal makes it matter most.
    """
    order = zh5.verify_order()
    assert order["dependency_violations"] == [], order[
        "dependency_violations"]
    assert order["commit_violations"] == [], order["commit_violations"]
    assert order["unknown_ids"] == [], order["unknown_ids"]
    assert order["changes_with_no_commit"] == [], order[
        "changes_with_no_commit"]
    assert order["steps_are_unique"]
    assert order["steps_are_ascending"]
    assert order["ok"]


def test_every_change_states_both_consequences():
    """The brief's acceptance: for each item, what breaks either way.

    A change list that only says what an edit achieves is a wish list.
    The asymmetric half -- what breaks if you DON'T apply it -- is what
    tells a reader whether an item is on the critical path or is
    housekeeping.
    """
    thin = [c.id for c in zh5.PROPOSALS
            if len(c.breaks_if_applied.strip()) < 20
            or len(c.breaks_if_not_applied.strip()) < 20
            or len(c.why.strip()) < 20]
    assert thin == [], thin


def test_the_change_list_touches_nothing_this_lane_owns():
    """A proposal lane may not be able to apply its own proposal."""
    overlap = [c.id for c in zh5.PROPOSALS
               if any(c.path == owned or c.path.startswith(owned)
                      for owned in OWNED)]
    assert overlap == [], overlap


def test_the_blocked_items_say_what_they_are_blocked_on():
    """Phase D is blocked on geometry, not on a decision.

    Recorded per item, because "blocked" with no object is how a plan
    grows items nobody can act on and nobody can close.
    """
    blocked = [c for c in zh5.PROPOSALS if c.blocked_on != zh5.NOT_BLOCKED]
    assert blocked, "the list must record what is blocked on geometry"
    for change in blocked:
        assert len(change.blocked_on) > 10, change.id
    # Every manifest / config change is blocked: none of them can be
    # applied before a rig that carries Ring bones exists.
    for change in zh5.PROPOSALS:
        if change.kind in ("manifest", "config"):
            assert change.blocked_on != zh5.NOT_BLOCKED, change.id


# =====================================================================
# Kairo and Gumbo, read from THEIR OWN contracts
# =====================================================================

def test_kairo_and_gumbo_are_four_in_their_own_contracts():
    """The isolation the brief asks to be proven, proven per avatar.

    Neither avatar is named anywhere in the module they cite as their
    enforcement. This reads what they actually declare.
    """
    rows = zh5.four_digit_avatars_still_hold(REPO_ROOT)
    for avatar_id in zh5.FOUR_DIGIT_AVATARS:
        row = rows["avatars"][avatar_id]
        assert tuple(row["digits"]) == zh5.FOUR, (avatar_id, row)
        assert "Ring" not in row["digits"], avatar_id
        assert row["expected_unmapped"] == 6, avatar_id


def test_their_cited_enforcement_has_never_read_their_contracts():
    """NEGATIVE FIXTURE. The defect, asserted rather than described.

    `contracts/anatomy/kairo.json` and `gumbo-gator.json` both name
    `tests/unit/motion/test_four_digit_invariant.py` as what enforces
    their four-digit count. That module loads `lord-zyvrax` in every
    `load_anatomy` call and neither avatar id occurs in its source.

    When the re-scope proposed as F1 lands, this test fails -- because
    the module will finally name them. Update it then; do not delete
    it.
    """
    rows = zh5.four_digit_avatars_still_hold(REPO_ROOT)
    assert rows["invariant_module_loads"] == ["lord-zyvrax"]
    for avatar_id in zh5.FOUR_DIGIT_AVATARS:
        row = rows["avatars"][avatar_id]
        assert row["cites_the_invariant_module"] is True, avatar_id
        assert row["named_in_the_invariant_module"] is False, avatar_id


# =====================================================================
# The three hard refusals -- measured, in a scratch tree
# =====================================================================

def test_a_five_digit_contract_is_refused_by_the_shared_validators(
        evidence):
    """"Just edit the contract" is REFUTED mechanically, not argued.

    Three shared functions refuse a five-digit Zyvrax outright, and
    each of the three serves Kairo and Gumbo too. Measured by editing
    copies in a temp dir and calling the real code against them; the
    live tree is never written to.
    """
    broke = evidence["measured_break"]

    hand = broke["motion_hand_validate"]
    assert hand["refused"] is True, hand
    assert hand["error"] == "HandContractError"
    # FOUR independent refusals in one validator, not one.
    assert len(hand["problems"]) == 4, hand["problems"]

    parity = broke["parity_load_contract"]
    assert parity["refused"] is True, parity
    assert parity["error"] == "SemanticsError"

    skel = broke["skeleton2_digits_for"]
    assert skel["returncode"] == 0, skel["stderr_tail"]
    out = skel["stdout"]
    assert out is not None, skel
    assert out["lord-zyvrax"]["refused"] == "DigitContractDivergence"
    assert out["audit"]["lord-zyvrax"] == "DIVERGES"
    # AND THE ISOLATION HOLDS THROUGH THE REFUSAL: a divergent Zyvrax
    # contract does not stop the other two resolving.
    for avatar_id in zh5.FOUR_DIGIT_AVATARS:
        assert out[avatar_id]["digits"] == list(zh5.FOUR), out[avatar_id]
        assert out["audit"][avatar_id] == "AGREES"


def test_the_divergence_check_is_symmetric_so_one_commit_is_forced(
        evidence):
    """Why C0 and C1 are ATOMIC rather than merely ordered.

    `digits_for` refuses when the literal and the contract disagree, in
    EITHER direction. So there is no sequence of "edit the literal
    first" or "edit the contract first" that leaves the tree green in
    between -- and the obvious escape, dropping the `lord-zyvrax` row
    from `DIGITS_BY_AVATAR` as an intermediate step, is closed by
    `test_avatar_digit_isolation.py`, which asserts the row is present.
    """
    message = evidence["measured_break"]["skeleton2_digits_for"][
        "stdout"]["lord-zyvrax"]["message"]
    assert "DIGITS_BY_AVATAR['lord-zyvrax']" in message
    assert "contracts/anatomy/lord-zyvrax.json" in message

    isolation = (REPO_ROOT / "tests" / "unit" / "motion"
                 / "test_avatar_digit_isolation.py").read_text(
        encoding="utf-8")
    assert 'set(sk.DIGITS_BY_AVATAR) >= {"lord-zyvrax"' in isolation

    assert "C1-anatomy-digits" in zh5.atomic_with("C0-zyvrax-literal")
    assert "C0-zyvrax-literal" in zh5.atomic_with("C1-anatomy-digits")
    # And the tests that fail on that edit are in the same commit, so
    # the required suite is never red between two commits.
    same = zh5.atomic_with("C1-anatomy-digits")
    assert "F1-four-digit-invariant-per-avatar" in same
    assert "F2-v2-core-freeze-test" in same


# =====================================================================
# The v2 core is still bound to one character's name
# =====================================================================

def test_the_frozen_v2_core_is_built_from_one_avatars_row(evidence):
    """THE ITEM THE BRIEF DOES NOT NAME, and it is first in the order.

    `skeleton2.FINGERS` builds BONE_NAMES_V2, BONE_PARENTS_V2 and
    UNWEIGHTED_BONES_M1A -- the frozen 48-bone `vrchat-humanoid-v2`
    core -- and a module-scope assert binds it to
    `DIGITS_BY_AVATAR[DEFAULT_AVATAR]` with DEFAULT_AVATAR set to
    "lord-zyvrax". So raising his row to five raises the SHARED CORE to
    54 bones, for Kairo and Gumbo too.

    The decoupling that already landed made the QUERY layer per avatar.
    It did not reach the PRODUCTION layer.
    """
    core = evidence["ring_survival"]["v2_bone_set"]
    assert core["n_bones"] == 48
    assert core["DEFAULT_AVATAR"] == "lord-zyvrax"
    assert core["ring_bones"] == []
    assert tuple(core["FINGERS"]) == zh5.FOUR

    source = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
              / "skeleton2.py").read_text(encoding="utf-8")
    assert "assert FINGERS == DIGITS_BY_AVATAR[DEFAULT_AVATAR]" in source
    assert "for _finger in FINGERS" in source


def test_the_production_fit_still_iterates_the_module_level_list(
        evidence):
    """`digit_by_bone_for` is per avatar; `fit_skeleton` is not.

    The lookup table already carries a `"Ring": "ring"` row, so the
    vocabulary is there and unreachable: the fit loops over the
    module-level FINGERS and takes no avatar_id at all.
    """
    fit = evidence["ring_survival"]["v2_skeleton_fit"]
    assert fit["digit_by_bone_has_ring"] is True
    assert fit["fit_iterates"] == "FINGERS"
    assert fit["ring_survives"] is False


# =====================================================================
# Where Ring is dropped
# =====================================================================

def test_ring_is_present_in_the_landmarks_and_nowhere_after(evidence):
    """The chain the brief asks to be traced, per consumer."""
    chain = evidence["ring_survival"]
    assert chain["production_base_landmarks"]["ring_survives"] is True
    assert len(chain["production_base_landmarks"]["ring_sets"]) == 8
    for stage in ("v2_bone_set", "v2_skeleton_fit", "zyvrax_rig_builder",
                  "unity_manifest", "unity_setup", "fist_poses"):
        assert chain[stage]["ring_survives"] is False, stage


def test_the_ring_landmarks_are_not_zyvraxs(evidence):
    """And this is why the brief's premise needs a correction.

    `production_base/landmarks.json` really does carry
    ring_mcp/pip/dip/tip for both sides, and `weights.json` beside it
    really does carry six Ring vertex groups over 276 vertices. Neither
    is Lord Zyvrax. The two rigs share six bone names -- the
    centreline -- out of fifty-odd, and use different naming
    conventions entirely.
    """
    whose = evidence["ring_survival"]["whose_body_is_it"]
    assert whose["measured"] is True, whose
    assert whose["production_base_declares_skeleton"] == \
        "vrchat-humanoid-v2"
    assert len(whose["production_base_ring_groups"]) == 6
    assert whose["vertices_with_nonzero_ring_weight"] > 0
    assert whose["n_shared"] == 6
    assert set(whose["names_shared_with_zyvrax"]) == {
        "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"}


def test_the_ring_groups_are_orphans_in_their_own_skeleton(evidence):
    """52 vertex groups against a skeleton that defines 48 bones.

    Six of the 52 are Ring, and `vrchat-humanoid-v2` defines no Ring
    bone at all. Worth pinning because the identity contract's
    `known_carrier` block cites exactly this, and C4 changes what it
    MEANS rather than making it wrong.
    """
    whose = evidence["ring_survival"]["whose_body_is_it"]
    core = evidence["ring_survival"]["v2_bone_set"]
    assert whose["production_base_group_count"] > core["n_bones"]
    assert whose["production_base_ring_groups"] == [
        "Ring1.L", "Ring1.R", "Ring2.L", "Ring2.R", "Ring3.L", "Ring3.R"]


def test_the_manifest_is_the_only_consumer_that_records_the_loss(
        evidence):
    """Everything else just does not produce a Ring; this one says so."""
    manifest = evidence["ring_survival"]["unity_manifest"]
    assert manifest["n_finger_rows"] == 24        # 4 digits x 3 x 2
    assert manifest["ring_rows"] == []
    assert len(manifest["unmapped_bones"]) == 6
    assert all("Ring" in slot for slot in manifest["unmapped_bones"])


def test_the_unity_finger_mapping_carries_measurements(evidence):
    """Which is why D4 cannot be repaired by a contract edit.

    Every `finger_mapping` row has a `length_mm`. A Ring row needs one
    too, there is no mesh to measure, and interpolating it from its
    neighbours is exactly what `poses.fist_tables_for` already refuses
    for the fist tables -- a fabricated measurement wearing the same
    type as a real one.
    """
    setup = evidence["ring_survival"]["unity_setup"]
    assert setup["finger_mapping_carries_measurements"] is True
    assert evidence["ring_survival"]["fist_poses"][
        "refuses_five_digit"] is True
    d4 = next(c for c in zh5.PROPOSALS if c.id == "D4-unity-setup")
    assert d4.blocked_on == zh5.NEEDS_MEASUREMENT


# =====================================================================
# The silent droppers
# =====================================================================

def test_most_hardcoded_digit_tables_are_pinned_by_nothing(evidence):
    """The real size of the downstream, and why it is not 8 files.

    Each of these iterates its own literal, so a fifth digit is never
    visited and the result LOOKS complete. Only a handful are pinned by
    any test, which is the difference between a refusal (which says no)
    and a silent drop (which reports four things and stops).
    """
    tables = evidence["digit_tables"]
    assert tables["n"] > 30, tables["n"]
    assert tables["n_needing_a_ring_entry"] >= 40, tables
    pinned = tables["pinned_by_the_invariant_module"]
    assert len(pinned) < tables["n_needing_a_ring_entry"] / 2, pinned


def test_the_census_does_not_count_itself(evidence):
    """NEGATIVE FIXTURE, and this repository has paid for it twice.

    `blend_writer_census` matched the comment that forbade the thing it
    was looking for; `frontier._live_workers` found the shell that had
    merely typed its own query and reported three live workers on an
    idle machine. This module defines `FIVE` and `FOUR` at the top and
    they are digit vocabularies by any honest test, so the census would
    count them -- inflating its own finding by exactly the tool
    reporting it.
    """
    tables = evidence["digit_tables"]
    assert tables["excludes"] == "tools/af/zh5_digit_downstream.py"
    assert not any(r["path"] == "tools/af/zh5_digit_downstream.py"
                   for r in tables["rows"])


# =====================================================================
# What a contracts-only edit actually costs
# =====================================================================

def test_every_control_failure_is_accounted_for(evidence):
    """The control is a BASELINE, not a green run, and the difference
    is the point.

    Fourteen tests fail in the control, and every one of them is in a
    module whose inputs the scratch tree deliberately does not carry --
    `test_sourcelock` reads the tracked reference rasters under
    `docs/r14/`, `test_unity_parity` reads the probe sources under
    `unity/`. Regressions are computed AGAINST the control, so those
    fourteen cannot be attributed to the edit.

    What would be fatal is an UNEXPLAINED control failure, or a control
    that collected nothing: pytest exits 4 on a conftest ImportError
    with zero tests collected, and an empty outcome map reads as
    "nothing regressed" -- a green answer from a measurement that never
    ran. Both are refused here and in `_run_measured_suite`.
    """
    tests = evidence["invariant_tests"]
    assert tests["n_collected"] > 250, tests["n_collected"]
    assert tests["control_failures_unexplained"] == [], tests[
        "control_failures_unexplained"]
    assert tests["control_is_accounted_for"] is True

    # And the modules the whole finding rests on ARE green in control.
    for module in ("tests/unit/motion/test_four_digit_invariant.py",
                   "tests/unit/motion/test_avatar_digit_isolation.py",
                   "tests/unit/motion/test_motion_contracts.py"):
        outcomes = {name: outcome for name, outcome
                    in tests["control"]["outcomes"].items()
                    if name.startswith(module + "::")}
        assert outcomes, module
        assert set(outcomes.values()) <= {"PASSED", "SKIPPED"}, outcomes


def test_a_contracts_only_edit_breaks_seven_tests_in_three_modules(
        evidence):
    """MEASURED by running them, not predicted by reading them.

    A source-reading heuristic over `test_four_digit_invariant.py`
    alone named six, and it was wrong in both directions: two of its
    six read the anatomy contract but assert fields the digit edit does
    not touch, and it could not see the FOUR failures outside that
    module at all.

    THREE OF THE SEVEN ARE IN `test_avatar_digit_isolation.py` -- the
    module the decoupling work delivered, which is genuinely
    Zyvrax-agnostic and still fails, because `digits_for` refuses when
    `DIGITS_BY_AVATAR` and the contract disagree. That is not a defect
    in it; it is the proof that C0 and C1 are one commit.
    """
    tests = evidence["invariant_tests"]
    assert tests["regressed_contracts_only"] == [
        "tests/unit/motion/test_avatar_digit_isolation.py::"
        "test_every_declared_avatar_agrees_with_its_own_contract",
        "tests/unit/motion/test_avatar_digit_isolation.py::"
        "test_every_dependent_module_answers_per_avatar[lord-zyvrax]",
        "tests/unit/motion/test_avatar_digit_isolation.py::"
        "test_two_different_avatars_resolve_in_one_process",
        "tests/unit/motion/test_four_digit_invariant.py::"
        "test_anatomy_contract_declares_the_four_digit_model",
        "tests/unit/motion/test_four_digit_invariant.py::"
        "test_contract_manifest_and_unity_setup_agree_on_digits",
        "tests/unit/motion/test_four_digit_invariant.py::"
        "test_zyvrax_authoring_tables_agree_with_the_contract",
        "tests/unit/motion/test_motion_contracts.py::"
        "test_zyvrax_declares_four_digits_and_no_fifth_is_invented",
    ], tests["regressed_contracts_only"]
    assert len({name.split("::")[0]
                for name in tests["regressed_contracts_only"]}) == 3


def test_three_more_fail_only_when_phase_d_lands(evidence):
    """Which is what makes those three un-rescopable today.

    They survive the contract edit untouched and fail only when the
    manifest maps Ring -- and the manifest cannot map Ring until a rig
    carries the bones. Two of the three are the unmapped-slot CITE
    tests, which is the mechanism that makes the anatomy contract's
    `expected_count` and the manifest's `unmapped_bones` one commit:
    `AnatomyContract.unmapped_slots()` resolves the cite and refuses on
    a length mismatch.

    So the brief's "unmapped_slots 6 -> 0" is not one edit. It is two
    phases, and the second is blocked on geometry.
    """
    tests = evidence["invariant_tests"]
    assert tests["attributable_to_phase_d"] == [
        "tests/unit/motion/test_four_digit_invariant.py::"
        "test_manifest_maps_four_digits_and_leaves_ring_unmapped",
        "tests/unit/motion/test_motion_contracts.py::"
        "test_a_slot_that_quietly_appears_is_a_refusal",
        "tests/unit/motion/test_motion_contracts.py::"
        "test_zyvrax_cites_its_unmapped_slots_rather_than_copying_them",
    ], tests["attributable_to_phase_d"]
    for change_id in ("D1-manifest-human-bones",
                      "D2-anatomy-unmapped-count"):
        change = next(c for c in zh5.PROPOSALS if c.id == change_id)
        assert change.blocked_on == zh5.NEEDS_RIG, change_id
    assert "D2-anatomy-unmapped-count" in zh5.atomic_with(
        "D1-manifest-human-bones")


# =====================================================================
# RECORD != LIVE STATE
# =====================================================================

@pytest.mark.record_not_live
def test_the_coverage_rows_precondition_is_already_met(evidence):
    """NEGATIVE FIXTURE. A record naming a blocker that no longer exists.

    `factory/limbref/features.py`'s digit_count row says
    `current_value_is_stale_until` the contract is edited, "which must
    not land before blender_scripts/builder/v2/skeleton2.py stops
    asserting FINGERS == _digit_names_from_anatomy() at import".

    THAT PRECONDITION IS MET. `_digit_names_from_anatomy` does not
    occur in skeleton2 at all any more; the decoupling landed and
    `digits_for()` reads disk per call. Anyone joining that record to
    the live tree would conclude the contract edit is unblocked -- and
    then hit three refusals the record never names.

    The record is not lying about the past. It is being read as a
    statement about the present, which is the whole category.
    """
    source = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
              / "skeleton2.py").read_text(encoding="utf-8")
    assert "_digit_names_from_anatomy" not in source

    features = (REPO_ROOT / "factory" / "limbref" / "features.py"
                ).read_text(encoding="utf-8")
    assert "_digit_names_from_anatomy() at import" in features

    # And the blockers the record does NOT name are all live.
    broke = evidence["measured_break"]
    assert broke["motion_hand_validate"]["refused"] is True
    assert broke["parity_load_contract"]["refused"] is True
    assert broke["skeleton2_digits_for"]["stdout"]["lord-zyvrax"][
        "refused"] == "DigitContractDivergence"


@pytest.mark.record_not_live
def test_a_ring_in_a_contract_is_not_always_the_digit():
    """NEGATIVE FIXTURE. The word, read as the thing.

    `contracts/landmarks/lord-zyvrax-digits.json` contains "ring"
    twelve times and `contracts/hand-topology/lord-zyvrax.json` twice,
    and NOT ONE of them is the digit: they are edge rings and crease
    loops -- "a named ring to be the centroid OF", "the CMC ring at the
    proximal end of the thenar column", "a continuous ring of quads".

    A textual sweep for Ring across the contracts would report these
    two files as needing a five-digit edit. They do need one, but for
    `digit_count` -- not for any of the strings a sweep would find. And
    the identity contract's own forbidden pattern MATCHES the
    topological sense, which is harmless only because it is applied to
    bone and vertex-group NAMES and never to prose.
    """
    import re

    digit_ring = re.compile(r"(?<![A-Za-z])Ring(?![a-z])"
                            r"|(?<=[a-z])Ring(?![a-z])")
    for rel in ("contracts/landmarks/lord-zyvrax-digits.json",
                "contracts/hand-topology/lord-zyvrax.json"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "ring" in text.lower(), rel
        # No capital-R Ring -- i.e. no digit -- anywhere in either.
        assert digit_ring.search(text) is None, rel

    # The identity contract's pattern is case-insensitive on the first
    # branch, so it DOES match the topological sense. Pinned so nobody
    # later runs it over prose believing it discriminates.
    identity = json.loads(
        (REPO_ROOT / "contracts/identity/lord-zyvrax.json").read_text(
            encoding="utf-8"))
    pattern = re.compile(identity["forbidden"]["bone_patterns"][0])
    assert pattern.search("a named ring to be the centroid of")
    assert pattern.search("Ring1.L")
    assert pattern.search("LeftRingProximal")
    for safe in ("Herring", "StringBone", "Bearing", "Earring",
                 "Ringmaster"):
        assert pattern.search(safe) is None, safe
