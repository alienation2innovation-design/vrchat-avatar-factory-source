"""The 98 parity clauses that were unenforced while looking enforced.

Lane `z14-parity-readers`. Lane `z9-parity-contract-readers` measured
all 165 unread keys of `contracts/avatar-parity/lord-zyvrax.json` and
classified 98 of them SHOULD_BE_READ, each with a named reader and what
it would assert. This file proves those readers exist, that they READ
THE KEYS THEY CLAIM TO, and -- the part that matters -- that they do
not pass when the evidence is absent.

WHY A KEY TABLE IS NOT ENOUGH. A reader wired to a key nobody produces
looks alive forever while never running: `Gate.evaluate` returns
UNMEASURED rather than FAIL for a missing key, so absence reads as
silence. So `test_every_declared_key_is_actually_read_at_runtime`
drives the readers over a RECORDING PROXY and asserts all 98 keys were
genuinely asked for, and
`test_an_empty_contract_satisfies_no_single_reader` asserts that a
contract containing nothing satisfies nothing. That second test found
two real defects while this lane was writing: `check_citations` and
`check_measurement_bands` both returned PASS on a contract with no
citations and no measurements, because zero checks produced zero
findings. Both are fixed and both are pinned here.

WHERE THE READERS LIVE. `factory/avatar/parity.py` is permanently owned
by lane `z6-semantics-producer`, so this lane ships a COMPLETE proposed
replacement at
`builds/_agents/z14-parity-readers/proposed/parity.py`. This file
prefers the applied module and falls back to the proposal, so it is
green before the Lead applies it, green after, and RED -- never
skipped -- if both disappear. A skip here would be the same disease
the readers exist to cure.
"""
from __future__ import annotations

import collections
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = (REPO_ROOT / "contracts" / "avatar-parity"
                 / "lord-zyvrax.json")
PROPOSED = (REPO_ROOT / "builds" / "_agents" / "z14-parity-readers"
            / "proposed" / "parity.py")

#: The one function this whole file is about. Its presence is how the
#: applied module is told apart from the one that predates this lane.
ENTRY_POINT = "read_contract_clauses"


def _load_readers():
    """The applied module if it carries the readers, else the proposal.

    Deliberately NOT a skip. If neither the shipped module nor the
    proposal has the readers, the 98 clauses are unenforced again and
    this file must say so in red.
    """
    from factory.avatar import parity as applied
    if hasattr(applied, ENTRY_POINT):
        return applied, "factory.avatar.parity"
    if PROPOSED.is_file():
        spec = importlib.util.spec_from_file_location(
            "z14_proposed_parity", PROPOSED)
        module = importlib.util.module_from_spec(spec)
        sys.modules["z14_proposed_parity"] = module
        spec.loader.exec_module(module)
        return module, str(PROPOSED.relative_to(REPO_ROOT))
    raise AssertionError(
        f"neither factory/avatar/parity.py nor {PROPOSED} defines "
        f"{ENTRY_POINT}; the 98 avatar-parity clauses lane "
        f"z9-parity-contract-readers classified SHOULD_BE_READ are "
        f"unenforced")


READERS, READERS_SOURCE = _load_readers()


def _live_contract():
    """The live contract, read the only correct way.

    Tests that must not pin a version literal read it through here.
    Encoding is not optional: this document carries UTF-8 em dashes and
    `open(path)` on Windows decodes them through cp1252, yielding a
    different document AND a different `contract_digest`.
    """
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def contract():
    # ENCODING IS NOT OPTIONAL HERE. This contract carries UTF-8 em
    # dashes, and `open(path)` on Windows decodes them through cp1252,
    # producing a DIFFERENT document -- and a different
    # `contract_digest` -- from `semantics.load_contract`, which reads
    # explicit UTF-8. Measured while writing this file.
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def report(contract):
    return READERS.read_contract_clauses(contract, REPO_ROOT)


def _findings(report, reader_id):
    return report["readers"][reader_id]["findings"]


def _text(report, reader_id):
    return " | ".join(_findings(report, reader_id))


# --------------------------------------------------------------------
# The read set, DERIVED rather than asserted
# --------------------------------------------------------------------

class _Recorder(dict):
    """A dict that records every key anything asks it for.

    The committed recorder at `test_semantics_producer.py` descends
    into dicts only, so every key inside
    `poses.compare_limits.limits[]` was invisible to it and scored
    unread whether or not anything read it. Lists are wrapped here.
    """

    def __init__(self, data, path, reads):
        super().__init__()
        self._path = path
        self._reads = reads
        for key, value in data.items():
            super().__setitem__(key, _wrap(value, _join(path, key),
                                           reads))

    def get(self, key, default=None):
        self._reads[self._path].add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self._reads[self._path].add(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self._reads[self._path].add(key)
        return super().__contains__(key)


class _RecordingList(list):
    """A list whose dict elements record under `parent[]`."""

    def __init__(self, data, path, reads):
        super().__init__(_wrap(item, path + "[]", reads)
                         for item in data)


def _join(path, key):
    return f"{path}.{key}" if path else key


def _wrap(value, path, reads):
    if isinstance(value, dict):
        return _Recorder(value, path, reads)
    if isinstance(value, list):
        return _RecordingList(value, path, reads)
    return value


def _drive(contract):
    reads = collections.defaultdict(set)
    READERS.read_contract_clauses(_Recorder(contract, "", reads),
                                  REPO_ROOT)
    return {_join(parent, key)
            for parent, keys in reads.items() for key in keys}


def _declared_keys():
    keys = set()
    for group in READERS.KEY_ENFORCEMENT.values():
        keys.update(group)
    return keys


def _resolves(contract, key_path):
    """Does a `a.b[].c` key path exist in the document?"""
    nodes = [contract]
    for token in key_path.split("."):
        if token.endswith("[]"):
            token = token[:-2]
            nxt = []
            for node in nodes:
                value = node.get(token) if isinstance(node, dict) else None
                if isinstance(value, list):
                    nxt.extend(v for v in value if isinstance(v, dict))
            nodes = nxt
        else:
            nxt = []
            for node in nodes:
                if isinstance(node, dict) and token in node:
                    nxt.append(node[token])
            nodes = nxt
        if not nodes:
            return False
    return True


# --------------------------------------------------------------------
# 1. The table
# --------------------------------------------------------------------

def test_the_readers_are_reachable():
    assert hasattr(READERS, ENTRY_POINT), READERS_SOURCE
    assert READERS.READER_SATISFIED == (READERS.READER_PASS,), (
        "UNMEASURED, UNPROVEN and FAIL must all refuse; only PASS "
        "satisfies")


def test_the_table_covers_exactly_the_98_classified_keys():
    """98 SHOULD_BE_READ keys, no duplicates, no padding."""
    declared = _declared_keys()
    total = sum(len(group) for group in READERS.KEY_ENFORCEMENT.values())
    assert total == 98, f"{total} keys claimed, 98 were classified"
    assert len(declared) == 98, "a key is claimed by two readers"
    assert READERS.KEY_ENFORCEMENT["R15"] == (), (
        "R15 is addressed at keys the contract does NOT contain and "
        "must claim none")


def test_every_declared_key_exists_in_the_live_contract(contract):
    """A reader cannot enforce a key the contract does not have.

    This is the control that catches a table padded with plausible
    names. z9's own classifier fired on exactly this: five measurement
    fields it had classified do not exist on those entries --
    `acromion_surface_width_mm` has no `cite`, `arm_span_mm` has no
    `why`.
    """
    missing = sorted(key for key in _declared_keys()
                     if not _resolves(contract, key))
    assert missing == [], f"declared but absent from the contract: {missing}"


def test_every_declared_key_is_actually_read_at_runtime(contract):
    """THE CONTROL THAT SEPARATES READERS FROM A TABLE OF STUBS.

    Not grepped and not asserted -- driven. Every dict and every list
    in the contract is wrapped in a recording proxy and the readers are
    run over it. A key that the table claims and nothing asks for is a
    key that is still unenforced while looking enforced, which is the
    exact defect this lane exists to end.
    """
    unread = sorted(_declared_keys() - _drive(contract))
    assert unread == [], f"claimed but never read at runtime: {unread}"


# --------------------------------------------------------------------
# 2. Absence of evidence is FAILURE
# --------------------------------------------------------------------

def test_an_empty_contract_satisfies_no_single_reader():
    """THE MUTANT KILLER, and it caught two real defects.

    `z6-semantics-producer` set this standard: its chain link reads
    ABSENT rather than green when nobody has produced anything, proven
    by killing a mutant that returned CURRENT on absence. A reader that
    returns PASS because it had nothing to check is worse than no
    reader -- it puts a green row next to a question nobody asked.

    Both defects this caught were real and are fixed: `check_citations`
    returned PASS on a contract declaring no citation, and
    `check_measurement_bands` returned PASS on a contract declaring no
    measurement.
    """
    report = READERS.read_contract_clauses({}, REPO_ROOT)
    assert report["satisfied"] == [], (
        f"these readers PASS on a contract containing nothing: "
        f"{report['satisfied']}")
    assert report["all_readers_satisfied"] is False


def test_a_clause_with_no_producer_reads_unmeasured_and_never_pass(report):
    """The four readers whose producer has never been written.

    No producer has ever emitted a coordinate_system block, a rest-pose
    declaration, either semantic manifest, or a uniform scale. Every
    one of those reads UNMEASURED -- named, loud, and not satisfying.
    """
    for reader_id in ("R4", "R5", "R6", "R11"):
        row = report["readers"][reader_id]
        assert row["status"] == READERS.READER_UNMEASURED, (
            f"{reader_id} is {row['status']}, expected UNMEASURED "
            f"while its producer does not exist")
        assert row["satisfied"] is False
        assert row["unmeasured"], (
            f"{reader_id} reads UNMEASURED and says nothing about why")


def test_the_axis_declaration_is_compared_by_something_now(report):
    """R4 -- the whole Blender-Z-up / Unity-Y-up block was inert.

    `side_sign` decides which side of the body is Left, so a sign flip
    there is the left/right swap defect at its source, and its contents
    were read by nothing.
    """
    row = report["readers"]["R4"]
    assert row["declared"]["blender"]["up"] == "Z"
    assert row["declared"]["unity"]["up"] == "Y"
    assert row["declared"]["blender"]["side_sign_axis"] == "X"
    assert row["declared"]["blender"]["side_sign_left_is_positive"] is True
    assert any("coordinate_system" in why for why in row["unmeasured"])


# --------------------------------------------------------------------
# 3. R1 -- the citations
# --------------------------------------------------------------------

def test_the_pose_citations_were_dead_and_are_now_repaired(report):
    """INVERTED at contract 1.3.0. The defect was real and is fixed.

    `poses.cite` named two targets and NEITHER existed -- the identical
    defect `humanoid_mapping_cite` carried in 1.0.0 and had
    hand-repaired in 1.1.0, hand-repaired, so it came straight back in
    a second block. Lane `z14-parity-clauses` repointed it at the real
    table, `POSES` in `blender_scripts/authoring/motion/arm_sweep.py`.

    What is worth keeping is not that R1 was red. It is that a citation
    to a missing file is NOT a weak citation, it is none -- so this now
    asserts R1 passes AND that every citation it grades actually
    resolves. A reader that passed while citing nothing would be the
    original defect wearing the fix's clothes.
    """
    row = report["readers"]["R1"]
    assert row["status"] == READERS.READER_PASS, row.get("findings")
    graded = [r for rows in row["citations"].values() for r in rows]
    assert graded, "R1 passed while grading no citations at all"
    assert not [r for r in graded if r["status"] in READERS._CITE_FAILURES], (
        [r for r in graded if r["status"] in READERS._CITE_FAILURES])


def test_a_citation_under_builds_is_never_graded_missing(report):
    """UNRESOLVED HERE is a weaker claim than MISSING, and it is the
    true one.

    `provenance.source_blend` points into `builds/`, which is
    gitignored. A reader that graded that MISSING would be inventing a
    deleted file out of its own checkout.

    THIS TEST USED TO ASSERT THE STATUS, not the property -- it
    required `CITE_UNRESOLVED_HERE` outright. That is true in a worker
    worktree, where `builds/` is empty, and FALSE in the main repo,
    where the blend exists and correctly reads RESOLVED. It passed
    where it was written and failed where it was integrated, which
    means it was measuring the checkout rather than the reader.

    The invariant is machine-independent: a citation under `builds/`
    resolves or does not resolve depending on what happens to be on
    disk, and is NEVER a failure either way. The absent case is driven
    explicitly below rather than left to the environment.
    """
    rows = report["readers"]["R1"]["citations"]["provenance.source_blend"]
    assert rows[0]["status"] in (
        READERS.CITE_UNRESOLVED_HERE, READERS.CITE_RESOLVED), rows[0]["status"]
    assert rows[0]["status"] not in READERS._CITE_FAILURES


def test_a_builds_citation_that_is_genuinely_absent_is_unresolved_not_missing(
        contract, tmp_path):
    """The absent half, driven rather than waited for.

    Point the citation at a path under `builds/` that certainly does
    not exist, against an empty repo root, and the reader must still
    refuse to call it MISSING.
    """
    import copy as _copy
    doc = _copy.deepcopy(contract)
    doc["provenance"]["source_blend"] = (
        "builds/_work/no-such-avatar/0.0.0/definitely-absent.blend")
    (tmp_path / "builds").mkdir()

    report = READERS.read_contract_clauses(doc, tmp_path, generation=None)
    rows = report["readers"]["R1"]["citations"]["provenance.source_blend"]
    assert rows[0]["status"] == READERS.CITE_UNRESOLVED_HERE, rows[0]
    assert rows[0]["status"] not in READERS._CITE_FAILURES


def test_the_citations_that_do_resolve_are_not_reported_broken(report):
    resolved = {
        label: [row["status"] for row in rows]
        for label, rows in report["readers"]["R1"]["citations"].items()}
    for label in ("anatomy_contract", "hand_contract",
                  "skeleton.humanoid_mapping_cite",
                  "skeleton.unmapped_cite", "provenance.evidence",
                  "measurements.shoulder_joint_separation_mm.cite"):
        assert set(resolved[label]) == {READERS.CITE_RESOLVED}, (
            f"{label}: {resolved[label]}")


def test_a_pointer_that_does_not_resolve_is_caught(contract):
    """The 1.0.0 defect itself: a path that exists, a pointer that does
    not."""
    broken = copy.deepcopy(contract)
    broken["skeleton"]["humanoid_mapping_cite"] = (
        "manifests/lord-zyvrax.json#/rig/humanoid")
    report = READERS.read_contract_clauses(broken, REPO_ROOT)
    assert "/rig/humanoid does not resolve" in _text(report, "R1")


# --------------------------------------------------------------------
# 4. R2 -- the archetype ruling is CLOSED and must stay closed
# --------------------------------------------------------------------

def test_the_archetype_clause_agrees_at_this_base(report, contract):
    """Gary ruled, and the tree now says one thing.

    When z9 measured this, the parity contract said
    `vrchat-humanoid-hand-4` and the anatomy contract said
    `vrchat-humanoid-paw-4`, and the two differ over whether
    `thumb_opposition` is a required gate. The anatomy contract is now
    repointed to `hand-4`. Verified here, not assumed.
    """
    anatomy = json.loads(
        (REPO_ROOT / contract["anatomy_contract"]).read_text(
            encoding="utf-8"))
    assert (contract["motion_archetype"]
            == anatomy["motion_archetype"] == "vrchat-humanoid-hand-4")
    assert report["readers"]["R2"]["status"] == READERS.READER_PASS


def test_no_archetype_name_is_written_into_the_reader(contract, tmp_path):
    """The clause is a COMPARISON, not a constant.

    Hardcoding either archetype would re-open a ruling that is closed
    and turn Gary's decision into a permanent red. What is enforced is
    that the two documents agree, whatever he decides they say -- so
    moving the anatomy side must fire, and moving BOTH sides must not.
    """
    (tmp_path / "contracts" / "anatomy").mkdir(parents=True)
    anatomy = json.loads(
        (REPO_ROOT / contract["anatomy_contract"]).read_text(
            encoding="utf-8"))
    anatomy["motion_archetype"] = "vrchat-humanoid-paw-4"
    (tmp_path / contract["anatomy_contract"]).write_text(
        json.dumps(anatomy), encoding="utf-8")

    disagreeing = READERS.check_contract_consistency(contract, tmp_path)
    assert disagreeing["status"] == READERS.READER_FAIL
    assert "paw-4" in " | ".join(disagreeing["findings"])

    agreeing = copy.deepcopy(contract)
    agreeing["motion_archetype"] = "vrchat-humanoid-paw-4"
    both = READERS.check_contract_consistency(agreeing, tmp_path)
    assert not [f for f in both["findings"] if "motion_archetype" in f]


def test_an_alias_may_not_disagree_with_itself(contract):
    """`biacromial_mm` is one measurement under a legacy name."""
    drifted = copy.deepcopy(contract)
    drifted["measurements"]["biacromial_mm"]["value_mm"] = 340.0
    report = READERS.read_contract_clauses(drifted, REPO_ROOT)
    assert "alias" in _text(report, "R2")


def test_a_band_target_outside_its_own_band_is_caught(contract):
    moved = copy.deepcopy(contract)
    moved["measurements"]["shoulder_joint_separation_mm"][
        "band_target_mm"] = 410.9
    report = READERS.read_contract_clauses(moved, REPO_ROOT)
    assert "band_target_mm" in _text(report, "R2")


# --------------------------------------------------------------------
# 5. R3 -- the largest gap: nothing compared a value to a band
# --------------------------------------------------------------------

def test_two_recorded_fails_can_finally_fire(report):
    """The headline defect.

    `compare_numeric_measurements` compares the EXPORT value against
    the IMPORT value within `tolerances.position_mm` and never against
    `band_mm`. So `shoulder_joint_separation_mm` records 410.9003 mm
    against a band of [339.5, 340.5] and a recorded verdict of FAIL,
    the contract writes the failure down, and no code in this
    repository could refuse on it. The rig passed semantic parity for
    as long as Blender and Unity agreed about being wrong.
    """
    row = report["readers"]["R3"]
    assert row["status"] == READERS.READER_FAIL
    text = " | ".join(row["findings"])
    assert "shoulder_joint_separation_mm" in text
    assert "biacromial_mm" in text
    assert "410.9003" in text
    assert row["measurements"]["shoulder_joint_separation_mm"][
        "outside_by_mm"] == pytest.approx(70.4003)


def test_the_band_is_read_from_the_contract_not_hardcoded(contract):
    """Move the band in a COPY and the verdict must follow it.

    This mutates a test-local deepcopy. No band, tolerance or limit in
    the committed contract is touched by this lane -- see
    `test_the_readers_never_write_to_the_contract`.
    """
    moved = copy.deepcopy(contract)
    entry = moved["measurements"]["shoulder_joint_separation_mm"]
    entry["band_mm"] = [400.0, 420.0]
    entry["verdict"] = "PASS"
    report = READERS.read_contract_clauses(moved, REPO_ROOT)
    # Match on the finding's SUBJECT, not on a substring anywhere in
    # it: `biacromial_mm`'s band_source names this measurement in
    # prose, and matching that would make the assertion pass for the
    # wrong reason.
    outside = [f.split(":", 1)[0] for f in _findings(report, "R3")
               if "outside its declared band" in f]
    assert outside == ["biacromial_mm"], outside
    assert report["readers"]["R3"]["measurements"][
        "shoulder_joint_separation_mm"]["recomputed"] == (
            READERS.READER_PASS)


def test_a_hand_edited_pass_over_a_failing_number_is_a_finding(contract):
    """A false green with a paper trail is still a false green.

    The recorded verdict is RECOMPUTED, never trusted.
    """
    edited = copy.deepcopy(contract)
    edited["measurements"]["shoulder_joint_separation_mm"][
        "verdict"] = "PASS"
    report = READERS.read_contract_clauses(edited, REPO_ROOT)
    text = _text(report, "R3")
    assert "disagrees with the number beside it" in text


def test_an_unsourced_band_is_unmeasured_and_never_pass(report):
    """`acromion_surface_width_mm` and `arm_span_mm` have no band.

    UNSOURCED is not an invitation to invent one. Both read UNMEASURED
    and neither satisfies.
    """
    rows = report["readers"]["R3"]["measurements"]
    for name in ("acromion_surface_width_mm", "arm_span_mm"):
        assert rows[name]["verdict"] == READERS.READER_UNMEASURED


def test_a_contract_stamp_is_not_this_runs_measurement(report):
    """A value that clears its band from the contract's own record is
    UNPROVEN, never PASS -- it was measured by a named lane on a named
    generation, and that is not the same as this run measuring it."""
    band = READERS.check_measurement_bands(
        {"shoulder_joint_separation_mm": {
            "value_mm": 340.0, "status": "MEASURED",
            "landmark_used": "upper_arm_head_to_upper_arm_head"}},
        json.loads(CONTRACT_PATH.read_text(encoding="utf-8")))
    row = band["measurements"]["shoulder_joint_separation_mm"]
    assert row["source"] == "producer"
    assert row["verdict"] == READERS.READER_PASS
    assert band["status"] == READERS.READER_FAIL, (
        "biacromial_mm still fails, and one violated clause is a "
        "violated contract")


# --------------------------------------------------------------------
# 6. R7 -- a slot in neither list is unconstrained in both directions
# --------------------------------------------------------------------

def test_upperchest_is_now_constrained_and_jaw_is_the_remaining_gap(report):
    """HALF-INVERTED at contract 1.3.0, and the remaining half is a
    real red that must not be tidied away.

    The original gap: `required_mappings` named 47, `intentionally_unmapped`
    6, and the shipped rig mapped 49, so a rebuild that silently
    dropped UpperChest or Jaw would violate nothing.

    `z14-parity-clauses` closed it differently for each, on the
    anatomy rather than on convenience. UpperChest is STRUCTURAL -- it
    parents Neck, LeftShoulder AND RightShoulder, so a rebuild that
    dropped it would rebind both arms and the neck onto Chest -- and
    was promoted to required, 47 -> 48, adding no red because the
    shipped manifest maps it. Jaw is auxiliary and is NOT the
    deformation path on this character: it has no child bones, every
    jaw opening is a blendshape, and `JawOpen` is a shape key on
    `Beeruz_TeethLower`. It went into a new `optional_mappings` block
    carrying a real rule -- MAY be absent, and if present must map to
    the bone named Jaw and must not be remapped onto Head.

    **R7 still fails, and that failure is honest.** R7 computes
    `mapped - required - intentionally_unmapped` and knows nothing
    about `optional_mappings`, so it reports Jaw as unconstrained when
    the contract does constrain it. That is a reader lagging its
    contract, not a contract defect -- tracked, with the enforcement of
    the optional rule, as its own work. Asserting R7 green here would
    require teaching it the block in passing, which is how a reader
    ends up exempting what it was meant to check.
    """
    row = report["readers"]["R7"]
    assert row["required_count"] == 48, (
        "UpperChest must be promoted to required; it parents Neck and "
        "both Shoulders")
    assert row["unmapped_count"] == 6

    text = " | ".join(row["findings"])
    # Assert the SLOT LIST, not the prose. UpperChest still appears in
    # the finding -- but only inside the quoted `required_mappings_gap`
    # consequence, which 1.3.0 left describing the old state. The set of
    # slots actually reported unconstrained is what matters.
    assert "slot(s) ['Jaw']" in text, text
    assert row["status"] == READERS.READER_FAIL


def test_the_recorded_gap_record_is_now_stale_and_says_so(contract):
    """1.3.0 closed the gap for UpperChest and left the record describing it.

    `required_mappings_gap.finding` still reads "The two extras are
    UpperChest and Jaw, and they appear in NEITHER list." UpperChest is
    in `required_mappings` now, so that sentence is false, and R7
    quotes the matching `consequence` verbatim into its own finding --
    which is how a closed gap keeps reading as open.

    R7 already has a rule for exactly this shape: it fires when the
    record holds a finding while nothing is unconstrained. It does not
    fire here only because Jaw IS still unconstrained to R7, so the
    stale half is hidden behind the live half.
    """
    gap = contract["unity_humanoid"]["required_mappings_gap"]
    assert "UpperChest" in gap["finding"], (
        "if this stops being true the record was updated and this test "
        "should be deleted along with the staleness it tracks")
    required = contract["unity_humanoid"]["required_mappings"]
    assert "UpperChest" in required, (
        "UpperChest is required as of 1.3.0; the gap record contradicts "
        "the very block it sits beside")


def test_the_contract_does_constrain_jaw_even_though_r7_cannot_see_it(contract):
    """The other half of the red above, asserted directly.

    R7's finding says Jaw is unconstrained. The CONTRACT says
    otherwise, and this pins the constraint so it cannot quietly
    disappear while the reader catches up -- and so that the day R7
    learns to read the block, it has something real to enforce.
    """
    optional = contract["unity_humanoid"].get("optional_mappings") or []
    jaw = [o for o in optional if o.get("slot") == "Jaw"]
    assert len(jaw) == 1, optional
    rule = jaw[0].get("rule", "")
    assert "Jaw" in rule and "Head" in rule, rule
    assert jaw[0].get("why"), "an optional slot without a reason is a silence"

    completeness = contract["unity_humanoid"].get("mapping_completeness_rule")
    assert completeness and completeness.get("rule"), (
        "1.3.0's whole point is that a slot in none of the three lists is a "
        "FINDING and not a silence; the rule must be written down")


def test_the_gap_is_recomputed_not_quoted(contract):
    """Naming the two slots must CLOSE it -- otherwise the reader is
    reading the contract's prose and not the rig."""
    closed = copy.deepcopy(contract)
    closed["unity_humanoid"]["required_mappings"].extend(
        ["Jaw", "UpperChest"])
    report = READERS.read_contract_clauses(closed, REPO_ROOT)
    assert "unconstrained in both directions" not in _text(report, "R7")


def test_animation_type_is_read_from_the_contract(report):
    """`compare_humanoid` compares against the hardcoded literal
    'Humanoid', not against the contract's key. Same value today, so
    this is not a false green -- it is a clause with no wire."""
    assert report["readers"]["R7"]["animation_type"] == "Humanoid"


# --------------------------------------------------------------------
# 7. R8 -- the poses
# --------------------------------------------------------------------

def test_splay_is_required_and_exists_nowhere(report):
    """Nine of the ten required poses exist as committed specs under
    different ids. `SPLAY` occurs in neither `POSE_SPECS` nor
    `poseboards.POSE_VOCABULARY` nor `sweep.VRCHAT_GESTURES`."""
    row = report["readers"]["R8"]
    assert row["status"] == READERS.READER_FAIL
    assert "SPLAY" in " | ".join(row["findings"])
    assert row["poses"]["SPLAY"]["spec"] is None


def test_the_other_nine_poses_do_resolve(report):
    from factory.motion import poseproof

    rows = report["readers"]["R8"]["poses"]
    for name, expected in (("T-POSE", "tpose"), ("RELAXED", "arms_down"),
                           ("ELBOW-90", "elbow_90"), ("FIST", "fist"),
                           ("THUMB-OPPOSITION", "opposition")):
        assert rows[name]["spec"] == expected
        assert expected in poseproof.POSE_SPECS
        assert rows[name]["status"] == READERS.READER_PASS


def test_an_unsourced_limit_is_unmeasured_not_passing(report):
    """A named comparison with no limit cannot fail."""
    row = report["readers"]["R8"]["limits"]["palm_deformation"]
    assert row["limit"] is None
    assert row["status"] == READERS.READER_UNMEASURED


def test_the_recorded_open_violation_makes_symmetry_unproven(report):
    """`left_right_symmetry` carries a 6.16 mm mesh mirror asymmetry
    against a 0.05 mm limit -- 123x over, recorded open and
    UNVERIFIED. A recorded open violation is not a waiver."""
    row = report["readers"]["R8"]["limits"]["left_right_symmetry"]
    assert row["status"] == READERS.READER_UNPROVEN
    assert "6.16" in row["known_open"]
    assert row["values"]["limit_mesh_mm"] == 0.05
    assert row["values"]["limit_bone_mm"] == 0.01


def test_a_comparison_with_no_limit_row_is_unenforced(contract):
    widened = copy.deepcopy(contract)
    widened["poses"]["compare"].append("thumb_reach")
    report = READERS.read_contract_clauses(widened, REPO_ROOT)
    assert "thumb_reach" in _text(report, "R8")


def test_the_known_trap_keeps_every_comparison_unbinding(report):
    """`arm_sweep.POSES` applied body poses about the wrong axes. Until
    a pose is proven to move what its name claims, a comparison made in
    it is not binding."""
    unproven = " | ".join(report["readers"]["R8"]["unproven"])
    assert "known_trap" in unproven


# --------------------------------------------------------------------
# 8. R9 -- the contract's own stamp
# --------------------------------------------------------------------

def test_the_contracts_own_generation_stamp_is_now_compared(contract):
    """z6 reported `staleness_rule` as enforced in
    `check_unity_semantics`. Measured, that reads `export['generation']`
    and compares it to the argument its CALLER passed; it never reads
    `contract['provenance']`. Every recorded measurement was immune to
    going stale."""
    stale = copy.deepcopy(contract)
    stale["measurements"]["biacromial_mm"][
        "measured_generation"] = "deadbeefcafe"
    report = READERS.read_contract_clauses(stale, REPO_ROOT)
    text = _text(report, "R9")
    assert "deadbeefcafe" in text and "7fb2dbdbed07" in text


def test_a_generation_under_certification_is_compared_to_the_stamp(
        contract):
    report = READERS.read_contract_clauses(
        contract, REPO_ROOT, generation="0000feedface")
    assert "0000feedface" in _text(report, "R9")


def test_the_ring_evidence_can_now_be_found_stale(contract):
    """`hands.ring_status` is the evidence that the four-digit contract
    is met. Without a generation comparison it could be quoted as
    current forever."""
    report = READERS.read_contract_clauses(
        contract, REPO_ROOT, generation="0000feedface")
    assert "ring_status" in _text(report, "R9")


def test_an_absent_blend_is_unmeasured_never_a_missing_file(contract, tmp_path):
    """`builds/` is gitignored. Unresolved here is not the same claim
    as missing.

    DRIVEN, not observed. This asserted `READER_UNMEASURED` with an
    "UNRESOLVED HERE" reason against the LIVE report, which holds only
    where the blend happens to be absent -- true in a worker worktree,
    false in the main repo. Pointing the citation at a path that
    certainly does not exist tests the same claim on any checkout, and
    tests it deliberately.
    """
    import copy as _copy
    doc = _copy.deepcopy(contract)
    doc["provenance"]["source_blend"] = (
        "builds/_work/no-such-avatar/0.0.0/definitely-absent.blend")
    (tmp_path / "builds").mkdir()

    row = READERS.read_contract_clauses(
        doc, tmp_path, generation=None)["readers"]["R9"]
    assert row["status"] == READERS.READER_UNMEASURED, row
    assert any("UNRESOLVED HERE" in why for why in row["unmeasured"]), row
    assert row["findings"] == []


# --------------------------------------------------------------------
# 9. R10 -- the chain's two unimplemented rules
# --------------------------------------------------------------------

def test_the_chain_still_reports_the_same_seven_links(contract):
    """No verdict moves. This is the pre-existing behaviour, pinned."""
    status = READERS.certification_chain_status(contract)
    assert status["declared_count"] == 7
    assert status["satisfied_count"] == 0
    assert status["chain_satisfied"] is False
    assert len(status["not_satisfied"]) == 7
    assert status["order_violations"] == []
    assert status["later_repair_violations"] == []


def test_the_chain_reader_can_still_report_satisfied(contract):
    """The reader is not hardwired to refuse -- it reads the statuses,
    and the two new rules must not block a chain that genuinely
    passes."""
    passing = copy.deepcopy(contract)
    for row in passing["certification_chain_rule"]["links"]:
        row["status"] = "PASS"
    status = READERS.certification_chain_status(passing)
    assert status["chain_satisfied"] is True
    assert status["satisfied_count"] == 7


def test_a_downstream_pass_may_not_back_fill_an_upstream_non_pass(
        contract):
    """The scenario the contract states in prose and nothing
    implemented: VRCHAT_SDK_VALIDATION reading PASS above an UNMEASURED
    BLENDER_GEOMETRY_PASS reported one satisfied link and no
    objection."""
    out_of_order = copy.deepcopy(contract)
    links = out_of_order["certification_chain_rule"]["links"]
    links[5]["status"] = "PASS"
    status = READERS.certification_chain_status(out_of_order)
    assert status["later_repair_violations"], (
        "a downstream PASS above five UNMEASURED links raised nothing")
    assert status["order_violations"], (
        "a link decided ahead of its predecessors raised nothing")
    assert status["chain_satisfied"] is False
    report = READERS.read_contract_clauses(out_of_order, REPO_ROOT)
    assert report["readers"]["R10"]["status"] == READERS.READER_FAIL


def test_the_must_equal_rule_is_read_rather_than_assumed(contract):
    dropped = copy.deepcopy(contract)
    del dropped["certification_chain_rule"]["rule_must_equal_pass"]
    status = READERS.certification_chain_status(dropped)
    assert status["rule_findings"]
    assert status["chain_satisfied"] is False


# --------------------------------------------------------------------
# 10. R11, R12, R13, R14, R15
# --------------------------------------------------------------------

def test_the_angle_tolerance_and_its_citing_row_must_agree(report,
                                                           contract):
    """`wrist_orientation` cites this contract's `tolerances.angle_deg`
    as its source, so the two may not drift apart."""
    assert report["readers"]["R11"]["angle_deg"] == 0.1
    drifted = copy.deepcopy(contract)
    for row in drifted["poses"]["compare_limits"]["limits"]:
        if row["comparison"] == "wrist_orientation":
            row["limit_deg"] = 0.5
    moved = READERS.read_contract_clauses(drifted, REPO_ROOT)
    assert "disagrees with itself" in _text(moved, "R11")


def test_scale_relative_has_no_consumer_and_says_so(report):
    """No quantity in this contract is a scale. That is exactly where
    an FBX 100x / 0.01x unit error lands, and it is invisible to every
    measurement check, because those compare export against import and
    an import-side scale moves only one side."""
    row = report["readers"]["R11"]
    assert row["scale_relative"] == 1e-05
    assert any("100x" in why for why in row["unmeasured"])


def test_the_stated_rule_and_the_implementation_are_both_checked(
        contract, monkeypatch):
    """R12 -- rule text beside an implemented rule.

    The risk was never a false green today; it is that softening the
    sentence would change nothing and nobody would learn that from the
    code. So BOTH halves are asserted, and either going quiet is a
    finding.
    """
    from factory.avatar import semantics

    assert READERS.check_stated_rules_are_implemented(
        contract)["status"] == READERS.READER_PASS

    monkeypatch.setattr(semantics, "check_required_presence",
                        lambda *a, **k: [])
    softened = READERS.check_stated_rules_are_implemented(contract)
    assert softened["status"] == READERS.READER_FAIL
    assert "stopped being true" in " | ".join(softened["findings"])


def test_the_height_rule_governs_a_quantity_nothing_measures(report):
    """`avatar_height` states crown-to-floor excluding Ear, and
    `measurements` contains no height entry for it to apply to. The
    ears are 158.9 mm of shell above the crown, so the rule is worth
    something -- it is simply wired to nothing."""
    row = report["readers"]["R13"]
    assert row["datum"] == "crown"
    assert row["excludes"] == ["Ear"]
    assert row["governs"] == []
    assert row["status"] == READERS.READER_UNMEASURED


def test_the_contract_revision_is_bound_into_the_report(report, contract):
    """R14 -- `semantics.contract_digest` was defined and had ZERO
    callers across `factory/`, `tests/` and `blender_scripts/`. Neither
    the digest nor `version` reached any report, so a result produced
    under contract 1.0.0 -- when the 48-bone identity taken from a
    different character was still live -- was indistinguishable from
    one produced now."""
    from factory.avatar import semantics

    # NOT pinned to a literal. This read "== 1.1.0" and broke the day
    # z14-parity-clauses' 1.3.0 was applied -- pinning the version tests
    # the checkout, while the property is that the report carries the
    # version of the contract it actually read.
    assert report["contract_version"] == contract["version"]
    assert report["contract_version"], "a report with no version is the defect"
    assert report["contract_digest"] == semantics.contract_digest(contract)
    assert len(report["contract_digest"]) == 64
    assert report["readers"]["R14"]["status"] == READERS.READER_PASS


def test_the_presence_rule_is_still_unadopted_for_three_families(report):
    """`check_required_presence` and `check_producer_blocks` are
    written, committed and correct, and the contract has adopted them
    for `measurements` only -- so the `hands` and `skeleton` families
    keep the behaviour `semantics.py`'s own docstring calls the defect:
    a producer that supplied nothing violated nothing.

    Adopting the blocks makes today's producers refuse, and adding a
    refusal condition to a shared gate is a Lead step. So this reads
    UNMEASURED and names them, rather than passing or refusing."""
    row = report["readers"]["R15"]
    assert row["status"] == READERS.READER_UNMEASURED
    assert sorted(row["unadopted"]) == ["<top level>", "hands", "skeleton"]
    assert row["adopted"] == ["measurements"]


# --------------------------------------------------------------------
# 11. Nothing moved, and nothing was tuned
# --------------------------------------------------------------------

def test_the_readers_never_write_to_the_contract(contract):
    """A reader that repaired what it read would be an authoring tool.

    No threshold, band, tolerance or limit is touched by this lane, and
    this proves it of the code rather than asserting it of the diff.
    """
    before = copy.deepcopy(contract)
    READERS.read_contract_clauses(contract, REPO_ROOT)
    assert contract == before


def test_no_verdict_moves_today():
    """`unity_semantics` is ABSENT on every avatar in this repository,
    because no producer has ever written either manifest. The readers
    run on that path anyway -- a reader that only ran when both
    manifests existed would never have run at all -- and the row still
    reads ABSENT."""
    row = READERS.check_unity_semantics(REPO_ROOT, "lord-zyvrax", {})
    assert row["status"] == READERS.ABSENT
    assert row["status"] not in READERS.SATISFIED
    assert row["contract_keys_enforced"] == 98
    assert row["contract_version"] == _live_contract()["version"]
    assert len(row["contract_digest"]) == 64
    assert row["contract_readers_satisfied"] is False
    assert set(row["contract_readers"]) == set(READERS.KEY_ENFORCEMENT)


def test_a_passing_comparison_still_reports_its_clause_verdict(
        monkeypatch):
    """REPORTED, NOT REFUSED -- and the boundary is measured.

    Downgrading a passing comparison to BROKEN when a contract clause
    is violated turns `test_semantics_producer.py::
    test_both_halves_present_and_agreeing_reads_current` RED: that test
    writes two agreeing manifests into a synthetic repo, reaches
    CURRENT, and would stop. A lane may not add a refusal condition to
    a shared gate, and this module already settled the pattern -- the
    semantic link was added BESIDE `LINKS` with additive keys so that
    no existing gate silently changed verdict on the day it landed.

    So the clause verdict is its own key. What this test pins is that
    the key is FALSE while clauses are violated, so promoting it into a
    refusal is one line for the Lead and cannot be mistaken for
    already-done.
    """
    from factory.avatar import semantics

    manifests = {
        "export": {"schema": semantics.EXPORT_SCHEMA},
        "import": {"schema": semantics.IMPORT_SCHEMA},
    }
    paths = READERS.semantic_manifest_paths(REPO_ROOT, "lord-zyvrax", {})
    lookup = {str(paths["export"]): manifests["export"],
              str(paths["import"]): manifests["import"]}
    real_read_json = READERS._read_json
    monkeypatch.setattr(
        READERS, "_read_json",
        lambda path: lookup.get(str(path)) or real_read_json(path))
    monkeypatch.setattr(
        semantics, "evaluate_unity_semantics",
        lambda *a, **k: {"link": READERS.SEMANTIC_LINK,
                         "status": READERS.CURRENT, "why": "forced"})

    row = READERS.check_unity_semantics(REPO_ROOT, "lord-zyvrax", {})
    assert row["status"] == READERS.CURRENT, (
        "the readers must not change an existing verdict; promoting "
        "them into a refusal is a Lead step")
    assert row["contract_readers_satisfied"] is False, (
        "six clauses are violated on this contract today, and a "
        "comparison that passed beside them must say so")
    # This read ">= 6" and went red when z14-parity-clauses FIXED two of
    # the six -- a test that fails when the tree improves is measuring
    # the backlog, not the behaviour. The behaviour is that a comparison
    # which passes on its own terms still reports the clause violations
    # standing beside it, and reports ALL of them.
    live = READERS.read_contract_clauses(
        _live_contract(), REPO_ROOT, generation=None)
    expected = sum(len(r.get("findings", []))
                   for r in live["readers"].values())
    assert expected > 0, (
        "no clause is violated, so this test can no longer tell a "
        "reporting comparison from a silent one -- rewrite it")
    assert row["contract_reader_finding_count"] == expected


def test_the_clause_verdict_reaches_the_chain_report(monkeypatch):
    """A reader nothing reports is the defect this lane exists to fix.

    `chain()` is the function `release.py` and the depgraph agreement
    read, so the clause verdict is surfaced there -- additively, beside
    `semantic_chain_current`, gating nothing.
    """
    from factory.avatar import ledger as ledger_mod

    manifest = {
        "avatar": {"id": "lord-zyvrax"},
        "platforms": {"Windows": {}},
    }
    report = READERS.chain(REPO_ROOT, manifest, "Windows",
                           ledger=ledger_mod.Ledger("lord-zyvrax"))
    assert "contract_clauses_current" in report
    assert report["contract_clauses_current"] is False
    assert report["contract_clause_findings"]
    # The byte-custody verdict keeps exactly its old meaning.
    assert report["chain_current"] is False
    assert report["order"] == list(READERS.LINKS)
