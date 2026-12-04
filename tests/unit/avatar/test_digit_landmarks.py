"""The Lord Zyvrax digit landmark contract.

`contracts/pipeline/lord-zyvrax-limb.json`'s `rig_landmarks` node stops
the pipeline on *"a digit landmark is absent"* and names
`limb_landmark_contract.sha256` as an identity input. Nothing supplied
that artefact, so `palm`, `thumb`, `fingers`, `limb_topology` and
`joint_zone_loops` all sat behind an absence.

These tests hold two things. The FIRST is that the contract cannot be
weakened into uselessness: the two refusals the lane brief names as
controls -- a set missing a digit joint, and a landmark with no method
-- are driven to failure here, along with every other refusal the
loader claims. The SECOND is that the contract stays HONEST: its
resolution statuses, its precondition verdicts and its groundable
closure are all recomputed from the recorded evidence rather than read
out of the file, so a stale verdict cannot outlive the number that
earned it.

No Blender. Nothing here opens a `.blend`, imports `bpy` or measures a
mesh; every number under test is quoted from a committed artefact.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.avatar import digitlandmarks as D
from factory.limbref.contracts import DIGIT_REGIONS

#: `tests/unit/avatar/` -> the repo (or worktree) root. Defined here
#: rather than in a shared conftest: this lane owns exactly one test
#: file and a fixture added to `tests/unit/avatar/conftest.py` would be
#: a change to every sibling's environment.
REPO = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------


@pytest.fixture()
def repo_root() -> Path:
    return REPO


@pytest.fixture(scope="module")
def built():
    return D.build_contract()


@pytest.fixture()
def draft(built):
    """A mutable copy, for driving refusals to failure."""
    return copy.deepcopy(built)


def _record(contract, landmark_id):
    for record in contract["landmarks"]:
        if record["id"] == landmark_id:
            return record
    raise AssertionError(f"{landmark_id} not in the contract")


def _refuses(data, fragment):
    with pytest.raises(D.DigitLandmarkError) as caught:
        D.load_contract(data=data)
    assert fragment in str(caught.value), str(caught.value)
    return str(caught.value)


# ---------------------------------------------------------------------
# 1. The committed artefact is what the writer produces
# ---------------------------------------------------------------------


def test_the_committed_artefact_matches_its_one_writer(repo_root):
    """ONE canonical writer, and a byte-drift check on it.

    `propose_face_landmarks.py` refuses to rewrite the frozen head
    landmark input; the equivalent discipline here is that the
    committed contract is `build_contract()`'s output and nothing may
    hand-edit it. A hand edit shows up as a failure of THIS test
    rather than as a silent divergence between the file the pipeline
    hashes and the vocabulary the code enforces.
    """
    path = D.contract_path(repo_root)
    assert path.is_file(), f"{D.CONTRACT_PATH} is not committed"
    on_disk = path.read_text(encoding="utf-8")
    regenerated = json.dumps(D.build_contract(), indent=2,
                             sort_keys=True) + "\n"
    assert on_disk == regenerated, (
        "the committed contract and its writer disagree; regenerate "
        "with factory.avatar.digitlandmarks.write_contract()")


def test_the_committed_artefact_loads(repo_root):
    contract = D.load_contract(repo_root)
    assert contract["schema"] == D.SCHEMA
    assert contract["avatar_id"] == "lord-zyvrax"
    assert len(contract["landmarks"]) == 38


def test_the_artefact_is_pure_ascii_and_lf(repo_root):
    """A contract a pipeline hashes must not drift on line endings or
    on a locale-dependent encoding."""
    raw = D.contract_path(repo_root).read_bytes()
    assert b"\r\n" not in raw, "CRLF in a hashed contract"
    raw.decode("ascii")


# ---------------------------------------------------------------------
# 2. CONTROL ONE -- a set missing a digit joint is refused
# ---------------------------------------------------------------------


def test_control_a_set_missing_a_digit_joint_is_refused(draft):
    """The known-bad the lane brief requires, driven to failure.

    This is the `rig_landmarks` stop criterion itself. A loader that
    tolerated the omission would let the landmark stage report success
    while the hand stayed unbuildable -- which is exactly the state the
    repository was in before this contract existed.
    """
    draft["landmarks"] = [r for r in draft["landmarks"]
                          if r["stem"] != "middle_pip"]
    message = _refuses(draft, "missing 2 digit joint(s)")
    assert "middle_pip.L" in message and "middle_pip.R" in message
    assert "STOP before the hand stages" in message


@pytest.mark.parametrize("stem", sorted(
    {f"{digit}_{joint}"
     for digit, joints in D.DIGIT_CHAINS.items() for joint in joints}))
def test_control_holds_for_every_declared_digit_joint(draft, stem):
    """Not just one joint: dropping ANY of the 16 digit-joint stems is
    refused. A control that only fires for the one case somebody
    thought of is a control that has not been tested."""
    draft["landmarks"] = [r for r in draft["landmarks"]
                          if r["stem"] != stem]
    _refuses(draft, "digit joint(s)")


def test_an_empty_landmark_list_is_refused(draft):
    draft["landmarks"] = []
    _refuses(draft, "declares no landmarks at all")


# ---------------------------------------------------------------------
# 3. CONTROL TWO -- a landmark with no method is refused
# ---------------------------------------------------------------------


@pytest.mark.parametrize("method", [None, "", "   ", "\n\t "])
def test_control_a_landmark_with_no_method_is_refused(draft, method):
    """The second known-bad, in all four ways a method can be missing.

    Absent, empty, spaces and whitespace are one defect: a landmark
    whose method reads as blank cannot be reproduced by anyone, and a
    set of those is a list of names.
    """
    record = _record(draft, "index_tip.L")
    if method is None:
        record.pop("method")
    else:
        record["method"] = method
    message = _refuses(draft, "records no method")
    assert "index_tip.L" in message


def test_a_non_string_method_is_refused(draft):
    _record(draft, "thumb_cmc.R")["method"] = ["a", "list"]
    _refuses(draft, "records no method")


def test_every_committed_landmark_states_a_method(built):
    for record in built["landmarks"]:
        assert record["method"].strip(), record["id"]


# ---------------------------------------------------------------------
# 4. The id grammar and the closed vocabulary
# ---------------------------------------------------------------------


@pytest.mark.parametrize("bad", [
    "index_mcp",            # no side
    "index_mcp.C",          # a hand landmark is never centreline
    "index_mcp.left",       # not the anatomical single letter
    "IndexMcp.L",           # not snake_case
    "in.L",                 # too short for the grammar
    "index mcp.L",          # a space
    "",
])
def test_the_id_grammar_is_enforced(bad):
    with pytest.raises(D.DigitLandmarkError):
        D.parse_id(bad)


def test_a_centreline_landmark_cannot_be_minted():
    from factory.rc1g.contracts import Side
    with pytest.raises(D.DigitLandmarkError):
        D.landmark_id("index_mcp", Side.CENTRE)


def test_an_id_outside_the_vocabulary_is_refused(draft):
    """A typo may not create a landmark nothing measures -- the same
    refusal `rc1g.contracts.landmark_region` makes for the head."""
    record = copy.deepcopy(_record(draft, "index_mcp.L"))
    record["id"] = "ring_mcp.L"
    record["stem"] = "ring_mcp"
    draft["landmarks"].append(record)
    _refuses(draft, "not in the Lord Zyvrax digit landmark vocabulary")


def test_a_duplicate_id_is_refused(draft):
    draft["landmarks"].append(copy.deepcopy(_record(draft, "index_tip.L")))
    _refuses(draft, "is declared twice")


def test_sides_are_anatomical_not_pictorial(built):
    assert "character LEFT" in built["side_convention"]
    for record in built["landmarks"]:
        assert record["side"] in ("L", "R")
        assert record["id"].endswith(f".{record['side']}")


# ---------------------------------------------------------------------
# 5. Four digits, and the thumb's own chain
# ---------------------------------------------------------------------


def test_the_canon_is_read_from_limbref_not_restated():
    assert set(D.DIGIT_CHAINS) == {r.value for r in DIGIT_REGIONS}
    assert D.CANON_DIGIT_COUNT == 4


def test_there_is_no_fifth_digit_anywhere(built):
    blob = json.dumps(built["landmarks"])
    assert "ring_mcp" not in blob and "ring_tip" not in blob
    assert not any(r["stem"].startswith("ring_")
                   for r in built["landmarks"])


def test_the_thumb_has_a_cmc_an_ip_and_no_dip():
    """Unity gives a thumb three slots and a thumb has two phalanges,
    so ThumbProximal is the METACARPAL and the chain is
    CMC -> MCP -> IP -> tip. The one per-digit landmark artefact in
    the repository names the thumb's joints mcp/pip/dip/tip -- a
    finger's chain -- which mints a joint the thumb does not have and
    leaves the CMC, the only joint opposition happens at, unnamed."""
    assert D.DIGIT_CHAINS["thumb"] == ("cmc", "mcp", "ip", "tip")
    assert "thumb_dip" not in D.STEMS
    assert "thumb_pip" not in D.STEMS
    assert "thumb_cmc" in D.STEMS


def test_every_finger_has_the_four_finger_joints():
    for digit in D.FINGERS:
        assert D.DIGIT_CHAINS[digit] == ("mcp", "pip", "dip", "tip")


def test_the_naming_correction_is_recorded_where_a_porter_will_see_it(built):
    record = _record(built, "thumb_ip.L")
    assert record["naming_correction"]["not"] == ["thumb_pip",
                                                  "thumb_dip"]
    assert "production_base" in record["naming_correction"]["why"]


# ---------------------------------------------------------------------
# 6. Bilateral completeness
# ---------------------------------------------------------------------


def test_a_one_sided_landmark_set_is_refused(draft):
    """A FRAME landmark, deliberately: dropping one side of a digit
    joint is caught earlier, by the missing-digit-joint control, so it
    would not exercise this refusal at all."""
    draft["landmarks"] = [r for r in draft["landmarks"]
                          if r["id"] != "thenar.R"]
    _refuses(draft, "has no mirror")


def test_dropping_one_side_of_a_digit_joint_is_caught_as_the_absence(draft):
    """And the ordering is the right way round: a half-present digit
    joint is reported as the stop criterion it is, not as a symmetry
    complaint."""
    draft["landmarks"] = [r for r in draft["landmarks"]
                          if r["id"] != "little_dip.R"]
    _refuses(draft, "missing 1 digit joint(s)")


def test_every_landmark_has_its_mirror(built):
    ids = {r["id"] for r in built["landmarks"]}
    for lid in ids:
        assert D.mirror_of(lid) in ids


def test_the_two_sides_are_identical_apart_from_the_id(built):
    """The hands are mirror images, so a method that differs by side
    is a defect in one of them."""
    for record in built["landmarks"]:
        if record["side"] != "L":
            continue
        partner = _record(built, D.mirror_of(record["id"]))
        assert record["method"] == partner["method"]
        assert record["resolution"] == partner["resolution"]
        assert record["blocked_by"] == partner["blocked_by"]


# ---------------------------------------------------------------------
# 7. Resolution honesty
# ---------------------------------------------------------------------


def test_an_unresolved_landmark_must_name_its_blocker(draft):
    """'needs Blender' is a category and not a reason; an unnamed
    blocker cannot be worked on, so it may not be omitted."""
    _record(draft, "index_mcp.L")["blocked_by"] = ""
    _refuses(draft, "names no blocker")


def test_a_resolved_landmark_may_not_also_be_blocked(draft):
    _record(draft, "index_tip.L")["blocked_by"] = "something"
    _refuses(draft, "still carries a blocker")


@pytest.mark.parametrize("field,bad", [
    ("resolution", "PROBABLY"),
    ("measurement", "SOON"),
])
def test_a_status_outside_its_vocabulary_is_refused(draft, field, bad):
    _record(draft, "wrist.L")[field] = bad
    _refuses(draft, "which is not one of")


def test_every_unresolved_landmark_names_a_concrete_blocker(built):
    """Not merely non-empty: each blocker names a file, a measured
    number or a contract path, so the next reader can start."""
    for record in built["landmarks"]:
        if record["resolution"] != D.UNRESOLVED:
            continue
        blocker = record["blocked_by"]
        assert len(blocker) > 80, record["id"]
        assert any(token in blocker for token in
                   (".py", ".json", "mm", "vertices")), record["id"]


def test_the_thumb_is_unresolved_because_its_shell_is_not_on_its_axis(built):
    """47 (Left) / 64 (Right) shell vertices, all within +/-3.5 mm of
    s = 0.00, none at any station past it, on all five committed
    builds. A landmark with no subject is not merely unmeasured."""
    for stem in ("thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"):
        record = _record(built, f"{stem}.L")
        assert record["resolution"] == D.UNRESOLVED
        assert record["measurement"] == D.NEEDS_AUTHORED_GEOMETRY
        assert "47" in record["blocked_by"]


# ---------------------------------------------------------------------
# 8. Preconditions are DERIVED, never asserted
# ---------------------------------------------------------------------


def test_the_fingertip_precondition_is_unmet_on_the_committed_build():
    """>= 8 shell vertices within +/-3.5 mm of s = 1.00, per digit per
    side, is the topology contract's own MEASURABILITY requirement.
    Measured: 6/2/3 Left and 2/1/4 Right. Every one is short."""
    for digit, counts in D.TIP_SAMPLE_COUNTS.items():
        for side, n in counts.items():
            assert n < D.TIP_SAMPLE_FLOOR, (digit, side, n)
    for spec in (D.LANDMARK_SPECS[f"{d}_tip"] for d in D.FINGERS):
        assert not D.preconditions_met(spec)


def test_a_precondition_verdict_that_disagrees_with_its_number_is_refused(draft):
    """The failure this refusal exists for: a MET that outlives the
    measurement that earned it."""
    record = _record(draft, "index_tip.L")
    record["preconditions"][0]["status"] = D.MET
    _refuses(draft, "may not carry a verdict that outlives")


def test_a_precondition_status_agreeing_with_its_number_is_accepted(draft):
    _record(draft, "index_tip.L")["preconditions"][0]["status"] = D.UNMET
    D.load_contract(data=draft)


def test_a_precondition_with_no_measurement_is_refused():
    with pytest.raises(D.DigitLandmarkError) as caught:
        D.precondition_status(
            {"id": "x", "kind": "min_count", "floor": 8, "measured": {}})
    assert "UNMET, not absent" in str(caught.value)


def test_a_precondition_of_an_unknown_kind_is_refused():
    with pytest.raises(D.DigitLandmarkError):
        D.precondition_status({"id": "x", "kind": "vibes"})


def test_the_precondition_would_pass_if_the_geometry_improved():
    """A gate that cannot pass is not a gate. Raise the counts to the
    floor and the same arithmetic returns MET, so the UNMET above is
    the measurement failing and not the check."""
    record = {"id": "x", "kind": "min_count", "floor": 8,
              "measured": {"L": 8, "R": 9}}
    assert D.precondition_status(record) == D.MET


# ---------------------------------------------------------------------
# 9. The groundable closure -- the blocker is at the ROOT
# ---------------------------------------------------------------------


def test_only_the_finger_tips_are_groundable():
    closure = D.groundable()
    assert closure["groundable"] == ["index_tip", "little_tip",
                                     "middle_tip"]


def test_nothing_at_all_is_ready_to_measure():
    """Six landmarks have a complete method and not one of them
    satisfies its own precondition on any committed build. That is the
    honest headline: the hand pipeline is blocked at the roots of its
    landmark graph, not at its leaves."""
    closure = D.groundable()
    assert closure["ready_to_measure"] == []
    assert set(closure["blocked_by_precondition"]) == {
        "index_tip", "little_tip", "middle_tip"}


def test_pip_and_dip_are_blocked_by_the_mcp_they_are_fractions_of():
    """Their METHOD is resolved -- a construction at a locked fraction
    -- and it is still not groundable, because the segment it is a
    fraction OF starts at an unresolved knuckle."""
    closure = D.groundable()
    for digit in D.FINGERS:
        for joint in ("pip", "dip"):
            stem = f"{digit}_{joint}"
            assert D.LANDMARK_SPECS[stem]["resolution"] == D.RESOLVED
            assert stem not in closure["groundable"]
            assert f"{digit}_mcp" in closure["not_groundable"][stem]


def test_the_closure_refuses_a_cycle():
    specs = {
        "a": {"resolution": D.RESOLVED, "blocked_by": None,
              "derived_from": ["b"], "preconditions": []},
        "b": {"resolution": D.RESOLVED, "blocked_by": None,
              "derived_from": ["a"], "preconditions": []},
    }
    with pytest.raises(D.DigitLandmarkError) as caught:
        D.groundable(specs)
    assert "cycle" in str(caught.value)


def test_a_stored_closure_that_outlived_its_records_is_refused(draft):
    """A stored closure is a claim, and the file's own `digest` covers
    it. Silently replacing a wrong one would leave a contract whose
    hash certifies something the loader had already decided was
    false, so the disagreement is refused instead."""
    draft["closure"] = {"groundable": ["everything"],
                        "not_groundable": {}, "ready_to_measure":
                        ["everything"], "blocked_by_precondition": {}}
    _refuses(draft, "outlived the records that earned it")


def test_the_loader_derives_the_closure_it_returns(draft):
    """And when the file carries none at all, the loader still
    answers -- from the records in front of it, never from the
    file's claim."""
    draft.pop("closure")
    loaded = D.load_contract(data=draft)
    assert loaded["closure"]["ready_to_measure"] == []
    assert loaded["closure"]["groundable"] == ["index_tip",
                                              "little_tip",
                                              "middle_tip"]


def test_a_derived_from_outside_the_vocabulary_is_refused(draft):
    _record(draft, "index_pip.L")["derived_from"] = ["ring_mcp.L"]
    _refuses(draft, "which is not a landmark in this vocabulary")


# ---------------------------------------------------------------------
# 10. The canon may not stand in for a measurement
# ---------------------------------------------------------------------


def test_the_digit_count_refuses_to_answer_from_the_canon():
    """MASTER_DIGIT_COUNT returns 4 on the master and 3-or-2 on a
    build known to have four, so it is not validated, and the canon
    agreeing with one reading of an unvalidated probe is not
    evidence."""
    with pytest.raises(D.DigitLandmarkError) as caught:
        D.resolve_digit_count()
    assert "canon is NOT a measurement" in str(caught.value)


def test_a_measured_digit_count_must_name_its_subject():
    with pytest.raises(D.DigitLandmarkError) as caught:
        D.resolve_digit_count(4)
    assert "cannot be attributed to a build" in str(caught.value)


def test_a_disagreeing_measurement_is_reported_not_rewritten():
    got = D.resolve_digit_count(2, subject="b8f1ac698a6b",
                                evidence="a probe record")
    assert got["measured"] == 2
    assert got["canon"] == 4
    assert got["agrees"] is False


def test_an_agreeing_measurement_still_carries_its_subject():
    got = D.resolve_digit_count(4, subject="7fb2dbdbed07")
    assert got["agrees"] is True and got["subject"] == "7fb2dbdbed07"


# ---------------------------------------------------------------------
# 11. The overlay obligation
# ---------------------------------------------------------------------


def test_every_landmark_requires_a_render_overlay(built):
    for record in built["landmarks"]:
        overlay = record["render_overlay"]
        assert overlay["required"] is True
        assert overlay["views"]
        assert overlay["must_show"].strip()


def test_a_landmark_with_no_overlay_is_refused(draft):
    _record(draft, "wrist.L")["render_overlay"] = {"required": False}
    _refuses(draft, "requires no render overlay")


def test_an_unknown_overlay_view_is_refused(draft):
    _record(draft, "wrist.L")["render_overlay"]["views"] = ["from_orbit"]
    _refuses(draft, "outside")


def test_no_overlay_claims_to_have_been_produced(built):
    """This lane holds no Blender lease. An overlay recorded as
    produced would be a false green of exactly the kind this
    repository treats as seriously as a false red."""
    for record in built["landmarks"]:
        assert record["render_overlay"]["produced"] is False


# ---------------------------------------------------------------------
# 12. The contract binds to the pipeline it claims to unblock
# ---------------------------------------------------------------------


def test_every_unblocks_names_a_real_node_or_gate(repo_root):
    """A landmark that unblocks a name nothing declares unblocks
    nothing -- the same defect `limbadapters.register()` refuses for a
    gate keyed to a name no node carries."""
    pipeline = json.loads(
        (repo_root / "contracts" / "pipeline"
         / "lord-zyvrax-limb.json").read_text(encoding="utf-8"))
    nodes = {n["node_id"] for n in pipeline["nodes"]}
    gates = {g for n in pipeline["nodes"]
             for g in n.get("domain_gates", ())}
    for spec in D.LANDMARK_SPECS.values():
        for name in spec["unblocks"]:
            assert name in nodes or name in gates, name


def test_the_contract_answers_the_rig_landmarks_stop_criterion(repo_root):
    """The node names `limb_landmark_contract.sha256` as an identity
    input and there was no such artefact. There is now, and its digest
    is computable."""
    pipeline = json.loads(
        (repo_root / "contracts" / "pipeline"
         / "lord-zyvrax-limb.json").read_text(encoding="utf-8"))
    node = next(n for n in pipeline["nodes"]
                if n["node_id"] == "rig_landmarks")
    assert "limb_landmark_contract.sha256" in node["identity_inputs"]
    assert any("digit landmark is absent" in c
               for c in node["stop_criteria"])
    assert len(D.contract_digest(repo_root)) == 64


# ---------------------------------------------------------------------
# 13. The unblocking order
# ---------------------------------------------------------------------


def test_the_unblocking_order_covers_every_landmark():
    """The order IS the deliverable: a reader must be able to take it
    top to bottom and know that nothing was left off."""
    named = {lid for step in D.unblocking_order()
             for lid in step["unblocks"]}
    assert named == set(D.VOCABULARY)


def test_the_unblocking_order_is_root_first():
    """Step n may not unblock a landmark whose dependency is unblocked
    at a later step."""
    position = {}
    for step in D.unblocking_order():
        for lid in step["unblocks"]:
            position[lid] = step["step"]
    for lid, when in position.items():
        stem, side = D.parse_id(lid)
        for dep in D.LANDMARK_SPECS[stem].get("derived_from", ()):
            assert position[f"{dep}.{side.value}"] <= when, (lid, dep)


def test_every_step_names_a_class_and_a_probe_output():
    for step in D.unblocking_order():
        assert step["class"] in D.MEASUREMENT_CLASSES
        assert step["probe_output"].strip()
        assert step["needs"].strip()


def test_the_thumb_is_last_and_carries_twelve_landmarks():
    """Twelve of the thirty-eight are behind one step, and nothing
    else in the set depends on it -- which is why it is last rather
    than first."""
    last = D.unblocking_order()[-1]
    assert last["step"] == 5
    assert len(last["unblocks"]) == 12
    assert "thumb_trajectory" in last["not_this_lane"]


# ---------------------------------------------------------------------
# 14. What this lane deliberately did not do
# ---------------------------------------------------------------------


def test_the_two_live_segment_fractions_are_both_recorded(built):
    """0.42001 / 0.75001 is this hand's LOCK; 0.493 / 0.803 is what
    the v2 fit engine brings with it. Two live numbers for one joint
    on two characters is not a conflict to average, and this lane does
    not pick."""
    pip = _record(built, "index_pip.L")
    dip = _record(built, "index_dip.L")
    assert pip["station_s"] == 0.42001
    assert "0.493" in pip["do_not_port"]["what"]
    assert dip["station_s"] == 0.75001
    assert "0.803" in dip["do_not_port"]["what"]
    assert pip["do_not_port"]["resolve"].startswith("Lead")


def test_nothing_fills_thumb_trajectory(built):
    blob = json.dumps(built)
    assert "thumb_trajectory" in blob
    assert "Gary's to rule on" in blob


def test_the_measured_subject_is_not_the_promoted_master(built):
    """Every precondition number was read on 7fb2dbdbed07, which is
    not the promoted master. Recorded so nobody clears a gate with
    it."""
    subject = built["subject_of_measured_preconditions"]
    assert subject["is_the_promoted_master"] is False
    assert subject["generation"] == "7fb2dbdbed07"
    assert subject["promoted_master_at_authoring"] == "b8f1ac698a6b"
