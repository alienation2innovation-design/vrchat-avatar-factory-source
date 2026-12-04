"""`factory.avatar.limbadapters` -- what it measures, and what it refuses.

EVERY ADAPTER HERE HAS A KNOWN-GOOD AND A KNOWN-BAD CONTROL, and every
known-bad is driven to failure. An adapter that has never been seen to
fail has never been tested, and this module's whole job is to be the
thing that reports a red graph honestly rather than the thing that
makes a red graph green.

The known-bad controls are built as small fake repositories under
`tmp_path`, carrying only the files the adapter under test reads. That
is deliberate: an adapter reads committed artefacts by relative path,
so a fake root with a mutated copy exercises the real code against a
condition the live tree does not currently contain. Nothing here
mutates the live tree.

THE CONTROL THAT FOUND A LIVE DEFECT. `test_one_unmeasured_gate_denies
_current` and `test_every_declared_gate_gets_a_row` pin the behaviour
that the first draft of `limbadapters.measure()` did NOT have: it
returned rows only for gates an adapter answered, so `node_status` at
the `wrist` node saw one PASS and nothing else and returned CURRENT
with `rest_clearance` unmeasured. Five nodes composed CURRENT that way,
including `deltoid_shell` -- whose two gates are both UNRESOLVED
UPSTREAM and cannot be measured by anyone today. That is the exact
defect the module's own docstring warns about, committed one function
below the warning, and only running the composition found it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import depgraph as D
from factory.avatar import limbadapters as A
from factory.motion.gates import FAIL, PASS, UNMEASURED

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def graph():
    return A.load_limb_graph(REPO)


@pytest.fixture(scope="module")
def live_rows(graph):
    return A.measure(REPO, graph)


@pytest.fixture(scope="module")
def composed():
    return A.compose(REPO)


def fake_repo(tmp_path, **files) -> Path:
    """A repo root carrying only the named files, as JSON or text."""
    for rel, payload in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path


def live(rel):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


# =====================================================================
# 1. The triage table, against the contract
# =====================================================================

def test_the_triage_classifies_every_declared_gate_and_invents_none(graph):
    """Both directions, because both have already gone wrong.

    A gate the contract declares and the table omits is an
    unclassified gate hiding behind a table that looks complete. A
    table row naming a gate the contract does not declare is the
    `no_limb_weight_outside_envelope` mistake pointing the other way.
    """
    declared = set(A.declared_gates(graph))
    assert len(declared) == 37, declared
    assert set(A.TRIAGE) == declared
    table = A.triage_table(graph)
    assert table["total"] == 37
    assert sum(table["counts"].values()) == 37


def test_the_contract_declares_43_gate_mentions_over_18_nodes(graph):
    """The shape the triage is a table of, pinned so it cannot drift."""
    assert len(graph["order"]) == 18
    mentions = sum(len(D.gates_for(graph["nodes"][n]))
                   for n in graph["order"])
    assert mentions == 43


def test_every_triage_row_that_is_not_measurable_names_what_blocks_it():
    """"Needs Blender" is not a reason; it is a category.

    A blocked row has to name the probe output, the contract field or
    the unresolved quantity it is waiting on, or the next reader
    cannot tell a gate that needs one measurement from a gate that
    needs a ruling from Gary.
    """
    for name, row in A.TRIAGE.items():
        assert row["triage"] in A.TRIAGE_CLASSES, name
        if row["triage"] != A.MEASURABLE_NOW:
            assert row.get("blocked_by"), name
        else:
            assert row.get("reads"), name


def test_the_three_unresolved_upstream_quantities_have_no_adapter():
    """An adapter that answers one of these is wrong, not helpful.

    `MASTER_DIGIT_COUNT` is not validated -- the probe returns 4 on the
    master and 3-or-2 on a build known to have four.
    `MASTER_DELTOID_CAP_DEPTH` cannot be expressed at all, because the
    master has no armature and cap depth subtracts a joint separation.
    Skin-only bideltoid is refused on all three builds.
    """
    for gate in ("digit_count_is_four", "deltoid_cap_depth",
                 "bideltoid_width"):
        assert A.TRIAGE[gate]["triage"] == A.UNRESOLVED_UPSTREAM
        assert gate not in A.adapters()


def test_gary_approved_is_human_and_has_no_adapter():
    assert A.TRIAGE["gary_approved"]["triage"] == A.HUMAN
    assert "gary_approved" not in A.adapters()


def test_the_carry_forward_refusal_for_human_results_is_undisturbed():
    """Gating harder must not have opened a way to inherit an approval.

    `_carry_forward` refuses to let a human result cross a generation,
    and nothing in this lane touches it. Asserted rather than assumed
    because the brief names it explicitly.
    """
    node = {"node_id": "gary_visual_approval", "human_result": True,
            "carry_forward": None}
    assert D.is_gated(node) is True


# =====================================================================
# 2. The refusals -- each one driven to fire
# =====================================================================

def test_registering_an_adapter_for_an_undeclared_gate_is_refused():
    """The known-bad for the registry, and it is not hypothetical.

    This lane's brief named `no_limb_weight_outside_envelope` as an
    already-answerable gate to wire. It is declared by no node of the
    contract. `evaluate_composed` computes `unmeasured_gates` as
    declared-minus-supplied and never inspects supplied-minus-declared,
    so an adapter keyed to it would have run, measured something real,
    contributed nothing, and reported no error.
    """
    with pytest.raises(A.AdapterError) as excinfo:
        A.register("no_limb_weight_outside_envelope",
                   lambda repo_root: None)
    assert "no_limb_weight_outside_envelope" in str(excinfo.value)


def test_the_briefs_gate_name_appears_nowhere_in_the_contract(graph):
    """The evidence behind the finding, not just the refusal.

    Z4 measured `no_limb_weight_outside_envelope` and its numbers are
    real -- 2,112 out-of-envelope weights to 0. The gate name is its
    own; the limb contract's `limb_weights` node declares four
    different names and none of them is this one.
    """
    assert "no_limb_weight_outside_envelope" not in A.declared_gates(graph)
    raw = (REPO / "contracts/pipeline/lord-zyvrax-limb.json").read_text(
        encoding="utf-8")
    assert "no_limb_weight_outside_envelope" not in raw
    assert set(graph["nodes"]["limb_weights"]["domain_gates"]) == {
        "unweighted_vertices_zero", "bilateral_weight_mirror",
        "immutable_region_frozen", "no_dominant_weight_attribution"}


def test_a_verdict_with_no_evidence_path_is_refused():
    """The defence against answering from a prior.

    An adapter that reports what the campaign document says has no
    committed artefact to name, so it cannot build a row at all.
    """
    with pytest.raises(A.AdapterError, match="answering from a prior"):
        A.verdict("digit_count_is_four", PASS, why="canon says four",
                  subject="the master", evidence_rows=[])


def test_a_verdict_with_no_subject_is_refused():
    with pytest.raises(A.AdapterError, match="subject"):
        A.verdict("reference_gaps_declared", PASS, why="fine",
                  subject="", evidence_rows=[{"path": "x", "sha256": "y"}])


def test_a_pass_from_an_absent_input_is_refused():
    """An unmeasurable gate is a finding, never a pass."""
    with pytest.raises(A.AdapterError, match="absent input"):
        A.verdict("reference_gaps_declared", PASS, why="fine",
                  subject="registers",
                  evidence_rows=[{"path": "gone.json", "sha256": None,
                                  "absent": True}])


def test_an_unknown_gate_status_is_refused():
    with pytest.raises(A.AdapterError):
        A.verdict("reference_gaps_declared", "GREEN", why="fine",
                  subject="registers",
                  evidence_rows=[{"path": "x", "sha256": "y"}])


def test_a_row_filed_at_a_node_that_does_not_declare_the_gate_is_refused(
        graph, monkeypatch):
    """Matching is by name PER NODE, so a misfiled row is invisible."""
    stray = dict(A._ADAPTERS)
    monkeypatch.setattr(A, "_ADAPTERS", stray)

    def wrong_node(repo_root, node_id=None):
        return {"gate": "silhouette_pose_declared", "status": PASS,
                "why": "misfiled", "subject": "x", "evidence": []}

    monkeypatch.setattr(
        A, "measure",
        lambda repo_root=None, g=None, **kw: {
            "limb_source": [wrong_node(repo_root)]})
    with pytest.raises(A.AdapterError, match="does not declare"):
        A.domain_verdicts(REPO, graph)


def test_a_node_status_derived_from_a_subset_of_its_gates_is_refused(
        graph, monkeypatch):
    """The structural guarantee behind `no_adapter_row`.

    If `measure` ever goes back to returning only the answered gates,
    `domain_verdicts` refuses rather than deriving CURRENT from the
    subset that happened to be looked at.
    """
    full = A.measure(REPO, graph)
    thin = {"wrist": [r for r in full["wrist"]
                      if r["gate"] == "reference_gap_flagged"]}
    monkeypatch.setattr(A, "measure",
                        lambda repo_root=None, g=None, **kw: thin)
    with pytest.raises(A.AdapterError, match="rest_clearance"):
        A.domain_verdicts(REPO, graph)


# =====================================================================
# 3. The derived node status
# =====================================================================

def test_a_measured_failure_makes_the_node_broken():
    """BROKEN, not UNPROVEN. UNPROVEN would say nobody measured."""
    rows = [{"gate": "a", "status": FAIL},
            {"gate": "b", "status": UNMEASURED}]
    assert A.node_status(rows)["status"] == D.BROKEN


def test_one_unmeasured_gate_denies_current():
    """The known-bad that a live defect walked straight through.

    Two gates, one PASS and one UNMEASURED, must not be CURRENT.
    "Nobody measured the floor" and "the floor is fine" must not
    produce the same answer, and a node is exactly as measured as its
    least-measured gate.
    """
    rows = [{"gate": "a", "status": PASS},
            {"gate": "b", "status": UNMEASURED}]
    assert A.node_status(rows)["status"] == D.UNPROVEN


def test_every_gate_passing_is_the_only_route_to_current():
    rows = [{"gate": "a", "status": PASS}, {"gate": "b", "status": PASS}]
    assert A.node_status(rows)["status"] == D.CURRENT
    assert A.node_status([])["status"] == D.UNPROVEN


def test_a_failure_outranks_a_missing_gate():
    """A node with one known contradiction is not merely unmeasured."""
    rows = [{"gate": "a", "status": UNMEASURED},
            {"gate": "b", "status": UNMEASURED},
            {"gate": "c", "status": FAIL}]
    assert A.node_status(rows)["status"] == D.BROKEN


def test_every_declared_gate_gets_a_row(graph, live_rows):
    """No declared gate is skipped, including the thirty nobody answers."""
    for node_id in graph["order"]:
        declared = set(D.gates_for(graph["nodes"][node_id]))
        assert {r["gate"] for r in live_rows[node_id]} == declared


def test_a_gate_with_no_adapter_says_so_and_names_what_blocks_it(live_rows):
    row = next(r for r in live_rows["deltoid_shell"]
               if r["gate"] == "deltoid_cap_depth")
    assert row["status"] == UNMEASURED
    assert row["no_adapter"] is True
    assert row["triage"] == A.UNRESOLVED_UPSTREAM
    assert "armature" in row["blocked_by"]


def test_only_concluded_rows_reach_the_engines_gates_map(graph):
    """So `unmeasured_gates` keeps meaning something.

    `evaluate_composed` derives `unmeasured_gates` from the keys of the
    supplied map. Supplying a key for all 43 mentions -- including the
    thirty nothing measured -- empties that list, and sixteen UNPROVEN
    nodes then print `unmeasured_gates: []`, which reads as "measured,
    and refused for some other reason".
    """
    verdicts = A.domain_verdicts(REPO, graph)
    supplied = verdicts["deltoid_shell"]["gates"]
    assert set(supplied) == {"silhouette_pose_declared"}
    assert set(verdicts["deltoid_shell"]["rows"]) == {
        "silhouette_pose_declared", "bideltoid_width",
        "deltoid_cap_depth"}


# =====================================================================
# 4. authority_resolved_per_feature
# =====================================================================

LOCK = A.SOURCE_LOCK


def test_authority_known_bad_the_live_lock_still_has_an_open_conflict():
    """The live tree IS the known-bad, and it still is -- but smaller.

    This lane found BOTH declared conflicts carrying an OPEN status,
    including `sheet_vs_master_arm_volume`, which Gary had already RULED
    on 2026-09-03 (`docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md`, concept
    sheet over 3D master for muscular arm volume). The lock was measured
    the same day and never written back.

    THE LEAD HAS SINCE APPLIED THAT RULING to the lock, so the count is
    now 1 rather than 2. The remaining one, `sheet_vs_prior_elbow_
    fraction`, is genuinely unruled and is correctly declared -- so the
    adapter still FAILS, and it should. A gate that went green here
    would be claiming Gary had settled something he has not.

    The adapter reads the CONTRACT and not the ruling document on
    purpose: every other consumer reads the contract too, which is
    exactly why a ruling that never reaches the contract does no work.
    """
    row = A.measure_authority_resolved_per_feature(REPO)
    assert row["status"] == FAIL
    assert row["measured"] == 1
    ids = {c["id"] for c in row["signal"]["unsettled"]}
    assert ids == {"sheet_vs_prior_elbow_fraction"}, (
        "expected only the unruled elbow-fraction conflict to remain open; "
        f"got {sorted(ids)}")


def test_the_ruling_now_reaches_the_contract_and_must_not_regress():
    """The staleness this lane found, asserted as CLOSED.

    Inverted deliberately rather than deleted. The failure mode it
    guards is not hypothetical -- it already happened once: a decision
    Gary made was recorded in a document, the contract every consumer
    actually reads was never updated, and a gate stayed red for a
    question that had been answered. Re-opening this entry without a new
    ruling would recreate that exactly, so the assertion runs in both
    directions: the ruling exists, AND the contract carries it.
    """
    ruling = (REPO / "docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md").read_text(
        encoding="utf-8")
    assert "sheet_vs_master_arm_volume" in ruling
    assert "CONCEPT SHEET > 3D MASTER" in ruling

    conflict = next(c for c in live(LOCK)["authority_conflicts"]
                    if c["id"] == "sheet_vs_master_arm_volume")
    assert not conflict["status"].upper().startswith("OPEN"), (
        "the lock has gone back to calling a ruled conflict OPEN")
    assert conflict["resolved_by"]["who"] == "Gary Barrios"
    assert conflict["resolved_by"]["when_utc"] == "2026-09-03"
    assert conflict["resolved_by"]["recorded_at"] == (
        "docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md")

    # The ruling names the AUTHORITY; it does not supply the NUMBER, and
    # nothing here may be read as having measured the cap depth.
    assert "UNRESOLVED" in conflict["still_unresolved_after_the_ruling"]


def test_authority_known_good_every_conflict_settled(tmp_path):
    lock = live(LOCK)
    for conflict in lock["authority_conflicts"]:
        conflict["status"] = "RESOLVED by Gary's ruling of 2026-09-03."
    root = fake_repo(tmp_path, **{LOCK: lock})
    row = A.measure_authority_resolved_per_feature(root)
    assert row["status"] == PASS
    assert row["measured"] == 0


def test_the_word_resolved_inside_an_open_status_does_not_settle_it(
        tmp_path):
    """The substring trap, driven to fire.

    The committed statuses are sentences. Matching "RESOLVED" anywhere
    in the string reads the word out of a sentence that exists to
    explain that nothing is resolved -- the live lock's own wording is
    "OPEN ... Not resolvable by this package and deliberately not
    resolved by it."
    """
    lock = live(LOCK)
    lock["authority_conflicts"] = [{
        "id": "x", "quantity": "q",
        "status": "OPEN. Not resolvable here and deliberately not "
                  "RESOLVED by it."}]
    root = fake_repo(tmp_path, **{LOCK: lock})
    assert A.measure_authority_resolved_per_feature(root)["status"] == FAIL


def test_an_empty_conflict_register_is_unmeasured_not_a_pass(tmp_path):
    """Silence is not agreement."""
    root = fake_repo(tmp_path, **{LOCK: {"authority_conflicts": []}})
    assert (A.measure_authority_resolved_per_feature(root)["status"]
            == UNMEASURED)


def test_an_absent_lock_is_unmeasured(tmp_path):
    assert (A.measure_authority_resolved_per_feature(tmp_path)["status"]
            == UNMEASURED)


# =====================================================================
# 5. reference_gaps_declared
# =====================================================================

COV, AUT = A.COVERAGE, A.AUTHORITY


def test_gaps_declared_known_good_is_the_live_register():
    row = A.measure_reference_gaps_declared(REPO)
    assert row["status"] == PASS
    assert row["measured"] == 6
    assert set(row["signal"]["regions_with_no_primary_view"]) == {
        "axilla", "wrist", "thumb", "index", "middle", "little"}


def test_gaps_declared_known_bad_both_registers_empty(tmp_path):
    cov, aut = live(COV), live(AUT)
    cov["register_summary"]["regions_with_no_primary_view"] = []
    cov["register_summary"]["no_authority_exists"] = []
    aut["regions_with_no_primary_view"] = []
    root = fake_repo(tmp_path, **{COV: cov, AUT: aut})
    row = A.measure_reference_gaps_declared(root)
    assert row["status"] == FAIL
    assert "silence" in row["why"]


def test_gaps_declared_known_bad_a_gap_against_a_region_that_does_not_exist(
        tmp_path):
    cov, aut = live(COV), live(AUT)
    cov["register_summary"]["regions_with_no_primary_view"] = ["elbow_pit"]
    root = fake_repo(tmp_path, **{COV: cov, AUT: aut})
    row = A.measure_reference_gaps_declared(root)
    assert row["status"] == FAIL
    assert "elbow_pit" in row["why"]


# =====================================================================
# 6. reference_gap_flagged -- the palm is why both registers are read
# =====================================================================

def test_gap_flagged_known_good_at_all_four_nodes():
    for node_id in ("wrist", "palm", "thumb", "fingers"):
        row = A.measure_reference_gap_flagged(REPO, node_id)
        assert row["status"] == PASS, node_id


def test_the_palm_is_a_gap_that_the_region_register_alone_calls_covered():
    """The case a one-register adapter gets wrong in the safe-looking
    direction.

    `palm` is NOT in `regions_with_no_primary_view` -- the wrist/hand
    callout is a primary view for it, and by that register alone the
    palm reads as covered. It owns the DORSUM only, and
    `palm_arch_and_depth` is registered as a quantity no reference can
    supply. Palm width and depth were never authored.
    """
    authority = live(AUT)
    assert "palm" not in authority["regions_with_no_primary_view"]
    assert "palm_arch_and_depth" in (
        authority["prior_quantities_reference_cannot_supply"])
    row = A.measure_reference_gap_flagged(REPO, "palm")
    assert row["status"] == PASS
    assert row["signal"]["palm"]["no_primary_view"] is False
    assert row["signal"]["palm"]["unsupplied_quantities"] == [
        "palm_arch_and_depth"]


def test_gap_flagged_known_bad_the_palm_falls_out_of_both_registers(
        tmp_path):
    """Drop the quantity and the palm becomes an undeclared gap."""
    cov, aut = live(COV), live(AUT)
    aut["prior_quantities_reference_cannot_supply"].pop(
        "palm_arch_and_depth")
    root = fake_repo(tmp_path, **{COV: cov, AUT: aut})
    row = A.measure_reference_gap_flagged(root, "palm")
    assert row["status"] == FAIL
    assert "palm" in row["why"]


def test_gap_flagged_known_bad_a_finger_loses_its_declaration(tmp_path):
    cov, aut = live(COV), live(AUT)
    cov["register_summary"]["regions_with_no_primary_view"] = ["axilla"]
    aut["regions_with_no_primary_view"] = ["axilla"]
    aut["prior_quantities_reference_cannot_supply"].pop(
        "digit_segment_ratios", None)
    root = fake_repo(tmp_path, **{COV: cov, AUT: aut})
    row = A.measure_reference_gap_flagged(root, "fingers")
    assert row["status"] == FAIL
    for region in ("index", "middle", "little"):
        assert region in row["why"]


# =====================================================================
# 7. digit_landmarks_present
# =====================================================================

def test_digit_landmarks_known_bad_is_the_live_repository():
    """Measured, not quoted: the landmark stage cannot name a digit.

    `s3_limbs.joint_sites()` documents itself as "every joint the brief
    names" and can emit twenty site names -- neck, crotch, tail, the
    two armpits, the two ear bases, and shoulder/elbow/wrist/hip/knee/
    ankle per side. Not one is a digit joint. No MCP, PIP, DIP, CMC or
    twist site exists anywhere in it.
    """
    row = A.measure_digit_landmarks_present(REPO)
    assert row["status"] == FAIL
    assert row["measured"] == 0
    sites = row["signal"]["sites"]
    assert len(sites) == 20
    assert "wrist_left" in sites and "elbow_right" in sites
    assert not [s for s in sites
                if any(t in s for t in ("mcp", "pip", "dip", "thumb"))]


def test_the_absence_is_confirmed_by_over_approximation():
    """The parser could be wrong; the string census still answers.

    If not one string literal anywhere in `joint_sites` carries a digit
    token, no interpolation of any of them can produce a digit site,
    whatever the key resolver failed to follow.
    """
    row = A.measure_digit_landmarks_present(REPO)
    literals = row["signal"]["all_string_literals"]
    assert literals
    assert not [s for s in literals
                if any(t in s.lower() for t in A.DIGIT_TOKENS)]


def test_digit_landmarks_known_good_a_stage_that_names_one(tmp_path):
    """The adapter reports PASS when a digit site is reachable."""
    source = (
        "def joint_sites(points, region, s0):\n"
        "    sites = {}\n"
        "    sites['neck'] = 1\n"
        "    for side in ('left', 'right'):\n"
        "        for name, z in (('mcp_index', 1), ('pip_index', 2)):\n"
        "            sites[f'{name}_{side}'] = z\n"
        "    return sites\n")
    root = fake_repo(tmp_path, **{A.S3_LIMBS: source})
    row = A.measure_digit_landmarks_present(root)
    assert row["status"] == PASS
    assert "mcp_index_left" in row["why"]


def test_digit_landmarks_is_unmeasured_if_the_function_moves(tmp_path):
    """A shape change is not an absence of digits."""
    root = fake_repo(tmp_path, **{A.S3_LIMBS: "def other():\n    pass\n"})
    assert (A.measure_digit_landmarks_present(root)["status"]
            == UNMEASURED)


# =====================================================================
# 8. silhouette_pose_declared -- and the pose confound beside it
# =====================================================================

def test_pose_declared_known_good_is_the_live_records():
    row = A.measure_silhouette_pose_declared(REPO)
    assert row["status"] == PASS
    assert row["measured"] == 3


def test_the_declaration_passes_and_the_comparison_is_still_refused():
    """The gate is declaration. It is not permission to compare.

    All three committed records are HANG and the probe measures REST --
    50.370 mm of bideltoid, in the direction of the defect being
    chased. Gary's ruling of 2026-09-03 forbids certifying or rejecting
    anatomy from that comparison, so the confound is carried in the row
    where a reader cannot miss it.
    """
    row = A.measure_silhouette_pose_declared(REPO)
    assert row["signal"]["probe_pose"] == "rest"
    assert sorted(row["signal"]["pose_confounded"]) == [
        "sil_candidate", "sil_current", "sil_s3"]
    for record in row["signal"]["records"].values():
        assert record["pose"] == "hang"
        assert record["against_probe"]["verdict"] == "POSE_CONFOUNDED"
        assert record["against_probe"]["comparable"] is False


def test_no_adapter_turns_a_confounded_silhouette_into_an_anatomy_verdict():
    """`bideltoid_width` and `deltoid_cap_depth` stay unanswered.

    The numbers are right there in the same records the pose adapter
    reads -- 598.646 mm against a 534.2 mm target. Reporting that as a
    width verdict would be certifying anatomy from a POSE_CONFOUNDED
    comparison, on a silhouette that includes armour, against a target
    whose two published values may not be midpointed.
    """
    assert "bideltoid_width" not in A.adapters()
    assert "deltoid_cap_depth" not in A.adapters()
    row = A.measure_silhouette_pose_declared(REPO)
    assert row["gate"] == "silhouette_pose_declared"


def test_pose_declared_known_bad_a_record_with_no_pose(tmp_path):
    files = {}
    for rel in A.SIL_RECORDS:
        files[rel] = live(rel)
    files[A.SIL_RECORDS[0]]["pose"] = ""
    root = fake_repo(tmp_path, **files)
    row = A.measure_silhouette_pose_declared(root)
    assert row["status"] == FAIL
    assert "sil_current" in row["why"]


def test_pose_declared_known_bad_a_whitespace_pose_is_not_a_pose(tmp_path):
    files = {rel: live(rel) for rel in A.SIL_RECORDS}
    files[A.SIL_RECORDS[1]]["pose"] = "   "
    root = fake_repo(tmp_path, **files)
    assert A.measure_silhouette_pose_declared(root)["status"] == FAIL


# =====================================================================
# 9. reach_envelope_clear
# =====================================================================

def test_reach_known_bad_the_recorded_cell_is_refused_on_the_live_tree():
    """"0 failed IK cells" describes a body that no longer exists.

    `evidence_currency`'s rule is identity, not tolerance: a micron
    refuses exactly as a metre does. The adapter reports UNMEASURED --
    there is no current reach verdict -- rather than carrying the old
    pass forward, which is the second invalid pass `z-reach-harness`
    predicted.
    """
    row = A.measure_reach_envelope_clear(REPO)
    assert row["status"] == UNMEASURED
    assert row["signal"]["currency"] == "REFUSED"
    assert (row["signal"]["recorded_digest"]
            != row["signal"]["current_digest"])


def test_reach_never_reports_pass_even_when_the_inputs_are_identical(
        tmp_path):
    """Currency is not a reach verdict, and the adapter says so.

    Feeding the same record as both recorded and current makes the
    digests identical, which is the most favourable input this adapter
    can be given. It is still UNMEASURED: three of the five directions
    are produced by axes nobody measured, and `arm.overhead` raises the
    wrist 0.0 mm.
    """
    candidate = live(A.VERIFY_CANDIDATE)
    root = fake_repo(tmp_path, **{A.VERIFY_CANDIDATE: candidate,
                                  A.INVENTORY: live(A.INVENTORY)})
    row = A.measure_reach_envelope_clear(root)
    assert row["status"] == UNMEASURED
    assert PASS not in row["status"]


def test_reach_is_unmeasured_when_a_record_is_absent(tmp_path):
    row = A.measure_reach_envelope_clear(tmp_path)
    assert row["status"] == UNMEASURED
    assert "not in this checkout" in row["why"]


# =====================================================================
# 10. bilateral_bone_symmetry -- the subject, not the number
# =====================================================================

def test_bilateral_measures_a_pass_and_still_refuses_to_report_one():
    """The known-bad is the temptation, and it is a green number.

    The committed record's bilateral row PASSES: 23 pairs, worst delta
    0.000201 mm against a 0.01 mm threshold. It was measured on
    `6.0.0-pc-armredesign`, the candidate this rebuild exists to
    replace, and the `limb_armature` node's subject is an armature
    nobody has built. Carrying it forward would certify a body that
    does not exist -- the shape of the failure that once sent Gary to a
    headset in a package seven hours older than its own fix while every
    local report was green.
    """
    row = A.measure_bilateral_bone_symmetry(REPO)
    assert row["status"] == UNMEASURED
    assert row["signal"]["bilateral"]["status"] == PASS
    assert row["signal"]["bilateral"]["pairs_compared"] == 23
    assert row["signal"]["subject_is_the_nodes_subject"] is False
    assert "armredesign" in row["subject"]


def test_bilateral_is_unmeasured_when_the_record_carries_no_row(tmp_path):
    record = live(A.VERIFY_CANDIDATE)
    record.pop("bilateral")
    root = fake_repo(tmp_path, **{A.VERIFY_CANDIDATE: record})
    row = A.measure_bilateral_bone_symmetry(root)
    assert row["status"] == UNMEASURED
    assert "no bilateral row" in row["why"]


# =====================================================================
# 11. The composed limb report
# =====================================================================

def test_no_limb_node_composes_current(composed):
    """Writing real adapters did not turn anything green.

    That is the correct outcome and it is the lane's headline. Seven of
    thirty-seven gates can be answered from committed artefacts today;
    two of those answers are measured FAILURES; the rest of the
    contract measures geometry nobody has authored.
    """
    assert composed["current"] == []
    assert len(composed["not_current"]) == 18


def test_two_nodes_are_broken_by_measurement_not_by_assumption(composed):
    """BROKEN is the domain layer's, and it is reached from evidence."""
    broken = sorted(n for n, r in composed["nodes"].items()
                    if r["status"] == D.BROKEN)
    assert broken == ["reference_authority", "rig_landmarks"]
    for node_id in broken:
        row = composed["nodes"][node_id]
        assert row["identity_status"] == D.CURRENT
        assert row["composed_by"] == D.DOMAIN_LAYER
        assert row["domain_status"] == D.BROKEN


def test_the_identity_layer_is_untouched_by_any_of_this(graph, composed):
    """`evaluate` still answers the digest question alone.

    `agreement()` and `invalidation_proof()` compare against it, so a
    domain adapter that moved it would move a number other lanes have
    already recorded. Nothing here writes to that layer.
    """
    for row in composed["identity_only"].values():
        assert row["status"] == D.CURRENT


def test_the_unproven_nodes_each_name_the_gate_that_is_missing(composed):
    unproven = [n for n, r in composed["nodes"].items()
                if r["status"] == D.UNPROVEN]
    assert len(unproven) == 16
    for node_id in unproven:
        row = composed["nodes"][node_id]
        assert row["unmeasured_gates"], node_id
        assert set(row["unmeasured_gates"]) <= set(row["domain_gates"])


def test_deltoid_shell_stays_unproven_and_names_both_unresolved_gates(
        composed):
    """The node the first draft's defect made CURRENT.

    Its `silhouette_pose_declared` passes, and both of its other gates
    are quantities nobody can measure today. A node with one passing
    gate out of three is not current.
    """
    row = composed["nodes"]["deltoid_shell"]
    assert row["status"] == D.UNPROVEN
    assert sorted(row["unmeasured_gates"]) == ["bideltoid_width",
                                               "deltoid_cap_depth"]


def test_gary_visual_approval_is_unproven_and_nothing_here_approves(
        composed):
    row = composed["nodes"]["gary_visual_approval"]
    assert row["status"] == D.UNPROVEN
    assert row["unmeasured_gates"] == ["gary_approved"]
    assert row["gated"] is True


def test_the_summary_reports_seven_adapters_over_thirty_seven_gates():
    report = A.summary(REPO)
    assert report["gates_declared"] == 37
    assert report["gate_mentions"] == 43
    assert len(report["adapters"]) == 7
    assert report["triage"] == {A.MEASURABLE_NOW: 7,
                                A.NEEDS_GEOMETRY_LEASE: 24,
                                A.HUMAN: 1,
                                A.UNRESOLVED_UPSTREAM: 5}
    assert report["nodes"][D.CURRENT] == []
    assert len(report["nodes"][D.BROKEN]) == 2
    assert len(report["nodes"][D.UNPROVEN]) == 16


# =====================================================================
# 12. This lane holds no Blender lease
# =====================================================================

def test_the_adapter_module_never_imports_bpy():
    """z5-basis-repair holds the capacity-1 lease; this lane has none.

    Asserted on the source rather than on an import, because the module
    reads `s3_limbs` -- which does import bpy -- and reading it with
    `ast` instead of importing it is the whole point.
    """
    source = (REPO / "factory/avatar/limbadapters.py").read_text(
        encoding="utf-8")
    assert "import bpy" not in source
    assert "ast.parse" in source
