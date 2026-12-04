"""Lane G7 — the Gumbo Quest feasibility record must stay true.

WHAT THIS SUITE IS FOR. `docs/g7/GUMBO-QUEST-FEASIBILITY.md` reaches a
verdict about whether Gumbo Gator can rank *Good* on Quest. That verdict
rests on twenty published VRChat limits, on a bone count that lives in
executable code, and on arithmetic over four explicitly-stated
assumptions. Every one of those is checkable, and a feasibility record
whose numbers have quietly drifted from the snapshot they cite is worse
than no record, because it reads as evidence.

So this suite asserts three separable things:

1. **Citation integrity.** Every limit the record states equals the
   value the cited rule carries in the rules snapshot, and every cited
   rule is OFFICIAL and citable as a VRChat limit.
2. **Arithmetic reproducibility.** The core bone count comes from
   `skeleton2.BONE_NAMES_V2`, not from prose; every scenario total is
   the sum of its own parts; the break-even is the solution of its own
   equation; and every scenario's rank is what the published bone ladder
   says it is.
3. **Rung discipline.** Nothing built means no CERTIFIED FACT. Every
   dimension the sheet does not state is recorded as UNSPECIFIED with a
   null value rather than an invented one, and no non-OFFICIAL row is
   dressed up as a VRChat limit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD = REPO_ROOT / "docs" / "g7" / "gumbo-quest-feasibility.json"
NARRATIVE = REPO_ROOT / "docs" / "g7" / "GUMBO-QUEST-FEASIBILITY.md"

# blender_scripts is not an installed package (it runs inside Blender);
# tests import it the way tests/unit/v2/conftest.py does.
_BLENDER_SCRIPTS = str(REPO_ROOT / "blender_scripts")
if _BLENDER_SCRIPTS not in sys.path:
    sys.path.insert(0, _BLENDER_SCRIPTS)

from factory.vrchat import rules as R                       # noqa: E402

#: The only four answers this lane was permitted to reach.
VERDICTS = frozenset({
    "REACHABLE",
    "REACHABLE-ONLY-WITH-REDESIGN",
    "NOT-REACHABLE",
    "CANNOT-DETERMINE-FROM-CURRENT-RECORD",
})

#: Mobile rank names in ascending cost order, for classifying a value
#: against a published ladder.
LADDER = ("excellent", "good", "medium", "poor")


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def snapshot(record) -> R.RulesSnapshot:
    return R.load_snapshot(record["rules_snapshot"], REPO_ROOT)


def _limit(snapshot: R.RulesSnapshot, rule_id: str):
    rule = R.rule(snapshot, rule_id)
    return rule.maximum if rule.is_bound else rule.value


def _rank_of(snapshot: R.RulesSnapshot, metric: str, value: int) -> str:
    """Lowest published mobile rank whose ceiling still admits `value`."""
    for rank in LADDER:
        ceiling = _limit(snapshot, f"mobile.{metric}.{rank}")
        if ceiling is not None and value <= ceiling:
            return rank
    return "very_poor"


# --------------------------------------------------------------- files

def test_both_artifacts_exist():
    assert RECORD.is_file(), f"missing machine-readable record: {RECORD}"
    assert NARRATIVE.is_file(), f"missing narrative record: {NARRATIVE}"


def test_record_is_bound_to_the_latest_snapshot(record):
    """A feasibility record citing a superseded snapshot is stale by
    construction, and `latest()` picks by date rather than by name."""
    assert record["rules_snapshot"] == R.latest(REPO_ROOT).snapshot_id


def test_cited_snapshot_file_is_the_one_named(record):
    assert (REPO_ROOT / record["rules_snapshot_path"]).is_file()


# ---------------------------------------------------- citation integrity

def test_every_recorded_limit_matches_the_snapshot(record, snapshot):
    """The point of the whole suite. A number in the record that no
    longer matches the rule it cites is an uncitable number."""
    for row in record["mobile_good_limits"]:
        assert _limit(snapshot, row["rule_id"]) == row["good_limit"], (
            f"{row['metric']}: record says {row['good_limit']}, "
            f"{row['rule_id']} says {_limit(snapshot, row['rule_id'])}")


def test_every_cited_mobile_rule_is_official_and_citable(record, snapshot):
    for row in record["mobile_good_limits"]:
        rule = R.rule(snapshot, row["rule_id"])
        assert rule.confidence == "OFFICIAL", row["rule_id"]
        assert rule.citable, row["rule_id"]
        assert rule.verbatim_quote, (
            f"{row['rule_id']} carries no verbatim quotation, so it is "
            f"not a platform fact")


def test_every_row_cites_the_good_rank(record):
    """The lane's question is about *Good*. A row silently citing a
    Medium ceiling would make the table read easier than it is."""
    for row in record["mobile_good_limits"]:
        assert row["rule_id"].endswith(".good"), row["rule_id"]
        assert row["rule_id"].startswith("mobile."), row["rule_id"]


def test_the_twenty_published_mobile_good_rows_are_all_enumerated(
        record, snapshot):
    """Rung 2 says every rank dimension, not a convenient subset. The
    record must carry every `mobile.*.good` row the snapshot publishes."""
    published = {r.rule_id for r in R.rules(snapshot)
                 if r.rule_id.startswith("mobile.")
                 and r.rule_id.endswith(".good")}
    recorded = {row["rule_id"] for row in record["mobile_good_limits"]}
    assert recorded == published, (
        f"missing from the record: {sorted(published - recorded)}; "
        f"not published: {sorted(recorded - published)}")


def test_disabled_mobile_components_are_recorded_as_disabled(
        record, snapshot):
    """A metric with no mobile row is DISABLED, never unlimited."""
    published = {r.rule_id for r in R.rules(snapshot)
                 if r.rule_id.startswith("mobile.disabled_components.")}
    recorded = {row["rule_id"] for row in record["mobile_disabled_components"]}
    assert recorded == published
    for row in record["mobile_disabled_components"]:
        assert R.rule(snapshot, row["rule_id"]).value is True


def test_pc_sanity_rows_cite_real_pc_excellent_ceilings(record, snapshot):
    for row in record["pc_claim_sanity_check"]["rows"]:
        assert row["rule_id"].startswith("pc.")
        assert _limit(snapshot, row["rule_id"]) == row["excellent_limit"]
        assert R.rule(snapshot, row["rule_id"]).confidence == "OFFICIAL"


# -------------------------------------------------- bone arithmetic

def test_core_bone_count_comes_from_executable_code(record):
    """48, not the 54 that Kairo's prose carried until lane p0-48bone
    corrected it. The record must agree with the frozen contract, not
    with a document about it."""
    from builder.v2.skeleton2 import BONE_NAMES_V2

    assert record["bone_arithmetic"]["core_bone_count"] == len(BONE_NAMES_V2)
    assert len(BONE_NAMES_V2) == 48


def test_the_core_contains_neither_jaw_nor_tail(record):
    """Both are carried as auxiliary assumptions in the arithmetic
    precisely because the frozen core has neither."""
    from builder.v2.skeleton2 import BONE_NAMES_V2

    assert not [b for b in BONE_NAMES_V2 if "Jaw" in b or "Tail" in b]
    arith = record["bone_arithmetic"]
    assert arith["core_contains_jaw"] is False
    assert arith["core_contains_tail"] is False


def test_every_scenario_total_is_the_sum_of_its_own_parts(record):
    for s in record["bone_arithmetic"]["scenarios"]:
        parts = (s["core_humanoid"] + s["jaw"] + s["tail_segments"]
                 + s["companion_bones"] + s["prop_attach_bones"])
        assert parts == s["total"], s["name"]


def test_every_scenario_uses_the_frozen_core(record):
    core = record["bone_arithmetic"]["core_bone_count"]
    for s in record["bone_arithmetic"]["scenarios"]:
        assert s["core_humanoid"] == core, s["name"]


def test_every_scenario_ranks_where_the_published_ladder_puts_it(
        record, snapshot):
    """The verdict says bones are not the binding cap. That is only true
    if every scenario total actually clears `mobile.bones.good`."""
    good = _limit(snapshot, "mobile.bones.good")
    for s in record["bone_arithmetic"]["scenarios"]:
        assert s["total"] <= good, (
            f"{s['name']} totals {s['total']} against a Good ceiling of "
            f"{good}; the record's WITHIN status would be false")
        assert _rank_of(snapshot, "bones", s["total"]) in ("excellent", "good")


def test_the_recorded_bone_range_brackets_the_scenarios(record):
    totals = [s["total"] for s in record["bone_arithmetic"]["scenarios"]]
    row = next(r for r in record["mobile_good_limits"] if r["metric"] == "bones")
    assert row["gumbo_claimed"] == f"COMPUTED_RANGE_{min(totals)}_{max(totals)}"
    assert row["status"] == "WITHIN"


def test_break_even_is_the_solution_of_its_own_equation(record, snapshot):
    be = record["bone_arithmetic"]["break_even"]
    core = record["bone_arithmetic"]["core_bone_count"]
    fixed = (core + be["fixed"]["jaw"] + be["fixed"]["companion_bones"]
             + be["fixed"]["prop_attach_bones"])
    assert be["fixed"]["core_humanoid"] == core
    assert be["fixed_total"] == fixed
    assert be["bones_good_limit"] == _limit(snapshot, "mobile.bones.good")
    assert be["max_tail_segments"] == be["bones_good_limit"] - fixed
    # And the break-even really is a break-even, not an off-by-one.
    assert fixed + be["max_tail_segments"] <= be["bones_good_limit"]
    assert fixed + be["max_tail_segments"] + 1 > be["bones_good_limit"]


def test_break_even_is_the_most_expensive_non_tail_case(record):
    """A break-even computed on cheap assumptions would flatter the
    verdict. It must dominate every scenario in the table."""
    be = record["bone_arithmetic"]["break_even"]["fixed"]
    for s in record["bone_arithmetic"]["scenarios"]:
        assert s["companion_bones"] <= be["companion_bones"], s["name"]
        assert s["prop_attach_bones"] <= be["prop_attach_bones"], s["name"]


def test_the_zyvrax_anchor_composition_sums_to_its_measured_total(record):
    """59 bones is a measurement of Zyvrax recorded in three documents.
    Its composition must actually add up, or it is a story."""
    anchor = record["bone_arithmetic"]["empirical_anchor"]
    assert sum(anchor["composition"].values()) == anchor["measured_bone_count"]
    assert anchor["composition"]["core_humanoid_v2"] == \
        record["bone_arithmetic"]["core_bone_count"]


def test_the_zyvrax_anchor_is_corroborated_by_the_documents_it_cites(record):
    anchor = record["bone_arithmetic"]["empirical_anchor"]
    total = str(anchor["measured_bone_count"])
    for rel in [p.strip() for p in anchor["measured_source"].split(",")]:
        path = REPO_ROOT / rel
        assert path.is_file(), rel
        assert f"{total} bones" in path.read_text(encoding="utf-8"), rel


def test_the_zyvrax_tail_length_matches_the_chain_it_cites(record):
    """The anchor claims a six-bone tail. `tools/lb_unity_setup.py` is
    where that chain is actually declared."""
    anchor = record["bone_arithmetic"]["empirical_anchor"]
    setup = (REPO_ROOT / "tools" / "lb_unity_setup.py").read_text(
        encoding="utf-8")
    n = anchor["composition"]["tail"]
    assert f'"tail": [f"Tail{{n}}" for n in range(1, {n + 1})]' in setup


def test_the_assumptions_are_labelled_as_assumptions(record):
    """A range with stated assumptions beats a fabricated number only
    while the assumptions are visibly assumptions."""
    assumptions = record["bone_arithmetic"]["assumptions"]
    assert len(assumptions) >= 4
    for a in assumptions:
        assert a.startswith("ASSUMPTION:"), a


# ------------------------------------------------------ rung discipline

def test_the_verdict_is_one_of_the_four(record):
    assert record["verdict"] in VERDICTS
    assert record["verdict_as_literally_claimed"] in VERDICTS


def test_the_narrative_states_the_same_verdict(record):
    text = NARRATIVE.read_text(encoding="utf-8")
    assert record["verdict"] in text
    # And it states exactly one verdict as its own headline answer. The
    # match is on a WHOLE LINE, because "## REACHABLE" is a prefix of
    # "## REACHABLE-ONLY-WITH-REDESIGN" and a substring test would find
    # two headlines in a document that has one.
    lines = {ln.strip().lstrip("> ").strip() for ln in text.splitlines()}
    headline = [v for v in VERDICTS if f"## {v}" in lines]
    assert headline == [record["verdict"]], headline


def test_nothing_is_built_so_nothing_is_a_certified_fact(record):
    assert record["nothing_is_built"] is True
    assert record["evidence_rung"] == "PLATFORM FACT"
    assert "CERTIFIED FACT" in record["why_no_certified_fact"]


def test_the_sheets_numbers_are_labelled_TARGET(record):
    assert record["gumbo_sheet_claims"]["all_of_these_are"] == "TARGET"


def test_the_physbone_claim_is_recorded_as_unit_ambiguous(record):
    """'20 PhysBones' scores against two different ladders. Picking one
    silently would make the table look decided when it is not."""
    assert record["gumbo_sheet_claims"]["physbones_unit_stated"] is False
    ambiguous = [r for r in record["mobile_good_limits"]
                 if r["claimed_kind"] == "TARGET_AMBIGUOUS"]
    assert {r["metric"] for r in ambiguous} == {
        "physbones_components", "physbones_transforms"}
    for r in ambiguous:
        assert r["gumbo_claimed"] == record["gumbo_sheet_claims"]["physbones"]


def test_unspecified_dimensions_carry_no_invented_number(record):
    """The one rule that stops this document becoming folklore."""
    for row in record["mobile_good_limits"]:
        if row["claimed_kind"] == "UNSPECIFIED":
            assert row["gumbo_claimed"] is None, row["metric"]
        else:
            assert row["gumbo_claimed"] is not None, row["metric"]


def test_every_unspecified_row_is_listed_in_the_unspecified_index(record):
    """Each UNSPECIFIED row names the exact index phrase it belongs to.
    An inferred string match between "skinned_meshes" and "skinned mesh
    count" would be a test that passes by luck."""
    index = record["unspecified"]
    assert len(index) == len(set(index)), "the index repeats itself"
    for row in record["mobile_good_limits"]:
        if row["claimed_kind"] != "UNSPECIFIED":
            assert "unspecified_key" not in row, row["metric"]
            continue
        assert row["unspecified_key"] in index, (
            f"{row['metric']} is UNSPECIFIED but its key "
            f"{row['unspecified_key']!r} is absent from the index")


def test_the_unspecified_index_also_names_the_authoring_unknowns(record):
    """The index is wider than the limit table: the tail segment count
    and the PhysBone unit are not rank metrics, and they are the two
    unknowns the verdict actually turns on."""
    index = " ".join(record["unspecified"]).lower()
    assert "tail segment count" in index
    assert "physbones" in index and "components vs affected transforms" in index


def test_every_claimed_number_over_its_ceiling_is_marked_OVER(
        record, snapshot):
    for row in record["mobile_good_limits"]:
        claimed = row["gumbo_claimed"]
        if not isinstance(claimed, int):
            continue
        ceiling = _limit(snapshot, row["rule_id"])
        assert (claimed > ceiling) == (row["status"] == "OVER"), row["metric"]


def test_the_status_vocabulary_is_closed(record):
    allowed = {"OVER", "WITHIN", "UNSPECIFIED", "AT_RISK"}
    assert {r["status"] for r in record["mobile_good_limits"]} <= allowed


def test_the_literal_claim_is_refused(record, snapshot):
    """The sheet says Quest Good at 70,000 triangles / 13 material slots.
    That reading must come back NOT-REACHABLE, and it does so on
    arithmetic rather than on opinion."""
    claims = record["gumbo_sheet_claims"]
    assert claims["triangles"] > _limit(snapshot, "mobile.triangles.good")
    assert claims["material_slots"] > _limit(snapshot,
                                             "mobile.material_slots.good")
    assert claims["physbones"] > _limit(snapshot,
                                        "mobile.physbones_components.good")
    assert record["verdict_as_literally_claimed"] == "NOT-REACHABLE"


def test_the_twenty_physbone_components_reading_is_below_the_whole_ladder(
        record, snapshot):
    """Reading A is not merely over Good; it is off the published ladder
    entirely, which is why the record calls it Very Poor."""
    assert _rank_of(snapshot, "physbones_components",
                    record["gumbo_sheet_claims"]["physbones"]) == "very_poor"


def test_redesign_items_each_name_a_dimension_and_a_real_rule(
        record, snapshot):
    assert record["redesign"], "a REDESIGN verdict with no redesign is a claim"
    for item in record["redesign"]:
        assert item["id"].startswith("GQ-")
        R.rule(snapshot, item["rule_id"])          # raises if absent
        assert item["identity"], item["id"]


def test_the_armature_scope_question_is_left_open_not_resolved(record):
    """The verbatim quote scopes the requirement to 'essential bones'.
    Resolving that either way from the current record would be inventing
    a platform fact."""
    q = record["open_question_armature_scope"]
    assert q["status"].startswith("UNRESOLVED")
    assert "essential bones" in q["verbatim_quote"]
    assert q["what_the_repo_can_settle"].startswith("NOTHING")


def test_the_armature_quote_is_the_snapshots_own_words(record, snapshot):
    q = record["open_question_armature_scope"]
    rule = R.rule(snapshot, q["rule_id"])
    assert rule.verbatim_quote == q["verbatim_quote"]


def test_the_kairo_correction_was_reported_by_g7_and_has_been_applied(record):
    """RETIRED CANARY, replaced rather than deleted. Lane p0-48bone,
    2026-09-03.

    This row used to be `test_the_kairo_correction_is_reported_not_applied`
    and asserted that the string "54" was STILL present in both
    `docs/k2/KAIRO-PRODUCT-SPEC.md` and `specs/kairo/product.json`, as a
    handoff canary. Its own failure message instructed whoever fixed
    those files to retire it: "someone fixed it, so this lane's
    correction row is stale and should be retired". Lane p0-48bone has
    now fixed them, so it is retired here.

    What survives unchanged is the half that is still true and still
    worth gating: G7 did not itself edit Kairo. What replaces the
    stale-prose half is the corrected end state of the one file this
    lane actually owns.

    DELIBERATE OMISSION. `specs/kairo/product.json` is dropped from this
    check, not inverted. `specs/` is LEAD_ONLY (`tools/af/manifest.py`,
    `LEAD_ONLY`), so its seven stale sites are corrected by
    `builds/_agents/p0-48bone/lead-patch.json` applied by the Lead. An
    assertion here would flip on integration timing rather than on
    truth. See `docs/p0/p0-48bone-report.md`."""
    c = record["kairo_precedent_correction"]
    assert c["this_lane_did_not_edit_kairo"] is True
    k2 = (REPO_ROOT / "docs" / "k2" / "KAIRO-PRODUCT-SPEC.md").read_text(
        encoding="utf-8")
    assert "54-bone" not in k2, (
        "docs/k2/KAIRO-PRODUCT-SPEC.md states a 54-bone core again; the "
        "frozen core is 48 and G7's correction row would be live again")
    assert "48-bone" in k2
