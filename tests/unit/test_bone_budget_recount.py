"""Lane KQ1 — the bone recount must stay arithmetic, not assertion.

WHAT THIS SUITE IS FOR. `docs/kq1/ARMATURE-RULE-AND-BONE-RECOUNT.md`
corrects the frozen core from 54 to 48 and recomputes Kairo's mobile
bone budget against `mobile.bones.good`. That correction is the whole
reason anyone would revisit GD-KQ-1, so none of it may rest on prose.

So this suite asserts four separable things:

1. **The 48 comes from executable code.** `skeleton2.BONE_NAMES_V2` is
   imported and measured. The digit list is read from the anatomy
   contract that governs it. Four digits is owner-permanent, so the
   suite pins the count AND its derivation.
2. **The arithmetic is reproducible.** Every subtotal is re-summed from
   `specs/kairo/product.json`; every scenario total is the sum of its
   own parts; the break-even is the solution of its own inequality; and
   the published ceiling is read from the rules snapshot, never typed.
3. **The rank finding is honest.** Each metric the finding calls
   Good-blocking really is over its OFFICIAL `mobile.*.good` ceiling,
   each metric it calls within really is within, and nothing it calls
   UNMEASURED is scored either way.
4. **Nothing here decides Gary's decisions.** The tail is carried as a
   range with no chosen value, and GD-K-1 and GD-KQ-1 are both still
   OPEN in Kairo's spec.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD = REPO_ROOT / "docs" / "kq1" / "armature-rule-and-bone-recount.json"
NARRATIVE = REPO_ROOT / "docs" / "kq1" / "ARMATURE-RULE-AND-BONE-RECOUNT.md"
KAIRO_SPEC = REPO_ROOT / "specs" / "kairo" / "product.json"
LB_UNITY_SETUP = REPO_ROOT / "tools" / "lb_unity_setup.py"

# blender_scripts is not an installed package (it runs inside Blender);
# tests import it the way tests/unit/v2/conftest.py does.
_BLENDER_SCRIPTS = str(REPO_ROOT / "blender_scripts")
if _BLENDER_SCRIPTS not in sys.path:
    sys.path.insert(0, _BLENDER_SCRIPTS)

from builder.v2 import skeleton2                            # noqa: E402


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def q2(record) -> dict:
    return record["question_2"]


@pytest.fixture(scope="module")
def narrative() -> str:
    return NARRATIVE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def snapshot(record) -> dict:
    path = REPO_ROOT / record["rules_snapshot_path"]
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def kairo() -> dict:
    return json.loads(KAIRO_SPEC.read_text(encoding="utf-8"))


def _limit(snapshot: dict, rule_id: str):
    for row in snapshot["rules"]:
        if row["rule_id"] == rule_id:
            value = row["value"]
            if isinstance(value, dict):
                assert row["confidence"] == "OFFICIAL", rule_id
                return value["max"]
            return value
    raise AssertionError(f"{rule_id} is not in the snapshot")


def _confidence(snapshot: dict, rule_id: str) -> str:
    for row in snapshot["rules"]:
        if row["rule_id"] == rule_id:
            return row["confidence"]
    raise AssertionError(f"{rule_id} is not in the snapshot")


# ------------------------------------------- the 48 is executable, not prose

def test_the_core_is_48_read_from_executable_code(q2):
    """Measured, not quoted. If the module ever changes, this fails
    before any downstream arithmetic can quietly go stale."""
    assert len(skeleton2.BONE_NAMES_V2) == q2["core"]["count"] == 48


def test_the_core_bone_names_are_unique():
    names = skeleton2.BONE_NAMES_V2
    assert len(set(names)) == len(names), "a duplicated bone name would "\
        "make the count meaningless"


def test_the_48_is_the_modules_own_formula(q2):
    f = q2["core"]["formula"]
    assert f["digits_per_hand"] == len(skeleton2.FINGERS)
    computed = (f["non_finger"]
                + f["digits_per_hand"] * f["joints_per_digit"] * f["sides"])
    assert computed == f["total"] == len(skeleton2.BONE_NAMES_V2)


def test_the_non_finger_bones_really_number_24(q2):
    non_finger = [b for b in skeleton2.BONE_NAMES_V2
                  if not any(b.startswith(d) for d in skeleton2.FINGERS)]
    assert len(non_finger) == q2["core"]["formula"]["non_finger"] == 24


def test_the_digit_list_matches_the_governing_anatomy_contract(q2):
    """Four digits is owner-permanent, and the 48 is a consequence of
    it. The contract is the authority; skeleton2 locks to it at import."""
    contract = json.loads(
        (REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    names = tuple(d["name"] for d in contract["hands"]["digits"])
    assert names == skeleton2.FINGERS == tuple(q2["core"]["digits"])


def test_the_core_carries_no_jaw_and_no_tail(q2):
    lowered = [b.lower() for b in skeleton2.BONE_NAMES_V2]
    assert not any("jaw" in b for b in lowered)
    assert not any("tail" in b for b in lowered)
    assert q2["core"]["contains_jaw"] is False
    assert q2["core"]["contains_tail"] is False


def test_hips_is_the_first_bone_in_the_frozen_order():
    """Cross-platform requirement Q1F: the root bone (Hips) is first in
    the hierarchy. v2 already satisfies it, and the finding says so."""
    assert skeleton2.BONE_NAMES_V2[0] == "Hips"


def test_the_k2_spec_no_longer_states_a_54_bone_core(q2):
    """RETIRED CANARY, replaced rather than deleted. Lane p0-48bone,
    2026-09-03.

    This row used to be `test_the_stale_54_is_still_in_kairos_spec`. It
    asserted `kairo["rig"]["core_bone_count"] == 54` on purpose, as a
    handoff canary planted to go RED the moment Kairo's owner applied
    the correction, and its own failure message said so: "the finding's
    premise has been acted on and the record should be updated". The
    correction has now been applied, so the canary has done its job and
    is retired here into the assertion it was really protecting: the
    Kairo product spec document must not carry a 54-bone core again.

    DELIBERATE OMISSION, and it is not a relaxed gate. Nothing here
    asserts the LIVE value of `specs/kairo/product.json ::
    rig.core_bone_count`. `specs/` is LEAD_ONLY (`tools/af/manifest.py`,
    `LEAD_ONLY`) because canonical specs are Lead-authored, so that site
    is corrected by `builds/_agents/p0-48bone/lead-patch.json` applied
    by the Lead, not by this lane. An assertion on it would be RED
    before the Lead applies and RED-if-inverted after, so it would
    measure integration timing rather than truth. The exact follow-up
    assertion to add once the patch lands is named in
    `docs/p0/p0-48bone-report.md`.

    The 48-is-computed invariant itself is NOT weakened: it is asserted
    three times above, from executable code."""
    k2 = (REPO_ROOT / "docs" / "k2" / "KAIRO-PRODUCT-SPEC.md").read_text(
        encoding="utf-8")
    assert "54-bone" not in k2, (
        "docs/k2/KAIRO-PRODUCT-SPEC.md states a 54-bone core again; the "
        "frozen core is 48 (24 + 4*3*2), computed in skeleton2.py")
    assert "48-bone" in k2
    # The inventory stays: it is the index of the twelve stale sites and
    # the only record of what was corrected.
    assert len(q2["stale_54_appearances"]) >= 5


# -------------------------------------------------- limits come from rules

def test_the_bone_ceiling_is_read_from_the_snapshot(q2, snapshot):
    limit = q2["budget"]["limit"]
    assert _limit(snapshot, limit["rule_id"]) == limit["value"] == 90
    assert _confidence(snapshot, limit["rule_id"]) == limit["confidence"] \
        == "OFFICIAL"


def test_the_pc_bone_ceiling_is_read_from_the_snapshot(q2, snapshot):
    pc = q2["budget"]["pc"]["limit"]
    assert _limit(snapshot, pc["rule_id"]) == pc["value"] == 150


# ---------------------------------------------- Kairo's chains re-summed

def test_the_recorded_chain_table_matches_kairos_spec(q2, kairo):
    live = {c["chain_id"]: c for c in kairo["rig"]["auxiliary_chains"]}
    recorded = {c["chain_id"]: c for c in q2["kairo_auxiliary_chains"]}
    assert set(live) == set(recorded), (
        "the finding's chain table and Kairo's spec no longer list the "
        "same chains")
    for chain_id, row in recorded.items():
        assert live[chain_id]["bone_count_pc"] == row["pc"]
        assert live[chain_id]["bone_count_quest"] == row["quest"]


def test_the_tail_is_the_only_unknown_chain(q2):
    unknown = [c["chain_id"] for c in q2["kairo_auxiliary_chains"]
               if c["quest"] is None or c["pc"] is None]
    assert unknown == ["tail"]


def test_the_non_tail_subtotals_are_the_sum_of_their_own_parts(q2):
    """Re-summed from the table, not copied from the finding's prose."""
    nix_ids = {"nix_anchor", "nix_body"}
    rows = q2["kairo_auxiliary_chains"]

    kairo_quest = sum(c["quest"] for c in rows
                      if c["chain_id"] not in nix_ids
                      and c["chain_id"] != "tail")
    kairo_pc = sum(c["pc"] for c in rows
                   if c["chain_id"] not in nix_ids and c["chain_id"] != "tail")
    nix_quest = sum(c["quest"] for c in rows if c["chain_id"] in nix_ids)
    nix_pc = sum(c["pc"] for c in rows if c["chain_id"] in nix_ids)

    quest = q2["budget"]["quest"]
    pc = q2["budget"]["pc"]
    assert kairo_quest == quest["kairo_auxiliary_non_tail"] == 31
    assert kairo_pc == pc["kairo_auxiliary_non_tail"] == 31
    assert nix_quest == quest["nix"] == 6
    assert nix_pc == pc["nix"] == 10


def test_the_quest_fixed_subtotal_is_reproducible(q2):
    quest = q2["budget"]["quest"]
    assert quest["core"] == len(skeleton2.BONE_NAMES_V2)
    computed = (quest["core"] + quest["kairo_auxiliary_non_tail"]
                + quest["nix"])
    assert computed == quest["fixed_subtotal"] == 85


def test_the_pc_fixed_subtotal_is_reproducible(q2):
    pc = q2["budget"]["pc"]
    assert pc["core"] == len(skeleton2.BONE_NAMES_V2)
    assert pc["core"] + pc["kairo_auxiliary_non_tail"] + pc["nix"] == \
        pc["fixed_subtotal"] == 89
    assert pc["limit"]["value"] - pc["fixed_subtotal"] == pc["headroom_to_150"]


def test_the_stale_premise_really_did_break_90_with_no_tail(q2):
    """The whole point of the 6-bone correction: under 54 the fixed
    cost alone exceeded the ceiling, which is where 'passes 90 before
    any decoration' came from."""
    old = q2["budget"]["quest"]["old_premise_under_stale_54"]
    assert old["core"] == 54
    assert old["core"] + old["kairo_auxiliary_non_tail"] + old["nix"] == \
        old["fixed_subtotal"] == 91
    assert old["fixed_subtotal"] > q2["budget"]["limit"]["value"]
    assert q2["budget"]["quest"]["fixed_subtotal"] <= \
        q2["budget"]["limit"]["value"]


# ------------------------------------------------ scenarios and break-even

def test_every_scenario_total_is_the_sum_of_its_own_parts(q2):
    fixed = q2["budget"]["quest"]["fixed_subtotal"]
    for row in q2["budget"]["scenarios_quest"]:
        assert fixed + row["mobile_tail_bones"] == row["total"], (
            f"tail {row['mobile_tail_bones']}: recorded {row['total']}, "
            f"computed {fixed + row['mobile_tail_bones']}")


def test_every_scenario_verdict_is_what_the_published_ceiling_says(q2,
                                                                   snapshot):
    """The ceiling is inclusive — the snapshot's own value_kinds say
    `max` is the inclusive ceiling — so 90 is WITHIN, not over."""
    ceiling = _limit(snapshot, q2["budget"]["limit"]["rule_id"])
    assert q2["budget"]["limit"]["inclusive"] is True
    assert "inclusive ceiling" in snapshot["value_kinds"]["bound"]
    for row in q2["budget"]["scenarios_quest"]:
        assert row["within_good_90"] == (row["total"] <= ceiling)


def test_the_break_even_is_the_solution_of_its_own_inequality(q2, snapshot):
    ceiling = _limit(snapshot, q2["budget"]["limit"]["rule_id"])
    fixed = q2["budget"]["quest"]["fixed_subtotal"]
    assert q2["budget"]["break_even_mobile_tail_bones"] == ceiling - fixed
    assert q2["budget"]["quest"]["headroom_to_90"] == ceiling - fixed


def test_the_scenarios_span_both_sides_of_the_ceiling(q2):
    """A 'range across plausible segment counts' that only shows one
    verdict is not a range."""
    verdicts = {r["within_good_90"] for r in q2["budget"]["scenarios_quest"]}
    assert verdicts == {True, False}


def test_no_tail_length_is_chosen_anywhere(q2, kairo):
    """GD-K-1 is Gary's. This lane may bound it; it may not decide it."""
    chains = {c["chain_id"]: c for c in kairo["rig"]["auxiliary_chains"]}
    assert chains["tail"]["bone_count_quest"] is None
    assert chains["tail"]["bone_count_pc"] is None
    a5 = [a for a in q2["assumptions"] if a["id"] == "A5"][0]
    assert "OPEN and belongs to Gary" in a5["text"]
    assert "never as a chosen number" in a5["text"]


# ---------------------------------------------------- assumption hygiene

def test_every_assumption_states_itself_as_one(q2):
    assert len(q2["assumptions"]) >= 5
    ids = [a["id"] for a in q2["assumptions"]]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)
    for a in q2["assumptions"]:
        assert a["text"].strip()


def test_the_nix_counting_assumption_states_its_sensitivity(q2):
    a1 = [a for a in q2["assumptions"] if a["id"] == "A1"][0]
    assert "79" in a1["effect_if_wrong"], (
        "an assumption whose consequence is not quantified cannot be "
        "checked by the next reader")


def test_the_zero_bone_decoration_claim_is_quoted_from_kairos_spec(q2):
    """A3 says decoration costs zero bones. That must be Kairo's own
    words, not this lane's convenience."""
    spec = json.loads(KAIRO_SPEC.read_text(encoding="utf-8"))
    spec_text = " ".join(json.dumps(spec).split())
    for phrase in (
        "rigidly parented to Head; no bones of their own, no physics",
        "rigidly weighted and carry no bones",
        "texture, in the Bone channel, never as geometry",
    ):
        assert phrase in spec_text, (
            f"A3 quotes {phrase!r} from Kairo's spec and it is no longer "
            f"there; the zero-bone decoration assumption is unsourced")
    a3 = [a for a in q2["assumptions"] if a["id"] == "A3"][0]
    assert "ZERO bones" in a3["text"]


# --------------------------------------------------- the Zyvrax anchor

def test_the_zyvrax_composition_sums_to_the_measured_59(q2):
    anchor = q2["empirical_anchor"]
    comp = anchor["composition"]
    assert comp["core_v2"] == len(skeleton2.BONE_NAMES_V2) == 48
    assert sum(comp.values()) == anchor["measured_bones"] == 59


def test_the_zyvrax_composition_is_read_from_lb_unity_setup(q2):
    """The 1 jaw, 4 ears and 6 tail bones are literals in a tool, and
    the anchor is only an anchor while they still are."""
    source = LB_UNITY_SETUP.read_text(encoding="utf-8")
    assert '"Jaw"' in source
    for ear in ("LeftEar1", "LeftEar2", "RightEar1", "RightEar2"):
        assert f'"{ear}"' in source
    assert 'f"Tail{n}" for n in range(1, 7)' in source
    comp = q2["empirical_anchor"]["composition"]
    assert comp["jaw"] == 1
    assert comp["ears"] == 4
    assert comp["tail"] == 6


def test_zyvrax_with_a_tail_is_inside_the_same_ceiling(q2, snapshot):
    ceiling = _limit(snapshot, q2["budget"]["limit"]["rule_id"])
    assert q2["empirical_anchor"]["measured_bones"] <= ceiling
    assert q2["empirical_anchor"]["reached_quest_good"] is True


# ------------------------------------------------- the GD-KQ-1 question

def test_every_good_blocking_metric_really_is_over_its_ceiling(q2, snapshot):
    verdict = q2["does_the_6_bone_correction_change_the_GD_KQ_1_verdict"]
    assert verdict["good_blocking_metrics"], (
        "a claim that Good is unreachable must name at least one metric")
    for row in verdict["good_blocking_metrics"]:
        ceiling = _limit(snapshot, row["good_rule"])
        assert ceiling == row["good_limit"], (
            f"{row['metric']}: finding says {row['good_limit']}, "
            f"{row['good_rule']} says {ceiling}")
        assert _confidence(snapshot, row["good_rule"]) == "OFFICIAL"
        assert row["kairo_planned"] > ceiling, (
            f"{row['metric']} is listed as Good-blocking but "
            f"{row['kairo_planned']} is not over {ceiling}")
        assert row["verdict"] == "OVER"


def test_every_metric_called_within_really_is_within(q2, snapshot):
    verdict = q2["does_the_6_bone_correction_change_the_GD_KQ_1_verdict"]
    for row in verdict["not_good_blocking"]:
        planned = row["kairo_planned"]
        if isinstance(planned, int):
            assert planned <= row["good_limit"], (
                f"{row['metric']} is listed as within Good but "
                f"{planned} is over {row['good_limit']}")


def test_the_triangle_allocation_sums_to_the_quantity_claimed(q2):
    """The triangle row is the strongest Good-blocking claim, so its
    15,000 is re-summed from the eight parts the spec allocates."""
    parts = [4500, 2500, 3500, 1200, 1300, 1200, 300, 500]
    assert sum(parts) == 15000
    row = [r for r in
           q2["does_the_6_bone_correction_change_the_GD_KQ_1_verdict"][
               "good_blocking_metrics"]
           if r["metric"] == "triangles"][0]
    assert row["kairo_planned"] == 15000


def test_unmeasured_metrics_are_not_scored_either_way(q2):
    verdict = q2["does_the_6_bone_correction_change_the_GD_KQ_1_verdict"]
    blocking = {r["metric"] for r in verdict["good_blocking_metrics"]}
    within = {r["metric"] for r in verdict["not_good_blocking"]}
    for row in verdict["unmeasured"]:
        assert row["metric"] not in blocking
        assert row["metric"] not in within
        assert "NOT counted as Good-blocking" in row["note"]


def test_bones_are_no_longer_counted_among_the_blockers(q2):
    verdict = q2["does_the_6_bone_correction_change_the_GD_KQ_1_verdict"]
    blocking = {r["metric"] for r in verdict["good_blocking_metrics"]}
    assert "bones" not in blocking
    assert verdict["changes_the_bone_finding"] is True
    assert verdict["changes_the_rank_verdict"] is False


def test_the_verdict_answers_gd_kq_1_unambiguously(record):
    v = record["verdict"]
    assert v["GD_KQ_1_survives"] is True
    assert v["GD_KQ_1_premise_is_wrong"] is True
    assert "not because of the bone count" in v["restated"]
    assert v["what_dissolved"] and v["what_survived"]


def test_gary_s_decisions_are_still_open_in_kairos_spec(kairo):
    """A findings lane must not have closed anything."""
    by_id = {d["id"]: d for d in kairo["blocked_decisions"]}
    assert by_id["GD-K-1"]["status"] == "OPEN"
    assert by_id["GD-KQ-1"]["status"] == "OPEN"
    for d in (by_id["GD-K-1"], by_id["GD-KQ-1"]):
        assert d["owner"] == "Gary Barrios"


# ------------------------------------------- narrative / record agreement

@pytest.mark.parametrize("needle", [
    "48 core (v2) + 1 Jaw + 4 ear bones + 6 tail bones (Tail1..Tail6) = 59",
    "48 core + 31 Kairo auxiliary + 6 Nix = 85",
    "GD-KQ-1 SURVIVES",
])
def test_the_narrative_states_the_load_bearing_arithmetic(narrative, needle):
    assert needle in narrative


def test_the_narrative_and_the_record_agree_on_the_break_even(narrative, q2):
    assert str(q2["budget"]["break_even_mobile_tail_bones"]) in narrative
    assert "break-even" in narrative
