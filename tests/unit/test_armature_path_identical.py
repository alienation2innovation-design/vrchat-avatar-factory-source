"""Lane KQ1 — the armature-rule finding must keep resolving to its sources.

WHAT THIS SUITE IS FOR. `docs/kq1/ARMATURE-RULE-AND-BONE-RECOUNT.md`
rules that `android.cross_platform.armature_path_identical` has the
NARROW scope — essential bones only — and that removing non-essential
bones from the Android edition is explicitly permitted. That ruling
licenses a class of destructive edit (deleting bones from a Quest
build), so the citations behind it have to stay true or the ruling has
to stop being quotable.

So this suite asserts four separable things:

1. **Citation integrity.** The rule row the finding quotes exists in
   the snapshot it names, and the quotation, value, confidence and
   source_url in the finding are byte-identical to the row's.
2. **Snapshot immutability.** rules-2026-09-03 is DATED EVIDENCE. This
   lane proposed rows; it must not have added them. The proposed rule
   ids must be ABSENT from every existing snapshot, and the existing
   row's note must still be the note it shipped with.
3. **Scope discipline.** The verbatim quote actually contains the
   scoping clause the ruling turns on, and the ruling is one of the
   three answers the lane was permitted to reach.
4. **The contradiction is still there.** The STRONG statements and the
   NARROW practice the finding names in Kairo's spec are still in
   Kairo's spec. If someone fixes them, this suite says so loudly
   rather than letting a stale finding read as current.

The live-documentation quotes (Q1B..Q1F) cannot be re-fetched by a unit
test and are not asserted against the network here. What IS asserted is
that the finding records them verbatim in both its narrative and its
machine-readable form, so the two cannot drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD = REPO_ROOT / "docs" / "kq1" / "armature-rule-and-bone-recount.json"
NARRATIVE = REPO_ROOT / "docs" / "kq1" / "ARMATURE-RULE-AND-BONE-RECOUNT.md"
KAIRO_SPEC = REPO_ROOT / "specs" / "kairo" / "product.json"
VRCHAT_RULES_DIR = REPO_ROOT / "contracts" / "vrchat"

RULE_ID = "android.cross_platform.armature_path_identical"

#: The only three answers this lane was permitted to reach.
RULINGS = frozenset({"STRONG", "NARROW", "UNRESOLVED"})


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def q1(record) -> dict:
    return record["question_1"]


@pytest.fixture(scope="module")
def narrative() -> str:
    return NARRATIVE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def snapshot(record) -> dict:
    path = REPO_ROOT / record["rules_snapshot_path"]
    return json.loads(path.read_text(encoding="utf-8"))


def _plain(text: str) -> str:
    """Whitespace-collapsed, emphasis-stripped text.

    A quotation is a claim about WORDS. Markdown wraps lines and marks
    fragments up with `*`, backticks and blockquote `>`, and none of
    that changes what was quoted. Comparing on the raw string would
    make bolding a word inside a quote look like a broken citation, so
    both sides are reduced to their words before comparison.
    """
    stripped = "".join(c for c in text if c not in "*`>_")
    return " ".join(stripped.split())


def _row(snapshot: dict, rule_id: str) -> dict | None:
    for row in snapshot["rules"]:
        if row["rule_id"] == rule_id:
            return row
    return None


# --------------------------------------------------------------- files

def test_both_artifacts_exist():
    assert RECORD.is_file(), f"missing machine-readable record: {RECORD}"
    assert NARRATIVE.is_file(), f"missing narrative record: {NARRATIVE}"


def test_the_cited_snapshot_file_is_the_one_named(record):
    path = REPO_ROOT / record["rules_snapshot_path"]
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8"))["snapshot_id"] == (
        record["rules_snapshot"])


# ---------------------------------------------------- citation integrity

def test_the_quoted_row_exists_in_the_snapshot(snapshot):
    assert _row(snapshot, RULE_ID) is not None, (
        f"{RULE_ID} is gone from the snapshot the finding cites; the "
        f"whole of question 1 rests on it")


def test_the_recorded_row_is_reproduced_field_for_field(q1, snapshot):
    """The finding quotes the row inline. A quotation that has drifted
    from the row is not a citation, it is a paraphrase."""
    live = _row(snapshot, RULE_ID)
    quoted = q1["recorded_row"]
    for field in ("rule_id", "value_kind", "value", "source_url",
                  "doc_last_updated", "retrieved_utc", "verbatim_quote",
                  "confidence", "note"):
        assert quoted[field] == live[field], (
            f"recorded_row.{field} in the finding says {quoted[field]!r}, "
            f"the snapshot row says {live[field]!r}")


def test_the_narrative_reproduces_the_row_verbatim(narrative, snapshot):
    live = _row(snapshot, RULE_ID)
    assert live["verbatim_quote"] in narrative
    assert live["source_url"] in narrative
    assert live["note"] in narrative


def test_the_verbatim_quote_carries_the_scoping_clause(snapshot):
    """The entire NARROW ruling turns on this clause being in the
    OFFICIAL quotation rather than in somebody's summary of it."""
    quote = _row(snapshot, RULE_ID)["verbatim_quote"]
    assert "essential bones like the head, hands, and feet" in quote


def test_the_row_is_official_and_true(snapshot):
    live = _row(snapshot, RULE_ID)
    assert live["confidence"] == "OFFICIAL"
    assert live["value"] is True


# ------------------------------------------------- snapshot immutability

def test_no_dated_snapshot_carries_this_lanes_proposed_rows(q1):
    """DATED EVIDENCE. This lane PROPOSED four rows and applied none.
    If one shows up in an existing snapshot, either this lane broke its
    constraint or somebody applied a proposal to the wrong file."""
    proposed = {r["rule_id"] for r
                in q1["proposed_rows_for_the_NEXT_dated_snapshot"]["rows"]}
    for path in sorted(VRCHAT_RULES_DIR.glob("rules-*.json")):
        ids = {r["rule_id"] for r
               in json.loads(path.read_text(encoding="utf-8"))["rules"]}
        clash = proposed & ids
        assert not clash, (
            f"{path.name} carries {sorted(clash)}; a proposal must be "
            f"applied by cutting a NEW dated snapshot, and this finding "
            f"must then be updated to stop calling it 'proposed'")


def test_the_proposed_note_amendment_has_not_been_applied_in_place(q1,
                                                                   snapshot):
    """The amendment is a PROPOSAL. rules-2026-09-03 must still carry
    the note it shipped with."""
    amendment = q1["proposed_rows_for_the_NEXT_dated_snapshot"][
        "proposed_amendment_to_the_existing_row"]
    live = _row(snapshot, RULE_ID)
    assert live["note"] != amendment["proposed_note"], (
        "the proposed note has been written into a dated snapshot in "
        "place; snapshots are immutable evidence")
    assert amendment["value_unchanged"] is True
    assert amendment["verbatim_quote_unchanged"] is True


def test_every_proposed_row_is_well_formed_and_cites_the_same_page(q1):
    block = q1["proposed_rows_for_the_NEXT_dated_snapshot"]
    assert block["rows"], "a proposal with no rows is not a proposal"
    for row in block["rows"]:
        assert row["source_url"] == q1["recorded_row"]["source_url"], (
            f"{row['rule_id']} cites a different page than the row it "
            f"is meant to scope")
        assert row["confidence"] == "OFFICIAL"
        assert row["value_kind"] == "scalar"
        assert isinstance(row["verbatim_quote"], str)
        assert row["verbatim_quote"].strip()
        assert row["doc_last_updated"] is None, (
            f"{row['rule_id']} asserts a doc_last_updated this lane did "
            f"not read; an unread stamp is an invented one")


def test_the_rules_owner_is_named_and_is_not_this_lane(q1):
    block = q1["proposed_rows_for_the_NEXT_dated_snapshot"]
    assert "s1-vrchat-rules" in block["who_applies"]
    assert "NEW dated snapshot" in block["how_to_apply"]


# ----------------------------------------------------- ruling discipline

def test_the_ruling_is_one_of_the_permitted_answers(q1):
    assert q1["ruling"] in RULINGS


def test_a_ruling_that_is_not_unresolved_must_rest_on_a_live_read(q1):
    """UNRESOLVED is a legitimate outcome. STRONG or NARROW is not,
    unless the network was actually reached — a confident ruling from
    the repo alone is exactly what G7 declined to make."""
    if q1["ruling"] == "UNRESOLVED":
        return
    assert q1["live_read"]["reached_network"] is True
    assert q1["ruling_basis"] == "LIVE_SOURCE_READ"
    assert q1["live_read"]["url"] == q1["recorded_row"]["source_url"]


def test_the_live_read_does_not_claim_a_stamp_it_did_not_capture(q1):
    read = q1["live_read"]
    assert read["doc_last_updated_recaptured"] is False
    assert "NOT captured" in read["doc_last_updated_note"]


def test_every_live_quote_appears_verbatim_in_the_narrative(q1, narrative):
    """The two artifacts must not drift."""
    flat = _plain(narrative)
    assert q1["live_read"]["quotes"], "a live read with no quotes is not one"
    for quote in q1["live_read"]["quotes"]:
        assert _plain(quote["text"]) in flat, (
            f"live quote {quote['id']} is in the JSON record but not in "
            f"the narrative: {quote['text'][:70]!r}")


def test_the_decisive_permission_sentence_is_recorded(q1):
    """The NARROW ruling stands or falls on this one sentence."""
    texts = [q["text"] for q in q1["live_read"]["quotes"]]
    decisive = [t for t in texts
                if "remove non-essential bones" in t
                and "that's fine" in t
                and "do not change the base structure" in t]
    assert decisive, (
        "the ruling is NARROW but the permission sentence it rests on "
        "is not in the record")


def test_narrow_does_not_license_touching_the_essentials(q1):
    if q1["ruling"] != "NARROW":
        return
    forbidden = " ".join(q1["what_narrow_still_forbids"]).lower()
    for guardrail in ("base structure", "root bone", "essential"):
        assert guardrail in forbidden, (
            f"a NARROW ruling that does not restate the {guardrail!r} "
            f"guardrail is a licence to break avatars")


def test_both_error_directions_are_weighed(q1):
    risk = q1["risk_if_wrong"]
    for key in ("if_narrow_is_wrong", "if_strong_is_wrong"):
        assert isinstance(risk[key], str) and len(risk[key]) > 80, (
            f"{key} must actually weigh the consequence, not gesture at it")


def test_the_unenumerated_edge_is_admitted(q1):
    assert "by example, not by enumeration" in q1["unresolved_edge"]


# --------------------------------------------- the contradiction is real

def test_kairos_strong_claims_are_still_in_kairos_spec(q1):
    """If these have been fixed, the finding is stale and must be
    updated rather than quietly reading as current."""
    spec_text = KAIRO_SPEC.read_text(encoding="utf-8")
    k2_text = (REPO_ROOT / "docs" / "k2"
               / "KAIRO-PRODUCT-SPEC.md").read_text(encoding="utf-8")
    haystack = _plain(spec_text + " " + k2_text)
    for claim in q1["kairo_internal_contradiction"]["strong_claims_in_kairo"]:
        needle = _plain(claim["text"])
        assert needle in haystack, (
            f"the finding quotes a STRONG claim that is no longer in "
            f"{claim['path']}: {claim['text'][:70]!r}")


def test_nix_still_decimates_its_bones_on_mobile(q1):
    """The NARROW practice half of the contradiction."""
    spec = json.loads(KAIRO_SPEC.read_text(encoding="utf-8"))
    chains = {c["chain_id"]: c for c in spec["rig"]["auxiliary_chains"]}
    nix = chains["nix_body"]
    assert nix["bone_count_pc"] == 9
    assert nix["bone_count_quest"] == 5
    assert nix["bone_count_quest"] < nix["bone_count_pc"], (
        "Nix no longer sheds bones on mobile, so the contradiction the "
        "finding documents no longer exists")


def test_the_finding_says_which_claim_must_give(q1):
    verdict = q1["kairo_internal_contradiction"]["which_claim_must_give"]
    assert verdict.startswith("THE STRONG CLAIM")


def test_this_lane_did_not_edit_the_files_it_reports_on(q1):
    claim = q1["kairo_internal_contradiction"]["not_edited_by_this_lane"]
    assert "did not touch" in claim
    assert "specs/kairo" in claim and "docs/k2" in claim
