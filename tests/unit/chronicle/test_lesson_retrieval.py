"""Task-scoped retrieval: general principles cross products; nothing else does.

Gary 2026-09-28: "Return applicable general lessons plus the active avatar's
history, filtered by region and production stage." "Ambiguous or
unclassified lessons remain local." Verdict-shaped and avatar-specific rows
never cross products.

Two products in a private tmp repository (`conftest.make_authority_repo`):
a lord-z-like chronicle (A) and the SYNTHETIC `synthetic-biped` (B), each
with its own chronicle. Every A row carries origin-only detail -- a subject
sha256, an evidence path, a measurement, a rule sentence -- and each test
asserts those SPECIFIC tokens never reach B.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.chronicle import retrieval as R
from factory.chronicle.event import build
from factory.chronicle.writer import Chronicle
from tests.unit.chronicle.conftest import make_authority_repo
from tests.unit.chronicle.test_active_project import (
    LZ, SYNTH, add_lord_z_package, add_synthetic)

SHA_A = "ab12cd34ef56" + "0" * 52
EVIDENCE_A = "docs/r14/evidence/origin-only/FINDINGS.md"
NUMBER_A = "63.7 mm"
RULE_A = "ORIGIN RULE SENTENCE that names the origin rig"
HEADLINE_A = "ORIGIN HEADLINE with its own figures"

GENERAL_PRINCIPLE = "Name the centre before quoting a radius."
MIXED_PRINCIPLE = "Compare the thing under test with the thing certified."
HANDS_PRINCIPLE = "A landmark that cannot be extracted must raise."


def _lesson(repo, avatar, key, **extra):
    body = {"headline": f"{HEADLINE_A} {NUMBER_A} [{key}]",
            "the_general_rule": f"{RULE_A} {NUMBER_A} [{key}]",
            "evidence_path": EVIDENCE_A, "scope": "origin scope",
            "gary_verdict_effect": "NONE"}
    body.update(extra)
    event = build(avatar_id=avatar, event_type="lesson_retained",
                  actor_type=body.pop("actor_type", "lead"),
                  status="REPORTED", logical_key=key,
                  subject={"path": "builds/origin.blend", "sha256": SHA_A},
                  **body)
    return Chronicle(repo, avatar).append_event(event)[0]


def _entry(row, kind, principle="", confidence="clear", regions=("any",),
           stages=("any",), product=LZ):
    return {"event_id": row["event_id"], "product": product,
            "seq": row["seq"], "kind": kind,
            "reusable_principle": principle,
            "applies_to": {"regions": list(regions), "stages": list(stages)},
            "confidence": confidence}


@pytest.fixture
def world(tmp_path):
    repo = make_authority_repo(tmp_path / "repo")
    add_lord_z_package(repo)
    add_synthetic(repo)
    rows = {
        "general": _lesson(repo, LZ, "a-general"),
        "mixed": _lesson(repo, LZ, "a-mixed"),
        "hands": _lesson(repo, LZ, "a-hands-only"),
        "specific": _lesson(repo, LZ, "a-specific"),
        "unclassified": _lesson(repo, LZ, "a-unclassified"),
        "ambiguous": _lesson(repo, LZ, "a-ambiguous"),
        "unlisted": _lesson(repo, LZ, "a-unlisted"),
        "verdict_payload": _lesson(repo, LZ, "a-verdict-payload",
                                   decision={"verdict": "APPROVE"}),
        "no_principle": _lesson(repo, LZ, "a-no-principle"),
    }
    decided = build(avatar_id=LZ, event_type="decided", actor_type="gary",
                    status="REPORTED", logical_key="a-decided",
                    decision={"verdict": "APPROVE_VISUAL"})
    rows["decided"] = Chronicle(repo, LZ).append_event(decided)[0]
    rows["b_own"] = _lesson(repo, SYNTH, "b-own",
                            headline="B OWN LESSON headline",
                            the_general_rule="B own rule")
    overlay = {"schema": R.OVERLAY_SCHEMA, "lessons": [
        _entry(rows["general"], "general", GENERAL_PRINCIPLE,
               regions=["wrist"], stages=["measurement"]),
        _entry(rows["mixed"], "mixed", MIXED_PRINCIPLE),
        _entry(rows["hands"], "general", HANDS_PRINCIPLE,
               regions=["hands"], stages=["extraction"]),
        _entry(rows["specific"], "avatar_specific", "SPECIFIC PRINCIPLE"),
        _entry(rows["unclassified"], "unclassified", "UNCLASSIFIED PRINCIPLE"),
        _entry(rows["ambiguous"], "general", "AMBIGUOUS PRINCIPLE",
               confidence="ambiguous"),
        _entry(rows["verdict_payload"], "general", "VERDICT PRINCIPLE"),
        _entry(rows["decided"], "general", "DECIDED PRINCIPLE"),
        _entry(rows["no_principle"], "general", ""),
        _entry(rows["b_own"], "avatar_specific", "", product=SYNTH),
    ]}
    path = repo / R.OVERLAY_PATH
    path.write_text(json.dumps(overlay, indent=2), encoding="utf-8")
    return repo, rows


def _ids(items):
    return {i["row"]["event_id"] for i in items}


def _dump(result) -> str:
    doc = dict(result)
    doc["own"] = [{k: v for k, v in o.items() if k != "event"}
                  for o in result["own"]]
    return json.dumps({"general": doc["general"],
                       "brief": R.brief_lines(result)}, default=str)


# --- what crosses -----------------------------------------------------------

def test_a_general_row_crosses_with_its_principle_and_nothing_else(world):
    repo, rows = world
    result = R.retrieve_for(repo, SYNTH)
    assert result["product"] == SYNTH
    crossed = {i["row"]["event_id"]: i for i in result["general"]}
    item = crossed[rows["general"]["event_id"]]
    assert item["principle"] == GENERAL_PRINCIPLE
    assert item["from_product"] == LZ
    assert item["row"] == {"product": LZ, "chronicle": LZ,
                           "seq": rows["general"]["seq"],
                           "event_id": rows["general"]["event_id"]}
    text = _dump(result)
    for token in (SHA_A, SHA_A[:12], EVIDENCE_A, NUMBER_A, RULE_A,
                  HEADLINE_A, "builds/origin.blend"):
        assert token not in text, token


def test_a_mixed_row_carries_the_overlay_principle_not_its_rule(world):
    repo, rows = world
    result = R.retrieve_for(repo, SYNTH)
    item = next(i for i in result["general"]
                if i["row"]["event_id"] == rows["mixed"]["event_id"])
    assert item["kind"] == "mixed"
    assert item["principle"] == MIXED_PRINCIPLE
    assert RULE_A not in json.dumps(item)


@pytest.mark.parametrize("which,reason", [
    ("specific", R.R_AVATAR_SPECIFIC), ("unclassified", R.R_UNCLASSIFIED),
    ("ambiguous", R.R_AMBIGUOUS), ("unlisted", R.R_UNLISTED),
    ("verdict_payload", R.R_VERDICT), ("decided", R.R_VERDICT),
    ("no_principle", R.R_NO_PRINCIPLE)])
def test_rows_that_must_stay_local_never_cross(world, which, reason):
    repo, rows = world
    result = R.retrieve_for(repo, SYNTH)
    event_id = rows[which]["event_id"]
    assert event_id not in _ids(result["general"])
    dropped = {r["event_id"]: r["reason"]
               for r in result["filtered_out"]["rows"]}
    assert dropped[event_id] == reason
    text = _dump(result)
    for principle in ("SPECIFIC PRINCIPLE", "UNCLASSIFIED PRINCIPLE",
                      "AMBIGUOUS PRINCIPLE", "VERDICT PRINCIPLE",
                      "DECIDED PRINCIPLE", "APPROVE"):
        assert principle not in text


def test_a_classification_naming_another_seq_does_not_cross(world):
    repo, rows = world
    overlay = json.loads((repo / R.OVERLAY_PATH).read_text(encoding="utf-8"))
    for entry in overlay["lessons"]:
        if entry["event_id"] == rows["general"]["event_id"]:
            entry["seq"] = entry["seq"] + 100
    result = R.retrieve_for(repo, SYNTH, overlay=overlay)
    assert rows["general"]["event_id"] not in _ids(result["general"])
    assert R.R_MISMATCH in result["filtered_out"]["counts"]


# --- region / stage filtering ----------------------------------------------

def test_region_filter_drops_non_matching_general_rows_and_reports_them(world):
    repo, rows = world
    result = R.retrieve_for(repo, SYNTH, region="wrist")
    got = _ids(result["general"])
    assert rows["general"]["event_id"] in got        # regions [wrist]
    assert rows["mixed"]["event_id"] in got          # regions [any]
    assert rows["hands"]["event_id"] not in got
    dropped = {r["event_id"]: r["reason"]
               for r in result["filtered_out"]["rows"]}
    assert dropped[rows["hands"]["event_id"]] == R.R_REGION
    assert result["filtered_out"]["counts"][R.R_REGION] == 1


def test_stage_filter_drops_non_matching_general_rows_and_reports_them(world):
    repo, rows = world
    result = R.retrieve_for(repo, SYNTH, stage="extraction")
    got = _ids(result["general"])
    assert rows["hands"]["event_id"] in got
    assert rows["mixed"]["event_id"] in got
    assert rows["general"]["event_id"] not in got
    assert result["filtered_out"]["counts"][R.R_STAGE] == 1


def test_no_filter_returns_every_applicable_general_row(world):
    repo, rows = world
    got = _ids(R.retrieve_for(repo, SYNTH)["general"])
    assert got == {rows[k]["event_id"] for k in ("general", "mixed", "hands")}


# --- missing overlay ----------------------------------------------------------

def test_a_missing_overlay_crosses_nothing_and_says_why(world):
    repo, rows = world
    (repo / R.OVERLAY_PATH).unlink()
    result = R.retrieve_for(repo, SYNTH)
    assert result["general"] == []
    assert result["provenance"]["overlay_state"] == "absent"
    assert "absent" in result["provenance"]["overlay_why"]
    assert result["filtered_out"]["counts"][R.R_NO_OVERLAY] >= 9
    brief = "\n".join(R.brief_lines(result))
    assert "absent" in brief
    assert "B OWN LESSON headline" in brief


# --- own history ----------------------------------------------------------------

@pytest.mark.parametrize("kw", [{}, {"region": "wrist"}, {"stage": "rig"},
                                {"region": "tail", "stage": "uv"}])
def test_the_active_products_own_rows_are_always_present(world, kw):
    repo, rows = world
    result = R.retrieve_for(repo, SYNTH, **kw)
    own = {o["event_id"]: o for o in result["own"]}
    assert set(own) == {rows["b_own"]["event_id"]}
    assert own[rows["b_own"]["event_id"]]["overlay_kind"] == "avatar_specific"


def test_the_origin_product_keeps_all_its_own_rows_as_own(world):
    repo, rows = world
    result = R.retrieve_for(repo, LZ)
    own_ids = {o["event_id"] for o in result["own"]}
    lessons = {k for k in rows if k not in ("decided", "b_own")}
    assert own_ids == {rows[k]["event_id"] for k in lessons}
    assert result["general"] == [], "B's only lesson is avatar_specific"
    assert rows["b_own"]["event_id"] in {
        r["event_id"] for r in result["filtered_out"]["rows"]}


# --- the brief ----------------------------------------------------------------------

def test_brief_lists_general_principles_first_then_own(world):
    repo, rows = world
    lines = R.brief_lines(R.retrieve_for(repo, SYNTH, region="wrist"))
    text = "\n".join(lines)
    g = text.index(GENERAL_PRINCIPLE)
    o = text.index("B OWN LESSON headline")
    assert g < o
    assert f"[{LZ}#{rows['general']['seq']}] {GENERAL_PRINCIPLE}" in text
    assert HANDS_PRINCIPLE not in text
    for token in (SHA_A[:12], EVIDENCE_A, NUMBER_A, RULE_A):
        assert token not in text


def test_the_task_digest_moves_when_the_crossing_set_changes(world):
    repo, rows = world
    before = R.task_digest(R.retrieve_for(repo, SYNTH))
    overlay = json.loads((repo / R.OVERLAY_PATH).read_text(encoding="utf-8"))
    for entry in overlay["lessons"]:
        if entry["event_id"] == rows["ambiguous"]["event_id"]:
            entry["confidence"] = "clear"
    (repo / R.OVERLAY_PATH).write_text(json.dumps(overlay), encoding="utf-8")
    after = R.retrieve_for(repo, SYNTH)
    assert rows["ambiguous"]["event_id"] in _ids(after["general"])
    assert R.task_digest(after) != before
