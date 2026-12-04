"""The lesson classification overlay: principles cross, specifics stay local.

Gary 2026-09-28: "Separate transferable principles from avatar-specific
evidence ... Mixed lessons need an explicit reusable principle linked to
the original event -- not merely a GENERAL tag on text containing Lord Z
measurements ... Ambiguous or unclassified lessons remain local." And:
"do not rewrite historical events".
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.chronicle import overlay as O
from factory.chronicle.writer import Chronicle

REPO = Path(__file__).resolve().parents[3]
DOC_PATH = REPO / O.CLASSIFICATION_PATH
PRODUCTS = ("lord-z", "lord-zyvrax")


@pytest.fixture(scope="module")
def live():
    return O.load(REPO)


@pytest.fixture(scope="module")
def doc():
    return json.loads(DOC_PATH.read_text(encoding="utf-8"))


def _write(tmp_path, doc):
    path = tmp_path / "lesson-classification.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _all_rows():
    return [r for p in PRODUCTS
            for r in Chronicle(REPO, p).by_type("lesson_retained")]


# --- the live classification ----------------------------------------

def test_every_historical_lesson_row_has_exactly_one_entry(live, doc):
    # history = the rows without their own applies_to; a row admitted since
    # 2026-09-28 classifies itself (overlay.self_classified)
    rows = [r for r in _all_rows() if O.self_classified(r) is None]
    assert len(rows) == 78
    ids = [e["event_id"] for e in doc["lessons"]]
    assert len(ids) == len(set(ids)) == 78
    assert set(ids) == {r["event_id"] for r in rows}


def test_every_entry_links_back_to_its_original_event(live):
    for eid, entry in live["by_id"].items():
        product, row = live["rows"][eid]
        assert entry["links"] == {"event_id": eid, "product": product,
                                  "seq": row["seq"]}


def test_no_general_or_mixed_principle_leaks_its_rows_specifics(live):
    checked = 0
    for eid, entry in live["by_id"].items():
        if entry["kind"] not in O.CROSSING_KINDS:
            continue
        product, row = live["rows"][eid]
        assert O.leaks_specifics(entry["reusable_principle"], row,
                                 product=product, repo_root=REPO) == [], eid
        checked += 1
    assert checked >= 60


def test_a_principle_exists_exactly_where_something_may_cross(live):
    for entry in live["by_id"].values():
        if entry["kind"] in O.CROSSING_KINDS:
            assert entry["reusable_principle"].strip()
            assert entry["confidence"] == O.CLEAR
        else:
            assert entry["reusable_principle"] is None


def test_every_ambiguous_live_entry_is_unclassified(live):
    ambiguous = [e for e in live["by_id"].values()
                 if e["confidence"] == O.AMBIGUOUS]
    assert ambiguous
    assert {e["kind"] for e in ambiguous} == {O.UNCLASSIFIED}


def test_general_rows_return_only_clear_general_or_mixed(live):
    rows = _all_rows()
    pairs = O.general_rows(live, rows)
    kinds = {(live["by_id"].get(r["event_id"]) or O.self_classified(r))["kind"] for r, _ in pairs}
    assert kinds <= set(O.CROSSING_KINDS)
    crossing = {r["event_id"] for r, _ in pairs}
    for eid, entry in live["by_id"].items():
        if entry["kind"] in (O.AVATAR_SPECIFIC, O.UNCLASSIFIED):
            assert eid not in crossing
    # the principle crosses: for HISTORY the overlay's principle, never the
    # row's own rule text; a row admitted with applies_to {kind: general}
    # declared its rule general at admission, so its rule IS its principle
    for row, principle in pairs:
        entry = live["by_id"].get(row["event_id"])
        if entry is not None:
            assert principle == entry["reusable_principle"]
        else:
            assert principle == O.self_classified(row)["reusable_principle"]


def test_the_vocabulary_matches_the_live_region_and_stage_sources(doc):
    project = json.loads((REPO / "avatar-projects/lord-z/PROJECT.json")
                         .read_text(encoding="utf-8"))
    workflow = json.loads((REPO / "contracts/pipeline/region-item-workflow.json")
                          .read_text(encoding="utf-8"))
    assert set(doc["vocabulary"]["regions"]) == {
        w["region"] for w in project["writers"].values()}
    assert doc["vocabulary"]["stages"] == [n["node_id"]
                                           for n in workflow["nodes"]]


def test_zyvrax_lineage_only_rows_are_never_general(live):
    transfer = json.loads((REPO / "contracts/lessons/lord-z-lesson-transfer.json")
                          .read_text(encoding="utf-8"))
    for row in transfer["lessons"]:
        if row["transfer"] == "LINEAGE_ONLY":
            assert live["by_id"][row["event_id"]]["kind"] == O.AVATAR_SPECIFIC


# --- refusals --------------------------------------------------------

def test_an_ambiguous_entry_cannot_be_general(tmp_path, doc):
    bad = copy.deepcopy(doc)
    entry = next(e for e in bad["lessons"] if e["kind"] == O.GENERAL)
    entry["confidence"] = O.AMBIGUOUS
    with pytest.raises(O.OverlayError, match="ambiguous lesson must be"):
        O.load(REPO, path=_write(tmp_path, bad))


def test_an_unknown_event_id_is_refused(tmp_path, doc):
    bad = copy.deepcopy(doc)
    extra = copy.deepcopy(bad["lessons"][0])
    extra["event_id"] = "00000000-0000-5000-8000-000000000000"
    extra["links"]["event_id"] = extra["event_id"]
    bad["lessons"].append(extra)
    with pytest.raises(O.OverlayError, match="not a lesson_retained row"):
        O.load(REPO, path=_write(tmp_path, bad))


def test_a_duplicate_event_id_is_refused(tmp_path, doc):
    bad = copy.deepcopy(doc)
    bad["lessons"].append(copy.deepcopy(bad["lessons"][0]))
    with pytest.raises(O.OverlayError, match="duplicate event_id"):
        O.load(REPO, path=_write(tmp_path, bad))


def test_a_general_tag_on_text_carrying_the_rows_numbers_is_refused(tmp_path, doc):
    """The exact failure Gary named: GENERAL on text with Lord Z figures."""
    bad = copy.deepcopy(doc)
    rows = {r["event_id"]: r for r in _all_rows()}
    entry = next(e for e in bad["lessons"]
                 if e["product"] == "lord-z" and e["seq"] == 22)
    entry["kind"] = O.GENERAL
    entry["reusable_principle"] = rows[entry["event_id"]]["the_general_rule"] \
        + " The Lord Z wrist swelled 63.7 mm."
    with pytest.raises(O.OverlayError, match="leaks"):
        O.load(REPO, path=_write(tmp_path, bad))


SHA = hashlib.sha256(b"synthetic subject").hexdigest()


def _synthetic():
    row = {"event_id": "11111111-1111-5111-8111-111111111111", "seq": 5,
           "event_type": "lesson_retained", "logical_key": "lesson:x:y",
           "headline": "FALSE GREEN -- candidate 3fa9c2e1 passed at 12.5 mm",
           "the_general_rule": "count what you protect",
           "subject": {"path": "docs/evidence/synthetic-subject.json",
                       "sha256": SHA}}
    entry = {"event_id": row["event_id"], "product": "synthetic-biped",
             "seq": 5, "kind": O.MIXED,
             "reusable_principle": "A preservation check counts what it protects.",
             "specifics_retained_locally": ["12.5 mm"],
             "applies_to": {"regions": ["any"], "stages": ["any"]},
             "links": {"event_id": row["event_id"],
                       "product": "synthetic-biped", "seq": 5},
             "classified_by": "lead", "classified_utc": "2026-09-28",
             "confidence": O.CLEAR}
    doc = {"schema": O.SCHEMA, "products": ["synthetic-biped"],
           "vocabulary": {"regions": [], "stages": []}, "lessons": [entry]}
    return row, entry, doc


def test_the_synthetic_fixture_loads_clean(tmp_path):
    row, _, doc = _synthetic()
    ov = O.load(tmp_path, path=_write(tmp_path, doc),
                rows={row["event_id"]: ("synthetic-biped", row)})
    assert O.general_rows(ov, [row]) == [
        (row, "A preservation check counts what it protects.")]


@pytest.mark.parametrize("principle, klass", [
    (f"Bind the subject by {SHA}.", "hash"),
    (f"Bind the subject by {SHA[:12]}.", "hash"),
    ("Refuse candidate 3fa9c2e1 as a template.", "hash"),
    ("Keep the gap under 12.5 mm.", "number"),
    ("Read builds/_work/anything/registration.json first.", "path"),
    ("Compare with synthetic-subject.json.", "path"),
    ("Every synthetic-biped rule binds.", "identity"),
])
def test_a_principle_carrying_a_specific_is_refused(tmp_path, principle, klass):
    row, entry, doc = _synthetic()
    entry["reusable_principle"] = principle
    assert klass in {k for k, _ in O.leaks_specifics(
        principle, row, product="synthetic-biped", repo_root=tmp_path)}
    with pytest.raises(O.OverlayError, match="leaks"):
        O.load(tmp_path, path=_write(tmp_path, doc),
               rows={row["event_id"]: ("synthetic-biped", row)})


def test_a_general_word_is_not_a_leak():
    """Not blanket bans: 'mm' and 'PASS' are words; this row's 12.5 is not."""
    row, _, _ = _synthetic()
    assert O.leaks_specifics(
        "A gap in mm that reads PASS is still checked against the frame.",
        row, product="synthetic-biped") == []


def test_a_64_hex_digest_is_refused_even_if_the_row_never_named_it():
    row, _, _ = _synthetic()
    other = hashlib.sha256(b"other").hexdigest()
    assert ("hash", other) in O.leaks_specifics(f"bind {other}", row)


def test_a_mixed_entry_without_a_principle_is_refused(tmp_path):
    row, entry, doc = _synthetic()
    entry["reusable_principle"] = None
    with pytest.raises(O.OverlayError, match="needs a reusable_principle"):
        O.load(tmp_path, path=_write(tmp_path, doc),
               rows={row["event_id"]: ("synthetic-biped", row)})


def test_an_avatar_specific_entry_carries_no_principle(tmp_path):
    row, entry, doc = _synthetic()
    entry["kind"] = O.AVATAR_SPECIFIC
    with pytest.raises(O.OverlayError, match="carries no reusable_principle"):
        O.load(tmp_path, path=_write(tmp_path, doc),
               rows={row["event_id"]: ("synthetic-biped", row)})


# --- coverage --------------------------------------------------------

def test_coverage_report_lists_a_deliberately_missing_id(tmp_path, doc):
    trimmed = copy.deepcopy(doc)
    dropped = trimmed["lessons"].pop(5)
    ov = O.load(REPO, path=_write(tmp_path, trimmed))
    report = O.coverage_report(_all_rows(), ov)
    assert [m["event_id"] for m in report["missing"]] == [dropped["event_id"]]
    assert O.classification_for(dropped["event_id"], ov) is None
    # a missing lesson stays local
    assert dropped["event_id"] not in {
        r["event_id"] for r, _ in O.general_rows(ov, _all_rows())}


def test_live_coverage_has_nothing_missing_and_names_the_unclassified(live):
    rows = _all_rows()
    report = O.coverage_report(rows, live)
    assert report["missing"] == []
    assert sum(report["counts"].values()) == len(rows)
    assert len(report["self_classified"]) == sum(1 for r in rows if O.self_classified(r) is not None)
    assert len(report["unclassified"]) == report["counts"][O.UNCLASSIFIED]


# --- read view only --------------------------------------------------

def test_loading_the_overlay_leaves_both_chronicles_byte_identical():
    before = {p: (REPO / "chronicle" / p / "events.jsonl").read_bytes()
              for p in PRODUCTS}
    O.load(REPO)
    O.coverage_report(_all_rows(), O.load(REPO))
    after = {p: (REPO / "chronicle" / p / "events.jsonl").read_bytes()
             for p in PRODUCTS}
    assert before == after


def test_the_overlay_module_never_appends_or_writes():
    tree = ast.parse(Path(O.__file__).read_text(encoding="utf-8"))
    called = {n.func.attr for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert "append_event" not in called
    assert "write_text" not in called and "write_bytes" not in called
