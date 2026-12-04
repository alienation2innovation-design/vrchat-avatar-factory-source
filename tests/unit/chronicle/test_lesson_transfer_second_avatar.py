"""TRANSFER PROOF on the REAL history: a second avatar receives Lord Z's
reusable lessons, and none of Lord Z's measurements, sources or authority.

The fixture is a private tmp repository holding the ACTUAL lord-z and
lord-zyvrax chronicles (78 historical lesson rows), the ACTUAL
classification overlay (`contracts/lessons/lesson-classification.json`),
and the existing SYNTHETIC second product `synthetic-biped`
(tests/unit/chronicle/test_active_project.add_synthetic) with no history
of its own. Nothing here writes to the real repository.

Leakage is tested SPECIFICALLY: the tokens a row itself carries (its
numbers-with-units, hashes, paths, candidate/lineage ids, names --
`overlay.row_specifics` / `leaks_specifics`) must not reach the second
avatar, and a list of named Lord Z evidence tokens is checked by name.
There is no blanket ban on "mm", "PASS" or hex-looking strings, which
general guidance may legitimately contain.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from factory.chronicle import overlay as O
from factory.chronicle import retrieval as TR
from tests.unit.chronicle.conftest import make_authority_repo
from tests.unit.chronicle.test_active_project import SYNTH, add_synthetic

REPO = Path(__file__).resolve().parents[3]
REAL_CHRONICLES = ("chronicle/lord-z", "chronicle/lord-zyvrax")
OVERLAY = "contracts/lessons/lesson-classification.json"
ORIGINS = ["lord-z", "lord-zyvrax"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    repo = make_authority_repo(tmp_path_factory.mktemp("transfer") / "repo")
    for rel in REAL_CHRONICLES:
        shutil.copytree(REPO / rel, repo / rel)
    add_synthetic(repo)
    return repo


@pytest.fixture(scope="module")
def overlay_doc():
    return json.loads((REPO / OVERLAY).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def entries(overlay_doc):
    return TR.normalise_overlay(overlay_doc)


@pytest.fixture(scope="module")
def history(world):
    """event_id -> (product, row) for the real HISTORICAL lesson rows (78:
    the rows that carry no applies_to of their own, the overlay's domain)."""
    return O.historical_rows(world, ORIGINS)


@pytest.fixture(scope="module")
def all_rows(world):
    """event_id -> (product, row) for EVERY real lesson row: history plus
    the rows admitted since 2026-09-28, which classify themselves."""
    from factory.chronicle.writer import Chronicle
    out = {}
    for product in ORIGINS:
        for row in Chronicle(world, product).by_type("lesson_retained"):
            out[row["event_id"]] = (product, row)
    return out


@pytest.fixture(scope="module")
def effective(entries, all_rows):
    """The classification retrieval applies: the overlay for history, the
    row's own applies_to for a new row."""
    out = dict(entries)
    for eid, (_p, row) in all_rows.items():
        if eid not in out:
            sc = O.self_classified(row)
            if sc is not None:
                out[eid] = sc
    return out


@pytest.fixture(scope="module")
def synth(world):
    return TR.retrieve_for(world, SYNTH)


def _ids(result):
    return {g["row"]["event_id"] for g in result["general"]}


def test_the_real_history_is_what_is_tested(history, entries, all_rows):
    assert len(history) >= 78, "history never shrinks"
    assert set(history) == set(entries), "every historical row is classified, and only history"
    new = set(all_rows) - set(history)
    assert all(O.self_classified(all_rows[e][1]) is not None for e in new),         "every row outside the overlay classifies itself"


def test_the_second_avatar_receives_reusable_lessons(synth, effective):
    eligible = {eid for eid, e in effective.items()
                if e["kind"] in ("general", "mixed") and e["confidence"] == "clear"
                and e.get("reusable_principle")}
    got = _ids(synth)
    assert got, "a second avatar with no history must still receive general lessons"
    assert got <= eligible
    assert synth["own"] == []


def test_only_the_principle_and_the_link_cross(synth, effective):
    for g in synth["general"]:
        eid = g["row"]["event_id"]
        assert g["principle"] == " ".join(effective[eid]["reusable_principle"].split())
        assert set(g["row"]) == {"product", "chronicle", "seq", "event_id"}
        dumped = json.dumps(g)
        for forbidden in ("subject", "evidence_path", "the_general_rule",
                          "headline", "enforcement", "sha256"):
            assert f'"{forbidden}"' not in dumped, (eid, forbidden)


def test_no_origin_specific_token_reaches_the_second_avatar(world, synth, all_rows):
    for g in synth["general"]:
        product, row = all_rows[g["row"]["event_id"]]
        leaks = O.leaks_specifics(g["principle"], row, product=product,
                                  repo_root=world)
        assert not leaks, (g["row"], leaks)


def test_named_lord_z_evidence_never_appears(synth):
    text = json.dumps(synth) + "\n" + "\n".join(TR.brief_lines(synth))
    # SPECIFIC tokens from Lord Z's record: candidate hashes, a source hash,
    # a lineage id and measured figures.
    for token in ("e98e90a6", "17149dbf", "05bf7664", "02acd43c", "7f6fdab0",
                  "4dfb9985", "lord-z-replay-r1", "61,162", "-67.6"):
        assert token not in text, token


def test_no_verdict_authority_crosses(synth, all_rows):
    for g in synth["general"]:
        _, row = all_rows[g["row"]["event_id"]]
        assert row.get("event_type") == "lesson_retained"
        assert not TR.is_verdict_shaped(row)
        assert not ({"verdict", "decision", "gate", "approval"} & set(g))


def test_local_rows_stay_local(synth, entries):
    local = {eid for eid, e in entries.items()
             if e["kind"] in ("avatar_specific", "unclassified")
             or e["confidence"] != "clear"}
    assert local, "the overlay holds rows that stay local"
    assert not (_ids(synth) & local)


def test_irrelevant_lessons_are_filtered_by_region_and_stage(world, synth, effective):
    stages = sorted({s for e in effective.values()
                     for s in e["applies_to"]["stages"]} - {"any"})
    assert stages
    narrowed = TR.retrieve_for(world, SYNTH, stage=stages[0])
    assert _ids(narrowed) < _ids(synth), "a stage filter drops some general rows"
    assert narrowed["filtered_out"], "what was dropped, and why, is reported"
    for g in narrowed["general"]:
        st = effective[g["row"]["event_id"]]["applies_to"]["stages"]
        assert stages[0] in st or "any" in st


def test_a_missing_classification_cannot_become_global(world, synth, overlay_doc):
    victim = sorted(_ids(synth))[0]
    doc = copy.deepcopy(overlay_doc)
    body = doc
    for key in ("lessons", "entries", "classifications"):
        if key in doc:
            body = doc[key]
            break
    if isinstance(body, dict):
        body.pop(victim)
    else:
        body[:] = [e for e in body if e.get("event_id") != victim]
    result = TR.retrieve_for(world, SYNTH, overlay=doc)
    assert victim not in _ids(result)
    assert _ids(result) == _ids(synth) - {victim}


def test_an_ambiguous_entry_does_not_cross_even_if_marked_general(world, synth, overlay_doc):
    victim = sorted(_ids(synth))[0]
    doc = copy.deepcopy(overlay_doc)
    entries = TR.normalise_overlay(doc)
    entries[victim] = dict(entries[victim], confidence="ambiguous")
    result = TR.retrieve_for(world, SYNTH, overlay=entries)
    assert victim not in _ids(result)


@pytest.mark.parametrize("kind", ["avatar_specific", "unclassified"])
def test_a_local_kind_does_not_cross_even_with_a_principle(world, synth, overlay_doc, kind):
    # the sharp case: the entry still HAS a principle, only its kind says
    # local -- so the kind check, not an empty principle, must stop it
    victim = sorted(_ids(synth))[0]
    entries = TR.normalise_overlay(copy.deepcopy(overlay_doc))
    entries[victim] = dict(entries[victim], kind=kind)
    result = TR.retrieve_for(world, SYNTH, overlay=entries)
    assert victim not in _ids(result)


def test_the_origin_keeps_its_whole_history(world, all_rows):
    lz = TR.retrieve_for(world, "lord-z")
    assert len(lz["own"]) == len(all_rows)
    assert lz["general"] == [], "an avatar's own lessons are OWN, not 'from another product'"


def test_a_new_row_crosses_by_its_own_applies_to_and_only_its_rule(synth, all_rows, entries):
    """Admitted 2026-09-28 with applies_to {kind: general}: it crosses with
    its general rule as the principle, and nothing else of the row."""
    new = {eid for eid in all_rows if eid not in entries}
    assert new, "rows admitted after the overlay exist"
    crossed = {g["row"]["event_id"]: g for g in synth["general"]} 
    general_new = {e for e in new if (all_rows[e][1].get("applies_to") or {}).get("kind") == "general"}
    assert general_new & set(crossed)
    for e in general_new & set(crossed):
        assert crossed[e]["principle"] == " ".join(all_rows[e][1]["the_general_rule"].split())
