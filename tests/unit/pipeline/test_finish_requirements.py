"""Requirements are append-only: a re-open can add or tighten, never loosen, drop the visual review, drop references/views or flip the kind, unless an amendment's authority_ref RESOLVES against a recorded ruling.
Every case appends the weakening to the real store layout in a tmp repo and reads the DERIVED inventory (a record that would have fooled the old reader)."""
import json
from pathlib import Path

import pytest

from factory.avatar import defect_inventory as DI, requirements as RQ
from tests.unit.pipeline.test_finish_loop import A, B, LIN, _close, _event, _view

pytestmark = pytest.mark.record_not_live


def _row(tmp, cand=A, defect="d1"):
    inv = DI.inventory(tmp, "p", LIN, cand)
    return next(d for d in inv["defects"] if d["defect_id"] == defect)


def _crit(**kw):
    c = {"text": "no clip", "metric": "clip_mm", "op": "<=", "value": 1.0}
    c.update(kw)
    return c


def test_a_loosened_threshold_is_not_folded_and_cannot_close(tmp_path):
    _event(tmp_path, "open")
    _event(tmp_path, "open", closure_criterion=_crit(value=50.0))
    _close(tmp_path, measured={"clip_mm": 40.0})
    row = _row(tmp_path)
    assert row["status"] != "closed"
    assert any("amendment rejected" in x and "loosened" in x for x in row["ignored"])
    assert row["closure_criterion"]["value"] == 1.0                      # the requirement in force is still the original


def test_dropping_the_numeric_requirement_or_changing_its_operator_is_rejected(tmp_path):
    _event(tmp_path, "open")
    _event(tmp_path, "open", closure_criterion={"text": "fine"})
    row = _row(tmp_path)
    assert row["closure_criterion"].get("metric") == "clip_mm" and any("removed" in x for x in row["ignored"])


def test_a_numeric_clause_never_replaces_a_visual_review(tmp_path):
    vis = {"text": "matches the reference", "purpose": "appearance", "views": ["front"], "metric": "clip_mm", "op": "<=", "value": 1.0}
    _event(tmp_path, "open", closure_criterion=vis)
    _event(tmp_path, "open", closure_criterion=_crit())                    # numeric only: no views, no purpose
    row = _row(tmp_path)
    assert row["closure_criterion"]["views"] == ["front"]
    assert any("visual review requirement was dropped" in x or "required views dropped" in x for x in row["ignored"])
    _close(tmp_path, measured={"clip_mm": .1})                             # the numbers alone do not close an appearance defect
    assert _row(tmp_path)["status"] != "closed"


def test_dropping_a_reference_file_or_flipping_the_kind_is_rejected(tmp_path):
    _event(tmp_path, "open")
    _event(tmp_path, "open", reference_views=[_view(tmp_path, "other.png", b"x")])
    assert any("reference file" in x for x in _row(tmp_path)["ignored"])
    _event(tmp_path, "open", defect_id="d2")
    _event(tmp_path, "open", defect_id="d2", kind="aesthetic_choice")
    row = _row(tmp_path, defect="d2")
    assert row["kind"] == "technical" and any("kind changed" in x for x in row["ignored"])


def test_tightening_and_added_clauses_are_folded(tmp_path):
    _event(tmp_path, "open")
    _event(tmp_path, "open", closure_criterion=_crit(value=0.5, all_of=[{"metric": "folds", "op": "<=", "value": 3}]))
    row = _row(tmp_path)
    assert row["closure_criterion"]["value"] == 0.5 and not row["ignored"]
    _close(tmp_path, measured={"clip_mm": .4})                              # the added clause has no measurement: not closed
    assert _row(tmp_path)["status"] != "closed"
    _close(tmp_path, measured={"clip_mm": .4, "folds": 2})
    assert _row(tmp_path)["status"] == "closed"


def test_a_citation_string_authorizes_nothing_but_a_resolving_ruling_does(tmp_path):
    _event(tmp_path, "open")
    _event(tmp_path, "open", closure_criterion=_crit(value=50.0), amendment={"authority_ref": "Gary said so"})
    assert _row(tmp_path)["closure_criterion"]["value"] == 1.0
    rul = tmp_path / "avatar-projects" / "p" / "candidate-rulings.json"
    rul.parent.mkdir(parents=True, exist_ok=True)
    rul.write_text(json.dumps({"schema": "af-candidate-rulings/1", "product": "p", "rulings": [{"sha256": "ab" * 32, "ruling": "ACCEPTED", "label": "x"}]}), encoding="utf-8")
    _event(tmp_path, "open", closure_criterion=_crit(value=50.0), amendment={"authority_ref": {"kind": "candidate_ruling", "sha256": "ab" * 32}})
    row = _row(tmp_path)
    assert row["closure_criterion"]["value"] == 50.0                       # a resolving ruling authorizes the amendment (the rejected earlier one stays auditable)
    assert any("amendment rejected" in x for x in row["ignored"])


def test_a_chronicle_decision_must_be_gary_and_name_the_defect(tmp_path):
    ev = {"event_id": "e1", "event_type": "decided", "actor_type": "gary", "headline": "relaxes the d1 clip threshold", "scope": "gown"}
    other = {"event_id": "e2", "event_type": "decided", "actor_type": "lead", "headline": "d1", "scope": "gown"}
    p = tmp_path / "chronicle" / "p" / "events.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("\n".join(json.dumps(x) for x in (ev, other)) + "\n", encoding="utf-8")
    assert RQ.authority_resolves(tmp_path, "p", {"kind": "chronicle_decided", "event_id": "e1"}, "d1", "gown")[0]
    assert not RQ.authority_resolves(tmp_path, "p", {"kind": "chronicle_decided", "event_id": "e2"}, "d1", "gown")[0]       # not Gary
    assert not RQ.authority_resolves(tmp_path, "p", {"kind": "chronicle_decided", "event_id": "e1"}, "zz", "other")[0]      # names neither
    assert not RQ.authority_resolves(tmp_path, "p", {"kind": "chronicle_decided", "event_id": "nope"}, "d1", "gown")[0]
    assert not RQ.authority_resolves(tmp_path, "p", "Gary approved", "d1", "gown")[0]


def test_legacy_open_rows_without_any_chain_read_as_the_root(tmp_path):
    _event(tmp_path, "open")
    row = _row(tmp_path)
    assert row["closure_criterion"]["metric"] == "clip_mm" and not row["ignored"]
