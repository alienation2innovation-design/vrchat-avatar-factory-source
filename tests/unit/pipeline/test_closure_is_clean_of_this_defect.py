"""A view that shows ANOTHER tracked defect does not block the closure of this one; a finding that belongs to this defect does; INCONCLUSIVE never passes."""
import hashlib
from pathlib import Path

import pytest

from factory.avatar import coverage as CV, defect_inventory as DI
from tests.unit.pipeline.test_capture_chain_and_inspection_classes import LIN, repo_with, run_of, stub, world
from tools.af import inspect_worker as IW
from tools.phase import repair_cycle as RC

pytestmark = pytest.mark.record_not_live


def _defect(tmp, did, csha):
    Path(tmp, "r.png").write_bytes(b"r")
    ref = {"path": "r.png", "sha256": hashlib.sha256(b"r").hexdigest()}
    RC.append_event({"event": "open", "defect_id": did, "product": "p", "lineage": LIN, "component": "m", "candidate_sha256": csha, "region": "x", "symptom": "s", "kind": "technical", "measured": {}, "hypotheses": [],
                     "owner": "Lead", "dependencies": [], "authority": {"scope": "t", "citation": "c"},
                     "closure_criterion": {"text": "t", "inspection": True, "requires_visual_review": True, "views": ["mouth"], "obligation": "m|appearance"}, "reference_views": [ref], "candidate_views": [ref]}, repo=tmp)


def _run(tmp, finding):
    repo = repo_with(tmp, obligations=[{"item": "m", "kind": "appearance", "views": ["mouth"]}], known_defects={"m|tongue": "tongue-defect", "m|interior": "interior-defect"})
    csha, imgs, chain, _ = world(tmp, views=("mouth",))
    for d in ("tongue-defect", "interior-defect"):
        _defect(tmp, d, csha)
    res = IW.inspect(repo, "p", LIN, csha, "m|appearance", run_of(tmp, csha, imgs, chain), imgs, runner=stub({"mouth": ("DEFECT", "x", [finding])}))
    assert res["valid"]
    ev = {"path": res["document_path"], "sha256": IW.sha(res["document_path"])}
    out = {}
    for d in ("tongue-defect", "interior-defect"):
        RC.append_event({"event": "closure", "defect_id": d, "product": "p", "lineage": LIN, "component": "m", "candidate_sha256": csha, "closure": {"product": "p", "evidence": [ev], "measured": {"inspection_clean": 1}}}, repo=tmp)
        out[d] = next(x for x in DI.inventory(tmp, "p", LIN, csha)["defects"] if x["defect_id"] == d)["status"]
    return out


def test_a_finding_of_another_defect_does_not_block_this_closure_but_its_own_defect_stays_open(tmp_path):
    st = _run(tmp_path, {"category": "CONFIRMED_DEFECT", "region_id": "interior", "issue_class": "fold", "symptom": "starburst"})
    assert st == {"tongue-defect": "closed", "interior-defect": "open"} or (st["tongue-defect"] == "closed" and st["interior-defect"] != "closed")


def test_an_unattributed_finding_blocks_every_defect_and_a_legacy_defect_needs_a_clean_view(tmp_path):
    st = _run(tmp_path, {"category": "CONFIRMED_DEFECT", "region_id": "somewhere-else", "issue_class": "fold", "symptom": "unmapped"})
    assert st["tongue-defect"] != "closed" and st["interior-defect"] != "closed"


def test_an_inconclusive_view_closes_neither(tmp_path):
    repo = repo_with(tmp_path, obligations=[{"item": "m", "kind": "appearance", "views": ["mouth"]}], known_defects={"m|tongue": "tongue-defect"})
    csha, imgs, chain, _ = world(tmp_path, views=("mouth",))
    _defect(tmp_path, "tongue-defect", csha)
    res = IW.inspect(repo, "p", LIN, csha, "m|appearance", run_of(tmp_path, csha, imgs, chain), imgs, runner=stub({"mouth": ("INCONCLUSIVE", "too small", [{"category": "CAPTURE_FAILURE", "symptom": "recapture"}])}))
    ev = {"path": res["document_path"], "sha256": IW.sha(res["document_path"])}
    RC.append_event({"event": "closure", "defect_id": "tongue-defect", "product": "p", "lineage": LIN, "component": "m", "candidate_sha256": csha, "closure": {"product": "p", "evidence": [ev], "measured": {"inspection_clean": 1}}}, repo=tmp_path)
    assert next(x for x in DI.inventory(tmp_path, "p", LIN, csha)["defects"] if x["defect_id"] == "tongue-defect")["status"] != "closed"


def test_an_inspection_only_defect_without_references_closes_on_clean_documents_but_declared_missing_references_still_refuse(tmp_path):
    repo = repo_with(tmp_path, obligations=[{"item": "m", "kind": "appearance", "views": ["mouth"]}], known_defects={"m|tongue": "tongue-defect"})
    csha, imgs, chain, _ = world(tmp_path, views=("mouth",))
    Path(tmp_path, "cv.png").write_bytes(b"cv")
    cv = {"path": "cv.png", "sha256": hashlib.sha256(b"cv").hexdigest()}
    # no reference_views at all (a candidate view only): a technical inspection-only criterion
    RC.append_event({"event": "open", "defect_id": "no-ref", "product": "p", "lineage": LIN, "component": "m", "candidate_sha256": csha, "region": "x", "symptom": "s", "kind": "technical", "measured": {}, "hypotheses": [],
                     "owner": "Lead", "dependencies": [], "authority": {"scope": "t", "citation": "c"},
                     "closure_criterion": {"text": "t", "inspection": True, "requires_visual_review": True, "views": ["mouth"], "obligation": "m|appearance"}, "reference_views": [], "candidate_views": [cv]}, repo=tmp_path)
    # declared references that go missing AFTER the record was opened (the validator refuses a missing file at write time)
    Path(tmp_path, "gone.png").write_bytes(b"gone")
    RC.append_event({"event": "open", "defect_id": "lost-ref", "product": "p", "lineage": LIN, "component": "m", "candidate_sha256": csha, "region": "x", "symptom": "s", "kind": "technical", "measured": {}, "hypotheses": [],
                     "owner": "Lead", "dependencies": [], "authority": {"scope": "t", "citation": "c"},
                     "closure_criterion": {"text": "t", "inspection": True, "requires_visual_review": True, "views": ["mouth"], "obligation": "m|appearance"},
                     "reference_views": [{"path": "gone.png", "sha256": hashlib.sha256(b"gone").hexdigest()}], "candidate_views": [cv]}, repo=tmp_path)
    Path(tmp_path, "gone.png").unlink()
    res = IW.inspect(repo, "p", LIN, csha, "m|appearance", run_of(tmp_path, csha, imgs, chain), imgs, runner=stub({"mouth": ("CLEAN", "fine", [])}))
    ev = {"path": res["document_path"], "sha256": IW.sha(res["document_path"])}
    out = {}
    for d in ("no-ref", "lost-ref"):
        RC.append_event({"event": "closure", "defect_id": d, "product": "p", "lineage": LIN, "component": "m", "candidate_sha256": csha, "closure": {"product": "p", "evidence": [ev], "measured": {"inspection_clean": 1}}}, repo=tmp_path)
        out[d] = next(x for x in DI.inventory(tmp_path, "p", LIN, csha)["defects"] if x["defect_id"] == d)["status"]
    assert out["no-ref"] == "closed" and out["lost-ref"] != "closed"
