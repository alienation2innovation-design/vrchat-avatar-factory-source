"""A requirement whose views come from different capture runs closes only when the clean inspections TOGETHER examine every required view; a missing view or a defect in any run keeps it open."""
import hashlib
from pathlib import Path

import pytest

from factory.avatar import defect_inventory as DI
from tests.unit.pipeline.test_capture_chain_and_inspection_classes import LIN, repo_with, run_of, stub, world
from tools.af import inspect_worker as IW
from tools.phase import repair_cycle as RC

pytestmark = pytest.mark.record_not_live


def sha(b):
    return hashlib.sha256(b).hexdigest()


def _setup(tmp):
    repo = repo_with(tmp, obligations=[{"item": "a", "kind": "appearance", "views": ["a1", "a2"]}, {"item": "b", "kind": "appearance", "views": ["b1"]}])
    cand = Path(tmp) / "cand-x.bin"
    csha, imgs_a, chain_a, _ = world(tmp, "x", views=("a1", "a2"))
    # a second capture run of the SAME candidate bytes (another capture group)
    _, imgs_b, chain_b, _ = world(tmp, "y", views=("b1",), cand_bytes=(Path(tmp) / "cand-x.bin").read_bytes())
    Path(tmp, "r.png").write_bytes(b"r")
    ref = {"path": "r.png", "sha256": sha(b"r")}
    RC.append_event({"event": "open", "defect_id": "multi-1", "product": "p", "lineage": LIN, "component": "a", "candidate_sha256": csha, "region": "x", "symptom": "s", "kind": "technical", "measured": {}, "hypotheses": [],
                     "owner": "Lead", "dependencies": [], "authority": {"scope": "t", "citation": "c"},
                     "closure_criterion": {"text": "t", "inspection": True, "requires_visual_review": True, "views": ["a1", "a2", "b1"], "obligation": "a|appearance", "obligations": ["a|appearance", "b|appearance"]},
                     "reference_views": [ref], "candidate_views": [ref]}, repo=tmp)
    return repo, csha, (imgs_a, chain_a), (imgs_b, chain_b)


def _inspect(tmp, repo, csha, oid, group, name):
    imgs, chain = group
    run = run_of(tmp, csha, imgs, chain, name)
    res = IW.inspect(repo, "p", LIN, csha, oid, run, imgs, runner=stub({v: ("CLEAN", "clean") for v in imgs}))
    assert res["valid"] and res["covered"], res
    return {"path": res["document_path"], "sha256": IW.sha(res["document_path"])}


def _close(tmp, csha, evidence):
    RC.append_event({"event": "closure", "defect_id": "multi-1", "product": "p", "lineage": LIN, "component": "a", "candidate_sha256": csha,
                     "closure": {"product": "p", "evidence": evidence, "measured": {"inspection_clean": 1}}}, repo=tmp)
    return next(d for d in DI.inventory(tmp, "p", LIN, csha)["defects"] if d["defect_id"] == "multi-1")


def test_two_clean_runs_together_close_it_and_one_run_alone_does_not(tmp_path):
    repo, csha, ga, gb = _setup(tmp_path)
    ea = _inspect(tmp_path, repo, csha, "a|appearance", ga, "ra")
    assert _close(tmp_path, csha, [ea])["status"] != "closed"
    eb = _inspect(tmp_path, repo, csha, "b|appearance", gb, "rb")
    row = _close(tmp_path, csha, [ea, eb])
    assert row["status"] == "closed", row["ignored"]
