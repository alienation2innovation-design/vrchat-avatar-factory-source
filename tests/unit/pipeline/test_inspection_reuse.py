"""Reusing an old inspection's observations needs a validated capture chain and per-finding classification; the old record stays history and is never relabelled."""
import json
from pathlib import Path

import pytest

from factory.avatar import coverage as CV, defect_inventory as DI
from tests.unit.pipeline.test_capture_chain_and_inspection_classes import LIN, repo_with, run_of, stub, world
from tools.af import inspect_worker as IW, inspection_reuse as RU

pytestmark = pytest.mark.record_not_live


def old_doc(tmp, imgs, wrong_sha="b" * 64):
    """An 'old' inspection bound to the wrong hash, with unclassified findings."""
    views = [{"view": "front", "image": {"path": str(imgs["front"]), "sha256": IW.sha(imgs["front"])}, "verdict": "DEFECT", "notes": "jagged edge and a cord",
              "findings": [{"region": "lids", "symptom": "jagged torn edge"}, {"region": "hip", "symptom": "thin gold cord"}]},
             {"view": "side", "image": {"path": str(imgs["side"]), "sha256": IW.sha(imgs["side"])}, "verdict": "CLEAN", "notes": "smooth", "findings": []}]
    doc = {"schema": "af-inspection/1", "product": "p", "lineage": LIN, "candidate_sha256": wrong_sha, "obligation": "hem|appearance", "run_id": "old123", "worker": {"kind": "claude -p"}, "views": views}
    p = Path(tmp) / "old-inspection.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


CLS = {"front": [{"category": "CONFIRMED_DEFECT", "region_id": "lids", "issue_class": "edge_jagged"}, {"category": "HYPOTHESIS", "region_id": "hip", "issue_class": "other"}]}


def setup(tmp):
    repo = repo_with(tmp, obligations=[{"item": "hem", "kind": "appearance", "views": ["front", "side"]}], known_defects={"hem|lids": "named-lid-defect"})
    csha, imgs, chain, f = world(tmp)
    return repo, csha, imgs, chain, f


def test_reuse_validates_the_chain_classifies_each_finding_and_keeps_the_old_record_as_history(tmp_path):
    repo, csha, imgs, chain, _ = setup(tmp_path)
    old = old_doc(tmp_path, imgs)
    before = old.read_bytes()
    res = RU.reuse(repo, "p", LIN, csha, old, run_of(tmp_path, csha, imgs, chain), CLS, "Lead")
    assert res["valid"] and not res["covered"] and res["joined"][0]["defect_id"] == "named-lid-defect" and res["inconclusive"] == []
    new = json.loads(Path(res["document_path"]).read_text())
    assert new["candidate_sha256"] == csha and new["reused_from"]["recorded_candidate_sha256"] == "b" * 64 and "reuse of inspection old123" in new["worker"]["kind"]
    assert {v["view"]: v["verdict"] for v in new["views"]} == {"front": "DEFECT", "side": "CLEAN"}
    assert old.read_bytes() == before
    assert not DI.inventory(repo, "p", None)["defects"]                     # the finding joined the NAMED defect; nothing new was opened


def test_a_hypothesis_only_view_is_inconclusive_and_certifies_nothing(tmp_path):
    repo, csha, imgs, chain, _ = setup(tmp_path)
    cls = {"front": [{"category": "HYPOTHESIS", "region_id": "lids", "issue_class": "other"}, {"category": "CAPTURE_FAILURE", "region_id": "hip", "issue_class": "other"}]}
    res = RU.reuse(repo, "p", LIN, csha, old_doc(tmp_path, imgs), run_of(tmp_path, csha, imgs, chain), cls, "Lead")
    assert res["valid"] and res["inconclusive"] == ["front"] and not res["covered"] and not CV.rows(repo, "p")


@pytest.mark.parametrize("case", ["broken_chain", "missing_classification", "wrong_count", "image_changed", "image_not_in_run", "unknown_category"])
def test_reuse_refuses_what_it_cannot_prove(tmp_path, case):
    repo, csha, imgs, chain, f = setup(tmp_path)
    old = old_doc(tmp_path, imgs)
    cls = json.loads(json.dumps(CLS))
    if case == "broken_chain":
        f["asset"].write_bytes(b"another import")
    if case == "missing_classification":
        cls = {}
    if case == "wrong_count":
        cls = {"front": cls["front"][:1]}
    if case == "unknown_category":
        cls["front"][0]["category"] = "PROBABLY_BAD"
    run = run_of(tmp_path, csha, imgs if case != "image_not_in_run" else {"side": imgs["side"]}, chain)
    if case == "image_changed":
        imgs["front"].write_bytes(b"swapped")
    res = RU.reuse(repo, "p", LIN, csha, old, run, cls, "Lead")
    assert not res["valid"] and res["problems"] and not CV.rows(repo, "p")
