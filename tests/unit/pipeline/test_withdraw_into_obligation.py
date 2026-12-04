"""A legacy inspection finding that was never classified is withdrawn only when a clean, chain-verified inspection of the same views covers the obligation on the candidate."""
import json
from pathlib import Path

import pytest

from factory.avatar import defect_inventory as DI, finish as FIN
from tests.unit.pipeline.test_capture_chain_and_inspection_classes import LIN, _open, _supersede, repo_with, run_of, stub, world
from tools.af import inspect_worker as IW

pytestmark = pytest.mark.record_not_live


def test_an_unclassified_legacy_finding_is_withdrawn_only_by_a_clean_inspection_of_its_views(tmp_path):
    repo = repo_with(tmp_path, obligations=[{"item": "hem", "kind": "appearance", "views": ["front", "side"]}])
    csha, imgs, chain, _ = world(tmp_path)
    _open(tmp_path, "old-1", ["front"])
    _supersede(tmp_path, "old-1", "obligation:hem|appearance")
    row = lambda: next(d for d in DI.inventory(repo, "p", None, csha)["defects"] if d["defect_id"] == "old-1")
    assert row()["status"] != "withdrawn" and any("not honoured" in x for x in row()["ignored"])
    run = run_of(tmp_path, csha, imgs, chain)
    res = IW.inspect(repo, "p", LIN, csha, "hem|appearance", run, imgs, runner=stub({"front": ("CLEAN", "smooth"), "side": ("CLEAN", "smooth")}))
    assert res["covered"]
    assert row()["status"] == "withdrawn" and row()["withdrawn_by"] == "obligation:hem|appearance"
    assert FIN.finish_status(repo, "p", csha)["technical_open"] == []


def test_a_partial_clean_inspection_does_not_withdraw_it(tmp_path):
    repo = repo_with(tmp_path, obligations=[{"item": "hem", "kind": "appearance", "views": ["front", "side"]}])
    csha, imgs, chain, _ = world(tmp_path)
    _open(tmp_path, "old-1", ["front", "side"])
    _supersede(tmp_path, "old-1", "obligation:hem|appearance")
    one = {"front": imgs["front"]}
    run = run_of(tmp_path, csha, one, chain)
    res = IW.inspect(repo, "p", LIN, csha, "hem|appearance", run, one, runner=stub({"front": ("CLEAN", "smooth")}))
    assert not res["covered"]
    assert next(d for d in DI.inventory(repo, "p", None, csha)["defects"] if d["defect_id"] == "old-1")["status"] != "withdrawn"
