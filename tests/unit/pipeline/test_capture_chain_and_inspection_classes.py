"""The capture must PROVE its relationship to the candidate (candidate -> export -> import -> capture); a cropped or inadequate capture is INCONCLUSIVE (certifies nothing, creates no repair);
hypotheses / intended design / capture failures never become defects; the same observation keeps one stable defect identity; a mistakenly recorded inspection defect is withdrawn only in favour
of a replacement that keeps its requirement."""
import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from factory.avatar import capture_chain as CC, coverage as CV, defect_inventory as DI, finish as FIN
from tools.af import inspect_worker as IW
from tools.phase import repair_cycle as RC

pytestmark = pytest.mark.record_not_live
LIN = "p/line"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def world(tmp, tag="a", views=("front", "side"), cand_bytes=None):
    """A real candidate -> export -> import -> capture chain on disk, with real hashes."""
    tmp = Path(tmp)
    cand = tmp / ("cand-%s.bin" % tag)
    cand.write_bytes(cand_bytes or ("candidate %s" % tag).encode())
    csha = sha(cand.read_bytes())
    fbx = tmp / ("export-%s.fbx" % tag)
    fbx.write_bytes(("fbx of %s" % tag).encode())
    rep = tmp / ("test-report-%s.json" % tag)
    rep.write_text(json.dumps({"provenance_binding": {"candidate_blend": {"sha256": csha}, "fbx": {"path": str(fbx), "sha256": sha(fbx.read_bytes())}}}), encoding="utf-8")
    proj = tmp / ("unity-%s" % tag)
    asset = proj / "Assets" / "Model" / "m.fbx"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(fbx.read_bytes())
    time.sleep(0.05)
    caps = tmp / ("caps-%s" % tag)
    caps.mkdir()
    imgs = {}
    for v in views:
        p = caps / ("%s.png" % v)
        p.write_bytes(("image %s %s" % (tag, v)).encode())
        imgs[v] = p
    done = caps / "DONE.json"
    done.write_text(json.dumps({"status": "COMPLETED", "project": str(proj).replace("\\", "/")}), encoding="utf-8")
    chain = {"candidate": {"path": str(cand)}, "build_report": str(rep), "import": {"project": str(proj), "asset": "Assets/Model/m.fbx"}, "unity_run": str(done)}
    return csha, imgs, chain, {"cand": cand, "fbx": fbx, "rep": rep, "asset": asset, "done": done, "proj": proj}


def run_of(tmp, csha, imgs, chain, name="run"):
    r = IW.write_capture_run(tmp, Path(tmp) / ("%s.json" % name), csha, list(imgs.values()), "test capture", chain=chain)
    return r["path"]


def repo_with(tmp, **cov):
    p = Path(tmp) / "avatar-projects" / "p"
    (p / "ship").mkdir(parents=True, exist_ok=True)
    (p / "coverage.json").write_text(json.dumps({"require_build": False, **cov}), encoding="utf-8")
    return Path(tmp)


def stub(table):
    def runner(text, dirs):
        out = []
        for line in text.splitlines():
            ls = line.strip()
            for v, spec in table.items():
                if ls.startswith("%s = " % v):
                    out.append({"view": v, "image_sha256": ls.split("sha256 ")[1].rstrip(")"), "verdict": spec[0], "notes": spec[1], "findings": spec[2] if len(spec) > 2 else []})
        return json.dumps({"views": out})
    return runner


# ---- the chain ------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_proven_chain_verifies(tmp_path):
    csha, imgs, chain, _ = world(tmp_path)
    ok, why = CC.verify(tmp_path, json.loads(Path(run_of(tmp_path, csha, imgs, chain)).read_text()), csha)
    assert ok, why


def test_a_bare_candidate_hash_is_not_a_relationship(tmp_path):
    csha, imgs, _, _ = world(tmp_path)
    ok, why = CC.verify(tmp_path, json.loads(Path(run_of(tmp_path, csha, imgs, None)).read_text()), csha)
    assert not ok and "no candidate->export" in why[0]


def test_an_old_capture_relabelled_to_another_candidate_is_rejected(tmp_path):
    old_sha, imgs, chain, _ = world(tmp_path, "old")
    new_sha, _, _, _ = world(tmp_path, "new")
    rec = json.loads(Path(run_of(tmp_path, old_sha, imgs, chain)).read_text())
    rec["candidate_sha256"] = new_sha                                       # the caller simply claims the new candidate for the old images and chain
    ok, why = CC.verify(tmp_path, rec, new_sha)
    assert not ok and any("does not hash" in x for x in why)
    # even with the NEW candidate file substituted into the chain, the old build report and import still describe the old build
    rec2 = dict(rec, chain=dict(chain, candidate={"path": str(tmp_path / "cand-new.bin")}))
    ok, why = CC.verify(tmp_path, rec2, new_sha)
    assert not ok and any("built from another candidate" in x for x in why)


@pytest.mark.parametrize("breakage", ["asset_differs", "image_older_than_import", "other_project", "image_tampered", "no_unity_run", "export_changed"])
def test_each_break_in_the_chain_is_caught(tmp_path, breakage):
    csha, imgs, chain, f = world(tmp_path)
    if breakage == "asset_differs":
        f["asset"].write_bytes(b"a different file was imported")
    if breakage == "image_older_than_import":
        old = time.time() - 3600
        for p in imgs.values():
            os.utime(p, (old, old))
    if breakage == "other_project":
        f["done"].write_text(json.dumps({"status": "COMPLETED", "project": str(tmp_path / "somewhere-else")}), encoding="utf-8")
    if breakage == "no_unity_run":
        f["done"].write_text(json.dumps({"status": "FAILED", "project": str(f["proj"])}), encoding="utf-8")
    if breakage == "export_changed":
        f["fbx"].write_bytes(b"changed after the report")
    run = run_of(tmp_path, csha, imgs, chain)
    if breakage == "image_tampered":
        next(iter(imgs.values())).write_bytes(b"swapped")
    ok, why = CC.verify(tmp_path, json.loads(Path(run).read_text()), csha)
    assert not ok, why


def test_inspection_refuses_an_unproven_capture_before_calling_the_worker(tmp_path):
    repo = repo_with(tmp_path)
    csha, imgs, chain, f = world(tmp_path)
    f["asset"].write_bytes(b"other")
    run = run_of(tmp_path, csha, imgs, chain)
    called = []

    def runner(text, dirs):
        called.append(1)
        return "{}"
    res = IW.inspect(repo, "p", LIN, csha, "hem|appearance", run, imgs, runner=runner)
    assert not res["valid"] and not called and any("capture chain" in x for x in res["problems"]) and not CV.rows(repo, "p")


# ---- verdict classes ------------------------------------------------------------------------------------------------------------------------------------------------------
def go(tmp, table, views=("front", "side"), **cov):
    repo = repo_with(tmp, obligations=[{"item": "hem", "kind": "appearance", "views": list(views)}], **cov)
    csha, imgs, chain, _ = world(tmp, views=views)
    run = run_of(tmp, csha, imgs, chain)
    return repo, csha, IW.inspect(repo, "p", LIN, csha, "hem|appearance", run, imgs, runner=stub(table))


def test_a_cropped_capture_is_inconclusive_certifies_nothing_and_makes_no_repair_task(tmp_path):
    repo, csha, res = go(tmp_path, {"front": ("CLEAN", "fine"),
                                    "side": ("INCONCLUSIVE", "the head is cropped out of the frame", [{"category": "CAPTURE_FAILURE", "symptom": "recapture with the head and hands in frame"}])})
    assert res["valid"] and not res["covered"] and not res["defects"] and res["inconclusive"][0]["view"] == "side"
    assert not CV.rows(repo, "p")
    assert not DI.inventory(repo, "p", None)["defects"]


def test_hypotheses_and_intended_design_never_open_defects_and_hypotheses_do_not_certify(tmp_path):
    repo, csha, res = go(tmp_path, {"front": ("CLEAN", "gold cord matches the approved pack", [{"category": "INTENDED_DESIGN", "symptom": "gold cord"}]),
                                    "side": ("INCONCLUSIVE", "something may be torn but the image is too small", [{"category": "HYPOTHESIS", "symptom": "possible tear at the cuff"}])})
    assert res["valid"] and not res["covered"] and not res["defects"] and res["inconclusive"]
    assert not DI.inventory(repo, "p", None)["defects"]


@pytest.mark.parametrize("bad", [("CLEAN", "x", [{"category": "CONFIRMED_DEFECT", "symptom": "s"}]), ("DEFECT", "x", [{"category": "HYPOTHESIS", "symptom": "s"}]), ("INCONCLUSIVE", "x", [])])
def test_contradictory_verdicts_are_invalid(tmp_path, bad):
    _, _, res = go(tmp_path, {"front": bad, "side": ("CLEAN", "ok")})
    assert not res["valid"] and res["problems"]


def test_duplicate_observations_keep_one_stable_defect_identity_across_views_and_runs(tmp_path):
    f = [{"category": "CONFIRMED_DEFECT", "region_id": "Left Lid", "issue_class": "edge_jagged", "symptom": "jagged torn edge"}]
    repo, csha, r1 = go(tmp_path, {"front": ("DEFECT", "x", f), "side": ("CLEAN", "ok")})
    assert len(r1["defects"]) == 1
    did = r1["defects"][0]
    # the same lid seen in the other view, different wording, a second capture run of the same candidate bytes: the SAME defect, now requiring both views
    csha2, imgs2, chain2, _ = world(tmp_path, "b", views=("front", "side"), cand_bytes=b"candidate a")
    run2 = run_of(tmp_path, csha2, imgs2, chain2, "run2")
    g = [{"category": "CONFIRMED_DEFECT", "region_id": "left-lid", "issue_class": "edge_jagged", "symptom": "ragged fringe with notches"}]
    r2 = IW.inspect(repo, "p", LIN, csha2, "hem|appearance", run2, imgs2, runner=stub({"front": ("DEFECT", "x", g), "side": ("DEFECT", "x", g)}))
    assert r2["valid"] and not r2["defects"] and r2["joined"] and [d["defect_id"] for d in DI.inventory(repo, "p", None)["defects"]] == [did]
    row = DI.inventory(repo, "p", None)["defects"][0]
    assert set(row["closure_criterion"]["views"]) == {"front", "side"}
    r3 = IW.inspect(repo, "p", LIN, csha2, "hem|appearance", run2, imgs2, runner=stub({"front": ("DEFECT", "x", g), "side": ("DEFECT", "x", g)}))
    assert not r3["defects"] and len(r3["existing"]) == 2 and len(DI.inventory(repo, "p", None)["defects"]) == 1


def test_a_finding_in_a_known_region_joins_the_existing_named_defect_instead_of_opening_another(tmp_path):
    repo, csha, res = go(tmp_path, {"front": ("DEFECT", "x", [{"category": "CONFIRMED_DEFECT", "region_id": "lids", "issue_class": "edge_jagged", "symptom": "jagged"}]), "side": ("CLEAN", "ok")},
                         known_defects={"hem|lids": "named-existing-defect"})
    assert res["valid"] and not res["defects"] and res["joined"][0]["defect_id"] == "named-existing-defect"
    assert not DI.inventory(repo, "p", None)["defects"]


# ---- withdrawing a mistakenly recorded inspection defect ---------------------------------------------------------------------------------------------------------------------
def _open(tmp, did, views, insp=True):
    Path(tmp, "r.png").write_bytes(b"r")
    ref = {"path": "r.png", "sha256": sha(b"r")}
    RC.append_event({"event": "open", "defect_id": did, "product": "p", "lineage": LIN, "component": "hem", "candidate_sha256": "a" * 64, "region": "x", "symptom": "s", "kind": "technical", "measured": {},
                     "hypotheses": [], "owner": "Lead", "dependencies": [], "authority": {"scope": "inspection", "citation": "c"},
                     "closure_criterion": {"text": "t", "inspection": insp, "requires_visual_review": True, "views": views, "obligation": "hem|appearance"}, "reference_views": [ref], "candidate_views": [ref]}, repo=tmp)


def _supersede(tmp, did, by):
    RC.append_event({"event": "disposition", "defect_id": did, "product": "p", "lineage": LIN, "component": "hem", "candidate_sha256": "a" * 64,
                     "disposition": {"status": "superseded_record", "superseded_by": by, "authority": {"scope": "record correction", "citation": "bundle-bound inspection record re-validated against the capture chain"}}}, repo=tmp)


def test_a_mistaken_inspection_record_is_withdrawn_only_for_a_replacement_that_keeps_its_requirement(tmp_path):
    _open(tmp_path, "old-1", ["front"])
    _open(tmp_path, "new-1", ["front", "side"])
    _supersede(tmp_path, "old-1", "new-1")
    inv = {d["defect_id"]: d for d in DI.inventory(tmp_path, "p", None)["defects"]}
    assert inv["old-1"]["status"] == "withdrawn" and inv["new-1"]["status"] != "withdrawn"
    st = FIN.finish_status(tmp_path, "p", "a" * 64)
    assert [d["defect_id"] for d in st["technical_open"]] == ["new-1"] and st["withdrawn"] == [{"defect_id": "old-1", "replaced_by": "new-1"}]


@pytest.mark.parametrize("case", ["missing_replacement", "narrower_views", "replacement_not_inspection", "self"])
def test_withdrawal_that_would_drop_the_requirement_is_not_honoured(tmp_path, case):
    _open(tmp_path, "old-1", ["front", "side"])
    if case == "narrower_views":
        _open(tmp_path, "new-1", ["front"])
    if case == "replacement_not_inspection":
        _open(tmp_path, "new-1", ["front", "side"], insp=False)
    _supersede(tmp_path, "old-1", "old-1" if case == "self" else "new-1")
    row = next(d for d in DI.inventory(tmp_path, "p", None)["defects"] if d["defect_id"] == "old-1")
    assert row["status"] != "withdrawn" and any("not honoured" in x for x in row["ignored"])


def test_a_gary_recorded_defect_cannot_be_withdrawn_this_way(tmp_path):
    _open(tmp_path, "gary-1", ["front"], insp=False)
    _open(tmp_path, "new-1", ["front"])
    _supersede(tmp_path, "gary-1", "new-1")
    assert next(d for d in DI.inventory(tmp_path, "p", None)["defects"] if d["defect_id"] == "gary-1")["status"] != "withdrawn"


def test_same_blend_different_unity_configuration_is_not_the_same_capture(tmp_path):
    """2026-11-03: z3z and z4a share the candidate blend sha256 but differ in the Unity Avatar configuration (rebuilt skeleton + reference roll,
    written to the project's tpose-skeleton.json).  A capture whose chain declares no configuration, or another project's, must not count for a
    candidate whose configuration the caller names; one that declares the live file's own hash does."""
    from factory.avatar import capture_chain as CC
    proj_a, proj_b = tmp_path / "proj-a", tmp_path / "proj-b"
    for p, roll in ((proj_a, 18.7), (proj_b, 0.0)):
        p.mkdir(); (p / "tpose-skeleton.json").write_text('{"tpose": true, "applied_roll_deg": {"Left": %s}}' % roll, encoding="utf-8")
    conf_a, conf_b = CC.configuration_sha256(proj_a), CC.configuration_sha256(proj_b)
    assert conf_a and conf_b and conf_a != conf_b and CC.configuration_sha256(tmp_path / "none") is None
    cand = "a" * 64
    base = {"candidate_sha256": cand, "chain": {"candidate": {"path": str(tmp_path / "missing.blend")}}}
    # no configuration declared: refused when the caller names one, silent when the caller does not
    _, probs = CC.verify(tmp_path, base, cand, conf_a)
    assert any("chain.configuration" in p and "declares nothing" in p for p in probs)
    _, probs0 = CC.verify(tmp_path, base, cand)
    assert not any("chain.configuration" in p for p in probs0)
    # another project's configuration: refused by name
    other = dict(base, chain=dict(base["chain"], configuration={"path": str(proj_b / "tpose-skeleton.json"), "sha256": conf_b}))
    _, probs = CC.verify(tmp_path, other, cand, conf_a)
    assert any("chain.configuration" in p and conf_b[:12] in p for p in probs)
    # the candidate's own configuration, live file intact: no configuration problem
    mine = dict(base, chain=dict(base["chain"], configuration={"path": str(proj_a / "tpose-skeleton.json"), "sha256": conf_a}))
    _, probs = CC.verify(tmp_path, mine, cand, conf_a)
    assert not any("chain.configuration" in p for p in probs)
    # the live file changed after the capture: refused
    (proj_a / "tpose-skeleton.json").write_text('{"tpose": true, "applied_roll_deg": {"Left": 1.0}}', encoding="utf-8")
    _, probs = CC.verify(tmp_path, mine, cand, conf_a)
    assert any("has changed since the capture" in p for p in probs)
