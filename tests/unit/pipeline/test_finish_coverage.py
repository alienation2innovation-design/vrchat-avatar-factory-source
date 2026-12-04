"""Obligation-specific coverage and the inspection route: closing a defect never covers a component; a missing inspection is UNVERIFIED; an inspection finding opens an actionable defect; a clean inspection of the REPAIRED
candidate closes it; client/headset/approval items never gate technical readiness.  The model call is a stub here (it proves routing); the live inspection of saved defective renders is in test_live_inspection.py."""
import json
from pathlib import Path

import pytest

from factory.avatar import coverage as CV, defect_inventory as DI, finish as FIN
from tests.unit.pipeline.test_finish_loop import A, B, LIN, _close, _event, _view
from tools.af import inspect_worker as IW
from tools.phase import evidence_binding as EB, finish_evidence as FE

pytestmark = pytest.mark.record_not_live


def _repo(tmp, obligations, runtime=()):
    p = tmp / "avatar-projects" / "p"
    (p / "ship").mkdir(parents=True, exist_ok=True)
    (p / "coverage.json").write_text(json.dumps({"require_build": False, "capture_chain": "off", "obligations": obligations, "runtime": list(runtime)}), encoding="utf-8")
    _event(tmp, "open")
    _close(tmp)                                                          # the one recorded defect is closed on A
    (tmp / "A.bin").write_bytes(b"a")
    return tmp


def _status(tmp, cand=A):
    return FIN.finish_status(tmp, "p", cand)


def _measure(tmp, oid, cand=A, verdict="PASS"):
    f = tmp / "cov" / ("%s-%s.json" % (oid.replace("|", "_").replace(":", "_"), cand[:4]))
    f.parent.mkdir(exist_ok=True)
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "t", "run_utc": "2026-10-29T00:00:00Z", "subject": {"candidate_sha256": cand, "sources": {}}, "covers": {oid: {"verdict": verdict, "measured": {"n": 1}}}}
    f.write_text(json.dumps(doc), encoding="utf-8")
    return CV.record(tmp, {"product": "p", "candidate_sha256": cand, "obligation": oid, "evidence": {"path": str(f), "sha256": EB.sha256_file(f)}})


def _images(tmp, cand=A, views=("front", "side")):
    d = tmp / "caps"
    d.mkdir(exist_ok=True)
    imgs = {}
    for v in views:
        p = d / ("%s-%s.png" % (cand[:4], v))
        p.write_bytes(("img %s %s" % (cand, v)).encode())
        imgs[v] = p
    run = IW.write_capture_run(tmp, d / ("run-%s.json" % cand[:4]), cand, list(imgs.values()), "test capture")
    return imgs, Path(run["path"])


def _stub(verdicts):
    def runner(text, dirs):
        out = []
        for line in text.splitlines():
            for v in verdicts:
                if line.strip().startswith("%s = " % v):
                    h = line.split("sha256 ")[1].rstrip(")")
                    out.append({"view": v, "image_sha256": h, "verdict": verdicts[v][0], "notes": verdicts[v][1], "findings": verdicts[v][2] if len(verdicts[v]) > 2 else []})
        return json.dumps({"views": out})
    return runner


def test_closing_a_defect_does_not_cover_the_component(tmp_path):
    _repo(tmp_path, [{"item": "hem", "kind": "appearance", "views": ["front"]}, {"item": "hem", "kind": "deformation"}])
    st = _status(tmp_path)
    assert st["state"] == FIN.NOT_COMPLETE and {u["id"] for u in st["coverage"]["unverified"]} == {"hem|appearance", "hem|deformation"}
    assert {a["action"] for a in st["next_actions"]} == {"INSPECT", "MEASURE"}


def test_each_obligation_needs_its_own_kind_of_evidence(tmp_path):
    _repo(tmp_path, [{"item": "hem", "kind": "appearance", "views": ["front"]}, {"item": "hem", "kind": "deformation"}, {"item": "toggle:hem", "kind": "toggle"}])
    _measure(tmp_path, "hem|deformation")
    st = _status(tmp_path)
    assert {u["id"] for u in st["coverage"]["unverified"]} == {"hem|appearance", "toggle:hem|toggle"}
    _measure(tmp_path, "toggle:hem|toggle")
    _measure(tmp_path, "hem|appearance")                                 # a measurement document is NOT an inspection: appearance still unverified
    assert {u["id"] for u in _status(tmp_path)["coverage"]["unverified"]} == {"hem|appearance"}


def test_evidence_for_another_candidate_or_a_failed_measurement_covers_nothing(tmp_path):
    _repo(tmp_path, [{"item": "hem", "kind": "deformation"}])
    _measure(tmp_path, "hem|deformation", cand=B)
    assert _status(tmp_path)["coverage"]["unverified"]
    _measure(tmp_path, "hem|deformation", verdict="FAIL")
    assert _status(tmp_path)["coverage"]["unverified"]


def test_runtime_items_are_listed_for_gary_and_never_gate_technical_readiness(tmp_path):
    _repo(tmp_path, [], runtime=["microphone lip sync", "headset"])
    st = _status(tmp_path)
    assert st["state"] == FIN.COMPLETE and st["waiting_human"] == ["microphone lip sync", "headset"]


def test_a_clean_inspection_covers_appearance_only_for_the_inspected_candidate(tmp_path):
    _repo(tmp_path, [{"item": "hem", "kind": "appearance", "views": ["front", "side"]}])
    imgs, run = _images(tmp_path)
    res = IW.inspect(tmp_path, "p", LIN, A, "hem|appearance", run, imgs, runner=_stub({"front": ("CLEAN", "smooth hem, no seam visible"), "side": ("CLEAN", "ribbon lies flat")}))
    assert res["valid"] and res["covered"] and not _status(tmp_path)["coverage"]["unverified"] and _status(tmp_path)["state"] == FIN.COMPLETE
    assert _status(tmp_path, cand=B)["coverage"]["unverified"]            # another candidate has no inspection


@pytest.mark.parametrize("break_it", ["missing_view", "wrong_hash", "empty_notes", "bad_verdict", "defect_without_finding"])
def test_an_invalid_inspection_creates_no_coverage_and_no_silent_pass(tmp_path, break_it):
    _repo(tmp_path, [{"item": "hem", "kind": "appearance", "views": ["front", "side"]}])
    imgs, run = _images(tmp_path)
    v = {"front": ("CLEAN", "ok"), "side": ("CLEAN", "ok")}
    if break_it == "missing_view":
        v.pop("side")
    if break_it == "empty_notes":
        v["side"] = ("CLEAN", " ")
    if break_it == "bad_verdict":
        v["side"] = ("MAYBE", "ok")
    if break_it == "defect_without_finding":
        v["side"] = ("DEFECT", "ugly", [])
    runner = _stub(v)
    if break_it == "wrong_hash":
        inner = runner
        runner = lambda text, dirs: inner(text, dirs).replace("image_sha256", "image_sha256").replace(IW.sha(imgs["front"]), "0" * 64)
    res = IW.inspect(tmp_path, "p", LIN, A, "hem|appearance", run, imgs, runner=runner)
    assert not res["valid"] and res["problems"] and not res["covered"]
    assert _status(tmp_path)["coverage"]["unverified"] and not CV.rows(tmp_path, "p")


def test_an_inspection_finding_opens_a_defect_the_mission_must_repair_and_only_a_clean_reinspection_closes_it(tmp_path):
    _repo(tmp_path, [{"item": "hem", "kind": "appearance", "views": ["front"]}])
    imgs, run = _images(tmp_path, views=("front",))
    res = IW.inspect(tmp_path, "p", LIN, A, "hem|appearance", run, imgs,
                     runner=_stub({"front": ("DEFECT", "a dark jagged outline runs along the hem", [{"symptom": "jagged dark outline along the hem", "region": "hem"}])}))
    assert res["valid"] and len(res["defects"]) == 1 and not res["covered"]
    did = res["defects"][0]
    st = _status(tmp_path)
    assert st["state"] == FIN.NOT_COMPLETE and did in [d["defect_id"] for d in st["technical_open"]]
    # the repaired candidate B: a clean inspection of B closes the inspection-found defect and covers the obligation
    imgs2, run2 = _images(tmp_path, cand=B, views=("front",))
    res2 = IW.inspect(tmp_path, "p", LIN, B, "hem|appearance", run2, imgs2, runner=_stub({"front": ("CLEAN", "the hem is a smooth continuous edge")}))
    assert res2["covered"]
    ev = {"path": res2["document_path"], "sha256": IW.sha(res2["document_path"])}
    # closure evidence is the inspection document itself, on candidate B, naming the same view
    from tools.phase import repair_cycle as RC
    RC.append_event({"event": "closure", "defect_id": did, "product": "p", "lineage": LIN, "component": "hem", "candidate_sha256": B, "closure": {"product": "p", "evidence": [ev], "measured": {"inspection_clean": 1}}}, repo=tmp_path)
    inv = DI.inventory(tmp_path, "p", LIN, B)
    row = next(d for d in inv["defects"] if d["defect_id"] == did)
    assert row["status"] == "closed", row["ignored"]
    # the old inspection (of A) can never close it on B, and a numeric document cannot either
    RC.append_event({"event": "closure", "defect_id": did, "product": "p", "lineage": LIN, "component": "hem", "candidate_sha256": A, "closure": {"product": "p", "evidence": [{"path": res["document_path"], "sha256": IW.sha(res["document_path"])}], "measured": {}}}, repo=tmp_path)
    assert next(d for d in DI.inventory(tmp_path, "p", LIN, A)["defects"] if d["defect_id"] == did)["status"] != "closed"


def test_an_inspection_requirement_is_additive_to_numeric_clauses(tmp_path):
    from tools.phase import repair_cycle as RC
    _repo(tmp_path, [])
    crit = {"text": "no clip and clean in front view", "metric": "clip2", "op": "<=", "value": 1.0, "inspection": True, "requires_visual_review": True, "views": ["front"]}
    _event(tmp_path, "open", defect_id="d2", closure_criterion=crit)
    row = next(d for d in DI.inventory(tmp_path, "p", LIN, A)["defects"] if d["defect_id"] == "d2")
    imgs, run = _images(tmp_path, views=("front",))
    res = IW.inspect(tmp_path, "p", LIN, A, "x|appearance", run, imgs, runner=_stub({"front": ("CLEAN", "clean front view")}))
    insp = {"path": res["document_path"], "sha256": IW.sha(res["document_path"])}
    RC.append_event({"event": "closure", "defect_id": "d2", "product": "p", "lineage": LIN, "component": "gown", "candidate_sha256": A, "closure": {"product": "p", "evidence": [insp], "measured": {}}}, repo=tmp_path)
    assert next(d for d in DI.inventory(tmp_path, "p", LIN, A)["defects"] if d["defect_id"] == "d2")["status"] != "closed"        # the inspection alone does not carry the numeric clause
    cand = tmp_path / "A.bin"
    ev = FE.write_evidence(tmp_path, tmp_path / "ev" / "d2.json", defect=row, candidate={"path": str(cand), "sha256": A}, tool="t", measured={"clip2": 0.2})
    RC.append_event({"event": "closure", "defect_id": "d2", "product": "p", "lineage": LIN, "component": "gown", "candidate_sha256": A, "closure": {"product": "p", "evidence": [insp, ev], "measured": {}}}, repo=tmp_path)
    assert next(d for d in DI.inventory(tmp_path, "p", LIN, A)["defects"] if d["defect_id"] == "d2")["status"] == "closed"
