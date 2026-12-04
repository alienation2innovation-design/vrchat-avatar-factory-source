"""Scripted mission handlers for the toy avatars (run in a worker process).  `repair` consumes one scripted step per call for its defect: "fail" (a repair that makes things no better: an attempt event with outcome failed),
"missing" (no executor: needs_engineering), "ok" (an improved attempt plus a typed closure whose measurement satisfies the criterion).  `engineer` records that a capability now exists (the script moves on)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from factory.avatar import coverage as CV, defect_inventory as DI
from tools.af import inspect_worker as IW
from tools.phase import finish_evidence as FE


def _state(repo):
    p = Path(repo) / "fixture-state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _save(repo, st):
    (Path(repo) / "fixture-state.json").write_text(json.dumps(st), encoding="utf-8")


def repair(ctx):
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    did = spec["defect_id"]
    sleep = float((ctx["config"] or {}).get("fixture_sleep", 0))
    if sleep:
        time.sleep(sleep)
    steps = json.loads((repo / "fixture-script.json").read_text(encoding="utf-8")).get(did, ["ok"])
    st = _state(repo)
    n = st.get(did, 0)
    step = steps[min(n, len(steps) - 1)]
    if step == "missing" and st.get("eng-" + did):
        step = "ok"                                  # the engineering task landed: the capability exists now
    st[did] = n + 1
    _save(repo, st)
    base = dict(defect_id=did, product=spec["product"], lineage=spec["lineage"], candidate_sha256=spec["candidate_sha256"])
    row = next(d for d in DI.inventory(repo, spec["product"], spec["lineage"], spec["candidate_sha256"])["defects"] if d["defect_id"] == did)
    if step == "empty":
        return {"status": "done", "detail": "nothing happened"}              # success claimed, nothing produced
    if step == "nostatus":
        return {}
    if step == "weaken":
        # the agent's shortcut: re-open with a looser threshold, then 'close' against the weaker criterion with a measurement that only passes it.  The reader must not accept either.
        crit = dict(row["closure_criterion"], value=50.0)
        events = [dict(base, event="open", component=row["component"], region=row["region"], symptom=row["symptom"], kind=row["kind"], measured={}, hypotheses=["relax"], owner="Lead", dependencies=[],
                       authority=row["authority"], closure_criterion=crit, reference_views=row["reference_views"], candidate_views=row["candidate_views"])]
        cand = json.loads((repo / "avatar-projects" / spec["product"] / "ship" / "SHIP-CANDIDATE-t1.json").read_text(encoding="utf-8"))["candidate_path"]
        metric = row["closure_criterion"]["metric"]
        weak = dict(row, closure_criterion=crit)
        ev = FE.write_evidence(repo, repo / "evidence" / ("%s-weak-%d.json" % (did, n)), defect=weak, candidate={"path": cand, "sha256": spec["candidate_sha256"]}, tool="fixture.measure", measured={metric: 30.0})
        events.append(dict(base, event="closure", component=row["component"], closure={"product": spec["product"], "evidence": [ev], "measured": {metric: 30.0}}))
        return {"status": "done", "events": events, "detail": "weakened"}
    if step == "missing":
        return {"status": "needs_engineering", "defect_id": did, "detail": "no executable method for %s" % row["component"]}
    if step == "ok" and row["closure_criterion"].get("inspection"):
        views = row["closure_criterion"]["views"]
        res = _inspect(repo, spec, row["closure_criterion"]["obligation"], views, "reinspect-%d" % n)
        ev = {"path": res["document_path"], "sha256": IW.sha(res["document_path"])}
        attempt = {"method": "m%d" % n, "writer": "fixture", "outcome": "improved", "evidence": "fixture repair of an inspection finding"}
        return {"status": "done", "events": [dict(base, event="attempt", component=row["component"], attempt=attempt),
                                             dict(base, event="closure", component=row["component"], closure={"product": spec["product"], "evidence": [ev], "measured": {"inspection_clean": 1}})], "detail": "reinspected"}
    attempt = {"method": "m%d" % n, "writer": "fixture", "outcome": "failed" if step == "fail" else "improved", "evidence": "fixture step %s" % step}
    events = [dict(base, event="attempt", component=row["component"], attempt=attempt)]
    if step == "ok":
        cand = json.loads((repo / "avatar-projects" / spec["product"] / "ship" / "SHIP-CANDIDATE-t1.json").read_text(encoding="utf-8"))["candidate_path"]
        metric = row["closure_criterion"]["metric"]
        ev = FE.write_evidence(repo, repo / "evidence" / ("%s-%d.json" % (did, n)), defect=row, candidate={"path": cand, "sha256": spec["candidate_sha256"]}, tool="fixture.measure", measured={metric: 0.5})
        events.append(dict(base, event="closure", component=row["component"], closure={"product": spec["product"], "evidence": [ev], "measured": {metric: 0.5}}))
    return {"status": "done", "events": events, "detail": step}


def engineer(ctx):
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    st = _state(repo)
    st["eng-" + spec["defect_id"]] = True
    _save(repo, st)
    return {"status": "done", "detail": "adapter written (fixture)", "produced": ["fixture adapter for " + spec["defect_id"]]}


def _stub(verdict, notes, finding):
    def runner(text, dirs):
        out = []
        for line in text.splitlines():
            ls = line.strip()
            if " = " in ls and "(sha256 " in ls and not ls.startswith(("Candidate", "Obligation", "What")):
                view = ls.split(" = ")[0]
                h = ls.split("sha256 ")[1].rstrip(")")
                out.append({"view": view, "image_sha256": h, "verdict": verdict, "notes": notes, "findings": [{"symptom": finding, "region": view}] if verdict == "DEFECT" else []})
        return json.dumps({"views": out})
    return runner


def _chain(repo, spec, d, step, images):
    """Candidate -> export -> import -> capture for the toy avatar, with real files (the fixture 'exports' and 'imports' the candidate bytes before capturing)."""
    import hashlib
    d = Path(d) / ("chain-" + __import__("uuid").uuid4().hex[:8])               # one export/import/capture per call: a later import must not make earlier captures look stale
    d.mkdir(parents=True, exist_ok=True)
    cand = json.loads((Path(repo) / "avatar-projects" / spec["product"] / "ship" / "SHIP-CANDIDATE-t1.json").read_text(encoding="utf-8"))["candidate_path"]
    fbx = d / "export.fbx"
    fbx.write_bytes(b"fbx " + Path(cand).read_bytes())
    fsha = hashlib.sha256(fbx.read_bytes()).hexdigest()
    rep = d / "build-report.json"
    rep.write_text(json.dumps({"provenance_binding": {"candidate_blend": {"sha256": spec["candidate_sha256"]}, "fbx": {"path": str(fbx), "sha256": fsha}}}), encoding="utf-8")
    proj = d / "unity"
    asset = proj / "Assets" / "m.fbx"
    asset.parent.mkdir(parents=True, exist_ok=True)
    asset.write_bytes(fbx.read_bytes())
    import time
    time.sleep(0.05)
    for im in images:                                                          # the capture happens after the import
        Path(im).write_bytes(Path(im).read_bytes())
    done = d / ("DONE-%s.json" % step)
    done.write_text(json.dumps({"status": "COMPLETED", "project": str(proj).replace("\\", "/")}), encoding="utf-8")
    return {"candidate": {"path": cand}, "build_report": str(rep), "import": {"project": str(proj), "asset": "Assets/m.fbx"}, "unity_run": str(done)}


def _inspect(repo, spec, obligation, views, step):
    cand = spec["candidate_sha256"]
    d = Path(repo) / "caps"
    d.mkdir(exist_ok=True)
    imgs = {}
    for v in views:
        p = d / ("%s-%s-%s-%s.png" % (obligation.replace("|", "_").replace(":", "_"), v, step, __import__("uuid").uuid4().hex[:6]))
        p.write_bytes(("image %s %s %s" % (obligation, v, step)).encode())
        imgs[v] = p
    chain = _chain(repo, spec, d, step, list(imgs.values()))
    run = IW.write_capture_run(repo, d / ("run-%s-%s.json" % (obligation.replace("|", "_").replace(":", "_"), step)), cand, list(imgs.values()), "fixture capture", chain=chain)
    verdict = "DEFECT" if step == "defect" else "CLEAN"
    return IW.inspect(repo, spec["product"], spec["lineage"], cand, obligation, run["path"], imgs, runner=_stub(verdict, "fixture observation of %s" % obligation, "visible seam"))


def cover(ctx):
    """INSPECT / MEASURE for a coverage obligation (spec.defect_id carries the obligation id).  The inspection script `inspect-<obligation>` is a list of "defect" / "clean" steps."""
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    oid = spec["defect_id"]
    item, kind = oid.split("|")
    steps = json.loads((repo / "fixture-script.json").read_text(encoding="utf-8")).get("inspect-" + oid, ["clean"])
    st = _state(repo)
    n = st.get("cov-" + oid, 0)
    st["cov-" + oid] = n + 1
    _save(repo, st)
    step = steps[min(n, len(steps) - 1)]
    ob = next(o for o in CV.obligations(repo, spec["product"])[0] if o["id"] == oid)
    if kind == "appearance":
        res = _inspect(repo, spec, oid, ob["needs"].get("views") or ["front"], step)
        return {"status": "done" if res["valid"] else "failed", "detail": "%s %s" % (step, res.get("defects")), "produced": [res.get("document_path")]}
    f = Path(repo) / "cov" / ("%s.json" % oid.replace("|", "_").replace(":", "_"))
    f.parent.mkdir(exist_ok=True)
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "fixture.measure", "run_utc": "2026-10-29T00:00:00Z", "subject": {"candidate_sha256": spec["candidate_sha256"], "sources": {}}, "covers": {oid: {"verdict": "PASS", "measured": {"n": 1}}}}
    f.write_text(json.dumps(doc), encoding="utf-8")
    from tools.phase import evidence_binding as EB
    CV.record(repo, {"product": spec["product"], "candidate_sha256": spec["candidate_sha256"], "obligation": oid, "evidence": {"path": str(f), "sha256": EB.sha256_file(f)}})
    return {"status": "done", "detail": "measured", "produced": [str(f)]}


def fingerprint(repo, product, did, binding):
    """The fixture's 'what changed for this defect': an authored note (stands for a plan entry or an activated adapter)."""
    f = Path(repo) / ("fp-%s.txt" % did)
    return f.read_text(encoding="utf-8") if f.is_file() else ""
