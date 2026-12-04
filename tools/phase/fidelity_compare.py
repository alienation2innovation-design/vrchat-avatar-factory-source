"""The af-fidelity/1 producer: a REFERENCE-MATCH judgment (does the part match its approved reference images?) as a hash-bound document — the evidence a `reference_match` criterion needs, which a technical-defect inspection is told
not to give.  Avatar-agnostic adapter: registered under `modules.fidelity` in the product's mission-adapters registry and audited by the mission on the real candidate before it is active.

    compare(repo, spec, cfg) -> [document path]
spec = {avatar_id, candidate_sha256, lineage, defect_id (the defect with the reference_match criterion, "|fidelity" suffix tolerated)}

Sources, all hash-bound: the defect's own `reference_views` (else the obligation's declared references); the candidate images the criterion's views name, resolved through the product's capture map and bound to the candidate by a
capture-run record whose chain is verified before the worker runs (the same discipline as af-inspection/1).  The worker compares each candidate view against the references and reports per view MATCH / MISMATCH / INCONCLUSIVE with
typed differences — kind `shape` (form, tiers, relief, placement, proportions) and `material` (tone, roughness character, gem colour/clarity, texture) are kept separate, because import parity only proves Unity received the exported
settings, not that they look right.  The document never approves anything: a MATCH verdict is technical evidence toward the criterion; the owner's design verdict stays theirs."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from factory.supervisor.lease import builds_root

VERDICTS = ("MATCH", "MISMATCH", "INCONCLUSIVE")
KINDS = ("shape", "material", "other")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prompt(candidate_sha256, defect, views, references, criterion):
    lines = ["You are the FIDELITY WORKER of an avatar finish mission. Compare the candidate's views against the APPROVED REFERENCE images with the Read tool (read every file; never guess from names).",
             "Candidate sha256: %s" % candidate_sha256, "Part under comparison: %s — %s" % (defect.get("defect_id"), defect.get("symptom", "")),
             "Requirement: %s" % (criterion or "the part matches the approved reference design"), "",
             "CANDIDATE VIEWS (view = path, sha256):"]
    lines += ["  %s = %s  (sha256 %s)" % (v, p, h) for v, p, h in views]
    lines.append("APPROVED REFERENCES (the intended design):")
    lines += ["  %s  (sha256 %s)" % (p, h) for p, h in references]
    lines += ["", "For EVERY candidate view report verdict MATCH (the part reads as the referenced design), MISMATCH (a visible difference from the design) or INCONCLUSIVE (this view cannot show it), and list each difference with",
              "  kind: shape    (form, tiers, relief, rim, gem placement/count, proportions)",
              "  kind: material (gold tone or roughness character, gem colour/clarity, texture detail)",
              "A rendering-style difference (photo vs toon shading, lighting) is NOT a difference: judge design content. Do not approve anything; the owner's design verdict is separate.",
              "Reply with ONLY one JSON object, no prose, no code fence:",
              '{"views":[{"view":"<name>","image_sha256":"<the sha256 given above>","verdict":"MATCH"|"MISMATCH"|"INCONCLUSIVE","differences":[{"kind":"shape"|"material"|"other","detail":"concrete, visible"}],"notes":"what you see"}]}',
              "Include EVERY candidate view listed."]
    return "\n".join(lines)


def build_document(repo, product, lineage, candidate_sha256, defect, views, references, criterion, capture_run, runner, out_dir=None, worker_kind="claude -p (headless)"):
    """`views` = {view: image path}; `references` = [path, ...].  Validates the reply exactly as the inspection path does (sha echo, verdict set, every view present) and writes the af-fidelity/1 document; raises on an invalid reply."""
    from tools.af import inspect_worker as IW
    repo = Path(repo)
    vs = [(v, str(Path(p)), _sha(p)) for v, p in sorted(views.items())]
    refs = [(str(Path(p)), _sha(p)) for p in references]
    if not refs:
        raise RuntimeError("a fidelity comparison needs hash-bound approved references; none were supplied")
    dirs = sorted({str(Path(p).parent) for _, p, _ in vs} | {str(Path(p).parent) for p, _ in refs})
    reply = runner(prompt(candidate_sha256, defect, vs, refs, criterion), dirs)
    data = IW.parse(reply)
    got = {v.get("view"): v for v in data.get("views") or [] if isinstance(v, dict)}
    problems, out_views = [], []
    for v, p, h in vs:
        r = got.get(v)
        if r is None:
            problems.append("view %s was not examined" % v)
            continue
        if r.get("image_sha256") != h:
            problems.append("view %s: the worker did not echo the image's sha256 (it may not have read it)" % v)
        if r.get("verdict") not in VERDICTS:
            problems.append("view %s: verdict %r is not one of %s" % (v, r.get("verdict"), VERDICTS))
        diffs = []
        for d in r.get("differences") or []:
            if not isinstance(d, dict) or d.get("kind") not in KINDS or not str(d.get("detail", "")).strip():
                problems.append("view %s: a difference needs kind (%s) and a concrete detail" % (v, "/".join(KINDS)))
                continue
            diffs.append({"kind": d["kind"], "detail": str(d["detail"])})
        if r.get("verdict") == "MISMATCH" and not diffs:
            problems.append("view %s: MISMATCH with no concrete difference" % v)
        out_views.append({"view": v, "image": {"path": p, "sha256": h}, "verdict": r.get("verdict"), "differences": diffs, "notes": str(r.get("notes", ""))[:500]})
    if problems:
        raise RuntimeError("fidelity reply invalid: " + "; ".join(problems)[:500])
    doc = {"schema": "af-fidelity/1", "product": product, "lineage": lineage, "candidate_sha256": candidate_sha256, "defect_id": defect.get("defect_id"),
           "references": [{"path": p, "sha256": h} for p, h in refs], "capture_run": capture_run, "views": out_views,
           "worker": {"kind": worker_kind}, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": uuid.uuid4().hex[:12]}
    d = Path(out_dir) if out_dir else (builds_root(repo) / "_missions" / product / "fidelity")
    d.mkdir(parents=True, exist_ok=True)
    out = d / ("fidelity-%s.json" % hashlib.sha256(json.dumps([candidate_sha256, defect.get("defect_id")] + [h for _, _, h in vs], sort_keys=True).encode()).hexdigest()[:12])
    out.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    return str(out)


def compare(repo, spec, cfg, runner=None):
    """Mission adapter (modules.fidelity): resolve the defect's references and criterion views on the CURRENT candidate, bind the images with a chain-verified capture run, and produce the af-fidelity/1 document."""
    from factory.avatar import capture_chain as CC, coverage as CV, defect_inventory as DI
    from tools.af import inspect_worker as IW
    from tools.phase import lord_z_mission_handlers as H
    repo = Path(repo)
    did = str(spec["defect_id"]).split("|")[0]
    product, tag, cand_sha, cand_path = H._candidate(repo, spec)
    row = next((d for d in DI.inventory(repo, product, spec["lineage"], cand_sha)["defects"] if d["defect_id"] == did), None)
    if row is None:
        raise RuntimeError("defect %s is not in the inventory" % did)
    crit = row.get("closure_criterion") or {}
    refs = [str(repo / r["path"]) if not Path(r["path"]).is_absolute() else r["path"] for r in (row.get("reference_views") or [])]
    if not refs:
        for ob in CV.obligations(repo, product)[0]:
            if ob["id"] in (crit.get("obligations") or [crit.get("obligation")]):
                refs += [str(repo / r["path"]) for r in (ob.get("needs") or {}).get("references") or [] if (repo / r["path"]).is_file()]
    cm = H._jload(repo / "avatar-projects" / product / "ship" / "capture-map.json")
    base = builds_root(repo) / "_avatar" / cfg.get("candidate_dir", spec["avatar_id"]) / "captures"
    views, missing, groups = {}, [], set()
    for v in crit.get("views") or []:
        rel = cm["views"].get(v)
        p = next((base / r for r in ([rel] if isinstance(rel, str) else (rel or [])) if (base / r).is_file()), None)
        if p is None:
            missing.append(v)
        else:
            views[v] = p
            groups.add(p.relative_to(base).parts[0])
    if missing or len(groups) != 1:
        raise RuntimeError("fidelity needs one proven capture run; missing views %s, groups %s" % (missing, sorted(groups)))
    group = groups.pop()
    run_path = builds_root(repo) / "_missions" / product / "captures" / ("fidelity-run-%s-%s.json" % (did, cand_sha[:12]))
    if run_path.is_file() and (H._jload(run_path) or {}).get("candidate_sha256") == cand_sha:
        run = {"path": str(run_path), "sha256": _sha(run_path)}
    else:
        run = IW.write_capture_run(repo, run_path, cand_sha, list(views.values()), "Unity Editor captures of the candidate project", chain=H.capture_chain(repo, cfg, spec, group, cand_path))
    ok, why = CC.verify(repo, json.loads(run_path.read_text(encoding="utf-8")), cand_sha)
    if not ok:
        raise RuntimeError("the captures do not prove their chain to the candidate: %s" % "; ".join(why)[:300])
    return [build_document(repo, product, spec["lineage"], cand_sha, row, views, refs, crit.get("text", ""), run, runner or IW.claude_runner)]
