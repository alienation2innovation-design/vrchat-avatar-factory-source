"""The inspecting worker: a headless Claude process that is GIVEN the exact capture images (and reference images) and must examine them; its findings become coverage evidence or actionable defects.

    python -m tools.af.inspect_worker --repo R --product P --lineage L --candidate SHA --obligation "part:x|appearance" --capture-run RUN.json --view front=IMG.png [--view ...] [--reference REF.png ...] [--criterion TEXT]

What makes this an inspection and not a wrapper PASS:
  * the capture RUN record (`write_capture_run`) binds the images to the candidate bytes (sha256 of every image, candidate sha256, the tool that captured them);
  * the worker is told the absolute paths and the sha256 of each image and must return a verdict, a concrete observation and findings PER VIEW, echoing each image's sha256 back; a missing view, a changed hash, an empty observation
    or an unknown verdict makes the whole inspection INVALID (no coverage, no defect is silently dropped);
  * a view with verdict DEFECT opens a v2 defect per finding (factory.avatar.coverage.open_defects_from_inspection); all views CLEAN records the coverage row for the obligation;
  * the model call is injectable (`runner`): tests prove the ROUTING with a stub, and a separate live test (AF_LIVE_INSPECTION=1) runs the real `claude -p` on SAVED defective renders.
No avatar names in this module; the criterion text and the images come from the caller."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import coverage as CV  # noqa: E402
from factory.supervisor.lease import builds_root

VERDICTS = ("CLEAN", "DEFECT", "INCONCLUSIVE")
CATEGORIES = ("CONFIRMED_DEFECT", "HYPOTHESIS", "INTENDED_DESIGN", "CAPTURE_FAILURE")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_capture_run(repo, out_path, candidate_sha256, images, tool, chain=None, **extra):
    """Record a set of capture images and the CHAIN that ties them to the candidate (candidate file -> build report/export -> Unity import -> Unity run).  The record is only a claim:
    capture_chain.verify re-derives the relationship from the files before any inspection of these images counts.  Returns {path, sha256} of the run record."""
    rec = {"schema": "af-capture-run/1", "candidate_sha256": candidate_sha256, "tool": tool, **({"chain": chain} if chain else {}), "captured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "images": [{"path": str(Path(i)), "sha256": sha(i)} for i in images], **extra}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    return {"path": str(out), "sha256": sha(out)}


def prompt(candidate, obligation, views, references, criterion, regions=()):
    lines = ["You are the INSPECTING WORKER of an avatar finish mission. Examine the actual images below with the Read tool (read every file; do not guess from names).",
             "Candidate sha256: %s" % candidate, "Obligation: %s" % obligation,
             "What counts as a defect: %s" % (criterion or "any visible artefact: seams, outlines, jagged edges, specks, penetration, stretched or folded cloth, wrong colour, missing parts, anything that reads as unfinished"), "",
             "IMAGES TO EXAMINE (view = path, sha256):"]
    for v, p, h in views:
        lines.append("  %s = %s  (sha256 %s)" % (v, p, h))
    if references:
        lines.append("APPROVED REFERENCE IMAGES (the intended design; read them too. Anything matching them is INTENDED_DESIGN, not a defect):")
        for p, h in references:
            lines.append("  %s  (sha256 %s)" % (p, h))
    else:
        lines.append("No approved reference applies to this obligation: judge technical artefacts only and mark anything that might be a design choice as INTENDED_DESIGN or HYPOTHESIS.")
    if regions:
        lines.append("Name each finding's region_id from: %s (or 'other')." % ", ".join(regions))
    lines += ["", "Classify EVERY finding with a category:",
              "  CONFIRMED_DEFECT  you can see a technical artefact in this image (needs region_id, issue_class one of edge_jagged|speckle|seam|stretch|fold|penetration|missing|colour|other, and a concrete symptom)",
              "  HYPOTHESIS        you suspect something but this image cannot show it; this does NOT certify the view and does NOT create a repair task",
              "  INTENDED_DESIGN   a detail that matches the approved reference or reads as deliberate design",
              "  CAPTURE_FAILURE   the capture itself is inadequate (cropped, too dark, wrong region, too small to judge): say what capture is needed",
              "Verdicts: DEFECT (at least one CONFIRMED_DEFECT), CLEAN (nothing confirmed, nothing uncertain, the view is adequate), INCONCLUSIVE (the evidence is inadequate or only hypotheses remain: never certify a view you could not judge).", "",
              "Reply with ONLY one JSON object, no prose, no code fence:",
              '{"views":[{"view":"<name>","image_sha256":"<the sha256 given above>","verdict":"CLEAN"|"DEFECT"|"INCONCLUSIVE","notes":"what you actually see in this image, concretely","findings":[{"category":"CONFIRMED_DEFECT","region_id":"...","issue_class":"...","symptom":"..."}]}]}',
              "Include EVERY view listed. Be strict about visible artefacts, but do not judge the design or claim approval: you judge technical defects only."]
    return "\n".join(lines)


def claude_runner(text, add_dirs, timeout=900):
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("the claude CLI is not on PATH")
    cmd = [exe, "-p", text, "--output-format", "json", "--allowedTools", "Read", "--max-turns", "12"]
    for d in add_dirs:
        cmd += ["--add-dir", str(d)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(REPO))
    if r.returncode:
        raise RuntimeError("claude -p failed (%s): %s" % (r.returncode, (r.stderr or r.stdout)[-400:]))
    env = json.loads(r.stdout)
    return env.get("result") if isinstance(env, dict) else r.stdout


def parse(reply):
    s = reply.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.index("{"):]
    a, b = s.index("{"), s.rindex("}")
    try:
        return json.loads(s[a:b + 1])
    except json.JSONDecodeError:
        return json.JSONDecoder().raw_decode(s[a:])[0]            # a complete object followed by extra prose or a repeat: the FIRST object is the reply; its content is still validated by the caller


def inspect(repo, product, lineage, candidate_sha256, obligation, capture_run_path, views, references=(), criterion="", runner=claude_runner, out_dir=None, worker_kind="claude -p (headless)", regions=(), mode="standard"):
    """Run one inspection.  `views` = {view: image path}.  Returns {valid, document_path, covered, defects[], problems[]}."""
    repo = Path(repo)
    run_ref = {"path": str(capture_run_path), "sha256": sha(capture_run_path)}
    run = json.loads(Path(capture_run_path).read_text(encoding="utf-8"))
    shown = {i["sha256"] for i in run.get("images") or []}
    vs = [(v, str(Path(p)), sha(p)) for v, p in views.items()]
    problems = [("view %s image is not in the capture run" % v) for v, p, h in vs if h not in shown]
    if run.get("candidate_sha256") != candidate_sha256:
        problems.append("the capture run is of another candidate")
    if CV.chain_required(repo, product):
        from factory.avatar import capture_chain as CC
        problems.extend("capture chain: %s" % x for x in CC.verify(repo, run, candidate_sha256)[1])              # an unproven capture is rejected BEFORE the worker runs (no cost, no finding)
    if problems:
        return {"valid": False, "problems": problems, "defects": [], "covered": False, "inconclusive": []}
    refs = [(str(Path(p)), sha(p)) for p in references]
    dirs = sorted({str(Path(p).parent) for _, p, _ in vs} | {str(Path(p).parent) for p, _ in refs})
    reply = runner(prompt(candidate_sha256, obligation, vs, refs, criterion, regions), dirs)
    try:
        data = parse(reply)
    except Exception as exc:                                                                  # noqa: BLE001
        return {"valid": False, "problems": ["the worker's reply is not the required JSON: %s" % exc], "defects": [], "covered": False}
    got = {v.get("view"): v for v in data.get("views") or [] if isinstance(v, dict)}
    # ONE bounded re-ask for only the views the worker skipped or whose sha echo is wrong (same images, same prompt form, same validation below; a second miss still refuses).
    # A 17-view document is not re-made — and no geometry or build is ever re-run — because one hash went unechoed.
    missed = [(v, p, h) for v, p, h in vs if got.get(v) is None or got[v].get("image_sha256") != h]
    if missed and len(missed) < len(vs):
        try:
            again = parse(runner(prompt(candidate_sha256, obligation, missed, refs, criterion, regions), dirs))
            names = {m[0] for m in missed}
            got.update({v.get("view"): v for v in again.get("views") or [] if isinstance(v, dict) and v.get("view") in names})
        except Exception:                                                                     # noqa: BLE001 - the re-ask is best effort; the validation below records what is still missing
            pass
    out_views = []
    for v, p, h in vs:
        r = got.get(v)
        if r is None:
            problems.append("view %s was not examined" % v)
            continue
        if r.get("image_sha256") != h:
            problems.append("view %s: the worker did not echo the image's sha256 (it may not have read it)" % v)
        if r.get("verdict") not in VERDICTS:
            problems.append("view %s: verdict %r is not one of %s" % (v, r.get("verdict"), VERDICTS))
        if not str(r.get("notes", "")).strip():
            problems.append("view %s: no concrete observation" % v)
        fnds = [dict(f, category=f.get("category") or ("CONFIRMED_DEFECT" if r.get("verdict") == "DEFECT" else "HYPOTHESIS")) for f in (r.get("findings") or []) if isinstance(f, dict)]
        cats = {f["category"] for f in fnds}
        if cats - set(CATEGORIES):
            problems.append("view %s: unknown finding category %s" % (v, sorted(cats - set(CATEGORIES))))
        if r.get("verdict") == "DEFECT" and "CONFIRMED_DEFECT" not in cats:
            problems.append("view %s: DEFECT without a confirmed finding" % v)
        if r.get("verdict") == "CLEAN" and cats & {"CONFIRMED_DEFECT", "HYPOTHESIS", "CAPTURE_FAILURE"}:
            problems.append("view %s: CLEAN while reporting an unresolved finding" % v)
        if r.get("verdict") == "INCONCLUSIVE" and ("CONFIRMED_DEFECT" in cats or not cats & {"CAPTURE_FAILURE", "HYPOTHESIS"}):
            problems.append("view %s: INCONCLUSIVE needs a capture failure or a hypothesis and no confirmed defect" % v)
        out_views.append({"view": v, "image": {"path": p, "sha256": h}, "verdict": r.get("verdict"), "notes": r.get("notes", ""), "findings": fnds})
    if problems:
        return {"valid": False, "problems": problems, "defects": [], "covered": False, "inconclusive": []}
    doc = {"schema": "af-inspection/1", "product": product, "lineage": lineage, "candidate_sha256": candidate_sha256, "obligation": obligation, "run_id": uuid.uuid4().hex[:12],
           "worker": {"kind": worker_kind}, "mode": mode, "capture_run": run_ref, "views": out_views, "references": [{"path": p, "sha256": h} for p, h in refs], "references_applicable": bool(refs), "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    od = Path(out_dir or builds_root(repo) / "_missions" / product / "inspections")
    od.mkdir(parents=True, exist_ok=True)
    docp = od / ("inspection-%s.json" % doc["run_id"])
    docp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    defects, covered = [], False
    rec = {"opened": [], "joined": [], "existing": []}
    inconclusive = [{"view": v["view"], "needs": [f.get("symptom") or f.get("needs") or "" for f in v["findings"] if f["category"] in ("CAPTURE_FAILURE", "HYPOTHESIS")]} for v in out_views if v["verdict"] == "INCONCLUSIVE"]
    if any(v["verdict"] == "DEFECT" for v in out_views):
        rec = CV.open_defects_from_inspection(repo, doc)
        defects = rec["opened"]
    ob = next((o for o in CV.obligations(repo, product)[0] if o["id"] == obligation), None)
    required = set((ob or {}).get("needs", {}).get("views") or [])
    if all(v["verdict"] == "CLEAN" for v in out_views) and required <= {v["view"] for v in out_views}:          # a partial re-inspection closes its defect, it does not cover the whole obligation
        CV.record(repo, {"product": product, "candidate_sha256": candidate_sha256, "obligation": obligation, "evidence": {"path": str(docp), "sha256": sha(docp)}, "tool": "tools/af/inspect_worker.py"})
        covered = True
    return {"valid": True, "document_path": str(docp), "covered": covered, "defects": defects, "joined": rec["joined"], "existing": rec["existing"], "inconclusive": inconclusive, "problems": []}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--product", required=True)
    ap.add_argument("--lineage", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--obligation", required=True)
    ap.add_argument("--capture-run", required=True)
    ap.add_argument("--view", action="append", required=True, help="name=image path")
    ap.add_argument("--reference", action="append", default=[])
    ap.add_argument("--criterion", default="")
    a = ap.parse_args(argv)
    res = inspect(a.repo, a.product, a.lineage, a.candidate, a.obligation, a.capture_run, dict(v.split("=", 1) for v in a.view), a.reference, a.criterion)
    print(json.dumps(res, indent=1))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
