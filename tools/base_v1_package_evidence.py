"""Write the committed evidence record of one component package candidate.

    python tools/base_v1_package_evidence.py --component torso-back-pelvis --candidate <blend> --report <blend>.report.json --metrics <metrics.json> --views <dir> --review <review.json> --out <json>

The record is EVIDENCE, not a frozen pin: it is schema `af-component-candidate-evidence/1`, status PENDING_GARY_VISUAL_APPROVAL, with `visual_decision_event_id: null`.  `factory.components.store.resolve_component`
refuses it by design (it is neither a selector nor a version pin) until Gary's VERIFIED_APPROVAL exists and `freeze_component` writes the real pin.  Every hash is recomputed here from the files named.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--views", required=True, help="directory of evidence PNGs (copied under docs by the caller); every file is hashed")
    ap.add_argument("--review", required=True, help="json with own_visual_verdict, worst_three, open_defects, amendments, diagnostics")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cand = Path(a.candidate)
    rep = json.loads(Path(a.report).read_text("utf-8"))
    met = json.loads(Path(a.metrics).read_text("utf-8"))
    rev = json.loads(Path(a.review).read_text("utf-8"))
    if sha(cand) != rep["output_sha256"]:
        raise SystemExit("REFUSED: the candidate on disk is not the one the writer reported")
    views = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(Path(a.views).glob("*.png"))}
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    doc = {
        "schema": "af-component-candidate-evidence/1",
        "avatar_id": "lord-z", "lineage_id": "lord-z-full-rebuild-v1", "component_id": a.component, "task_id": f"r15-{a.component}",
        "status": "PENDING_GARY_VISUAL_APPROVAL",
        "is_frozen_pin": False,
        "visual_decision_event_id": None,
        "approval_note": "NOT approved. No Gary verdict exists. resolve_component refuses this file by design; the DAG dependency gate that needs a frozen, Gary-approved pin stays unsatisfied until freeze_component writes one.",
        "candidate": {"path": str(cand).replace("\\", "/"), "sha256": rep["output_sha256"], "bytes": cand.stat().st_size, "report": rep},
        "sources": rev["sources"],
        "writer": {"module": "blender_scripts/authoring/base_v1_torso_package.py", "runner": "tools/base_v1_torso_build.py", "launch_gate": "factory/avatar/writer_gate.py (profile torso)", "repo_head": head},
        "plan_params": rev["plan_params"],
        "measured_metrics": met["metrics"], "compat_problems": met["problems"],
        "compat_limits": rev["compat_limits"],
        "views": views,
        "own_visual_review": {k: rev[k] for k in ("reviewer", "own_visual_verdict", "worst_three", "open_defects")},
        "amendments": rev["amendments"],
        "diagnostics_kept_not_inputs": rev["diagnostics"],
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists")
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("EVIDENCE_WRITTEN", out, doc["candidate"]["sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
