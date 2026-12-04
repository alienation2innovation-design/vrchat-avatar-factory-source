"""Bind a viewer's matched captures to a garment component (host side; read-only).

    python -m tools.lordz_garment_captures --evidence <preview .evidence dir> --component belt_medallion --out <captures.json>

The gate (factory.avatar.garment_construction) wants, per component, matched SOURCE / CANDIDATE captures in textured, clay and wireframe of the front, back, side, oblique, arm-down and elbow-bent views.  The diagnostic viewer (blender_scripts/qa/lordz_diagnostic_view.py) writes every
capture with its id and sha256 into evidence.json; this tool maps each (kind, view) to the capture ids that show that view of the component, checks that every file exists and still hashes to what the viewer recorded, that the candidate capture has its matched source counterpart (the same camera), and writes one
manifest (`captures.json`) whose own sha256 the record binds.  A missing capture leaves the set incomplete (`complete` false, `missing` lists them): nothing is invented.

View mapping (the component's own close views; `arm_down` is the neutral whole-avatar view with the arms down, `elbow_bent` the whole-avatar view with both elbows bent 90 degrees):
  belt_medallion  front belt, back belt-back, side belt-side, oblique belt-oblique, arm_down whole-front, elbow_bent whole-elbow-bent
The whole-avatar views show candidate and source in one frame; a close view has a `-candidate-` capture and a `-source-` capture from the same camera."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

KINDS = {"textured": "textured", "clay": "clay", "wireframe": "wire"}
VIEWS = {
    "belt_medallion": {"front": "belt", "back": "belt-back", "side": "belt-side", "oblique": "belt-oblique", "arm_down": "whole-front", "elbow_bent": "whole-elbow-bent"},
    "stole_front": {"front": "trousers", "back": "trousers-back", "side": "trousers-side", "oblique": "trousers-oblique", "arm_down": "whole-front", "elbow_bent": "whole-elbow-bent"},
    "stole_back": {"front": "trousers", "back": "trousers-back", "side": "trousers-side", "oblique": "trousers-oblique", "arm_down": "whole-front", "elbow_bent": "whole-elbow-bent"},
    **{f"cuff_{k}": {"front": f"cuff-{k}", "back": f"cuff-{k}-back", "side": f"cuff-{k}-radial", "oblique": f"cuff-{k}-oblique", "arm_down": "whole-front", "elbow_bent": "whole-elbow-bent",
                      "ulnar": f"cuff-{k}-ulnar", "distal_rim": f"cuff-{k}-distal-rim", "proximal_rim": f"cuff-{k}-proximal-rim",
                      "pose_neutral": f"cuff-{k}-pose-neutral", "wrist_flexion": f"cuff-{k}-pose-wrist-flexion", "wrist_extension": f"cuff-{k}-pose-wrist-extension", "forearm_twist": f"cuff-{k}-pose-forearm-twist", "fist": f"cuff-{k}-pose-fist"} for k in ("left", "right")},
    "trousers": {"front": "trousers", "back": "trousers-back", "side": "trousers-side", "oblique": "trousers-oblique", "arm_down": "whole-front", "elbow_bent": "whole-elbow-bent"},
}
WHOLE = {"whole-front", "whole-elbow-bent", "whole-back", "whole-oblique"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--component", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ev_dir = Path(a.evidence)
    ev = json.loads((ev_dir / "evidence.json").read_text("utf-8"))
    by_id = {s["id"]: s for s in ev["steps"]}
    recorded = ev.get("capture_sha256") or {}
    views = VIEWS[a.component]
    captures, missing = {}, []
    for kind, shade in KINDS.items():
        for view, stem in views.items():
            ids = [f"{stem}-{shade}"] if stem in WHOLE else [f"{stem}-candidate-{shade}"] if "-pose-" in stem else [f"{stem}-candidate-{shade}", f"{stem}-source-{shade}"]
            row = []
            for cid in ids:
                step = by_id.get(cid)
                f = ev_dir / step["file"] if step else None
                if not (step and f.is_file() and recorded.get(step["file"]) == sha(f)):
                    missing.append(f"{kind}/{view}: {cid}")
                    continue
                row.append({"id": cid, "file": step["file"], "sha256": sha(f), "role": "whole (candidate left, source right)" if stem in WHOLE else ("candidate" if "-candidate-" in cid else "source")})
            captures[f"{kind}/{view}"] = row
    complete = not missing
    doc = {"component": a.component, "preview_id": ev.get("preview_id"), "candidate_sha256": ev.get("candidate_sha256"), "evidence_dir": str(ev_dir), "kinds": list(KINDS), "views": list(views), "captures": captures, "missing": missing, "complete": complete,
           "source_candidate_matched": complete, "note": "close views pair a candidate capture with a source capture from the same camera (the source offset is +X); whole views show both in one frame; LIVE VISIBILITY IS NOT APPROVAL"}
    Path(a.out).write_text(json.dumps(doc, indent=1), "utf-8")
    print(json.dumps({"complete": complete, "missing": missing, "captures": sum(len(v) for v in captures.values())}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
