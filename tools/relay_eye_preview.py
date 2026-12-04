"""Publish the read-only Relay eye-boundary mapping preview (live viewer, mode eye_mapping2).

Shows the approved ORIGINAL Meshy source beside the budget working mesh, each with and without
the corrected curves, landmarks, canthi and the rejected old hull. Diagnostic only: it never
authors anything and never becomes current work.

    python -m tools.relay_eye_preview <eye-boundary-dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from factory.avatar import livepreview as lp

REPO = Path(__file__).resolve().parents[1]
BUDGET = REPO / ("builds/_work/relay-v1/meshy-budget-import-20261003T2150-recovery/generation/meshy/"
                 "01a10473-d546-76bf-a45b-88199cd192a2/model.glb")
SOURCE = REPO / "builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb"
SOURCE_SHA = "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
BUDGET_SHA = "700b5dcf91d3ad5ac91f1aa12e19433f084b8be0e8baff51db302e596c668562"
SRC_OFF = 0.6  # must equal live_preview_view.SRC_OFF


def _b(v):  # glTF Y-up -> Blender Z-up
    return np.array([v[0], -v[2], v[1]], float)


def _views(forward, up):
    fw, up = _b(forward), _b(up)
    fw /= np.linalg.norm(fw)
    up = up - fw * (up @ fw)
    up /= np.linalg.norm(up)
    rt = np.cross(fw, up)
    out = []
    for name, deg in (("front", 0), ("oblique_in", 35), ("oblique_out", -35)):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        out.append({"name": name, "dir": list(map(float, fw * c + rt * s)), "up": list(map(float, up))})
    return out


def regions_from_overlay(doc: dict) -> list[dict]:
    regions = []
    for label, key, dx in (("Budget", "eyes", 0.0), ("Source", "source_eyes", SRC_OFF)):
        for side in ("left", "right"):
            e = doc[key][side]
            c = _b(e["center"]) + np.array([dx, 0, 0])
            regions.append({"name": f"{label} {side} eye", "center": list(map(float, c)), "radius": 0.02,
                            "views": _views(e["forward"], e["up"])})
    return regions


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:])[0]).resolve()
    overlay3 = out / "eye-overlay3.json"
    overlay = overlay3 if overlay3.is_file() else out / "eye-overlay2.json"
    mode = "eye_mapping3" if overlay == overlay3 else "eye_mapping2"
    doc = json.loads(overlay.read_text("utf-8"))
    # An overlay may name the EXACT repaired successor (top-level "destination": {path, sha256});
    # otherwise the approved budget mesh is the destination.
    dest = doc.get("destination") or {"path": str(BUDGET), "sha256": BUDGET_SHA}
    dest_path = Path(dest["path"])
    dest_path = dest_path if dest_path.is_absolute() else REPO / dest_path
    for p, sha in ((SOURCE, SOURCE_SHA), (dest_path, dest["sha256"])):
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"REFUSED: {p} does not match its bound sha256")
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC",
                        candidate_path=dest_path, candidate_sha256=dest["sha256"], source_path=SOURCE,
                        source_sha256=SOURCE_SHA, stage="relay_eye_semantics" if mode == "eye_mapping3" else "relay_eye_boundary", operation_id=out.name,
                        app_project_path=str(REPO), region=regions_from_overlay(doc), mode=mode,
                        overlay=str(overlay))
    r = lp.publish(REPO, ident)
    print(json.dumps({k: r[k] for k in ("preview_id", "state", "pid", "queued") if k in r}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
