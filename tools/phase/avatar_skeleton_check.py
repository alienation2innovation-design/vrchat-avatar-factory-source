"""R-D1 detector: does the Unity humanoid Avatar's STORED skeleton (ModelImporter.humanDescription.skeleton, serialized in the FBX .meta) still describe the live model?

Why it exists: the importer keeps that list across an in-place FBX replacement, so a moved elbow leaves the Avatar built from the OLD bone lengths and `SetHumanPose` relocates the bones to them
(ship-r5: upper arm 173.1 mm stored vs 218.1 mm live, elbow moved 45.0 mm on both sides).  An inherited .meta is a silent divergence source; this check is its permanent guard.

Input: the JSON written by `ArmDivergence.Run` (tools/phase/ArmDivergence.cs.txt): `skeleton` (stored local positions) and `scene_all` (the instantiated prefab's local positions).
A bone is compared by the LENGTH of its local position (its distance from its parent), which is rotation-free.  Tolerance 2 mm.   python -m tools.phase.avatar_skeleton_check <arm-divergence.json>
"""
from __future__ import annotations

import json
import math
import sys

TOLERANCE_MM = 2.0
#: the root and the armature carry no bone length
SKIP = {"Armature"}


def _len(v):
    return math.sqrt(sum(float(x) ** 2 for x in v))


def check(doc: dict, tolerance_mm: float = TOLERANCE_MM) -> dict:
    stored = {s["name"]: _len(s["position"]) for s in doc.get("skeleton", [])}
    live = {}
    for s in doc.get("scene_all", []):
        live.setdefault(s["name"], _len(s["local"]))
    rows, missing = [], []
    for name, a in stored.items():
        if name in SKIP:
            continue
        if name not in live:
            continue                       # a stored bone the prefab does not carry (e.g. the model root) is not a length mismatch
        d = abs(a - live[name]) * 1000.0
        rows.append({"bone": name, "stored_mm": round(a * 1000, 3), "live_mm": round(live[name] * 1000, 3), "diff_mm": round(d, 3)})
    if not rows:
        missing.append("no bone is present in both the stored skeleton and the scene: nothing was compared")
    bad = [r for r in rows if r["diff_mm"] > tolerance_mm]
    return {"schema": "af-avatar-skeleton-check/1", "tolerance_mm": tolerance_mm, "compared": len(rows),
            "result": "FAIL" if (bad or missing) else "PASS", "mismatched": sorted(bad, key=lambda r: -r["diff_mm"]), "problems": missing}


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    res = check(json.load(open(argv[0], encoding="utf-8")))
    print(json.dumps(res, indent=1))
    return 0 if res["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
