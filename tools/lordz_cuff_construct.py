"""Construct the ONE left-cuff prototype (clean, closed, modeled) and measure it against the exact approved hand (no network, no credits).

    python -m tools.lordz_cuff_construct --fit-scene <body+armature blend> --wrist-spec <wrist-boundary-spec.json> --check <dir with classification.json> --out <new dir> [--rim-station-mm -67.3] [--length-mm 80]

The Meshy cuff is the SHAPE and PLACEMENT REFERENCE only (rim station = its native station on the arm, ring stations/widths from its measured census, emblem zone = its ring-free panel); the
geometry is constructed (`blender_scripts/authoring/lordz_cuff_construct.py`), then verified with the volumetric hand clearance (rest + nine poses) and an elbow-90 check.  Swept clearance is the
VERIFIER here, never the author of the placement.  Nothing is exported, registered, textured or approved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from tools import lordz_cuff_hand_check as HC  # noqa: E402

BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
RINGS = [{"from_rim_mm": 4.0, "width_mm": 3.5, "height_mm": 0.75}, {"from_rim_mm": 16.5, "width_mm": 4.5, "height_mm": 0.82}, {"from_rim_mm": 65.0, "width_mm": 6.5, "height_mm": 0.93}]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-scene", required=True)
    ap.add_argument("--wrist-spec", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rim-station-mm", type=float, default=-67.3)
    ap.add_argument("--length-mm", type=float, default=80.0)
    ap.add_argument("--contour-from", default="", help="a hand-clearance measurement dir of a cuff built at the SAME cap rim: its pose-swept requirement becomes the contoured opening (per-sector distal limit)")
    ap.add_argument("--angles", type=int, default=72)
    ap.add_argument("--step-mm", type=float, default=3.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cl = json.loads((Path(a.check) / "classification.json").read_text("utf-8"))
    ws = json.loads(Path(a.wrist_spec).read_text("utf-8"))
    mat = json.loads((HERE / "avatar-projects/lord-z/materials/shared-material-proposal.json").read_text("utf-8"))["materials"]
    fr = cl["frame"]
    h, k = np.array(fr["h"]), np.array(fr["k"])
    dorsal = -np.array(ws["palm_dir"])
    az = math.degrees(math.atan2(float(dorsal @ k), float(dorsal @ h)))
    rim_sectors = None
    contour_rec = None
    if a.contour_from:
        from factory.avatar import cuff_hand_clearance as H
        from tools.lordz_cuff_placement_diagnostic import kabsch
        z = np.load(Path(a.contour_from) / "placement.npz")
        hands = {}
        for name in H.POSES:
            if name == "rest":
                hands[name] = z["V__rest"].astype(float)
            else:
                R, t_ = kabsch(z["cuffV__rest"].astype(float), z[f"cuffV__{name}"].astype(float))
                hands[name] = (z[f"V__{name}"].astype(float) - t_) @ R
        sw = H.swept_requirement(hands, z["tri"], z["tri_class"], z["axis"], z["origin"])
        fit = H.fit_swept_contour(sw["requirement_mm"])
        rim_sectors = [min(float(x), a.rim_station_mm) for x in H.contour_to_sectors(fit["contour_mm"])]
        contour_rec = {"source_check": a.contour_from, "swept_requirement_min_mm": float(np.nanmin(sw["requirement_mm"])), "contour_min_max_mm": [min(rim_sectors), max(rim_sectors)],
                       "method": "pose-swept protected-hand requirement per sector (rest + nine poses, forearm-rigid cuff frame), smooth periodic contour with the declared margin (Amendment A1 machinery), capped at the cap rim"}
    spec = {"out": str(out / "cuff-construct.blend"), "check_out": str(out / "cuff-check.blend"), "frame": {x: fr[x] for x in ("origin_mm", "axis", "h", "k")},
            "rim_station_mm": a.rim_station_mm, "rim_sector_mm": rim_sectors, "length_mm": a.length_mm, "angles": a.angles, "station_step_mm": a.step_mm, "clearance_mm": 1.0, "wall_mm": 3.0, "rings": RINGS,
            "emblem": {"azimuths_deg": [round(az + d, 3) for d in (0.0, 120.0, -120.0)], "from_rim_mm": 40.75, "height_mm": 34.0, "raise_mm": 1.2},
            "materials": {"black_cloth": mat["black_cloth"]["base_rgb"], "gold": mat["gold_metal"]["base_rgb"], "emerald": mat["emerald_gem"]["base_rgb"]}}
    (out / "construct-spec.json").write_bytes(json.dumps(spec, indent=1).encode())
    r = subprocess.run([BLENDER, "-b", "--factory-startup", a.fit_scene, "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/authoring/lordz_cuff_construct.py"), "--", str(out / "construct-spec.json")],
                       capture_output=True, text=True, timeout=3600)
    (out / "construct.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not (out / "cuff-construct.blend").is_file() or not (out / "cuff-check.blend").is_file():
        print("REFUSED: the construction failed\n" + (r.stdout + r.stderr)[-3000:])
        return 2
    rep = json.loads((out / "cuff-construct.blend.construct.json").read_text("utf-8"))
    rc = HC.main(["--blend", str(out / "cuff-check.blend"), "--cuff", "Garment_Cuff_Left_CHECK", "--side", "Left", "--out", str(out / "check")])
    rec = {"schema": "af-cuff-prototype-record/1", "status": "PENDING_GARY_VISUAL_VERDICT", "side": "Left", "construction": rep, "spec": spec,
           "construct_blend": str(out / "cuff-construct.blend"), "construct_blend_sha256": sha(out / "cuff-construct.blend"), "check_blend_sha256": sha(out / "cuff-check.blend"),
           "hand_check_exit": rc, "hand_report": str(out / "check/hand-clearance-report.json"), "hand_report_sha256": sha(out / "check/hand-clearance-report.json"),
           "contoured_opening": contour_rec, "placement_basis": "Meshy cuff's native station on the arm (shape/placement reference); not an inferred wrist plane, not a rig weight, not a hand registration"}
    (out / "prototype.json").write_bytes((json.dumps(rec, indent=1) + "\n").encode())
    print(json.dumps({"triangles": rep["triangles_total"], "objects": rep["objects"], "hand_check_exit": rc}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
