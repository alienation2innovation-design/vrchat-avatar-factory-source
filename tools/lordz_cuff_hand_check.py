"""Measure a cuff against the exact approved hand: classification, 1 mm volumetric clearance, 72-sector gap, rest and every pose (no network, no credits).

    python -m tools.lordz_cuff_hand_check --blend <blend with the approved body, armature and the cuff> --cuff Garment_Cuff_Left --side Left --out <new dir>

Runs `blender_scripts/qa/lordz_cuff_placement_export.py` (read-only), then judges the arrays with `factory.avatar.cuff_hand_clearance` and writes
`hand-clearance-report.json` (binding + rest + poses + the problems found).  Exit 0 only when the report has no problems.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import cuff_hand_clearance as H  # noqa: E402

BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
APPROVED_HAND = "b328e3823647d664a506a498e42eacf83237ebe5536e0608994bd9a02f170293"


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--cuff", required=True)
    ap.add_argument("--side", default="Left")
    ap.add_argument("--out", required=True)
    ap.add_argument("--axis-projection", default="C:/Projects/vrchat-avatar-factory/builds/_vault/appearance/lord-z/astral-diamond-candidate04/projection.json")
    ap.add_argument("--base-sha256", default=APPROVED_HAND, help="sha256 of the approved hand/body geometry base the blend was built on (b328e382)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = {"cuff_object": a.cuff, "side": a.side, "npz": str(out / "placement.npz"), "classification": str(out / "classification.json"), "poses": list(H.POSES),
            "axis_projection": {"path": a.axis_projection, "entry": 0 if a.side == "Left" else 1}}
    (out / "spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    r = subprocess.run([BLENDER, "-b", "--factory-startup", a.blend, "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/qa/lordz_cuff_placement_export.py"), "--", str(out / "spec.json")],
                       capture_output=True, text=True, timeout=3600)
    (out / "export.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not (out / "placement.npz").is_file():
        print("REFUSED: the export failed\n" + (r.stdout + r.stderr)[-2500:])
        return 2
    cl = json.loads((out / "classification.json").read_text("utf-8"))
    z = np.load(out / "placement.npz")
    tri, tcls, axis, origin = z["tri"], z["tri_class"], z["axis"], z["origin"]
    report = {"schema": "af-cuff-hand-clearance-report/1", "blend": {"path": a.blend, "sha256": sha(a.blend)}, "cuff_object": a.cuff, "side": a.side,
              "binding": {**cl["binding"], "sectors_interpolated": cl["wrist_profile"]["sectors_interpolated"], "hand_geometry_sha256": a.base_sha256, "classification_sha256": sha(out / "classification.json")},
              "wrist_profile": cl["wrist_profile"], "poses": {}}
    for name in H.POSES:
        ov = cl["bvh_overlap"][name]
        rec = H.analyse(z[f"cuffV__{name}"].astype(float), z[f"cuffF__{name}"], z[f"V__{name}"].astype(float), tri, tcls, axis, origin, bvh_overlap_pairs=ov["pairs"], judge_gap=(name == "rest"), trust_sign=False)
        rec["bvh_overlap_cuff_faces"] = ov["cuff_faces"]
        if name == "rest":
            report["rest"] = rec
        else:
            report["poses"][name] = rec
    report["problems"] = H.clearance_problems(report, [a.base_sha256])
    (out / "hand-clearance-report.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    rest = report["rest"]
    summ = {"protected_triangles": rest["protected_triangles"], "boundary_mm_from_joint": [cl["wrist_profile"]["boundary_min_mm"], cl["wrist_profile"]["boundary_mean_mm"], cl["wrist_profile"]["boundary_max_mm"]],
            "rest": {k: rest.get(k) for k in ("bvh_overlap_pairs", "intersecting_cuff_faces", "intersecting_cuff_faces_total", "covered_protected_samples", "covered_protected_samples_total",
                                               "min_signed_clearance_mm", "min_distance_to_protected_mm", "gap_min_mm", "gap_max_mm", "sectors_measured")},
            "poses": {n: {"bvh_pairs": p["bvh_overlap_pairs"], "intersecting_faces": p["intersecting_cuff_faces_total"], "covered_samples": p["covered_protected_samples_total"],
                          "min_distance_mm": round(p["min_distance_to_protected_mm"], 2)} for n, p in report["poses"].items()},
            "problems": len(report["problems"]), "report_sha256": sha(out / "hand-clearance-report.json")}
    print(json.dumps(summ, indent=1))
    for p in report["problems"]:
        print(" -", p[:230])
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
