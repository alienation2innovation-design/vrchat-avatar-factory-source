"""Build ONE smooth-contour clay interface from the approved hand's pose-swept volume and measure it against the frozen contract incl. Amendment A1 (no spend, no network).

    python -m tools.lordz_cuff_swept_placement --check <dir of a hand-clearance measurement on the same body> --base <fixture .blend> --out <new dir>

1. the protected hand of REST and every pose is carried into the cuff's own frame (the forearm-rigid cuff's motion, Kabsch) and the pose-swept requirement is taken per 2.5-degree bin;
2. the smooth periodic contour is fitted (18-control B-spline, linear programme, `margin` proximal of the requirement in every bin);
3. ONE clay envelope is built on that contour (`blender_scripts/authoring/lordz_cuff_fit_envelope.py`), measured with `tools.lordz_cuff_hand_check` (exact hand, 1 mm, 72 sectors, rest and
   every pose), and judged with the swept record.  No iteration: whatever is measured is reported.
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
from tools import lordz_cuff_hand_check as HC  # noqa: E402
from tools.lordz_cuff_placement_diagnostic import kabsch  # noqa: E402

BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", default="Left")
    ap.add_argument("--length-mm", type=float, default=75.0)
    a = ap.parse_args(argv)
    chk, out = Path(a.check), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(chk / "placement.npz")
    cl = json.loads((chk / "classification.json").read_text("utf-8"))
    tri, tcls, axis, origin = z["tri"], z["tri_class"], z["axis"], z["origin"]
    hands = {}
    for name in H.POSES:
        if name == "rest":
            hands[name] = z["V__rest"].astype(float)
        else:
            R, t = kabsch(z["cuffV__rest"].astype(float), z[f"cuffV__{name}"].astype(float))
            hands[name] = (z[f"V__{name}"].astype(float) - t) @ R
    sw = H.swept_requirement(hands, tri, tcls, axis, origin)
    fit = H.fit_swept_contour(sw["requirement_mm"])
    sector_rim = H.contour_to_sectors(fit["contour_mm"])
    swept = H.build_swept_record(sw, fit)
    (out / "swept-record.json").write_text(json.dumps({"requirement_mm": sw["requirement_mm"].tolist(), "rest_mm": sw["rest_mm"].tolist(), "pose": sw["pose"], "region": sw["region"],
                                                      "filled_bins": sw["filled_bins"], "contour_mm": fit["contour_mm"].tolist(), "control_values_mm": fit["control_values_mm"].tolist(),
                                                      "max_violation_mm": fit["max_violation_mm"], "sector_rim_mm": sector_rim.tolist(), "swept": swept}), "utf-8")
    spec = {"out": str(out / "envelope.blend"), "side": a.side, "frame": {k: cl["frame"][k] for k in ("origin_mm", "axis", "h", "k")}, "rim_station_mm": [float(x) for x in sector_rim],
            "length_mm": a.length_mm, "clearance_mm": 1.0, "wall_mm": 3.0}
    (out / "envelope-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    r = subprocess.run([BLENDER, "-b", "--factory-startup", a.base, "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/authoring/lordz_cuff_fit_envelope.py"), "--", str(out / "envelope-spec.json")],
                       capture_output=True, text=True, timeout=3600)
    (out / "envelope.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not (out / "envelope.blend").is_file():
        print("REFUSED: envelope build failed\n" + (r.stdout + r.stderr)[-2000:])
        return 2
    HC.main(["--blend", str(out / "envelope.blend"), "--cuff", f"Cuff_FitEnvelope_{a.side}", "--side", a.side, "--out", str(out / "check")])
    rep = json.loads((out / "check/hand-clearance-report.json").read_text("utf-8"))
    rep["swept"] = swept
    rep["problems"] = H.clearance_problems(rep, [HC.APPROVED_HAND])
    (out / "check/hand-clearance-report-swept.json").write_text(json.dumps(rep, indent=1) + "\n", "utf-8")
    rest = rep["rest"]
    summary = {"state": "PENDING_MECHANICAL_INTERFACE_REVIEW", "rest": {k: rest.get(k) for k in ("bvh_overlap_pairs", "covered_protected_samples_total", "gap_min_mm", "gap_max_mm", "sectors_measured")},
               "median_neutral_gap_mm": float(np.median([g for g in rest["sector_gap_mm"] if g is not None])),
               "relaxed_sectors": len(swept["relaxed_sectors"]), "max_required_retreat_mm": max(swept["required_retreat_mm"]),
               "poses": {n: {"bvh_pairs": p["bvh_overlap_pairs"], "covered_samples": p["covered_protected_samples_total"], "min_distance_mm": round(p["min_distance_to_protected_mm"], 2)} for n, p in rep["poses"].items()},
               "problems": rep["problems"], "report_sha256": sha(out / "check/hand-clearance-report-swept.json"), "envelope_sha256": sha(out / "envelope.blend")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
    print(json.dumps(summary, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
