"""Build the CLAY FIT ENVELOPE for a cuff and iterate its per-sector distal contour until the volumetric hand clearance passes at rest (no spend, no network).

    python -m tools.lordz_cuff_placement --base <fixture .blend> --classification <classification.json of any measurement on the same body> --side Left --out <new dir>

Each iteration: build `Cuff_FitEnvelope_<Side>` (blender_scripts/authoring/lordz_cuff_fit_envelope.py) with the current per-sector rim contour, measure it with
`tools.lordz_cuff_hand_check` (exact approved hand, 1 mm, 72 sectors, rest and every pose), and move each sector's rim by its measured gap error.  Stops when rest passes or
after MAX_ITER; the report of every iteration is kept.  The pose results are reported as measured (a pass at rest is never enough).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import cuff_hand_clearance as H  # noqa: E402
from tools import lordz_cuff_hand_check as HC  # noqa: E402

BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
TARGET_GAP_MM = 2.2
MAX_ITER = 6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--classification", required=True)
    ap.add_argument("--side", default="Left")
    ap.add_argument("--out", required=True)
    ap.add_argument("--length-mm", type=float, default=75.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cl = json.loads(Path(a.classification).read_text("utf-8"))
    frame = cl["frame"]
    cs = np.array(cl["wrist_profile"]["protected_boundary_mm_from_joint_by_sector"], float)
    rim = cs - TARGET_GAP_MM
    history = []
    for it in range(1, MAX_ITER + 1):
        d = out / f"iter-{it}"
        d.mkdir(exist_ok=True)
        spec = {"out": str(d / "envelope.blend"), "side": a.side, "frame": {k: frame[k] for k in ("origin_mm", "axis", "h", "k")}, "rim_station_mm": [float(x) for x in rim],
                "length_mm": a.length_mm, "clearance_mm": 1.0, "wall_mm": 3.0}
        (d / "envelope-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
        r = subprocess.run([BLENDER, "-b", "--factory-startup", a.base, "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/authoring/lordz_cuff_fit_envelope.py"), "--", str(d / "envelope-spec.json")],
                           capture_output=True, text=True, timeout=3600)
        (d / "envelope.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
        if not (d / "envelope.blend").is_file():
            print("REFUSED: envelope build failed\n" + (r.stdout + r.stderr)[-2000:])
            return 2
        rc = HC.main(["--blend", str(d / "envelope.blend"), "--cuff", f"Cuff_FitEnvelope_{a.side}", "--side", a.side, "--out", str(d / "check")])
        rep = json.loads((d / "check/hand-clearance-report.json").read_text("utf-8"))
        rest = rep["rest"]
        gaps = [g for g in rest["sector_gap_mm"]]
        history.append({"iteration": it, "gap_min_mm": rest["gap_min_mm"], "gap_max_mm": rest["gap_max_mm"], "intersecting_faces": rest["intersecting_cuff_faces_total"],
                        "covered_samples": rest["covered_protected_samples_total"], "problems": len(rep["problems"]), "rest_problems": [p for p in rep["problems"] if p.startswith("rest")]})
        rest_ok = not [p for p in rep["problems"] if p.startswith("rest")]
        if rest_ok or it == MAX_ITER:
            break
        corr = np.array([0.0 if g is None else (g - TARGET_GAP_MM) for g in gaps])
        rim = rim + corr
    (out / "history.json").write_text(json.dumps({"target_gap_mm": TARGET_GAP_MM, "history": history, "final_iteration": it, "final_blend": str(d / "envelope.blend"),
                                                  "final_report": str(d / "check/hand-clearance-report.json")}, indent=1), "utf-8")
    print(json.dumps(history, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
