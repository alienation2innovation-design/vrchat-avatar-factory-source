"""Build ONE real left-cuff candidate from the source-bound feasibility fit (no spend, one Blender writer at a time).

    python -m tools.lordz_cuff_candidate --data-root <data root> --fit <diag-fit.blend> --side Left --out <new dir>

Stages (every stage reads, none overwrites):
  1. FORM  the existing grid-projection retopology (`blender_scripts/authoring/lordz_garment_tubes.py`): a structured all-quad closed solid whose OUTER
           profile is the Meshy cuff (fitted rigidly at the approved wrist by `lordz_cuff_feasibility_scene.py`), ragged rims cleaned by the lane's
           smoothing, INNER surface the approved body + clearance, the Meshy stand-off (bead and groove profile) preserved; band extents = candidate04's own
           band limits; own analytic UVs; weights from the approved body.  Nothing is invented: no wrap, no spacer, no gem geometry.
  2. APPEARANCE  the EXACT Astral Diamond (candidate04 art, projection, channel rules) re-authored on the cuff's own UVs by `tools.lordz_garment_author`; the
           emblem frame is candidate04's, moved rigidly with the cuff so the diamond keeps the same place within the band.  No legacy pixel is read.
  3. MATERIALS  `lordz_garment_build.run_materials`: the only way a candidate gets materials (body neutralized, rejected cuffs removed).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from tools import lordz_garment_build as GB  # noqa: E402

FORM_PARAMS = {"thickness_min_m": 0.0034, "wall_max_m": 0.0046, "rim_segments": 8, "rim_bulge": 0.9, "smooth_t": 0.6, "smooth_th": 1.2, "standoff_max_m": 0.0095,
               "standoff_axial_only": True, "body_smooth_t": 2.5, "body_smooth_th": 3.0, "fourier_tube": True, "fourier_cover": 98.0, "clearance_m": 0.0035}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--side", default="Left", choices=["Left", "Right"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, fit, out = Path(a.data_root), Path(a.fit), Path(a.out)
    side = a.side
    out.mkdir(parents=True, exist_ok=False)
    rep = json.loads(Path(str(fit) + ".fit-report.json").read_text("utf-8"))["sides"][side]
    P = np.array(rep["frame"]["distal_rim_centre"])
    u = np.array(rep["frame"]["axis_toward_hand"])
    cfg = json.loads((root / GB.PROJ).read_text("utf-8"))
    c4 = cfg["cuffs"][0 if side == "Left" else 1]
    d_mean = float(np.mean(c4["ring_limits"]["distal_m"]))
    p_mean = float(np.mean(c4["ring_limits"]["proximal_m"]))
    origin = P - u * d_mean                                          # candidate04's distal limit lands on the cleaned distal rim at the wrist
    sgn = 1 if side == "Left" else -1
    g = {**GB.COMMON, **FORM_PARAMS, "name": f"Garment_Cuff_{side}", "origin": [float(x) for x in origin], "axis": [float(x) for x in u], "toward_body": [-sgn, 0, 0],
         "source_blend": str(fit), "source_objects": [f"Cuff_Meshy_Fit_{side}"], "arm_source_objects": [f"ARMREF_MeshyArm_Fit_{side}"], "rings": 64, "segments": 96,
         "t_range": [p_mean, d_mean]}
    spec = {"garments": [g], "remove_objects": ["LeftForearmCuff", "RightForearmCuff"]}
    (out / "tubes-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    geo = out / "cuff-form.blend"
    r = GB.blender(root / GB.BASE, "blender_scripts/authoring/lordz_garment_tubes.py", out / "tubes-spec.json", geo)
    (out / "form-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not geo.is_file():
        raise SystemExit("REFUSED: form stage failed:\n" + (r.stdout + r.stderr)[-2500:])
    name = g["name"]
    r = GB.blender(geo, "blender_scripts/qa/lordz_garment_extract.py", out / "arrays.npz", name)
    if not (out / "arrays.npz").is_file():
        raise SystemExit("REFUSED: extract failed:\n" + (r.stdout + r.stderr)[-1500:])
    frames = {side: {"origin": [float(x) for x in origin], "axis": [float(x) for x in u], "t0": p_mean, "t1": d_mean}}
    (out / "cuff-frames.json").write_text(json.dumps(frames, indent=1), "utf-8")
    sub = subprocess.run([sys.executable, "-m", "tools.lordz_garment_author", "--data-root", str(root), "--arrays", str(out / "arrays.npz"), "--out", str(out / "textures"),
                          "--garments", name, "--sizes", f"{name}=2048", "--cuff-frames", str(out / "cuff-frames.json")], capture_output=True, text=True, cwd=str(HERE))
    (out / "author-stage.log").write_text((sub.stdout or "") + (sub.stderr or ""), "utf-8")
    if sub.returncode:
        raise SystemExit("REFUSED: authoring failed:\n" + (sub.stdout + sub.stderr)[-2500:])
    bake = json.loads((out / "textures/bake.json").read_text("utf-8"))
    rep_dir = root / "builds/_work/lord-z-sale/c04-on-b328-20261011e"
    mspec = {"garments": {name: {"textures": {k: str(out / "textures" / v["path"]) for k, v in bake["garments"][name]["textures"].items()}}},
             "body_underlayer": {"material": "LB_Beeruz_Body", "images": {"basecolor": str(rep_dir / "body_base.png")}}}
    (out / "materials-spec.json").write_text(json.dumps(mspec, indent=1), "utf-8")
    cand = out / "candidate.blend"
    r = GB.run_materials(geo, out / "materials-spec.json", cand, root)
    (out / "materials-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:\n" + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"candidate": str(cand), "garment": name, "band_mm": round((d_mean - p_mean) * 1000, 1), "origin": [round(float(x), 5) for x in origin]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
