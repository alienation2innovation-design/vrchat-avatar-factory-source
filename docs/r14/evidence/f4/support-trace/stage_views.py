"""Matched renders (identical orthographic cameras, scale, lighting) of the front-right hip, back-right hip and waist for the untouched original (registered), shaping stages, fitted source, retopologised shell and final: textured where the stage still carries the
source UVs, clay everywhere.  Diagnostic.  python -B stage_views.py STAGES.pkl M15_ARTIFACTS.pkl OUT_ROOT"""
import io, json, pickle, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR, render_board as RB     # noqa: E402

st = pickle.loads(Path(sys.argv[1]).read_bytes()); arts = pickle.loads(Path(sys.argv[2]).read_bytes()); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
src = np.load(io.BytesIO(arts["trousers.source.npz"]))
F, UV, inv, keep = src["F"].astype(np.int32), src["UV"].astype(np.float32), st["inv"], st["keep"]
alb = out / "albedo.png"
alb.write_bytes(arts["trousers_source_albedo.png"])
VIEWS = [{"name": "hip_front_right", "target": [-0.12, -0.10, 0.84], "dir": [-0.45, -1, 0.1], "dist": 6, "ortho_scale": 0.34},
         {"name": "hip_back_right", "target": [-0.12, 0.10, 0.82], "dir": [-0.45, 1, 0.1], "dist": 6, "ortho_scale": 0.34},
         {"name": "waist_back", "target": [0, 0.08, 0.98], "dir": [0, 1, 0.1], "ortho_scale": 0.55},
         {"name": "waist_front", "target": [0, 0, 0.98], "dir": [0, -1, 0.1], "ortho_scale": 0.55}]
base = {"res": [900, 1100], "samples": 16, "body_blend": CR.BODY_BLEND, "body": CR.BODY}
import os
SEL = os.environ.get("STAGES", "original,envelope,silhouette3").split(",")
ALL = {"original": st["W"], "profile": st["snaps"]["profile"], "standoff": st["snaps"]["standoff-snap"], "envelope": st["snaps"]["envelope"], "preport": st["snaps"]["pre-port-clearance"], "lobeflat": st["snaps"]["lobe-flatten"], "flapflat": st["snaps"]["flap-flatten"], "sil1": st["snaps"]["silhouette-1"], "sil2": st["snaps"]["silhouette-2"], "silhouette3": st["snaps"]["silhouette-3"]}
stages = {k: ALL[k] for k in SEL}
jobs = []
for name, Ws in stages.items():
    p = out / (name + ".npz"); np.savez(p, V=Ws[inv].astype(np.float32), F=F, UV=UV)
    jobs += [(name + "_tex", {"npz": str(p), "albedo": str(alb)}), (name + "_clay", {"npz": str(p)})]
fs = out / "fitted.npz"; a = np.load(io.BytesIO(arts["trousers.fitted_source.npz"])); np.savez(fs, V=a["V"], F=a["F"])
jobs.append(("fitted_clay", {"npz": str(fs)}))
for nm, label in (("trousers.prefit.npz", "retopo_clay"), ("trousers.npz", "final_clay")):
    p = out / (label + ".npz"); a = np.load(io.BytesIO(arts[nm])); np.savez(p, V=a["V"], F=a["F"]); jobs.append((label, {"npz": str(p)}))
ex = Path(sys.argv[2]).parent / "m15/review-extra/trousers.fitted_source_preview.npz"
if ex.is_file():
    jobs.append(("fitted_tex", {"npz": str(ex), "albedo": str(alb)}))
for label, piece in jobs:
    spec = {**base, "pieces": [piece], "out": str(out / label), "views": VIEWS}
    (out / label).mkdir(parents=True, exist_ok=True)
    (out / label / "spec.in.json").write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
    r = RB.render(str(out / label / "spec.in.json"), True)
    print(label, len(r["views"]), flush=True)
