"""Waviness / crease amplitude of a surface region at every stage, resolution independent: area-weighted surface samples (one per mm^2) inside the region, and for each sample the distance to the best-fit plane of the samples within RHO
of it (a fold of 2-10 mm reads as a deviation of that size; a smooth billow reads as its small sag).  The same measurement on the untouched original (registered), each shaping stage, the fitted source, the retopologised shell and the final.
python -B waviness_by_stage.py STAGES.pkl M15_ARTIFACTS.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase.surface_metrics import RHO, deviation_mm, samples, stat      # noqa: E402

REGIONS = {"front_right_hip": ((-0.12, -0.10, 0.85), 0.07), "back_right_fold": ((-0.12, 0.10, 0.82), 0.07)}


if __name__ == "__main__":
    st = pickle.loads(Path(sys.argv[1]).read_bytes())
    arts = pickle.loads(Path(sys.argv[2]).read_bytes())
    Fk = st["G"][st["keep"]]
    meshes = [("original (registered, untouched)", st["W"], Fk)]
    for name, V in st["snaps"].items():
        if name == "_start":
            continue
        meshes.append((name, V, Fk))
    for nm, label in (("trousers.fitted_source.npz", "fitted source (after source-fit)"), ("trousers.prefit.npz", "retopologised shell"), ("trousers.npz", "final (m15)")):
        a = np.load(io.BytesIO(arts[nm]))
        meshes.append((label, a["V"].astype(float), a["F"].astype(np.int64)))
    out = {}
    for label, V, F in meshes:
        out[label] = {}
        for rn, (c, r) in REGIONS.items():
            out[label][rn] = stat(samples(np.asarray(V, float), F, c, r))
        print(label, json.dumps(out[label]), flush=True)
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
