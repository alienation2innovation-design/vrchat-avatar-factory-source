"""Exact (generalised winding number) inside/outside test against the z-column parity test the pipeline uses, on the replay's own surfaces near the body.
Reports, per surface, how many near-body points the parity test classifies differently from the exact test, in which direction (parity says inside but the point is outside = phantom intrusion; parity says outside but the point is inside = hidden intrusion),
and the depth statistics of the genuine intrusions.   python -B sign_audit_surfaces.py ARTIFACTS.pkl OUT.json"""
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s2_garment_derive as D, surface_distance as SD     # noqa: E402

arts = pickle.loads(Path(sys.argv[1]).read_bytes())
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
MD = SD.MeshDistance(BV, BF)
CI = D.ColumnInside(BV, BF)


def load(name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


def audit(name, P, band_mm=15.0, zlo=0.55, zhi=1.12):
    t = time.time()
    P = P[(P[:, 2] >= zlo) & (P[:, 2] <= zhi)]
    d = MD.distance(P) * 1000.0
    near = d < band_mm
    Q, dq = P[near], d[near]
    par = CI.inside(Q)
    # the exact test costs O(points x body faces): it is run on every point the parity test calls inside (the phantom candidates) and on a random 4000-point sample of the rest (the hidden-intrusion estimate, scaled up)
    rng2 = np.random.default_rng(3)
    cand = np.flatnonzero(par)
    rest = np.flatnonzero(~par)
    pick = rng2.choice(rest, size=min(len(rest), 4000), replace=False) if len(rest) else rest
    wi = np.zeros(len(Q), bool)
    wi[cand] = D.winding_inside(Q[cand], BV, BF) > 0.5
    wi[pick] = D.winding_inside(Q[pick], BV, BF) > 0.5
    scale_rest = len(rest) / max(len(pick), 1)
    w = wi
    phantom, hidden = par & ~w, ~par & w
    genuine = w
    out = {"points_in_band": int(len(Q)), "exact_inside": int(w.sum()), "parity_inside": int(par.sum()), "phantom_intrusions(parity inside, exact outside)": int(phantom.sum()), "hidden_intrusions(parity outside, exact inside)_sampled": int(hidden.sum()), "hidden_estimate_for_all_points": int(round(hidden.sum() * scale_rest)), "points_in_exact_sample_of_the_rest": int(len(pick)),
           "phantom_distance_mm": {"max": float(dq[phantom].max()) if phantom.any() else 0.0, "p50": float(np.median(dq[phantom])) if phantom.any() else 0.0},
           "genuine_intrusion_depth_mm": {"max": float(dq[genuine].max()) if genuine.any() else 0.0, "p95": float(np.percentile(dq[genuine], 95)) if genuine.any() else 0.0, "count_deeper_than_4mm": int((dq[genuine] > 4.0).sum()), "count_deeper_than_2mm": int((dq[genuine] > 2.0).sum())},
           "hidden_depth_mm_max": float(dq[hidden].max()) if hidden.any() else 0.0, "seconds": round(time.time() - t, 1)}
    if genuine.any():
        G = Q[genuine]
        out["genuine_where"] = {"z": [round(float(G[:, 2].min()), 3), round(float(G[:, 2].max()), 3)], "x": [round(float(G[:, 0].min()), 3), round(float(G[:, 0].max()), 3)], "y": [round(float(G[:, 1].min()), 3), round(float(G[:, 1].max()), 3)]}
    if phantom.any():
        G = Q[phantom]
        out["phantom_where"] = {"z": [round(float(G[:, 2].min()), 3), round(float(G[:, 2].max()), 3)], "x": [round(float(G[:, 0].min()), 3), round(float(G[:, 0].max()), 3)], "y": [round(float(G[:, 1].min()), 3), round(float(G[:, 1].max()), 3)]}
    print(name, json.dumps(out), flush=True)
    return out


rng = np.random.default_rng(5)
res = {}
fV, fF = load("trousers.fitted_source.npz")
res["fitted_source_vertices"] = audit("fitted_source_vertices", fV)
V2, F2 = load("trousers.npz")
tri = V2[F2]
bary = rng.dirichlet([1.5, 1.5, 1.5], size=(len(F2), 8))
res["final_clearance_map_samples"] = audit("final_samples", np.vstack([V2, np.einsum("fkj,fjd->fkd", bary, tri).reshape(-1, 3)]))
loV, loF = load("trousers.prefit.npz")
res["retopologised_shell_vertices"] = audit("prefit_vertices", loV)
rV, rF = load("trousers.source.npz")
sel = rng.choice(len(rV), size=min(len(rV), 400000), replace=False)
res["registered_raw_source_sample"] = audit("raw_source_sample", rV[sel])
Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
