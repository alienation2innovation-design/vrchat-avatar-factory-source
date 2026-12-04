"""Is T4's required push real intrusion or a sign error?  T4 reads need0 = 2.4 mm - signed clearance with the sign from z-column ray parity on a 2 mm grid (ColumnInside, exact only 'except within about a millimetre of the surface').
Here the sign of every retopologised-shell vertex within 15 mm of the body is re-decided by the generalised winding number (exact for a closed body) and need0 is recomputed.  Diagnostic; nothing is gated by it.
python -B t4_sign_audit.py ARTIFACTS.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL, s2_garment_derive as D     # noqa: E402

arts = pickle.loads(Path(sys.argv[1]).read_bytes())
a = np.load(io.BytesIO(arts["trousers.prefit.npz"]))
loV, loF = a["V"].astype(float), a["F"].astype(np.int64)
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
raw = np.abs(D._ORIG_SIGNED(loV, BV, BF) if D._ORIG_SIGNED else CL.signed_clearance(loV, BV, BF)) * 1000.0
D.install_robust_sign()
sc_col = CL.signed_clearance(loV, BV, BF) * 1000.0                       # T4's own reading (column parity sign)
near = np.flatnonzero(raw < 15.0)
wn = D.winding_inside(loV[near], BV, BF)
sc_w = np.abs(sc_col).copy()
sc_w = np.where(sc_col >= 0, sc_col, -sc_col)                             # |d|
signed_w = np.abs(raw)
signed_w = np.where(np.isin(np.arange(len(loV)), near), np.where(np.isin(np.arange(len(loV)), near), 0, 0), 0)
sw = np.abs(sc_col).copy()
inside_w = np.zeros(len(loV), bool)
inside_w[near] = wn > 0.5
sw = np.where(inside_w, -np.abs(sc_col), np.abs(sc_col))
need_col = np.maximum(0, 2.4 - sc_col)
need_win = np.maximum(0, 2.4 - sw)
flip = np.flatnonzero((sc_col < 0) != inside_w & (np.arange(len(loV)) >= 0) & (raw < 15.0))
rows = [{"v": int(i), "xyz_m": [round(float(x), 4) for x in loV[i]], "distance_mm": round(float(abs(sc_col[i])), 2), "column_parity_inside": bool(sc_col[i] < 0), "winding_number": round(float(wn[np.searchsorted(near, i)]), 3), "need_column_mm": round(float(need_col[i]), 2), "need_winding_mm": round(float(need_win[i]), 2)}
        for i in np.argsort(-need_col)[:40]]
res = {"shell_vertices": int(len(loV)), "near_body_vertices": int(len(near)), "T4_with_column_parity_mm": float(need_col.max()), "T4_with_winding_number_mm": float(need_win.max()),
       "vertices_needing_push_column": int((need_col > 0).sum()), "vertices_needing_push_winding": int((need_win > 0).sum()), "vertices_over_cap_column": int((need_col > 8).sum()), "vertices_over_cap_winding": int((need_win > 8).sum()),
       "sign_disagreements": int(len(flip)), "disagreement_distance_mm": {"max": float(np.abs(sc_col[flip]).max()) if len(flip) else 0.0, "p50": float(np.median(np.abs(sc_col[flip]))) if len(flip) else 0.0}, "worst_by_column_need": rows}
Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: v for k, v in res.items() if k != "worst_by_column_need"}, indent=1))
for r in rows[:14]:
    print(r)
