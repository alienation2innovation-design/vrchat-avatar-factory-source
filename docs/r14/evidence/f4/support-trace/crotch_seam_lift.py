"""Offline: raise the crotch seam (the vertices where the two legs meet at the midline) to the join floor by a smooth displacement field on the shaped shell, no face deleted, no vertex added.
Measures the join height, leg gap, edge stretch and clearance.  Diagnostic only.   python -B crotch_seam_lift.py CAPTURE.pkl [TARGET_Z]"""
import sys, json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
sys.argv = [sys.argv[0], sys.argv[1], "x", "3.0"] + sys.argv[2:]
src = open(REPO / "docs/r14/evidence/f4/support-trace/shaping_clearance_limit.py").read().split('res = {"pre_shaping"')[0]
g = {"__file__": str(REPO / "docs/r14/evidence/f4/support-trace/shaping_clearance_limit.py")}
exec(compile(src, "x", "exec"), g)
from tools.phase import crotch_junction as CJ, clearance as CL
from tools.phase import s6t_run as T
Fk, Ws0, BV, BF = g["Fk"], g["Ws0"], g["BV"], g["BF"]
P = g["run"]("limit", iters=60)
TARGET = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8275
used = np.unique(Fk.reshape(-1))


def report(tag, Q):
    m = CJ.measure(Q, Fk, 0.30)
    e = np.concatenate([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]])
    l0 = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    l1 = np.linalg.norm(Q[e[:, 0]] - Q[e[:, 1]], axis=1)
    r = l1 / np.maximum(l0, 1e-9)
    sel = used[(np.abs(Q[used, 0]) < 0.03) & (Q[used, 2] > 0.7) & (Q[used, 2] < 0.9)]
    sc = CL.signed_clearance(Q[sel], BV, BF) * 1000
    print(tag, "join", m["join_z_contour_connectivity"], "gap", m["leg_gap"]["status"], round(m["leg_gap"].get("min_gap_over_required") or 0, 2), "max stretch %.2f edges>4x %d" % (r.max(), (r > 4).sum()), "clearance near seam min %.1f p5 %.1f" % (sc.min(), np.percentile(sc, 5)), flush=True)


report("shaped (no lift)", P)
seed = used[(np.abs(P[used, 0]) < 0.012) & (P[used, 2] > 0.74) & (P[used, 2] < TARGET)]
print("seed vertices", len(seed), "z range", P[seed, 2].min().round(3), P[seed, 2].max().round(3))
for radius in (0.04, 0.07):
    delta = np.zeros((len(seed), 3))
    delta[:, 2] = TARGET - P[seed, 2]
    fld = np.nan_to_num(T.harmonic_spread(P, Fk, seed, delta, radius), nan=0.0)
    report("lift radius %.2f" % radius, P + fld)
