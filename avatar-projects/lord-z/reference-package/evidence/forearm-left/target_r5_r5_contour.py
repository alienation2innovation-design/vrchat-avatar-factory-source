"""silhouette of current vs target per station, from a dense flat subdivision of the SAME coarse surfaces (so what the coarse mesh shows): python -B r5_contour.py <tag>"""
import sys
import numpy as np
import r5_common as C
z = np.load(C.OUT / ("target_r5_%s.npz" % sys.argv[1]))
V, T, used, rest, tri = C.arm_mesh()
def dense(X):
    Y, T2, _ = C.subdivide(X, T); Y, T2, _ = C.subdivide(Y, T2); Y, T2, _ = C.subdivide(Y, T2); return Y
A_, B_ = dense(z["old"]), dense(z["new"])
s = (A_ - C.ELBOW) @ C.A / C.SPAN
near = np.linalg.norm((A_ - C.ELBOW) - np.outer((A_ - C.ELBOW) @ C.A, C.A), axis=1) < 0.36 * C.SPAN
axis_pt = lambda X: (X - C.ELBOW) - np.outer((X - C.ELBOW) @ C.A, C.A)
for name, d in (("side view, FRONT edge", -C.FRONT), ("side view, BACK edge", C.FRONT), ("front view, edge +SIDE", C.SIDE), ("front view, edge -SIDE", -C.SIDE)):
    print(name)
    row_c, row_t = [], []
    for a in np.arange(0.06, 0.86, 0.04):
        m = near & (s >= a) & (s < a + 0.04)
        row_c.append((axis_pt(A_[m]) @ d).max() * 1000); row_t.append((axis_pt(B_[m]) @ d).max() * 1000)
    print("  s      ", " ".join("%5.2f" % a for a in np.arange(0.08, 0.88, 0.04)))
    print("  current", " ".join("%5.1f" % x for x in row_c)); print("  target ", " ".join("%5.1f" % x for x in row_t))
    print("  2nd diff current", " ".join("%5.1f" % x for x in np.diff(row_c, 2))); print("  2nd diff target ", " ".join("%5.1f" % x for x in np.diff(row_t, 2)))
