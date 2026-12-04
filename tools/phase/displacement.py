"""AC-2.4: the cumulative applied displacement across ALL stages of a fit.  The push cap (T4/R5) looked at the first repair's REQUIRED push (6.4 mm under an 8 mm cap) while the stages after it applied 23.5 mm in
total; a repair that ping-pongs (clear the body, restore the rim, clear the body again) can also end with a small NET move after a long path.  Both are measured here, per zone, on the same vertex indices.

    led = Ledger(prefit_vertices); led.step("fit_smooth", X1); led.step("exact_repair", X2); ...
    rep = led.report({"rim": mask, "fitted": mask, "rest": mask}, cap_mm=8.0)      # pass needs max NET and max PATH of every zone <= cap
"""
from __future__ import annotations

import numpy as np


class Ledger:
    def __init__(self, V0):
        self.V0 = np.asarray(V0, float).copy()
        self.last = self.V0.copy()
        self.path = np.zeros(len(self.V0))
        self.steps = []

    def step(self, name, V):
        V = np.asarray(V, float)
        assert V.shape == self.last.shape, "a stage changed the vertex count: record the ledger per topology"
        d = np.linalg.norm(V - self.last, axis=1)
        self.path += d
        self.steps.append({"stage": name, "max_mm": float(d.max() * 1000.0), "moved_over_0p1mm": int((d > 1e-4).sum())})
        self.last = V.copy()
        return V

    def report(self, zones, cap_mm=8.0):
        net = np.linalg.norm(self.last - self.V0, axis=1) * 1000.0
        path = self.path * 1000.0
        out = {}
        for k, m in zones.items():
            m = np.asarray(m, bool)
            if not m.any():
                out[k] = {"vertices": 0, "pass": True}
                continue
            out[k] = {"vertices": int(m.sum()), "max_net_mm": float(net[m].max()), "p99_net_mm": float(np.percentile(net[m], 99)), "max_path_mm": float(path[m].max()),
                      "pass": bool(net[m].max() <= cap_mm and path[m].max() <= cap_mm)}
        return {"cap_mm": cap_mm, "zones": out, "steps": self.steps, "pass": bool(all(z["pass"] for z in out.values()))}


def zones_for(V, rim_loops, z_fitted):
    """The zones of a piece by index: the rim rows (within 15 mm of a boundary loop), the fitted zone (z >= z_fitted), the rest."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    rim = np.zeros(len(V), bool)
    pts = [V[l] for l in rim_loops if len(l)]
    if pts:
        rim = cKDTree(np.vstack(pts)).query(V)[0] < 0.015
    fitted = V[:, 2] >= z_fitted
    return {"rim": rim, "fitted": fitted & ~rim, "rest": ~(rim | fitted)}
