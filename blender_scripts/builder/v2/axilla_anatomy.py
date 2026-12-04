"""m1a-r7 axilla REST-RESERVE displacement (pure math, no bpy).

The web investigation proved the pit needs resting concavity: the
A-pose axilla is a nearly flat wall, so a 72-degree arm lift must
synthesize skin across the wedge. This module digs a deterministic
RECESS into the pit of the loop-inserted (axilla_topology) mesh — a
cylindrical scoop toward the measured pit line — creating both the
concave underarm silhouette at rest and the skin reserve that unfolds
under lift (path length across the pit grows with the scoop).

Contract (sibling of knee_anatomy v2, test-enforced):
- positions only (faces/UV/order untouched), 6-decimal rounding;
- LEFT authored, right side the exact mirror through the partner map;
- ROI-bounded (ball around the measured pit centre); vertices outside
  are byte-identical;
- NO landmark-set vertex is ever displaced -> skelfit-2.0.0 stays
  BIT-IDENTICAL (hard guarantee, not a drift tolerance);
- smoothstep + sqrt only (no libm transcendentals) — cross-interpreter
  deterministic;
- three candidates (one architecture, three intensities).
"""

from __future__ import annotations

import math

from builder.v2 import base_data, skeleton_fit
from builder.v2.axilla_topology import collar_loop

AXILLA_ANATOMY_VERSION = "axilla-anatomy-1.0.0"

# ---- ROI / field (all measured against the fitted rig) --------------
ROI_RADIUS_M = 0.075        # ball around the pit centre
ROI_SIDE_MIN_ABS_X = 0.02   # strictly lateral (left authored)
PIT_UNDER_MARGIN_M = 0.015  # collar verts this far below the shoulder
                            # head define the pit-centre centroid
# scoop candidates: max inward displacement at the pit centre (m).
# MEASURED CLIFF: at 0.011 the scoop perturbs the armpit geodesic
# field enough to flip mask cuts (hand weights change, fist breaks
# 6.95 stretch) — 0.010 is the deepest mask-safe amplitude and the
# lineup stays strictly below the cliff (guard-tested).
CANDIDATES = {
    "subtle": 0.005,
    "balanced": 0.008,
    "deep": 0.010,
}


def _smoothstep01(t: float) -> float:
    t = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


def pit_center(base: dict, layout: dict) -> tuple[float, float, float]:
    """Centroid of the collar loop's under-arm segment (measured,
    deterministic; uses math.fsum for stable summation)."""
    collar = collar_loop(base, layout)
    verts = base["verts"]
    shz = layout["bones"]["UpperArm.L"]["head"][2]
    under = [verts[v] for v in collar if verts[v][2] < shz - PIT_UNDER_MARGIN_M]
    if len(under) < 4:
        raise ValueError("collar underside has fewer than 4 vertices — STOP")
    n = float(len(under))
    return (math.fsum(p[0] for p in under) / n,
            math.fsum(p[1] for p in under) / n,
            math.fsum(p[2] for p in under) / n)


def refine(base_r7: dict, partner: list[int], amplitude: float,
           landmarks: dict, layout: dict) -> dict:
    """Apply the pit scoop to a copy of the loop-inserted body.

    Every LEFT vertex inside the ROI ball moves toward the pit LINE
    (through the pit centre, along +-Y — the axillary crease runs
    front-to-back) by amplitude * smoothstep(1 - d/R), displacing in
    the x-z plane only; the partner receives the exact mirror."""
    cx, cy, cz = pit_center(base_r7, layout)
    protected = set()
    for indices in landmarks["sets"].values():
        protected.update(indices)

    verts = [list(v) for v in base_r7["verts"]]
    nd = base_data.ROUND_DECIMALS
    for i, (x, y, z) in enumerate(list(verts)):
        if x < ROI_SIDE_MIN_ABS_X or i in protected:
            continue
        d = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        if d >= ROI_RADIUS_M:
            continue
        rx, rz = x - cx, z - cz
        rn = math.sqrt(rx * rx + rz * rz)
        if rn < 1e-6:
            continue
        pull = amplitude * _smoothstep01(1.0 - d / ROI_RADIUS_M)
        pull = min(pull, 0.8 * rn)   # never cross the pit line
        nx = round(x - pull * rx / rn, nd)
        nz = round(z - pull * rz / rn, nd)
        p = partner[i]
        if p == i:  # pragma: no cover — no centerline verts in the ROI
            raise ValueError(f"unexpected centerline vertex {i} in axilla ROI")
        verts[i] = [nx, round(y, nd), nz]
        verts[p] = [round(-(x - pull * rx / rn), nd), round(y, nd), nz]
    refined = dict(base_r7)
    refined["verts"] = verts
    return refined


def candidate(base_r7: dict, partner: list[int], name: str,
              landmarks: dict, layout: dict) -> dict:
    if name not in CANDIDATES:
        raise ValueError(f"unknown axilla candidate {name!r}")
    return refine(base_r7, partner, CANDIDATES[name], landmarks, layout)
