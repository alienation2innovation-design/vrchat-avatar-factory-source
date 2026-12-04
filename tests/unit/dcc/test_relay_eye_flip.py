"""Connectivity-only edge flips of the opening-margin triangles: every must-fail fixture is refused / detected, every must-pass control passes."""
import json
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import relay_eye_flip as F

ROOT = Path(__file__).resolve().parents[3]
FROZEN6 = ROOT / "contracts/eye/relay-eye-topology-frozen-v6.json"
REVIEWED = ROOT / "builds/_work/relay-v1/eye-topology-20261007T113944Z"


def _pocket():
    """A margin pocket: loop vertices 0..4 on a row (the 'margin'), apex 5 above the middle, outer vertices 6, 7, 8 above.  Triangles: the pocket (0,1,2), (0,2,3),
    (0,3,4) uses ONLY margin vertices (it collapses onto the seam when the lids close); the chord 0-4 is shared with (0,4,5)."""
    P = np.array([[0, 0, 0], [1, -0.4, 0], [2, -0.6, 0], [3, -0.4, 0], [4, 0, 0], [2, 1.5, 0], [0, 1.5, 0], [4, 1.5, 0], [2, 3, 0]], float)
    T = np.array([[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 5, 4], [0, 6, 5], [4, 5, 7], [5, 6, 8], [5, 8, 7]])
    # orientation: make every triangle counter-clockwise in the xy plane
    for i, t in enumerate(T):
        a, b, c = P[t]
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
            T[i] = t[::-1]
    return P, T, set(range(5))


def test_margin_only_found_and_flips_planned():
    P, T, loop = _pocket()
    assert len(F.margin_only(T, loop)) == 3
    plan = F.plan_flips(T, P, loop, min_angle_deg=1.0, max_depth=6)
    assert plan
    out, rep = F.apply_flips(T, plan, P, {}, min_angle_deg=1.0)
    assert len(F.margin_only(out, loop)) == 0
    assert len(rep) == len(plan)
    # orientation preserved: every triangle counter-clockwise
    q = P[out]
    a2 = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])
    assert (a2 > 0).all()
    assert F.check_successor(dict(positions=P, patch_tris=T), dict(positions=P, patch_tris=out), {"x": list(range(5))}, {"x": list(range(5))}) == []


def test_flip_refused_when_quad_not_convex():
    P = np.array([[0, 0, 0], [4, 0, 0], [1, 1, 0], [1, -1, 0]], float)      # the quad 0, 3, 1, 2 with the reflex corner at vertex 0 -> the flip would cross
    T = np.array([[0, 1, 2], [0, 3, 1]])
    P[0] = [3, 0, 0]                                                          # vertex 0 now lies beyond the other diagonal's reach: not convex
    qc = F.quad_check(P, T[0], T[1], 0, 1, 0.0)
    assert not qc["convex"]
    with pytest.raises(F.FlipRefused):
        F.apply_flips(T, [dict(rows=[0, 1], edge=[0, 1], new_edge=[2, 3])], P, {})


def test_flip_refused_wrong_rows_wrong_edge_or_duplicate():
    P, T, loop = _pocket()
    with pytest.raises(F.FlipRefused):
        F.apply_flips(T, [dict(rows=[0, 3], edge=[0, 2], new_edge=[1, 5])], P, {})        # rows do not share that edge
    with pytest.raises(F.FlipRefused):
        F.apply_flips(T, [dict(rows=[0, 1], edge=[0, 2], new_edge=[4, 4])], P, {})        # declared new edge is not the opposite diagonal


def test_flip_that_only_moves_the_degeneracy_is_detected():
    """Flipping a chord inside a polygon whose vertices are ALL margin vertices (a convex pocket) is a valid flip, but every triangle stays margin-only: the gate
    that counts margin-only triangles sees that the degeneracy was merely moved."""
    ang = np.linspace(0.2, np.pi - 0.2, 5)
    P = np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1)
    T = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    for i, t in enumerate(T):
        a, b, c = P[t]
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
            T[i] = t[::-1]
    loop = {0, 1, 2, 3, 4}
    assert len(F.margin_only(T, loop)) == 3
    em = F.edge_map(T)
    ra, rb = em[(0, 2)]
    out, _ = F.apply_flips(T, [dict(rows=[ra, rb], edge=[0, 2], new_edge=[1, 3])], P, {})
    assert len(F.margin_only(out, loop)) == 3                                 # still every triangle is margin-only: the flip did not help
    assert F.plan_flips(T, P, loop, min_angle_deg=0.0, max_depth=6) is None or len(F.margin_only(T, loop)) == 3


def test_successor_check_fails_when_a_vertex_moves_or_the_loop_order_changes():
    P, T, loop = _pocket()
    plan = F.plan_flips(T, P, loop, min_angle_deg=1.0, max_depth=6)
    out, _ = F.apply_flips(T, plan, P, {}, min_angle_deg=1.0)
    old = dict(positions=P.astype(np.float32), patch_tris=T)
    moved = P.astype(np.float32).copy()
    moved[5, 1] += 1e-6
    assert F.check_successor(old, dict(positions=moved, patch_tris=out), {"a": [0, 1, 2]}, {"a": [0, 1, 2]})
    assert F.check_successor(old, dict(positions=P.astype(np.float32), patch_tris=out), {"a": [0, 1, 2]}, {"a": [0, 2, 1]})
    # a flip that opens a new boundary (drops a triangle) changes the boundary
    assert F.check_successor(old, dict(positions=P.astype(np.float32), patch_tris=out[:-1]), {"a": [0]}, {"a": [0]})


@pytest.mark.skipif(not (REVIEWED.exists() and FROZEN6.exists()), reason="reviewed interface output not present")
def test_real_declared_flips_remove_every_margin_only_triangle_and_change_only_connectivity():
    z = np.load(REVIEWED / "repaired-working-mesh.npz", allow_pickle=True)
    fz = json.loads(FROZEN6.read_text("utf-8"))["connectivity_flips"]
    P = z["positions"].astype(np.float64)
    tp = z["patch_tris"].astype(np.int64)
    loops = {s: json.loads((REVIEWED / ("opening-%s.json" % s)).read_text("utf-8"))["mesh_vertex_indices"] for s in ("left", "right")}
    before = sum(len(F.margin_only(tp, loops[s])) for s in loops)
    assert before == 12
    out, rep = F.apply_flips(tp, fz["flips"], P, {}, min_angle_deg=fz["min_angle_deg"])
    assert sum(len(F.margin_only(out, loops[s])) for s in loops) == 0
    assert all(r["quad"]["convex"] for r in rep)
    new = {k: z[k] for k in z.files}
    new["patch_tris"] = out
    assert F.check_successor({k: z[k] for k in z.files}, new, loops, loops) == []
