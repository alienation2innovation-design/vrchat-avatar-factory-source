"""Focused regression for the lid-closure construction: a painted notch wall in the upper margin must not collapse to a point at full closure, and
the socket collar hanging from it must not invert.  Reproduces the 45 failing triangles of eye-author-20261007T135523Z (closure by x column) in
seconds, without a full build or export."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import relay_eye_author as A
from factory.qa import eye_author as Q

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests/fixtures/eye_author/failing_triangles_v6.json"
INTERFACE = ROOT / "builds/_work/relay-v1/eye-topology-20261007T113944Z"
WEIGHTS17 = [k / 16 for k in range(17)]


def _cyl_to_xyz(x, rho, phi):
    return np.stack([x, rho * np.sin(phi), rho * np.cos(phi)], 1)


def _synthetic_eye():
    """Eye frame = identity, centre at the origin, R = 10 mm.  Upper margin: an arch with a steep notch wall (2 mm tall, 0.03 mm of x, like the left
    eye's loop columns 156-162); lower margin smooth; both meet at the canthi.  A row of exterior vertices lies 0.6 mm beyond the upper margin,
    measured normal to it in the chart (so beside the wall it lies to the side of it)."""
    R = 0.010
    E = np.eye(3)
    c = np.zeros(3)
    xs = np.unique(np.concatenate([np.linspace(-0.010, 0.0028, 50), np.linspace(0.0028, 0.0032, 41), np.linspace(0.0032, 0.010, 50)]))
    wall = 1.0 / (1.0 + np.exp((xs - 0.0030) / 0.00003))              # 1 left of x = 3 mm, 0 right of it: the wall
    phi_u = 0.30 * np.cos(xs / 0.010 * np.pi / 2) * (0.35 + 0.65 * wall)
    phi_l = -0.20 * np.cos(xs / 0.010 * np.pi / 2)
    rho = 0.0116 + 0 * xs
    U = _cyl_to_xyz(xs, rho, phi_u)
    L = _cyl_to_xyz(xs, rho, phi_l)
    assert np.allclose(U[0], L[0]) and np.allclose(U[-1], L[-1])      # one shared vertex at each canthus
    # exterior rows: offsets 0.6, 1.2, 1.8 mm along the in-chart normal of the upper margin (chart coordinates x, rho * phi); the last row is the
    # outer edge of the moving region (it does not move)
    chart = np.stack([xs, rho * phi_u], 1)
    tang = np.gradient(chart, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    nrm[nrm[:, 1] < 0] *= -1                                          # the side of increasing phi (towards the brow)
    rows = []
    for k in (1, 2, 3):
        off = chart + 0.0006 * k * nrm
        V = _cyl_to_xyz(off[:, 0], rho, off[:, 1] / rho)
        V[0], V[-1] = U[0] + [0, 0.0006 * k, 0], U[-1] + [0, 0.0006 * k, 0]
        rows.append(V)
    P = np.vstack([U] + rows + [L])
    n = len(xs)
    tris = []
    for r in range(3):
        for k in range(n - 1):
            a0, b0, a1, b1 = r * n + k, r * n + k + 1, (r + 1) * n + k, (r + 1) * n + k + 1
            tris += [(a0, b0, b1), (a0, b1, a1)]
    nv = len(P)
    w_u = np.zeros(nv)
    w_u[:3 * n] = 1.0
    return dict(E=E, c=c, R=R, U=U, L=L, P=P, tris=np.array(tris), n=n, rows=3)


def _pose(eye, t, cols):
    """Closing displacement as the pipeline builds it: margin vertices land on the seam by arc-length correspondence, the exterior rows follow the
    harmonic extension of the margin displacement (the outer row is fixed)."""
    P, n = eye["P"], eye["n"]
    d = np.zeros((len(P), 3))
    d[:n], _ = A.margin_displacements(cols, P[:n], np.ones(n, bool), eye["c"], eye["E"])
    d[4 * n:], _ = A.margin_displacements(cols, P[4 * n:], np.zeros(n, bool), eye["c"], eye["E"])
    free = np.zeros(len(P), bool)
    free[n:3 * n] = True
    d = A.harmonic_extension(P, eye["tris"], free, d)
    return A.pose_displaced(P, eye["E"], eye["c"], eye["R"], d, t)


def _deformation(P0, Pt, tris):
    q0, q = P0[tris], Pt[tris]
    n0 = np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0])
    n1 = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    a0 = np.linalg.norm(n0, axis=1) / 2
    ratio = np.linalg.norm(n1, axis=1) / 2 / np.maximum(a0, 1e-30)
    dot = (n0 * n1).sum(1) / np.maximum(np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1), 1e-30)
    return ratio, dot, a0


def test_synthetic_notch_wall_does_not_collapse_or_invert():
    eye = _synthetic_eye()
    cols = A.column_functions(eye["E"], eye["c"], eye["U"], eye["L"], eye["R"])
    t0 = time.time()
    worst_ratio, worst_dot, bad = 1e9, 1.0, []
    for t in WEIGHTS17[1:]:
        ratio, dot, a0 = _deformation(eye["P"], _pose(eye, t, cols), eye["tris"])
        ok = a0 * 1e6 >= Q.THRESHOLDS["min_neutral_area_mm2"]
        worst_ratio, worst_dot = min(worst_ratio, ratio[ok].min()), min(worst_dot, dot[ok].min())
        bad += [(t, i) for i in np.flatnonzero(ok & ((ratio < Q.THRESHOLDS["area_ratio_min"]) | (dot < Q.THRESHOLDS["normal_dot_min"])))]
    assert time.time() - t0 < 30
    assert not bad, "wall collapses / inverts: %d triangle-frames fail, worst area ratio %.4f, worst normal dot %.3f (first %s)" % (len(bad), worst_ratio, worst_dot, bad[:3])


def test_synthetic_wall_edges_keep_length_at_closure():
    """The margin edges of the wall must not shrink to nothing: closing by normalised arc length keeps every margin edge a similar fraction of its
    neutral length (the seam is about as long as the margin), where closing by x column collapses them to the x spacing."""
    eye = _synthetic_eye()
    cols = A.column_functions(eye["E"], eye["c"], eye["U"], eye["L"], eye["R"])
    n = eye["n"]
    P1 = _pose(eye, 1.0, cols)
    e0 = np.linalg.norm(np.diff(eye["P"][:n], axis=0), axis=1)
    e1 = np.linalg.norm(np.diff(P1[:n], axis=0), axis=1)
    x = eye["P"][:n, 0]
    wall = (x[:-1] > 0.0028) & (x[:-1] < 0.0032) & (e0 > 5e-5)         # the edges of the notch wall
    assert wall.sum() >= 10
    assert (e1[wall] / e0[wall]).min() > 0.3, "wall edge shrinks to %.3f of its neutral length (x-column closure: 0.06)" % (e1[wall] / e0[wall]).min()


def test_synthetic_closed_seam_is_shared():
    """At full closure the two margins lie on one seam (arc-length correspondence): the posed rims coincide at equal arc fractions."""
    eye = _synthetic_eye()
    cols = A.column_functions(eye["E"], eye["c"], eye["U"], eye["L"], eye["R"])
    P1 = _pose(eye, 1.0, cols)
    n = eye["n"]
    u, l = P1[:n], P1[4 * n:]

    def frac(V):
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(V, axis=0), axis=1))])
        f = np.linspace(0, 1, 33) * s[-1]
        return np.stack([np.interp(f, s, V[:, k]) for k in range(3)], 1)
    gap = np.linalg.norm(frac(u) - frac(l), axis=1).max() * 1000
    assert gap < Q.THRESHOLDS["seam_gap_mm"], gap


def test_synthetic_wall_is_caught_under_x_column_closure():
    """The fixture must FAIL under the legacy closure (frozen v6): every upper-margin vertex lands on the seam at ITS OWN x, so the wall (many vertices at
    nearly one x) collapses.  Reproduced here with the legacy rule: seam phi as a function of x = smoothed lerp of the two margins' phi at that x."""
    from scipy.ndimage import gaussian_filter1d
    eye = _synthetic_eye()
    n = eye["n"]
    U, L = eye["U"], eye["L"]
    rho = np.hypot(U[:, 1], U[:, 2])
    phi_u, phi_l = np.arctan2(U[:, 1], U[:, 2]), np.arctan2(L[:, 1], L[:, 2])
    xs = U[:, 0]
    xu = np.arange(xs[0], xs[-1], 0.25e-3)
    mid = np.interp(xu, xs, phi_u + 0.75 * (phi_l - phi_u))
    seam = np.interp(xs, xu, gaussian_filter1d(mid, 2.0 / 0.25, mode="nearest"))
    posed = _cyl_to_xyz(xs, rho, seam)
    e0 = np.linalg.norm(np.diff(U, axis=0), axis=1)
    e1 = np.linalg.norm(np.diff(posed, axis=0), axis=1)
    wall = (xs[:-1] > 0.0028) & (xs[:-1] < 0.0032) & (e0 > 5e-5)
    assert wall.sum() >= 10
    assert (e1[wall] / e0[wall]).min() < 0.1                              # the wall collapses: this is the failure the arc-length closure removes
