"""The clearance estimator the repairs and T4 read: exact ray-parity sign and exact near-body distance (s2_garment_derive).

The earlier estimator took the sign from crossings evaluated at a 2 mm cell CENTRE and the magnitude from the nearest body SAMPLE.  On the replay's own surfaces that made 1,009 of 1,404 'inside' fitted-source vertices phantoms (outside by up to 1.25 mm)
and read a vertex 0.46 mm off a flat face as 6.9 mm inside (T4 9.28 mm; the exact reading is 4.93 mm).  Negative fixtures: the legacy reading must still be reproducible (and wrong here), and a point genuinely inside the body must still read inside."""
import numpy as np
import pytest

from tools.phase import clearance as CL
from tools.phase import s2_garment_derive as D


def cylinder(r=0.05, h=0.30, n=64):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = [[r * np.cos(t), r * np.sin(t), 0.0] for t in th] + [[r * np.cos(t), r * np.sin(t), h] for t in th] + [[0, 0, 0], [0, 0, h]]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return np.array(V), np.array(F)


def box(a=0.2):
    V = np.array([[x, y, z] for x in (-a, a) for y in (-a, a) for z in (-a, a)], float)
    F = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return V, np.array(F)


def _near_wall_points(r=0.05, h=0.30, n=400, seed=2):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    rad = r + rng.uniform(-0.0012, 0.0012, n)                       # within 1.2 mm of the vertical wall, both sides
    return np.column_stack([rad * np.cos(th), rad * np.sin(th), rng.uniform(0.05, h - 0.05, n)]), rad < r


def _install(monkeypatch):
    """Install the robust estimator over the ORIGINAL sample-based one whatever an earlier test left installed; both globals are restored afterwards."""
    base = D._ORIG_SIGNED or CL.signed_clearance
    monkeypatch.setattr(CL, "signed_clearance", base)
    monkeypatch.setattr(D, "_ORIG_SIGNED", None)
    D.install_robust_sign()


def test_exact_parity_matches_the_winding_number_beside_a_steep_wall_where_the_cell_centre_reading_does_not():
    V, F = cylinder()
    P, truth = _near_wall_points()
    # the polygonal wall is inside the true circle by up to r(1-cos(pi/n)) = 0.06 mm: keep only points clear of that band
    w = D.winding_inside(P, V, F) > 0.5
    ci = D.ColumnInside(V, F)
    assert np.array_equal(ci.inside(P), w)                         # exact reading == the generalised winding number
    assert (ci.inside_cell(P) != w).sum() >= 5                     # the legacy reading is reproducible and wrong beside a steep wall


def test_a_point_half_a_millimetre_off_a_large_flat_face_reads_half_a_millimetre_not_the_sample_distance(monkeypatch):
    V, F = box()
    _install(monkeypatch)
    P = np.array([[0.031, 0.047, 0.2005], [0.031, 0.047, 0.1995]])    # 0.5 mm above / below the top face
    sc = CL.signed_clearance(P, V, F) * 1000.0
    assert abs(sc[0] - 0.5) < 0.05 and abs(sc[1] + 0.5) < 0.05
    legacy = np.abs(D._ORIG_SIGNED(P, V, F)) * 1000.0
    assert legacy.min() > 2.0                                      # the sample-based magnitude overstates it by an order of magnitude


def test_a_point_genuinely_inside_still_reads_inside_and_still_needs_the_push(monkeypatch):
    V, F = box()
    _install(monkeypatch)
    P = np.array([[0.031, 0.047, 0.194], [0.031, 0.047, 0.206]])      # 6 mm inside / outside
    sc = CL.signed_clearance(P, V, F) * 1000.0
    need = np.maximum(0, 2.4 - sc)
    assert abs(need[0] - 8.4) < 0.1 and need[1] == 0               # the real intrusion is not hidden by the exact estimator


# ---- verification on the ACTUAL body mesh (ratified instrument correction: known inside / outside / near-surface cases) ----
import os

BODY = "C:/s/z1/lod-z2.npz"


@pytest.mark.skipif(not os.path.isfile(BODY), reason="the Lord Z body mesh is not on this machine")
def test_on_the_actual_body_exact_sign_and_distance_agree_with_the_winding_number_at_known_offsets(monkeypatch):
    b = np.load(BODY, allow_pickle=True)
    BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
    rng = np.random.default_rng(11)
    f = rng.choice(len(BF), 1500, replace=False)
    tri = BV[BF[f]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    cen = tri.mean(1)
    for delta_mm in (0.3, 0.8, 2.0, 5.0):
        for sgn in (1, -1):
            P = cen + n * sgn * delta_mm / 1000.0
            ci = D.ColumnInside(BV, BF)
            ex = ci.inside(P)
            w = D.winding_inside(P, BV, BF) > 0.5
            assert np.array_equal(ex, w), (delta_mm, sgn)                   # exact parity == the independent control, everywhere on the body
            base = D._ORIG_SIGNED or CL.signed_clearance
            monkeypatch.setattr(CL, "signed_clearance", base)
            monkeypatch.setattr(D, "_ORIG_SIGNED", None)
            D.install_robust_sign()
            sc = np.abs(CL.signed_clearance(P, BV, BF)) * 1000.0
            assert (sc <= delta_mm + 1e-3).all()                            # a point delta off a face is never farther than delta from the surface
            assert np.mean(sc > delta_mm * 0.85) > 0.9                      # ... and on flat faces it reads delta (the estimator is not merely small)
    # near-surface negative control: the legacy cell-centre reading disagrees with the winding number somewhere in the sub-millimetre band
    P = np.vstack([cen + n * s * 0.3 / 1000.0 for s in (1, -1)])
    assert (ci.inside_cell(P) != (D.winding_inside(P, BV, BF) > 0.5)).sum() >= 1
