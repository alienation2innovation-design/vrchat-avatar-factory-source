import subprocess
import sys

import numpy as np

from tools.phase import surface_clearance as SC


def cylinder(r=0.05, h=0.2, seg=24, rings=6):
    """Closed, outward-oriented capped cylinder along z (metres)."""
    V, F = [], []
    for k in range(rings + 1):
        z = -h / 2 + h * k / rings
        for i in range(seg):
            a = 2 * np.pi * i / seg
            V.append([r * np.cos(a), r * np.sin(a), z])
    for k in range(rings):
        for i in range(seg):
            a, b = k * seg + i, k * seg + (i + 1) % seg
            F += [[a, b, b + seg], [a, b + seg, a + seg]]
    V.append([0, 0, -h / 2])
    V.append([0, 0, h / 2])
    lo, hi = len(V) - 2, len(V) - 1
    for i in range(seg):
        F.append([lo, i, (i + 1) % seg][::-1][::-1] if False else [lo, (i + 1) % seg, i])
        t = rings * seg
        F.append([hi, t + i, t + (i + 1) % seg])
    return np.array(V, float), np.array(F, np.int64)


def icosphere(r=1.0):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], np.int64)
    return V * r, F


WV = np.array([[-.01, -.01, 0], [.01, -.01, 0], [0, .01, 0]], float)
WF = np.array([[0, 1, 2]])
WP = np.array([[0, 0, .001], [0, 0, -.001]])


def test_witness_nearest_vertex_passes_but_surface_distance_is_1mm_opposite_sides():
    nv = np.linalg.norm(WP[:, None, :] - WV[None], axis=2).min(axis=1) * 1000
    assert (nv >= 10).all()                                     # both far past a 2.5 mm nearest-vertex check: the wrong instrument says "clear"
    d, side = SC.triangle_side_signed(WV, WF, WP)
    assert np.allclose(d * 1000, 1.0, atol=1e-6)
    assert side[0] == -side[1] != 0                             # opposite sides of the surface
    assert np.allclose(SC.brute_force_signed(WV, WF, WP)["distance"] * 1000, 1.0, atol=1e-6)


def test_open_reference_is_uncertain_not_pass():
    r = SC.clearance_report(WP, WV, WF, 0.5)
    assert r["status"] == "uncertain" and r["domain"] == "open" and r["uncertain_samples"] == 2
    assert SC.signed_clearance(WV, WF, WP)["valid"].tolist() == [False, False]
    assert (SC.signed_clearance(WV, WF, WP)["sign"] == 0).all()           # no fabricated sign


def test_closed_cylinder_signs_and_distances_with_proportions():
    for r_, h in ((0.05, 0.2), (0.12, 0.06)):                   # different proportions, no baked constants
        V, F = cylinder(r_, h)
        ok, why = SC.closed_manifold_check(V, F)
        assert ok, why
        P = np.array([[r_ + 0.01, 0, 0.0], [r_ * 0.5, 0, 0.0], [0, 0, h / 2 + 0.02]])
        m = SC.signed_clearance(V, F, P)
        assert m["domain"] == "closed" and m["valid"].all()
        assert m["sign"].tolist() == [1.0, -1.0, 1.0]
        assert abs(m["distance"][0] - 0.01) < 0.002 and abs(m["distance"][2] - 0.02) < 1e-9


def test_inside_out_orientation_is_normalised():
    V, F = cylinder()
    m = SC.signed_clearance(V, F[:, ::-1], np.array([[0, 0, 0.0], [0.2, 0, 0]]))
    assert m["sign"].tolist() == [-1.0, 1.0]


def test_icosphere_matches_oracle_and_radius():
    V, F = icosphere(0.3)
    rng = np.random.default_rng(1)
    P = rng.normal(size=(20, 3)) * 0.4
    a, b = SC.signed_clearance(V, F, P), SC.brute_force_signed(V, F, P)
    assert np.allclose(a["distance"], b["distance"], atol=1e-9) and (a["sign"] == b["sign"]).all()
    inside = np.linalg.norm(P, axis=1) < 0.23                   # inside the inscribed sphere (0.795 r)
    assert (a["sign"][inside] == -1).all()


def test_open_garment_over_closed_body_is_measurable():
    V, F = cylinder(0.05, 0.2)
    ang = np.linspace(0, np.pi, 8)
    strip = np.array([[0.056 * np.cos(a), 0.056 * np.sin(a), z] for a in ang for z in (-0.02, 0.02)])
    r = SC.clearance_report(strip, V, F, 3.0)                   # 6 mm outside a (faceted) 50 mm cylinder
    assert r["status"] == "pass" and r["domain"] == "closed" and r["min_distance_mm"] >= 3.0
    tight = SC.clearance_report(strip, V, F, 9.0)
    assert tight["status"] == "fail" and tight["too_close_samples"] > 0
    inside = SC.clearance_report(strip * 0.5, V, F, 1.0)
    assert inside["status"] == "fail" and inside["wrong_side_samples"] == len(strip)
    assert SC.clearance_report(strip * 0.5, V, F, 1.0, expect_side="inside")["wrong_side_samples"] == 0


def test_layered_reference_is_uncertain():
    V1, F1 = icosphere(0.3)
    V2, F2 = icosphere(0.2)
    V = np.concatenate([V1, V2])
    F = np.concatenate([F1, F2 + len(V1)])                      # nested same-orientation shells: winding 2 between them
    P = np.array([[0.25, 0, 0.0], [0.0, 0, 0.0]])
    m = SC.signed_clearance(V, F, P)
    assert m["domain"] == "layered_ambiguous" and not m["valid"][1]
    assert SC.clearance_report(P, V, F, 1.0)["status"] == "uncertain"


def test_open_body_with_hole_is_open():
    V, F = icosphere(0.3)
    r = SC.clearance_report(np.array([[0.5, 0, 0.0]]), V, F[:-1], 1.0)
    assert r["status"] == "uncertain" and r["domain"] == "open"


def test_imports_without_scipy_and_without_bpy():
    code = ("import sys; sys.modules['scipy']=None; sys.modules['mathutils']=None; sys.modules['bpy']=None;"
            "import tools.phase.surface_clearance, tools.phase.surface_distance, tools.phase.writer_invariants; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


def test_surface_distance_meshdistance_still_works_with_scipy():
    from tools.phase.surface_distance import MeshDistance
    V, F = icosphere(1.0)
    P = np.array([[2.0, 0, 0], [0.3, 0.1, 1.5]])
    assert np.allclose(MeshDistance(V, F).distance(P), SC.brute_force_signed(V, F, P)["distance"], atol=1e-9)
