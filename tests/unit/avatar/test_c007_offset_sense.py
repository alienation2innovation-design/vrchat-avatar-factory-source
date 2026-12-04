"""rev 5 D1: the offset must not decide inward/outward from the sign of noise.

Found on the real sheet: two hem vertices had dot(radial, normal) = 0.0 (exactly tangent) on the raw sheet;
smoothing their neighbours made it -0.0001 / -0.0094, the old `dot < 0 -> flip` rule reversed their direction, and they
moved OUTWARD by t (a 2t = 10.67 mm spike that took G2 from 41 to 149 degrees)."""
import numpy as np
import pytest

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D


def annulus(n=48, rings=4, r0=0.10, r1=0.20, wobble=None):
    """A flat flange: every vertex normal is +-z, i.e. (near) tangent to the radial direction."""
    pts = []
    for j in range(rings):
        r = r0 + (r1 - r0) * j / (rings - 1)
        for i in range(n):
            a = 2 * np.pi * i / n
            pts.append([r * np.cos(a), r * np.sin(a), 0.0])
    pts = np.asarray(pts)
    if wobble is not None:
        pts[:, 2] += wobble
    faces = []
    for j in range(rings - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            c, d = (j + 1) * n + i, (j + 1) * n + (i + 1) % n
            faces += [[a, b, d], [a, d, c]]
    return pts, np.asarray(faces, np.int64)


def alignment_of(pts, faces):
    normals = D.tri_vertex_normals(pts, faces)
    d = pts.copy()
    d[:, 2] = 0.0
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    return np.einsum("ij,ij->i", d, normals)


def test_noise_around_zero_never_flips_the_direction():
    flip = C.stable_offset_sense([0.0, -0.0001, -0.0094, 0.05, -0.099])
    assert not flip.any()                                 # the old rule flipped the 2nd, 3rd and 5th on noise


def test_a_clear_inward_facing_normal_still_flips():
    assert C.stable_offset_sense([-0.8, -0.1001, 0.9, -0.1]).tolist() == [True, True, False, False]


def test_the_old_rule_would_have_sent_noise_vertices_outward_and_the_new_one_does_not():
    rng = np.random.default_rng(7)
    pts, faces = annulus(wobble=rng.normal(0.0, 2e-4, 48 * 4))          # a rippled flange: normals tilt either way
    alignment = alignment_of(pts, faces)
    assert (alignment < 0.0).sum() > 5 and np.abs(alignment).max() < 0.1   # the old rule WOULD flip several of them
    out = C.offset_cloth_sheet(pts, faces, hem_loop=list(range(48)), hip_loops=[], t_mm=5.0, iterations=0,
                               feather_rings=0, radial_only=True)
    change = C.offset_radial_change_m(pts, out["vertices"])
    assert (change < 1e-12).all() and change[:48].max() < -4e-3        # every vertex, hem included, moved INWARD ~t
    assert out["report"]["undecided_sense_vertices"] == len(pts)


def test_the_detector_refuses_an_interface_vertex_that_moves_outward(monkeypatch):
    pts, faces = annulus()
    monkeypatch.setattr(C, "stable_offset_sense", lambda alignment, graph=None, **k: np.arange(len(alignment)) == 3)
    with pytest.raises(RuntimeError, match="interface .* OUTWARD"):
        C.offset_cloth_sheet(pts, faces, hem_loop=list(range(48)), hip_loops=[], t_mm=5.0, iterations=0,
                             feather_rings=0, radial_only=True)


def test_a_non_interface_patch_that_faces_inward_is_allowed(monkeypatch):
    pts, faces = annulus()
    patch = np.arange(96, 144)                              # a whole ring that faces the other way is legitimate
    monkeypatch.setattr(C, "stable_offset_sense", lambda alignment, graph=None, **k: np.isin(np.arange(len(alignment)), patch))
    out = C.offset_cloth_sheet(pts, faces, hem_loop=list(range(48)), hip_loops=[], t_mm=5.0, iterations=0,
                               feather_rings=0, radial_only=True)
    assert C.offset_radial_change_m(pts, out["vertices"])[96:144].min() > 0.0      # moved outward, by design


def test_radial_change_is_signed_inward_negative():
    before = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
    after = before * np.array([[0.9], [1.1], [0.9], [0.9]])
    assert np.sign(C.offset_radial_change_m(before, after)).tolist() == [-1.0, 1.0, -1.0, -1.0]
