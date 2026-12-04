"""Phase 4 atlas-cell degraders (N33 eye-side swap, N34 texture-noise patch) on small in-memory carrier packs.  No build, no GLB, no Blender."""
from __future__ import annotations

import types

import numpy as np
import pytest

from factory.qa import face_appearance as APP
from factory.qa import face_carrier_bake as CB
from factory.qa import face_fidelity as FF
from tools import relay_fidelity_carrier_control as K
from tools import relay_fidelity_carrier_extra as X

STEP = 0.004
EYE_L, EYE_R = np.array([0.03, 0.0, 0.0]), np.array([-0.03, 0.0, 0.0])
GEOM = {"eyes": {"left": EYE_L, "right": EYE_R}, "eye_mid_x": 0.0}
CHEEK = np.array([0.0, -0.02, 0.0])


def grid_pack(*, x_range=(-0.08, 0.08), jitter=0.0, groups=("BakedMaterial",), base_fn=None):
    """A planar quad grid (z = 0; diagonals mirrored about x = 0), two triangles per quad (consecutive, so one quad = one atlas cell), a triangle-pair atlas and per-group base / normal maps."""
    xs = STEP * np.arange(round(x_range[0] / STEP), round(x_range[1] / STEP) + 1)   # integer multiples: the grid mirrors exactly about x = 0
    ys = STEP * np.arange(-10, 11)
    X_, Y_ = np.meshgrid(xs, ys)
    P = np.column_stack([X_.ravel(), Y_.ravel(), np.zeros(X_.size)])
    if jitter:
        P[:, :2] += np.random.default_rng(7).uniform(-jitter, jitter, (len(P), 2))
    nx = len(xs)
    F = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            F += [[a, b, d], [a, d, c]] if xs[i] >= 0 else [[a, b, c], [b, d, c]]     # diagonal mirrored for x < 0: the TRIANGLES mirror too
    F = np.array(F, np.int64)
    uv, info = CB.triangle_pair_atlas(len(F), 256 if len(F) < 600 else 512)
    size = info["size"]
    rng = np.random.default_rng(11)
    maps = {}
    for g in groups:
        base = base_fn(size) if base_fn else rng.integers(0, 256, (size, size, 4), dtype=np.uint8)
        maps[g] = {"base": base, "normal": rng.integers(0, 256, (size, size, 3), dtype=np.uint8)}
    p = K.Pack.__new__(K.Pack)
    p.mesh = CB.CarrierMesh(P, F, np.tile([0.0, 0.0, 1.0], (len(P), 1)), uv.reshape(-1, 2), np.zeros(len(F), np.int32), list(groups), {})
    p.maps, p.cover, p.evidence, p.mat = maps, None, {"atlas": info}, None
    p.group_names, p.material_patch, p.size, p.note = list(groups), {}, size, None
    return p


def env(cheek=CHEEK):
    return types.SimpleNamespace(cheek=lambda: np.asarray(cheek, float))


def block_mask(p, cells):
    k, cols = p.evidence["atlas"]["cell_texels"], p.evidence["atlas"]["cols"]
    m = np.zeros((p.size, p.size), bool)
    for c in cells:
        m[(c // cols) * k:(c // cols) * k + k, (c % cols) * k:(c % cols) * k + k] = True
    return m


def cell_block(p, a, c):
    k, cols = p.evidence["atlas"]["cell_texels"], p.evidence["atlas"]["cols"]
    return a[(c // cols) * k:(c // cols) * k + k, (c % cols) * k:(c % cols) * k + k]


def ring_cells(p, centre):
    R = 24.0 / 1000.0
    t = (np.linalg.norm(p.mesh.P - centre, axis=1) <= R)[p.mesh.F].all(axis=1)
    return np.unique(np.nonzero(t)[0] // 2)


def geometry_same(a, b):
    for k in ("P", "N", "UV", "F"):
        assert np.array_equal(getattr(a.mesh, k), getattr(b.mesh, k)), k


# ---------------------------------------------------------------- must fail first
def test_noise_refuses_when_no_triangle_is_in_the_patch():
    with pytest.raises(FF.FidelityRefused):
        X.d_patch_noise(env([1.0, 1.0, 1.0]), 10.0, 8.0 / 255.0)(grid_pack())


def test_swap_refuses_when_a_ring_has_no_cells():
    with pytest.raises(FF.FidelityRefused):                               # mesh covers only the left eye
        X.d_eye_swap(env(), GEOM)(grid_pack(x_range=(0.0, 0.08)))
    with pytest.raises(FF.FidelityRefused):                               # neither eye on the mesh
        X.d_eye_swap(env(), {"eyes": {"left": np.array([5.0, 0, 0]), "right": np.array([-5.0, 0, 0])}, "eye_mid_x": 0.0})(grid_pack())


# ---------------------------------------------------------------- N34 texture noise
def test_noise_is_deterministic():
    a = X.d_patch_noise(env(), 10.0, 8.0 / 255.0)(grid_pack())
    b = X.d_patch_noise(env(), 10.0, 8.0 / 255.0)(grid_pack())
    assert np.array_equal(a.maps["BakedMaterial"]["base"], b.maps["BakedMaterial"]["base"])
    assert a.note == b.note and a.note["seed"] == X.NOISE_SEED


def test_noise_changes_only_the_selected_cells_with_the_declared_statistics():
    grey = lambda s: np.dstack([np.full((s, s, 3), 128, np.uint8), np.full((s, s, 1), 200, np.uint8)])
    p0 = grid_pack(base_fn=grey, groups=("BakedMaterial", "Other"))
    p = X.d_patch_noise(env(), 10.0, 8.0 / 255.0)(p0.clone())
    inside = (np.linalg.norm(p0.mesh.P - CHEEK, axis=1) <= 0.010)[p0.mesh.F].all(axis=1)
    cells = np.unique(np.nonzero(inside)[0] // 2)
    assert p.note["cells"] == len(cells) > 0 and p.note["triangles"] == int(inside.sum())
    sel = block_mask(p0, cells)
    for g in ("BakedMaterial", "Other"):
        a0, a1 = p0.maps[g]["base"], p.maps[g]["base"]
        assert np.array_equal(a0[~sel], a1[~sel])                         # every other pixel byte-identical
        assert np.array_equal(a0[..., 3], a1[..., 3])                     # alpha untouched
        assert np.array_equal(p0.maps[g]["normal"], p.maps[g]["normal"])  # non-base map untouched
        d = a1[sel][:, :3].astype(np.float64) - 128.0
        assert (d != 0).mean() >= 0.90                                    # sigma 8: P(|n| < 0.5) ~ 5 %
        assert abs(d.mean()) < 0.5
        assert abs(d.std() - 8.0) < 0.5
    geometry_same(p0, p)


# ---------------------------------------------------------------- N33 eye-side swap
def test_swap_exchanges_exactly_the_ring_cells_symmetric_mesh():
    p0 = grid_pack(groups=("BakedMaterial", "Other"))
    p = X.d_eye_swap(env(), GEOM)(p0.clone())
    cl, cr = ring_cells(p0, EYE_L), ring_cells(p0, EYE_R)
    assert p.note["left_cells"] == len(cl) and p.note["right_cells"] == len(cr) and p.note["cells_exchanged"] == len(cl) + len(cr)
    assert p.note["correspondence_mutual_fraction"] == 1.0                # exact mirror grid: the nearest-mirror map is a bijection
    sel = block_mask(p0, np.concatenate([cl, cr]))
    for g in ("BakedMaterial", "Other"):
        a0, a1 = p0.maps[g]["base"], p.maps[g]["base"]
        assert np.array_equal(a0[~sel], a1[~sel])
        assert not np.array_equal(a0, a1)                                 # not the identity
        assert np.array_equal(p0.maps[g]["normal"], p.maps[g]["normal"])
        right_blocks = [cell_block(p0, a0, c).tobytes() for c in cr]
        left_blocks = [cell_block(p0, a0, c).tobytes() for c in cl]
        assert all(cell_block(p, a1, c).tobytes() in right_blocks for c in cl)   # each left cell now wears right content
        assert all(cell_block(p, a1, c).tobytes() in left_blocks for c in cr)    # and vice versa
    geometry_same(p0, p)
    twice = X.d_eye_swap(env(), GEOM)(p.clone())                          # bijective correspondence => involution
    for g in ("BakedMaterial", "Other"):
        assert np.array_equal(twice.maps[g]["base"], p0.maps[g]["base"])


def test_swap_on_an_asymmetric_mesh_is_deterministic_wrong_side_content_not_necessarily_an_involution():
    p0 = grid_pack(jitter=0.0012)
    a = X.d_eye_swap(env(), GEOM)(p0.clone())
    b = X.d_eye_swap(env(), GEOM)(p0.clone())
    assert np.array_equal(a.maps["BakedMaterial"]["base"], b.maps["BakedMaterial"]["base"]) and a.note == b.note
    cl, cr = ring_cells(p0, EYE_L), ring_cells(p0, EYE_R)
    a0, a1 = p0.maps["BakedMaterial"]["base"], a.maps["BakedMaterial"]["base"]
    sel = block_mask(p0, np.concatenate([cl, cr]))
    assert np.array_equal(a0[~sel], a1[~sel])
    right_blocks = {cell_block(p0, a0, c).tobytes() for c in cr}
    assert all(cell_block(a, a1, c).tobytes() in right_blocks for c in cl)  # the content is always the OTHER side's, whatever the multiplicity
    assert 0.0 < a.note["correspondence_mutual_fraction"] <= 1.0           # only what the note records is guaranteed; involution holds only on the mutual part
    geometry_same(p0, a)


def test_degrade_env_hooks_resolve():
    e = env()
    assert callable(K.DEGRADE_ENV["eye_swap"]({}, e))
    assert callable(K.DEGRADE_ENV["patch_noise"]({"radius_mm": 10.0, "sigma": 8.0 / 255.0}, e))


# ---------------------------------------------------------------- the eye-side metric reacts to a swapped eye (synthetic LAYERS, not the carrier control)
def _layers(albedo):
    h, w = albedo.shape[:2]
    return {"coverage": np.ones((h, w), bool), "mask": np.zeros((h, w), bool), "albedo": albedo, "texflag": np.zeros((h, w), np.uint8),
            "uv": np.zeros((h, w, 2)), "emissive": np.zeros((h, w, 3))}


def test_eye_side_metric_flags_wrong_side_content():
    rng = np.random.default_rng(3)
    left = np.dstack([rng.uniform(0.1, 0.9, (16, 16, 3)), np.ones((16, 16, 1))])
    right = np.dstack([rng.uniform(0.1, 0.9, (16, 16, 3)), np.ones((16, 16, 1))])      # an eye that is NOT the mirror of the other
    good = APP.measure_layers(_layers(left), _layers(left), opposite_source=_layers(right))
    swapped = APP.measure_layers(_layers(left), _layers(np.flip(right, axis=1)), opposite_source=_layers(right))
    assert good["eye_own_err_mean"] < 1e-9 and good["eye_side_margin"] > 0
    assert swapped["eye_own_err_mean"] > good["eye_own_err_mean"] + 0.05
    assert swapped["eye_side_margin"] < 0                                  # closer to the opposite eye than to its own: the intended reason
