"""The exact-artwork field replacement: mask from 3D, texels through UVs,
deterministic Lanczos, and a texel-diff that refuses any change outside
the mask. Negative fixtures throughout; nothing here touches Blender."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.qa import fieldreplace as FR

REPO = Path(__file__).resolve().parents[3]
SOURCE_A = (REPO / "builds/_work/lord-z-phase2/lord-z-exact-medallion-20260921T035014Z"
            / "exact-A-sheet-accessories-pendant-field-rgba-native.png")


def test_field_faces_select_the_front_of_the_disc_only():
    centre = np.array([0.0, -0.25, 0.3826]); axis = np.array([0.0, -1.0, 0.0])
    cents = np.array([
        [0.00, -0.26, 0.3826],     # on the front dome, at the axis
        [0.03, -0.24, 0.40],       # front, 3.5 cm off axis
        [0.05, -0.25, 0.3826],     # 5 cm off axis: outside a 3.6 cm field
        [0.00, -0.23, 0.3826],     # front but facing backwards (normal test)
        [0.00, -0.05, 0.3826],     # 20 cm behind the plane: outside the band
    ])
    normals = np.array([[0, -1, 0], [0, -1, 0], [0, -1, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
    got = FR.field_faces(cents, normals, centre=centre, axis=axis, radius=0.036, band=0.03)
    assert got.tolist() == [True, True, False, False, False]


def test_projection_is_right_and_up_in_the_disc_plane():
    centre = np.zeros(3); axis = np.array([0.0, -1.0, 0.0]); up = np.array([0.0, 0.0, 1.0])
    st = FR.project_to_field(np.array([[0.01, -0.3, 0.0], [0.0, -0.3, 0.02]]), centre=centre, axis=axis, up=up)
    assert st[0].tolist() == pytest.approx([0.01, 0.0])      # +x is to the right when looking along -y... (viewer at -y looking +y)
    assert st[1].tolist() == pytest.approx([0.0, 0.02])


def test_rasteriser_covers_a_triangle_exactly_once_and_no_more():
    # one right triangle covering the lower-left half of a 16x16 atlas (v up)
    tri = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    f, x, y, b = FR.rasterise_uv_triangles(tri, 16)
    assert len(x) == len(set(zip(x.tolist(), y.tolist())))          # no texel twice
    # texel centres with (x+0.5)/16 + (1-(y+0.5)/16) <= 1  -> x + 15 - y <= 15 -> x <= y
    expect = {(i, j) for j in range(16) for i in range(16) if i <= j}
    assert set(zip(x.tolist(), y.tolist())) == expect
    assert np.allclose(b.sum(axis=1), 1.0)


def test_two_triangles_sharing_an_edge_never_double_claim_a_texel():
    tris = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    f, x, y, b = FR.rasterise_uv_triangles(tris, 32)
    assert len(x) == 32 * 32
    assert len(set(zip(x.tolist(), y.tolist()))) == 32 * 32


def test_lanczos_matches_pillow_on_source_a_within_tolerance():
    if not SOURCE_A.exists():
        pytest.skip("Source A extraction not present on this machine")
    from PIL import Image
    im = Image.open(SOURCE_A).convert("RGBA")
    assert hashlib.sha256(SOURCE_A.read_bytes()).hexdigest() == FR.APPROVED_ARTWORK_SHA256
    src = np.asarray(im).astype(np.float64) / 255.0
    ours = FR.lanczos_resample_rgba(src, 129, 126)
    pil = np.asarray(im.resize((129, 126), Image.LANCZOS)).astype(np.float64) / 255.0
    inside = (ours[..., 3] > 0.9) & (pil[..., 3] > 0.9)
    err = np.abs(ours[..., :3] - pil[..., :3])[inside]
    assert np.median(err) < 0.02 and np.percentile(err, 99) < 0.12   # same filter family; Pillow premultiplies differently at the edge


def test_lanczos_is_deterministic_and_bounded():
    rng = np.random.default_rng(0); src = rng.random((20, 22, 4))
    a = FR.lanczos_resample_rgba(src, 61, 59); b = FR.lanczos_resample_rgba(src, 61, 59)
    assert np.array_equal(a, b) and a.min() >= 0.0 and a.max() <= 1.0


def test_apply_writes_only_where_the_artwork_has_alpha_and_texel_diff_agrees():
    size = 64
    atlas = np.full((size, size, 3), 0.2)
    # field texels: a 20x20 block; their disc-plane positions cover [-r, r]^2
    ys, xs = np.mgrid[10:30, 10:30]; tx, ty = xs.ravel(), ys.ravel()
    r = 0.036
    st = np.stack([(tx - 10 + 0.5) / 20 * 2 * r - r, r - (ty - 10 + 0.5) / 20 * 2 * r], axis=1)
    art = np.zeros((40, 40, 4)); yy, xx = np.mgrid[0:40, 0:40]
    disc = np.hypot(xx - 19.5, yy - 19.5) <= 18
    art[disc] = [0.5, 0.8, 0.1, 1.0]
    new, changed, counts = FR.apply_artwork(atlas, tx, ty, st, art, radius=r)
    mask = np.zeros((size, size), dtype=bool); mask[ty, tx] = True
    rep = FR.texel_diff(atlas, new, mask)
    assert rep["ok"] and rep["changed_outside_mask"] == 0
    assert counts["written"] == rep["changed_texels"] > 0
    assert counts["left_unchanged_in_field"] > 0                     # the corners outside the disc
    assert np.allclose(new[ty[0], tx[0]], 0.2)                        # a corner texel untouched


def test_texel_diff_catches_a_single_texel_changed_outside_the_mask():
    atlas = np.zeros((8, 8, 3)); after = atlas.copy(); after[0, 7] = 1.0 / 255.0 * 0.6
    mask = np.zeros((8, 8), dtype=bool); mask[3:5, 3:5] = True
    rep = FR.texel_diff(atlas, after, mask)
    assert rep["ok"] is False and rep["changed_outside_mask"] == 1 and rep["outside_examples_xy"] == [[7, 0]]


def test_texel_diff_ignores_sub_half_step_noise():
    atlas = np.zeros((8, 8, 3)); after = atlas + 0.4 / 255.0
    assert FR.texel_diff(atlas, after, np.zeros((8, 8), dtype=bool))["changed_texels"] == 0


def test_only_the_approved_artwork_hash_passes():
    FR.require_approved_artwork(FR.APPROVED_ARTWORK_SHA256, FR.APPROVED_ARTWORK_SHA256)
    with pytest.raises(FR.FieldReplaceError):
        FR.require_approved_artwork("0" * 64, FR.APPROVED_ARTWORK_SHA256)
    with pytest.raises(FR.FieldReplaceError):     # v1 and v2 by name of their hashes
        FR.require_approved_artwork("f6ca5115f9bfb90b095d84ff375901e28fd2f7dcd0ad3f9cd1ffc26115bc9001", FR.APPROVED_ARTWORK_SHA256)
    with pytest.raises(FR.FieldReplaceError):
        FR.require_approved_artwork("0818496b4b0ed3a06f5ae58dc72d58ee0f07d76e4e6bb30dc990f9aebc9eeeb9", FR.APPROVED_ARTWORK_SHA256)


# ------------------------------------------------- D13: alias containment
def _square_tris(x0, y0, x1, y1):
    """Two UV triangles covering the square [x0,x1]x[y0,y1] (v up)."""
    return [[[x0, y0], [x1, y0], [x0, y1]], [[x1, y0], [x1, y1], [x0, y1]]]


def test_an_unselected_triangle_sharing_changed_texels_is_refused():
    size = 64
    field = _square_tris(0.25, 0.25, 0.75, 0.75)                 # the authorised medallion field, tris 0 and 1
    alias = [[[0.30, 0.30], [0.60, 0.30], [0.30, 0.60]]]          # an UNSELECTED triangle laid over the same texels
    tris = np.array(field + alias)
    changed = np.zeros((size, size), dtype=bool); changed[20:40, 20:40] = True
    rep = FR.alias_claimants(tris, [0, 0, 0], {0: "atlas"}, size, changed, authorised_tris=[0, 1], image="atlas")
    assert rep["ok"] is False and rep["foreign_claims"] > 0 and 2 in rep["foreign_triangles"]
    with pytest.raises(FR.FieldReplaceError, match="UV alias"):
        FR.require_contained(rep)


def test_disjoint_triangles_do_not_alias_and_every_changed_texel_has_a_claimant():
    size = 64
    tris = np.array(_square_tris(0.25, 0.25, 0.75, 0.75) + _square_tris(0.80, 0.80, 0.95, 0.95))
    changed = np.zeros((size, size), dtype=bool); changed[20:40, 20:40] = True
    rep = FR.alias_claimants(tris, [0, 0, 1, 1], {0: "atlas", 1: "atlas"}, size, changed, authorised_tris=[0, 1], image="atlas")
    assert rep["ok"] is True and rep["foreign_claims"] == 0 and rep["texels_without_a_claimant"] == 0


def test_a_second_slot_on_the_same_image_counts_and_on_another_image_does_not():
    size = 64
    tris = np.array(_square_tris(0.25, 0.25, 0.75, 0.75) + [[[0.30, 0.30], [0.60, 0.30], [0.30, 0.60]]])
    changed = np.zeros((size, size), dtype=bool); changed[20:40, 20:40] = True
    same = FR.alias_claimants(tris, [0, 0, 1], {0: "atlas", 1: "atlas"}, size, changed, authorised_tris=[0, 1], image="atlas")
    other = FR.alias_claimants(tris, [0, 0, 1], {0: "atlas", 1: "other.png"}, size, changed, authorised_tris=[0, 1], image="atlas")
    assert same["ok"] is False and other["ok"] is True


def test_no_changed_texels_means_nothing_to_contain():
    tris = np.array(_square_tris(0.25, 0.25, 0.75, 0.75))
    rep = FR.alias_claimants(tris, [0, 0], {0: "atlas"}, 32, np.zeros((32, 32), dtype=bool), authorised_tris=[0, 1], image="atlas")
    assert rep["ok"] is True and rep["claims"] == 0


# ------------------------------------------------------ D13: pinned field
PINNED = {"centre_m": [0.0, -0.25, 0.3826], "axis": [0.0, -1.0, 0.0], "up": [0.0, 0.0, 1.0], "radius_m": 0.036, "band_m": 0.03}


def test_a_field_override_is_refused_and_a_byte_equivalent_field_is_accepted():
    assert FR.require_pinned_field(None, PINNED) == PINNED
    assert FR.require_pinned_field(json.loads(json.dumps(PINNED)), PINNED) == PINNED
    for bad in ({**PINNED, "radius_m": 0.05}, {**PINNED, "centre_m": [0.0, -0.25, 0.40]}, {**PINNED, "extra": 1}, {}):
        with pytest.raises(FR.FieldReplaceError, match="not byte-equivalent"):
            FR.require_pinned_field(bad, PINNED)


# ---------------------------------------------------- D13: matched blocks
def _block(**over):
    b = {"location": [0.0, -4.18, 0.0], "rotation_euler": [1.5708, 0.0, 0.0], "target": [0.0, 0.0, 0.0], "direction": [0.0, 1.0, 0.0],
         "framing": "full", "shading": "textured", "ortho_scale": 50.0, "resolution": [900, 900]}
    b.update(over); return b


def test_matched_blocks_pass_and_a_moved_camera_refuses():
    before = {"front": {"camera": _block()}, "jewellery": {"camera": _block(ortho_scale=85.0)}}
    after = {"front": {"camera": _block()}, "jewellery": {"camera": _block(ortho_scale=85.0)}}
    digests = FR.require_matched_blocks(before, after)
    assert set(digests) == {"front", "jewellery"}
    after["front"]["camera"] = _block(location=[0.0, -4.181, 0.0])
    with pytest.raises(FR.FieldReplaceError, match="not matched"):
        FR.require_matched_blocks(before, after)


def test_sub_tolerance_noise_still_matches_and_a_missing_view_refuses():
    before = {"front": {"camera": _block()}}
    after = {"front": {"camera": _block(location=[1e-9, -4.18, 0.0])}}
    FR.require_matched_blocks(before, after)
    with pytest.raises(FR.FieldReplaceError, match="views differ"):
        FR.require_matched_blocks(before, {})
