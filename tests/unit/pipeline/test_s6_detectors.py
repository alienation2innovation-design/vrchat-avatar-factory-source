"""S6-T synthetic checks of the hard detectors: a defective piece fails, a complete one passes."""
import numpy as np

from tools.phase import s6_detectors as DT
from tools.phase import s6_shell as SH


def _ring(n=36, z=0.0, r=0.045):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], axis=1)


def _ankle_body():
    pts = []
    for z in np.linspace(-0.02, 0.1, 13):
        pts.append(_ring(72, z, 0.04))
    return np.vstack(pts)


def test_a_cuff_that_rings_the_ankle_passes_and_one_with_a_missing_sector_fails():
    body = _ankle_body()
    cuff = np.vstack([_ring(72, z, 0.0435) for z in np.linspace(0.02, 0.06, 5)])          # 3.5 mm off the wall all round
    bands = [(0.02, 0.04), (0.04, 0.062)]
    ok = DT.cuff_ring(cuff, body, None, lambda z: (0.0, 0.0), bands)
    assert ok["pass"], ok
    a = np.arctan2(cuff[:, 1], cuff[:, 0])
    gap = cuff[~((a > 0.0) & (a < 0.9))]                                                  # one 50-degree sector of the ring is missing
    bad = DT.cuff_ring(gap, body, None, lambda z: (0.0, 0.0), bands)
    assert not bad["pass"] and bad["empty_sectors"] > 0


def test_a_cuff_standing_off_the_ankle_fails():
    body = _ankle_body()
    loose = np.vstack([_ring(72, z, 0.052) for z in np.linspace(0.02, 0.06, 5)])          # 12 mm off the wall
    assert not DT.cuff_ring(loose, body, None, lambda z: (0.0, 0.0), [(0.02, 0.062)])["pass"]


def _img(hole=False, tail_hole=False):
    im = np.zeros((200, 200, 3), np.uint8)
    im[40:160, 40:160] = (0, 255, 0)                                                      # garment silhouette
    if hole:
        im[90:94, 50:54] = (255, 0, 0)                                                    # a pinhole showing the body
    im[165:200, 0:200] = (255, 0, 0)                                                      # the body below the garment (a nonblank view shows body AND garment)
    im[0:200, 95:105] = (0, 0, 255)                                                       # the tail
    if tail_hole:
        im[100:110, 80:94] = (255, 0, 0)                                                  # body beside the tail, inside the rim zone
    return im


def test_exposure_detector():
    assert DT.exposure(_img())["pass"]
    assert not DT.exposure(_img(hole=True))["pass"]
    near = DT.exposure(_img(tail_hole=True))
    assert near["pass"] and near["inside_tail_rim_zone"] > 0                              # body at the tail rim is the rim zone, not exposure


def test_P4_a_blank_image_is_not_a_pass_and_a_missing_view_fails_the_set():
    blank = np.zeros((100, 100, 3), np.uint8)
    r = DT.exposure(blank)
    assert not r["pass"] and not r["valid"] and r["garment_pixels"] == 0                   # observed pass=True before AC-2.3 (Astra P4)
    ident = {"piece_npz_sha256": "p", "body_npz_sha256": "b", "views": {v: {"sha256": "h"} for v in DT.EXPOSURE_VIEWS}}
    full = {v: (_img(), "h") for v in DT.EXPOSURE_VIEWS}
    assert DT.exposure_set(full, ident, "p", "b")["pass"]
    short = dict(full)
    del short["back"]
    r2 = DT.exposure_set(short, ident, "p", "b")
    assert not r2["pass"] and any("'back' is missing" in p for p in r2["problems"])
    withblank = dict(full)
    withblank["right"] = (blank, "h")
    assert not DT.exposure_set(withblank, ident, "p", "b")["pass"]


def test_exposure_images_must_be_bound_to_the_candidate_that_was_rendered():
    ident = {"piece_npz_sha256": "p", "body_npz_sha256": "b", "views": {v: {"sha256": "h"} for v in DT.EXPOSURE_VIEWS}}
    full = {v: (_img(), "h") for v in DT.EXPOSURE_VIEWS}
    assert not DT.exposure_set(full, None, "p", "b")["pass"]                               # no identity record
    assert not DT.exposure_set(full, ident, "OTHER-PIECE", "b")["pass"]                    # rendered from a different piece
    swapped = dict(full)
    swapped["front"] = (_img(), "tampered")
    assert any("image sha256" in p for p in DT.exposure_set(swapped, ident, "p", "b")["problems"])


def test_the_tail_rim_zone_has_its_own_check_and_is_no_longer_silently_excluded():
    im = _img()
    im[50:150, 70:94] = (255, 0, 0)                                                        # large skin patches either side of the tail, inside the garment: the old detector excluded all of it
    im[50:150, 106:130] = (255, 0, 0)
    r = DT.exposure(im)
    assert r["inside_tail_rim_zone"] > 0 and r["tail_zone_skin_share"] > DT.TAIL_ZONE_MAX_SHARE and not r["tail_zone_pass"] and not r["pass"]


def test_a_shell_with_one_pinhole_fails_the_census_and_a_clean_one_passes():
    nt, nz = 24, 10
    V, F = [], []
    for k in range(nz + 1):
        for i in range(nt):
            a = 2 * np.pi * i / nt
            V.append([np.cos(a), np.sin(a), k * 0.1])
    for k in range(nz):
        for i in range(nt):
            a, b = k * nt + i, k * nt + (i + 1) % nt
            F += [[a, b, a + nt], [b, b + nt, a + nt]]
    F = np.array(F)
    assert SH.census(F, expected=2)["pass"]
    assert not SH.census(np.delete(F, [50], axis=0), expected=2)["pass"]


def test_rim_clearance_band():
    from tools.phase import s6_shell  # noqa: F401
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    loop = np.asarray(m.vertices)[np.abs(np.asarray(m.vertices)[:, 2]) < 0.002] * (0.0527 / 0.05)
    r = DT.rim_clearance(loop, np.asarray(m.vertices, float), np.asarray(m.faces))
    assert 2.0 <= r["min_mm"] <= r["max_mm"] <= 3.6
