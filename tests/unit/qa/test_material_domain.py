"""Material-domain verifier and replay builder: NEGATIVE fixtures reproducing the defects Codex named on 2026-10-11 (black / dark-green gaps, pale-lime leakage, broken panel seams, cuff softness, unresolved atlas overlaps, edits outside UV ownership,
edits to skin or gold trim).  Each must be refused by `factory.avatar.material_domain.problems`, and the per-texel builder must not reproduce the per-face failure that caused them.  Pure arrays; the real-data checks read the saved verdicts and skip when absent."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import material_domain as MD
from tools import lordz_candidate04_replay as RP

DATA = Path("C:/Projects/vrchat-avatar-factory/builds/_work/lord-z-sale")
REF = {"n": 1000, "leaf": 0.0066, "dark_green": 0.0200}
LEAF = (150, 200, 40)         # the legacy yellow-green leaf
DARK = (18, 70, 34)           # legacy dark-green cloth
BLACK = (6, 6, 6)
GOLD = (200, 160, 40)
PURPLE = (88, 60, 112)


def img(fill=BLACK, size=64):
    return np.full((size, size, 3), fill, np.uint8)


def clean_measurement():
    im, mask = img(), np.ones((64, 64), bool)
    return {"clothing_residue": {"n": 4096, "leaf": 0.0, "dark_green": 0.0}, "reference_residue": REF, "changed_in_eye_islands": 0, "changed_far_outside_ownership": 0, "protected": {"purple_changed": 0.0, "gold_changed": 0.0},
            "overlap_texels": 10, "overlap_residue": MD.overlap_residue(im, mask), "seam": MD.seam_edge_ratio(im, mask, mask), "sharpness": {"body_linear_vs_reference": 0.74, "cuff_body_ratio_vs_reference": 1.3}}


def test_a_clean_measurement_passes():
    assert MD.problems(clean_measurement()) == []


def test_hue_classes_separate_leaf_dark_green_gold_and_purple():
    px = np.array([LEAF, DARK, GOLD, PURPLE, BLACK], np.uint8)
    leaf, dark, gold, purple = MD.hue_classes(px)
    assert list(leaf) == [True, False, False, False, False] and list(dark) == [False, True, False, False, False]
    assert list(gold) == [False, False, True, False, False] and list(purple) == [False, False, False, True, False]


def test_must_fail__black_dark_green_gaps():
    im = img()
    im[:20, :] = DARK                                       # a gap band of legacy dark-green cloth
    m = clean_measurement()
    m["clothing_residue"] = MD.leaf_residue(im, np.ones((64, 64), bool))
    assert any("dark-green gaps" in p for p in MD.problems(m))


def test_must_fail__pale_lime_leakage():
    im = img()
    im[30:34, 30:34] = LEAF
    m = clean_measurement()
    m["clothing_residue"] = MD.leaf_residue(im, np.ones((64, 64), bool))
    m["clothing_residue"]["leaf"] = max(m["clothing_residue"]["leaf"], 0.02)
    assert any("lime fragments" in p for p in MD.problems(m))


def test_must_fail__broken_panel_seams_concentrate_legacy_pixels_on_island_edges():
    im = img()
    edge = np.zeros((64, 64), bool)
    edge[:, :2] = True
    im[:, :2] = LEAF
    interior = ~edge
    m = clean_measurement()
    m["seam"] = MD.seam_edge_ratio(im, edge, interior)
    assert m["seam"]["ratio"] > MD.MAX_SEAM_EDGE_RATIO and any("panel seams" in p for p in MD.problems(m))


def test_must_fail__cuff_softness_or_a_body_softer_than_the_reference():
    m = clean_measurement()
    m["sharpness"] = {"body_linear_vs_reference": 0.74, "cuff_body_ratio_vs_reference": 3.0}      # cuffs far sharper than the body, candidate04's ratio exceeded
    assert any("cuff sharpness mismatch" in p for p in MD.problems(m))
    m["sharpness"] = {"body_linear_vs_reference": 0.74, "cuff_body_ratio_vs_reference": 0.3}      # cuffs far softer
    assert any("cuff sharpness mismatch" in p for p in MD.problems(m))
    m["sharpness"] = {"body_linear_vs_reference": 0.37, "cuff_body_ratio_vs_reference": 1.0}      # body authored at 4096 (v1)
    assert any("body is softer" in p for p in MD.problems(m))


def test_texel_density_doubles_with_atlas_resolution():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    t = np.array([[0, 1, 2]])
    uv = np.array([[[0, 0], [1, 0], [0, 1]]], float)
    assert MD.texel_density(v, t, uv, 2048, 2048) == pytest.approx(4 * MD.texel_density(v, t, uv, 1024, 1024))


def test_must_fail__unresolved_overlap_texels_that_still_show_legacy_leaf():
    om = np.zeros((64, 64), bool)
    om[:10, :10] = True
    im = img()
    im[om] = LEAF
    m = clean_measurement()
    m["overlap_residue"] = MD.overlap_residue(im, om)
    assert any("overlap texels still show" in p for p in MD.problems(m))


def test_must_fail__edits_outside_ownership_and_to_skin_or_gold():
    m = clean_measurement()
    m["changed_in_eye_islands"] = 3
    assert any("outside the authorized UV ownership" in p for p in MD.problems(m))
    m = clean_measurement()
    orig = img(PURPLE)
    new = img((10, 10, 10))
    m["protected"] = MD.protected_changed(orig, new)
    assert any("purple" in p for p in MD.problems(m))
    orig = img(GOLD)
    m["protected"] = MD.protected_changed(orig, new)
    assert any("gold" in p for p in MD.problems(m))


def test_must_fail__no_reference_means_no_verdict():
    m = clean_measurement()
    m["reference_residue"] = {}
    assert MD.problems(m)


# ---------------------------------------------------------------- the replay builder: per-texel classification and explicit overlap ownership
def fake_author(alpha_of, color_of):
    def material_field(p, raw, skin, art, cfg):
        return alpha_of(p).astype("f4"), np.array([color_of(q) for q in p], float)
    return {"material_field": material_field}


def run(verts, tris, uv, alpha_of, color_of, W=32):
    atlas = np.zeros((W, W, 3), np.uint8)
    lookup = lambda p, full=True: (np.zeros((len(p), 3), np.float32), np.zeros(len(p), np.float32), np.zeros(len(p)))
    return RP.author_domain(fake_author(alpha_of, color_of), {"z_min": -9, "z_max": 9, "x_max": 9}, None, np.array(verts, float), np.array(tris), np.array(uv, float), lookup, W, W, atlas=atlas)


def test_per_texel_builder_does_not_keep_a_whole_face_for_one_protected_sample():
    """The per-face guard kept ENTIRE triangles (and their legacy leaf pixels) if any sample was protected; per texel only the protected half stays."""
    verts = [[-1, 0, 0], [1, 0, 0], [-1, 1, 0]]
    uv = [[[0.05, 0.05], [0.95, 0.05], [0.05, 0.95]]]
    alpha, color, st, fb = run(verts, [[0, 1, 2]], uv, lambda p: (p[:, 0] > 0).astype(float), lambda q: (255, 0, 0))
    owned = alpha > 0
    covered_half = (alpha > 0).sum()
    assert covered_half > 50 and st["changed_domain_texels"] == covered_half
    ys, xs = np.nonzero(owned)
    assert xs.min() >= 14      # nothing on the protected (x<0) half of the face changed ...
    assert (color[owned] == (255, 0, 0)).all()   # ... and the unprotected half is fully authored


def overlap_world():
    # triangle 0 (small) lies INSIDE triangle 1 (large) in UV: every texel of 0 is an overlap texel; their 3D positions are far apart (x = +5 vs x = -5)
    verts = [[5, 0, 0], [6, 0, 0], [5, 1, 0], [-5, 0, 0], [-5, 0, 3], [-5, 3, 0]]
    uv = [[[0.3, 0.3], [0.5, 0.3], [0.3, 0.5]], [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]]
    return verts, [[0, 1, 2], [3, 4, 5]], uv


def test_overlap__larger_uv_triangle_owns_when_both_want_art_and_disagree():
    verts, tris, uv = overlap_world()
    alpha, color, st, fb = run(verts, tris, uv, lambda p: np.ones(len(p)), lambda q: (255, 0, 0) if q[0] > 0 else (0, 255, 0))
    r = st["overlap_resolution"]
    assert st["interior_uv_overlap_texels"] > 0 and r["larger_uv_triangle_owns"] == st["interior_uv_overlap_texels"] - r["same_surface_owner1"] - r["fields_agree_owner1"] - r["protection_wins"]
    y, x = int(0.35 * 32), int(0.35 * 32)
    assert tuple(color[y, x]) == (0, 255, 0)           # the big face owns the contested texel, deterministically


def test_overlap__protection_wins_when_one_owner_is_protected():
    verts, tris, uv = overlap_world()
    alpha, color, st, fb = run(verts, tris, uv, lambda p: (p[:, 0] > 0).astype(float), lambda q: (255, 0, 0))   # the small face (x>0) is cloth, the big face (x<0) is protected
    assert st["overlap_resolution"]["protection_wins"] > 0
    assert alpha[int(0.35 * 32), int(0.35 * 32)] == 0


def test_overlap__same_surface_or_agreeing_fields_are_not_disturbed():
    verts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.001], [1, 0, 0.001], [0, 1, 0.001]]
    uv = [[[0.2, 0.2], [0.8, 0.2], [0.2, 0.8]], [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8]]]
    alpha, color, st, fb = run(verts, [[0, 1, 2], [3, 4, 5]], uv, lambda p: np.ones(len(p)), lambda q: (10, 20, 30))
    assert st["overlap_resolution"]["same_surface_owner1"] == st["interior_uv_overlap_texels"] > 0
    assert (color[alpha > 0] == (10, 20, 30)).all()


# ---------------------------------------------------------------- real data: v1 is the natural negative control, the cleaned output passes
def verdict(d):
    f = DATA / d / "material-domain-verdict.json"
    return json.loads(f.read_text("utf-8")) if f.is_file() else None


@pytest.mark.skipif(verdict("c04-on-b328-20261011b") is None, reason="needs the coordinating checkout's builds/")
def test_the_first_replay_is_refused_for_the_reported_defects_and_the_cleaned_one_passes():
    b, e = verdict("c04-on-b328-20261011b"), verdict("c04-on-b328-20261011e")
    assert MD.problems(b) == b["problems"] and b["verdict"] == "FAIL"
    joined = " ".join(b["problems"])
    assert "lime fragments" in joined and "overlap texels still show" in joined and "body is softer" in joined and "cuff sharpness mismatch" in joined
    assert e is not None and MD.problems(e) == [] and e["verdict"] == "PASS"
    assert e["clothing_residue"]["leaf"] <= e["reference_residue"]["leaf"] + MD.LEAF_MARGIN
    assert e["changed_in_eye_islands"] == 0 and e["changed_far_outside_ownership"] == 0
