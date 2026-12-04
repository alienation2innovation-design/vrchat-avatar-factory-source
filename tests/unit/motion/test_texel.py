"""Texel density of a UV layout, measured without Blender.

LB-PC1 judged atlases on utilisation, overlap, mm/texel and density
spread inside `s11_uvexperiment`. These tests pin the same formulas on
the host so a layout that buys utilisation by crushing uniformity, or
a derivative that quietly stretches islands, can be refused without
launching Blender.
"""
from __future__ import annotations

import math

import pytest

from factory.motion import texel as tx


# ---------------------------------------------------------------------
# Synthetic faces. UV is unit-square; world area is square metres.
# ---------------------------------------------------------------------

def face(uv, world_area_m2, region=None):
    row = {"uv": [list(p) for p in uv], "world_area_m2": float(world_area_m2)}
    if region is not None:
        row["region"] = region
    return row


def unit_square(world_area_m2=1.0, region=None):
    """One face covering the whole atlas."""
    return face([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                world_area_m2, region=region)


def half_square(u0, u1, world_area_m2, region=None):
    """Axis-aligned rectangle spanning [u0,u1] x [0,1]."""
    return face([(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)],
                world_area_m2, region=region)


# ---------------------------------------------------------------------
# UV area and density
# ---------------------------------------------------------------------

def test_a_unit_square_has_uv_area_one():
    assert tx.uv_ring_area(unit_square()["uv"]) == pytest.approx(1.0)


def test_a_triangle_half_of_the_unit_square_has_uv_area_half():
    tri = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    assert tx.uv_ring_area(tri) == pytest.approx(0.5)


def test_density_is_uv_area_over_world_area():
    # Half the atlas on 0.5 m^2 of surface -> density 1.0 UV^2/m^2.
    assert tx.face_density(0.5, 0.5) == pytest.approx(1.0)


def test_a_degenerate_world_face_is_dropped_not_divided_by_zero():
    assert tx.face_density(0.5, 0.0) is None
    assert tx.face_density(0.5, 1e-20) is None


def test_mm_per_texel_matches_the_s11_formula():
    """mm/texel = 1000 / (texture_px * sqrt(density)).

    dens=1 UV^2/m^2 at 1000 px -> 1 mm per texel.
    """
    assert tx.mm_per_texel(1.0, 1000) == pytest.approx(1.0)


def test_mm_per_texel_is_none_when_density_is_missing_or_zero():
    assert tx.mm_per_texel(None, 1024) is None
    assert tx.mm_per_texel(0.0, 1024) is None


# ---------------------------------------------------------------------
# Layout score — utilisation, median mm/texel, density spread
# ---------------------------------------------------------------------

def test_two_equal_halves_utilise_the_whole_atlas():
    faces = [
        half_square(0.0, 0.5, world_area_m2=0.5),
        half_square(0.5, 1.0, world_area_m2=0.5),
    ]
    scored = tx.score(faces, texture_px=1024)
    assert scored["schema"] == tx.SCHEMA
    assert scored["utilisation_pct"] == pytest.approx(100.0)
    assert scored["face_count"] == 2
    assert scored["usable_face_count"] == 2
    # dens = 0.5/0.5 = 1.0 for both; mm/texel = 1000/(1024*1) ≈ 0.9766
    assert scored["mm_per_texel_median"] == pytest.approx(
        1000.0 / 1024.0, rel=1e-6)
    assert scored["density_spread_p95_over_p05"] == pytest.approx(1.0)


def test_uneven_packing_widens_the_density_spread():
    """Same world area per face; one island class gets 4x the UV density.

    Twenty faces at dens=0.8 and twenty at dens=0.2 put p05/p95 on the
    extremes (linear percentile on two samples softens the ratio).
    Utilisation stays 100% -- the failure mode s11 refuses to reward.
    """
    faces = []
    # dens 0.8: each face UV area 0.8/20, world 1/20
    for i in range(20):
        u0 = i * (0.8 / 20.0)
        u1 = (i + 1) * (0.8 / 20.0)
        faces.append(half_square(u0, u1, world_area_m2=1.0 / 20.0))
    for i in range(20):
        u0 = 0.8 + i * (0.2 / 20.0)
        u1 = 0.8 + (i + 1) * (0.2 / 20.0)
        faces.append(half_square(u0, u1, world_area_m2=1.0 / 20.0))
    scored = tx.score(faces, texture_px=4096)
    assert scored["utilisation_pct"] == pytest.approx(100.0)
    assert scored["density_spread_p95_over_p05"] == pytest.approx(4.0)
    assert scored["density_p05_over_p95"] == pytest.approx(0.25)


def test_median_mm_per_texel_tracks_the_median_face_not_the_mean():
    """Three faces: densities 1, 1, 4. Median dens is 1, not the mean."""
    faces = [
        face([(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)], 0.25),  # dens=1
        face([(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (0.5, 0.5)], 0.25),  # dens=1
        face([(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)], 0.125),  # dens=4
    ]
    scored = tx.score(faces, texture_px=1000)
    assert scored["mm_per_texel_median"] == pytest.approx(1.0)


def test_regions_are_scored_separately_without_changing_the_global():
    faces = [
        half_square(0.0, 0.5, world_area_m2=0.5, region="skin"),
        half_square(0.5, 1.0, world_area_m2=0.25, region="leaf"),
    ]
    scored = tx.score(faces, texture_px=1000)
    assert scored["utilisation_pct"] == pytest.approx(100.0)
    assert set(scored["regions"]) == {"skin", "leaf"}
    # skin dens=1 -> 1 mm/texel; leaf dens=2 -> 1/sqrt(2) mm/texel
    assert scored["regions"]["skin"]["mm_per_texel_median"] == pytest.approx(1.0)
    assert scored["regions"]["leaf"]["mm_per_texel_median"] == pytest.approx(
        1.0 / math.sqrt(2.0))


# ---------------------------------------------------------------------
# Overlap raster — the fault that painted skin down the trouser leg
# ---------------------------------------------------------------------

def test_non_overlapping_triangles_report_zero_overlap():
    tris = [
        (0, [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]),
        (1, [(0.5, 0.5), (1.0, 0.5), (0.5, 1.0)]),
    ]
    probe = tx.rasterise_overlap(tris, resolution=32)
    assert probe["texels_overlapped"] == 0
    assert probe["overlap_pct_of_covered"] == pytest.approx(0.0)
    assert probe["overlapping_face_pairs"] == 0


def test_identical_triangles_share_every_covered_texel():
    tri = [(0.1, 0.1), (0.9, 0.1), (0.1, 0.9)]
    tris = [(0, tri), (1, tri)]
    probe = tx.rasterise_overlap(tris, resolution=64)
    assert probe["texels_overlapped"] == probe["texels_covered"]
    assert probe["texels_covered"] > 0
    assert probe["overlap_pct_of_covered"] == pytest.approx(100.0)
    assert probe["overlapping_face_pairs"] == 1


def test_score_includes_overlap_when_triangles_and_resolution_are_given():
    faces = [
        face([(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)], 0.1),
        face([(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)], 0.1),  # same UV
    ]
    tris = [
        (0, [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]),
        (1, [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]),
    ]
    scored = tx.score(faces, texture_px=1024,
                      probe_resolution=64, triangles=tris)
    assert scored["overlap_pct_of_covered"] == pytest.approx(100.0)
    assert scored["overlapping_face_pairs"] == 1


def test_score_omits_overlap_fields_when_no_probe_is_asked():
    scored = tx.score([unit_square()], texture_px=1024)
    assert "overlap_pct_of_covered" not in scored
    assert "overlapping_face_pairs" not in scored


def test_fan_uv_triangles_matches_s11_origin_fan():
    """A quad becomes two triangles sharing the ring origin — s7/s11 shape."""
    ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    tris = tx.fan_uv_triangles(7, ring)
    assert tris == [
        (7, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]),
        (7, [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
    ]


def test_triangles_from_faces_carries_face_indices():
    faces = [
        face([(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)], 0.1),
        face([(0.5, 0.5), (1.0, 0.5), (0.5, 1.0)], 0.1),
    ]
    tris = tx.triangles_from_faces(faces)
    assert [t[0] for t in tris] == [0, 1]
    assert tris[0][1] == [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]


def test_score_probes_overlap_from_face_uvs_without_caller_triangles():
    """The probe lane's contract: ask for a resolution, get an overlap fact.

    Density scoring already had face rings; forcing a second triangles=
    argument meant a layout could be scored for utilisation and silently
    skip the overlap axis that painted skin onto the trouser leg.
    """
    faces = [
        face([(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)], 0.1),
        face([(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)], 0.1),
    ]
    scored = tx.score(faces, texture_px=1024, probe_resolution=64)
    assert scored["overlap_pct_of_covered"] == pytest.approx(100.0)
    assert scored["overlapping_face_pairs"] == 1
    assert scored["max_faces_per_texel"] == 2
    assert scored["worst_overlaps"][0]["faces"] == [0, 1]
    assert scored["worst_overlaps"][0]["shared_texels"] > 0


def test_rasterise_reports_max_faces_and_worst_pairs_like_s7():
    tri_a = [(0.1, 0.1), (0.9, 0.1), (0.1, 0.9)]
    tri_b = [(0.1, 0.1), (0.9, 0.1), (0.1, 0.9)]
    tri_c = [(0.6, 0.6), (0.95, 0.6), (0.6, 0.95)]  # disjoint
    probe = tx.rasterise_overlap(
        [(0, tri_a), (1, tri_b), (2, tri_c)], resolution=64)
    assert probe["max_faces_per_texel"] == 2
    assert probe["overlapping_face_pairs"] == 1
    assert probe["worst_overlaps"][0]["faces"] == [0, 1]
    assert probe["worst_overlaps"][0]["shared_texels"] == probe["texels_overlapped"]


# ---------------------------------------------------------------------
# Evaluate / compare — refuse the failure modes, not the numbers
# ---------------------------------------------------------------------

def test_evaluate_passes_an_even_layout_under_delivered_spread():
    faces = [
        half_square(0.0, 0.5, 0.5),
        half_square(0.5, 1.0, 0.5),
    ]
    scored = tx.score(faces, texture_px=4096)
    verdict = tx.evaluate(
        scored,
        max_density_spread=tx.DELIVERED_REFERENCE["density_spread_p95_over_p05"]
        + 0.01)
    assert verdict["verdict"] == tx.PASS
    assert verdict["failed"] == []


def test_evaluate_refuses_a_layout_that_bought_utilisation_with_spread():
    faces = [
        half_square(0.0, 0.8, 1.0),
        half_square(0.8, 1.0, 1.0),
    ]
    scored = tx.score(faces, texture_px=4096)
    verdict = tx.evaluate(scored, max_density_spread=1.5)
    assert verdict["verdict"] == tx.FAIL
    assert any(f["fact"] == "density_spread_p95_over_p05"
               for f in verdict["failed"])


def test_evaluate_refuses_overlap_above_the_delivered_fault_line():
    faces = [unit_square(0.5), unit_square(0.5)]
    tris = [
        (0, [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]),
        (1, [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]),
    ]
    scored = tx.score(faces, texture_px=1024,
                      probe_resolution=32, triangles=tris)
    verdict = tx.evaluate(
        scored,
        max_overlap_pct=tx.DELIVERED_REFERENCE["overlap_pct_of_covered"])
    assert verdict["verdict"] == tx.FAIL
    assert any(f["fact"] == "overlap_pct_of_covered" for f in verdict["failed"])


def test_compare_refuses_a_derivative_that_widens_spread():
    master = tx.score([
        half_square(0.0, 0.5, 0.5),
        half_square(0.5, 1.0, 0.5),
    ], texture_px=2048)
    derivative = tx.score([
        half_square(0.0, 0.8, 0.5),
        half_square(0.8, 1.0, 0.5),
    ], texture_px=2048)
    verdict = tx.compare(master, derivative, max_spread_growth=1.05)
    assert verdict["verdict"] == tx.FAIL
    assert verdict["spread_grew"] is True


def test_compare_allows_a_derivative_that_kept_spread():
    layout = [
        half_square(0.0, 0.5, 0.5),
        half_square(0.5, 1.0, 0.5),
    ]
    master = tx.score(layout, texture_px=2048)
    derivative = tx.score(layout, texture_px=2048)
    verdict = tx.compare(master, derivative, max_spread_growth=1.05)
    assert verdict["verdict"] == tx.PASS
    assert verdict["spread_grew"] is False


def test_delivered_reference_constants_match_the_lb_pc1_table():
    """Pin the published numbers so a silent edit of the table is a failure."""
    assert tx.DELIVERED_REFERENCE == {
        "utilisation_pct": 26.80,
        "overlap_pct_of_covered": 0.0477,
        "mm_per_texel_median": 0.8226,
        "density_spread_p95_over_p05": 1.17,
    }
    assert tx.ADOPTED_REFERENCE["utilisation_pct"] == 35.19
    assert tx.ADOPTED_REFERENCE["density_spread_p95_over_p05"] == 1.17
