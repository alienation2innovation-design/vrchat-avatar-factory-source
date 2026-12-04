"""Analytic controls for the section instrument.

Every expected number here is closed-form (pi r^2, pi a b, 2 pi r), so
a wrong answer is the instrument's, not the fixture's. The tolerances
are the polygon's own: a 64-gon inscribed in a circle carries 0.16%
less area than the circle, so "within 1%" is resolution, not
acceptance.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from factory.limbs import frames, sections
from limb_meshes import (cylinder, ellipse_tube, rotation_90_x, rotation_90_z,
                         transform, tube)

STATIONS = (0.2, 0.4, 0.5, 0.6, 0.8)


def frame(length=200.0, origin=(0.0, 0.0, 0.0)):
    o = np.asarray(origin, dtype=np.float64)
    return frames.from_landmarks("upper_arm", "Left", o, o + [0, 0, length],
                                 section_minor_axis=[1.0, 0.0, 0.0])


def test_cylinder_r30_matches_pi_at_64_crossings():
    V, F = cylinder(30.0, 200.0, n_around=64)
    c = sections.census(V, F, frame(), STATIONS, "mm")
    for s in c.stations:
        assert s.validity.ok, s.validity
        m = s.measure
        assert m.crossings == 64
        assert m.area == pytest.approx(2827.43, rel=0.01)
        assert m.perimeter == pytest.approx(188.50, rel=0.01)
        assert m.aspect == pytest.approx(1.000, abs=1e-9)
        assert m.pca_aspect == pytest.approx(1.000, abs=1e-6)
        assert m.width == pytest.approx(60.0, abs=1e-9)
        assert m.depth == pytest.approx(60.0, abs=1e-9)
        assert m.eq_radius == pytest.approx(30.0, rel=0.01)
        assert m.isoperimetric >= 1.0 - 1e-9


def test_cut_between_rows_has_128_crossings_and_stays_within_1pct():
    V, F = cylinder(30.0, 200.0, n_around=64, n_along=20)
    s = sections.section_from_cut(V, F, frame(), 0.525)
    assert s.validity.ok
    assert s.measure.crossings == 128
    assert s.measure.area == pytest.approx(2827.43, rel=0.01)
    assert s.measure.perimeter == pytest.approx(188.50, rel=0.01)


def test_ellipse_40x20_aspect_and_area():
    V, F = ellipse_tube(40.0, 20.0, 200.0)
    s = sections.section_from_cut(V, F, frame(), 0.5)
    assert s.validity.ok
    m = s.measure
    assert m.aspect == pytest.approx(2.000, abs=1e-9)
    assert m.area == pytest.approx(2513.27, rel=0.01)
    assert m.width == pytest.approx(80.0, abs=1e-9)
    assert m.depth == pytest.approx(40.0, abs=1e-9)
    assert m.pca_semi_major == pytest.approx(40.0, abs=1e-6)
    assert m.pca_semi_minor == pytest.approx(20.0, abs=1e-6)
    assert m.pca_aspect == pytest.approx(2.0, abs=1e-6)
    assert m.pca_orientation_deg == pytest.approx(0.0, abs=1e-6)


def test_pca_orientation_follows_a_rotated_ellipse():
    """A section twisted 30 deg in its plane keeps width/depth roughly
    and moves the PCA orientation: twist is seen by the ellipse."""
    V, F = ellipse_tube(40.0, 20.0, 200.0)
    a = math.radians(30.0)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0],
                   [0, 0, 1]])
    s = sections.section_from_cut(transform(V, Rz, [0, 0, 0]), F, frame(), 0.5)
    assert s.validity.ok
    assert s.measure.pca_orientation_deg == pytest.approx(30.0, abs=1e-6)
    assert s.measure.pca_aspect == pytest.approx(2.0, abs=1e-6)
    assert s.measure.area == pytest.approx(2513.27, rel=0.01)


@pytest.mark.parametrize("R", [rotation_90_z(), rotation_90_x(),
                               rotation_90_x() @ rotation_90_z()])
def test_rigid_transform_with_following_frame_gives_ratio_one(R):
    """Rotate 90 deg and translate; the frame follows; every ratio is
    1.000 within 1e-9. A census that moved under this measures the
    world, not the limb."""
    V, F = ellipse_tube(40.0, 20.0, 200.0)
    fr = frame()
    t = np.array([123.0, -45.0, 67.0])
    base = sections.census(V, F, fr, STATIONS, "mm")
    moved = sections.census(transform(V, R, t), F, fr.transformed(R, t),
                            STATIONS, "mm")
    for r in sections.ratios(moved, base):
        assert r.comparable, r.reasons
        for k, v in r.ratios.items():
            assert v == pytest.approx(1.0, abs=1e-9), (r.fraction, k, v)


def test_pinched_tube_is_red_at_one_station_only():
    """Specificity: a pinch localised to the 0.5 row moves that ratio and
    leaves every other station at exactly 1.000."""
    n_along = 20
    length = 200.0

    def pinched(z):
        # only the vertex row exactly at z = 100 is pinched
        return (30.0, 20.0) if abs(z - 100.0) < 1e-9 else (30.0, 30.0)

    Vp, Fp = tube(pinched, length, n_along=n_along)
    Vr, Fr = cylinder(30.0, length, n_along=n_along)
    fr = frame(length)
    rest = sections.census(Vr, Fr, fr, STATIONS, "mm")
    posed = sections.census(Vp, Fp, fr, STATIONS, "mm")
    rows = {r.fraction: r for r in sections.ratios(posed, rest)}
    assert rows[0.5].ratios["depth"] == pytest.approx(20.0 / 30.0, abs=1e-9)
    assert rows[0.5].ratios["area"] < 0.7
    assert rows[0.5].ratios["aspect"] == pytest.approx(1.5, abs=1e-9)
    for f in (0.2, 0.4, 0.6, 0.8):
        for k, v in rows[f].ratios.items():
            assert v == pytest.approx(1.0, abs=1e-9), (f, k, v)


def test_open_cut_is_invalid_open_chain():
    V, F = cylinder(30.0, 200.0, drop_strip=5)
    s = sections.section_from_cut(V, F, frame(), 0.5)
    assert not s.validity.ok
    assert sections.OPEN_CHAIN in s.validity.reasons
    assert s.open_chains == 1
    assert s.measure is None


def test_two_nested_rings_is_multiple_enclosing_rings():
    Vo, Fo = cylinder(30.0, 200.0)
    Vi, Fi = cylinder(15.0, 200.0)
    V = np.vstack([Vo, Vi])
    F = np.vstack([Fo, Fi + len(Vo)])
    s = sections.section_from_cut(V, F, frame(), 0.5)
    assert not s.validity.ok
    assert s.validity.reasons == (sections.MULTIPLE_ENCLOSING_RINGS,)
    assert s.enclosing_rings == 2
    areas = s.validity.detail["enclosing_ring_areas"]
    assert areas[0] > areas[1]          # reported separately, never summed
    assert s.measure is None


def test_ring_beside_the_axis_is_no_enclosing_ring():
    """A second closed ring that does NOT enclose the axis point (a prop,
    a cuff standing off the limb) is counted but is not the section."""
    Vo, Fo = cylinder(30.0, 200.0)
    Vb, Fb = cylinder(10.0, 200.0)
    V = np.vstack([Vo, transform(Vb, np.eye(3), [80.0, 0.0, 0.0])])
    F = np.vstack([Fo, Fb + len(Vo)])
    s = sections.section_from_cut(V, F, frame(), 0.5)
    assert s.validity.ok
    assert s.rings_found == 2 and s.enclosing_rings == 1
    assert s.measure.area == pytest.approx(2827.43, rel=0.01)


def test_too_few_crossings_is_invalid():
    V, F = cylinder(30.0, 200.0, n_around=8)
    s = sections.section_from_cut(V, F, frame(), 0.5)
    assert not s.validity.ok
    assert sections.TOO_FEW_CROSSINGS in s.validity.reasons
    assert s.measure is not None and s.measure.crossings == 8


def test_off_axis_frame_is_invalid():
    """The frame axis passes 28 units off the cylinder's centre: inside the
    ring, so it still encloses, but 28 > 0.4 * 60."""
    V, F = cylinder(30.0, 200.0)
    off = frame(origin=(28.0, 0.0, 0.0))
    s = sections.section_from_cut(V, F, off, 0.5)
    assert not s.validity.ok
    assert sections.OFF_AXIS in s.validity.reasons
    assert s.measure.centroid_offset == pytest.approx(28.0, abs=1e-9)
    near = frame(origin=(20.0, 0.0, 0.0))
    assert sections.section_from_cut(V, F, near, 0.5).validity.ok


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_scaled_variant_keeps_aspect_and_scales_area(scale):
    V, F = ellipse_tube(40.0, 20.0, 200.0)
    base = sections.section_from_cut(V, F, frame(), 0.5).measure
    Vs = V * scale
    s = sections.section_from_cut(Vs, F, frame(200.0 * scale), 0.5).measure
    assert s.aspect == pytest.approx(base.aspect, abs=1e-9)
    assert s.pca_aspect == pytest.approx(base.pca_aspect, abs=1e-9)
    assert s.area == pytest.approx(base.area * scale * scale, rel=1e-9)
    assert s.perimeter == pytest.approx(base.perimeter * scale, rel=1e-9)


def test_elongated_segment_keeps_area_and_aspect():
    """Twice the length, same profile: sections are identical at the same
    fractions, and the station spacing simply doubles."""
    V, F = ellipse_tube(40.0, 20.0, 200.0)
    Vl, Fl = ellipse_tube(40.0, 20.0, 400.0)
    a = sections.census(V, F, frame(200.0), STATIONS, "mm")
    b = sections.census(Vl, Fl, frame(400.0), STATIONS, "mm")
    for r in sections.ratios(b, a):
        assert r.comparable
        assert r.ratios["area"] == pytest.approx(1.0, abs=1e-9)
        assert r.ratios["aspect"] == pytest.approx(1.0, abs=1e-9)


def test_ratio_of_an_invalid_station_is_not_a_number():
    Vr, Fr = cylinder(30.0, 200.0)
    Vo, Fo = cylinder(30.0, 200.0, drop_strip=0)
    rest = sections.census(Vr, Fr, frame(), (0.5,), "mm")
    posed = sections.census(Vo, Fo, frame(), (0.5,), "mm")
    (r,) = sections.ratios(posed, rest)
    assert not r.comparable
    assert "subject:OPEN_CHAIN" in r.reasons
    assert all(v is None for v in r.ratios.values())


def test_ratio_refuses_different_stations():
    V, F = cylinder(30.0, 200.0)
    a = sections.census(V, F, frame(), (0.4, 0.6), "mm")
    b = sections.census(V, F, frame(), (0.4, 0.61), "mm")
    with pytest.raises(sections.SectionError):
        sections.ratios(a, b)


def test_section_from_ring_measures_a_supplied_polygon():
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.stack([30 * np.cos(th), 30 * np.sin(th), np.full(64, 100.0)], axis=1)
    s = sections.section_from_ring(ring, frame(), 0.5)
    assert s.validity.ok
    assert s.measure.area == pytest.approx(2827.43, rel=0.01)


def test_cut_through_a_cap_reports_coplanar_faces_and_no_ring_of_the_limb():
    V, F = cylinder(30.0, 200.0)
    s = sections.section_from_cut(V, F, frame(), 0.0)
    assert s.coplanar_faces == 64


def test_plane_cut_refuses_bad_input():
    V, F = cylinder(30.0, 200.0)
    with pytest.raises(sections.SectionError):
        sections.plane_cut(V, F, [0, 0, 0], [0, 0, 0])
    with pytest.raises(sections.SectionError):
        sections.plane_cut(V[:, :2], F, [0, 0, 0], [0, 0, 1])


def test_census_json_round_trip_ratios_to_one_and_refuses_unit_mismatch():
    import json
    V, F = ellipse_tube(40.0, 20.0, 200.0)
    c = sections.census(V, F, frame(), STATIONS, "mm")
    back = sections.Census.from_json(json.loads(json.dumps(c.to_json())))
    assert back.units == "mm" and len(back.stations) == len(c.stations)
    assert np.allclose(back.frame.axis, c.frame.axis)
    for r in sections.ratios(c, back):
        assert r.comparable
        assert all(v == pytest.approx(1.0, abs=1e-12) for v in r.ratios.values())
    other = sections.census(V, F, frame(), STATIONS, "m")
    with pytest.raises(sections.SectionError, match="units"):
        sections.ratios(c, other)
