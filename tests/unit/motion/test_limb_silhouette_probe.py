"""The productionised section 6 silhouette instrument, held to the
definition it was productionised FROM.

The whole risk in productionising `rescued/p3_silhouette.py` is that
the cap-depth definition moves by a millimetre while the campaign goes
on quoting `sil_current` 93.873 and `sil_candidate` 89.843 as though
nothing had changed. So the first test in this file re-derives all six
committed numbers from their own rows, through the new module, and the
second proves the two algebraic forms of the definition agree.

The committed records live under gitignored `builds/`, so their numbers
are VENDORED here as literals with their citation, exactly the pattern
`test_digit_axis.py` uses. Where the JSON is present the test also
cross-checks it, so a machine that has the artefact gets the stronger
check and a fresh checkout still gets the real one.

Nothing here has a tuneable threshold. The tolerances are numerical
(1e-9 on a unit vector, 0.001 mm against a producer that rounds to
0.001) and no gate is touched.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import limb_silhouette_probe as probe

REPO_ROOT = Path(__file__).resolve().parents[3]

#: `docs/r14/ZYVRAX-LIMB-INSTRUMENTS.md` lines 92-94 and
#: `docs/r14/z2-shoulder-root.md` lines 121-123, which quote the three
#: records `rescued/p3_silhouette.py` wrote into
#: `builds/_agents/z-blender-1/probe/`. Skin PLUS armour, all six.
COMMITTED_P3_RECORDS = {
    "sil_current": {
        "build": "5.0.0-pc-chainrepair/c15_solved",
        "pose": "hang",
        "crest_half_width_mm": 299.323,
        "joint_separation_mm": 410.9003,
        "bideltoid_mm": 598.646,
        "deltoid_cap_depth_mm": 93.873,
    },
    "sil_s3": {
        "build": "6.0.0-pc-armredesign/s3_armvolume",
        "pose": "hang",
        "crest_half_width_mm": 259.854,
        "joint_separation_mm": 340.0221,
        "bideltoid_mm": 519.708,
        "deltoid_cap_depth_mm": 89.843,
    },
    "sil_candidate": {
        "build": "6.0.0-pc-armredesign/s5_sp66p0",
        "pose": "hang",
        "crest_half_width_mm": 259.854,
        "joint_separation_mm": 340.0221,
        "bideltoid_mm": 519.708,
        "deltoid_cap_depth_mm": 89.843,
    },
}

P3_PROBE_DIR = REPO_ROOT / "builds" / "_agents" / "z-blender-1" / "probe"


# ---------------------------------------------------------------------
# 1. The definition did not move
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(COMMITTED_P3_RECORDS))
def test_cap_depth_reproduces_every_committed_p3_record(name):
    """The one test that makes productionising safe."""
    rec = COMMITTED_P3_RECORDS[name]
    assert probe.bideltoid_mm(rec["crest_half_width_mm"]) == \
        rec["bideltoid_mm"]
    assert probe.deltoid_cap_depth_mm(
        rec["crest_half_width_mm"],
        rec["joint_separation_mm"]) == rec["deltoid_cap_depth_mm"]


@pytest.mark.parametrize("name", sorted(COMMITTED_P3_RECORDS))
def test_the_vendored_numbers_match_the_json_when_it_is_present(name):
    """The stronger check, on a machine that still has `builds/`.

    Skipped rather than failed when absent: `builds/` is gitignored and
    a fresh checkout genuinely does not have it. The vendored test
    above is the one that always runs.
    """
    path = P3_PROBE_DIR / f"{name}.json"
    if not path.is_file():
        pytest.skip(f"{path} is gitignored and absent on this machine")
    doc = json.loads(path.read_text(encoding="utf-8"))
    vendored = COMMITTED_P3_RECORDS[name]
    crest = probe.crest_row(doc["rows"])
    assert crest["half_width_mm"] == vendored["crest_half_width_mm"]
    assert doc["joint_separation_mm"] == vendored["joint_separation_mm"]
    assert doc["bideltoid_mm"] == vendored["bideltoid_mm"]
    assert doc["deltoid_cap_depth_mm"] == vendored["deltoid_cap_depth_mm"]


def test_the_two_algebraic_forms_of_the_definition_agree():
    """section 6's `half-width - separation/2` and section 5.1's
    `(bideltoid - separation)/2` are the same number."""
    for rec in COMMITTED_P3_RECORDS.values():
        half = rec["crest_half_width_mm"]
        sep = rec["joint_separation_mm"]
        section_6 = half - sep / 2.0
        section_5_1 = (probe.bideltoid_mm(half) - sep) / 2.0
        assert section_6 == pytest.approx(section_5_1, abs=1e-9)


def test_the_spec_rows_are_the_spec_rows():
    """`docs/r10` section 6's table, unaltered, in order."""
    assert probe.SPEC_SILHOUETTE_ROWS == (
        (0.8267, "acromion", 199.0),
        (0.8000, "deltoid rising", 247.0),
        (0.7647, "deltoid crest", 267.0),
        (0.7025, "mid humerus", 275.0),
        (0.6411, "elbow", 282.0),
        (0.6135, "forearm belly", 296.0),
        (0.4908, "wrist", 337.0),
        (0.4202, "knuckles", 337.0),
        (0.3635, "fingertip", 275.0),
    )
    assert probe.BAND_MM == 6.0
    assert probe.SPEC_CAP_DEPTH_MM == 97.0
    assert probe.SPEC_BIDELTOID_MM == 534.0
    assert probe.crest_row(
        probe.half_width_rows([(0.1, 0.0, 1.331)], 0.0, 1741.38)
    )["height_over_stature"] == 0.7647


# ---------------------------------------------------------------------
# 2. UNRESOLVED is a value, and it is not zero
# ---------------------------------------------------------------------


def test_no_skeleton_gives_UNRESOLVED_not_a_cap_depth_of_zero():
    """The approved original records `armatures: 0`. Subtracting a
    joint separation nobody measured would report "no cap" for a
    shoulder nothing looked at."""
    rows = probe.half_width_rows([(0.26, 0.0, 1.3316)], 0.0, 1741.38)
    rec = probe.cap_depth_record(rows, probe.joint_separation())
    assert rec["deltoid_cap_depth_state"] == "UNRESOLVED"
    assert rec["deltoid_cap_depth_mm"] is None
    assert rec["why_unresolved"]
    # A bideltoid is a pure silhouette width and survives the absence.
    assert rec["bideltoid_mm"] == pytest.approx(520.0, abs=1.0)


def test_a_derived_joint_separation_is_never_gate_eligible():
    measured = probe.joint_separation(340.0221, "ARMATURE_MEASURED")
    derived = probe.joint_separation(311.7, "CIRCLE_FIT_DERIVED")
    supplied = probe.joint_separation(340.0, "OPERATOR_SUPPLIED")
    assert measured["gate_eligible"] is True
    assert measured["confidence"] == "MEASURED"
    for row in (derived, supplied):
        assert row["gate_eligible"] is False
        assert row["confidence"] == "DERIVED"
    rows = probe.half_width_rows([(0.26, 0.0, 1.3316)], 0.0, 1741.38)
    assert probe.cap_depth_record(
        rows, derived)["deltoid_cap_depth_state"] == "DERIVED"
    assert probe.cap_depth_record(
        rows, measured)["deltoid_cap_depth_state"] == "MEASURED"


def test_an_unlabelled_provenance_is_refused():
    with pytest.raises(probe.SilhouetteProbeError):
        probe.joint_separation(340.0, "because it looked right")
    with pytest.raises(probe.SilhouetteProbeError):
        probe.joint_separation(340.0, None)


# ---------------------------------------------------------------------
# 3. The band scan
# ---------------------------------------------------------------------


def test_the_band_scan_takes_the_maximum_over_everything_in_the_slab():
    """Every surface counts, whatever drives it — that is the reason
    a silhouette can see a deltoid a weight-attributed probe cannot."""
    z = 0.7647 * 1.74138
    pts = [
        (0.100, 0.0, z),            # inside the band, narrow
        (0.267, 0.0, z + 0.005),    # inside the band, 5 mm off, widest
        (0.900, 0.0, z + 0.050),    # outside the band, must be ignored
        (-0.150, 0.0, z),           # the other side, |x| is used
    ]
    row = probe.crest_row(probe.half_width_rows(pts, 0.0, 1741.38))
    assert row["half_width_mm"] == 267.0
    assert row["samples"] == 3
    assert row["ratio_to_spec"] == 1.0


def test_the_sole_datum_is_not_assumed_to_be_zero():
    """The rigged builds stand on z = 0; the approved original is
    centred on the origin with its sole at z = -0.950973."""
    sole = -0.950973
    z = sole + 0.7647 * 1.74138
    rows = probe.half_width_rows([(0.267, 0.0, z)], sole, 1741.38)
    assert probe.crest_row(rows)["half_width_mm"] == 267.0


# ---------------------------------------------------------------------
# 4. The circle fit — the one procedure both artefacts go through
# ---------------------------------------------------------------------


def test_the_circle_fit_recovers_a_circle_exactly():
    cx, cy, r = 114.64, 337.44, 40.21
    pts = [(cx + r * math.cos(t * math.pi / 18.0),
            cy + r * math.sin(t * math.pi / 18.0)) for t in range(24)]
    fit = probe.fit_circle(pts)
    assert fit["centre"][0] == pytest.approx(cx, abs=1e-9)
    assert fit["centre"][1] == pytest.approx(cy, abs=1e-9)
    assert fit["radius"] == pytest.approx(r, abs=1e-9)
    assert fit["rms_residual"] == pytest.approx(0.0, abs=1e-9)
    assert fit["max_residual"] == pytest.approx(0.0, abs=1e-9)
    assert fit["n"] == 24


def test_the_circle_fit_reports_residuals_as_distances():
    """section 3b quotes 0.62 px rms and 1.45 px max, which are
    DISTANCES. An algebraic residual is in units of length squared and
    would be a different, larger number wearing the same label.

    Checked against the fit's own centre rather than the one the points
    were drawn from, because that is what a residual means.
    """
    cx, cy, r = 0.0, 0.0, 100.0
    pts = [(r * math.cos(t * math.pi / 12.0),
            r * math.sin(t * math.pi / 12.0)) for t in range(24)]
    pts[0] = (r + 3.0, 0.0)
    fit = probe.fit_circle(pts)
    fcx, fcy = fit["centre"]
    distances = [abs(math.hypot(x - fcx, y - fcy) - fit["radius"])
                 for x, y in pts]
    assert fit["max_residual"] == pytest.approx(max(distances), abs=1e-12)
    assert fit["rms_residual"] == pytest.approx(
        math.sqrt(sum(d * d for d in distances) / len(distances)),
        abs=1e-12)
    # The one displaced point is the largest residual, and it is of the
    # order of the displacement rather than of its square.
    assert 1.0 < fit["max_residual"] < 3.0


def test_a_collinear_contour_is_refused_not_fitted():
    with pytest.raises(probe.SilhouetteProbeError):
        probe.fit_circle([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0),
                          (3.0, 0.0)])
    with pytest.raises(probe.SilhouetteProbeError):
        probe.fit_circle([(0.0, 0.0), (1.0, 1.0)])


def test_contour_circle_fit_reports_the_sheet_beside_it_in_mm():
    """`report_beside` is a contract, not a courtesy: the master's
    radius is meaningless without the 107.4 mm it is being compared to."""
    contour = [{"outer_m": 0.1 * math.cos(t * math.pi / 18.0) + 0.6,
                "z_m": 0.1 * math.sin(t * math.pi / 18.0) + 1.3}
               for t in range(24)]
    out = probe.contour_circle_fit(contour)
    assert out["radius_mm"] == pytest.approx(100.0, abs=1e-6)
    assert out["sheet_radius_mm"] == 107.4
    assert out["delta_vs_sheet_mm"] == pytest.approx(-7.4, abs=1e-3)
    # 0.62 px and 1.45 px at 2.67083 mm/px.
    assert out["sheet_rms_residual_mm"] == pytest.approx(1.6559, abs=1e-3)
    assert out["sheet_max_residual_mm"] == pytest.approx(3.8727, abs=1e-3)


# ---------------------------------------------------------------------
# 5. The contour, the crown and the arm frame
# ---------------------------------------------------------------------


def test_the_lateral_contour_takes_each_side_outermost_not_max_abs():
    """`half_width_rows` uses |x| because section 6 does. A CONTOUR
    may not: fitting a left cap to points taken off the right arm is
    how two shoulders become one circle."""
    pts = [(0.30, 0.0, 1.30), (-0.45, 0.0, 1.30),
           (0.31, 0.0, 1.35), (-0.31, 0.0, 1.35),
           (0.32, 0.0, 1.40), (-0.20, 0.0, 1.40)]
    left = probe.lateral_contour(pts, 1.30, 1.40, 3, +1, band_mm=20.0)
    right = probe.lateral_contour(pts, 1.30, 1.40, 3, -1, band_mm=20.0)
    # At z = 1.30 the widest point in the slab is the RIGHT arm at
    # -0.45. `half_width_rows` would report it for both sides, because
    # section 6 asks for |x|; a contour may not.
    assert left[0]["x_m"] == pytest.approx(0.30)
    assert right[0]["x_m"] == pytest.approx(-0.45)
    assert left[2]["x_m"] == pytest.approx(0.32)
    assert right[2]["x_m"] == pytest.approx(-0.20)
    assert left[0]["outer_m"] > 0 and right[0]["outer_m"] > 0


def test_a_contour_span_off_the_subject_is_refused():
    with pytest.raises(probe.SilhouetteProbeError):
        probe.lateral_contour([(0.3, 0.0, 1.3)], 5.0, 5.1, 3, +1)


def test_the_crown_datum_excludes_the_ears():
    """The ears stand 158.9 mm above the crown and are lateral. A
    "superior" landmark once landed on them and moved a gate limit
    from FAIL to PASS."""
    pts = [(0.0, 0.0, 1.74138),          # the crown
           (0.30, 0.0, 1.90031),         # left ear tip
           (-0.30, 0.0, 1.90031)]        # right ear tip
    crown = probe.measure_crown_z(pts)
    assert crown["crown_z_m"] == pytest.approx(1.74138)
    assert crown["samples"] == 1


def test_the_arm_frame_is_orthonormal_and_lateral_is_anatomical():
    for side_sign in (+1, -1):
        shoulder = (0.17 * side_sign, 0.0, 1.20)
        distal = (0.60 * side_sign, 0.02, 0.55)
        f = probe.arm_frame(shoulder, distal, side_sign)
        for v in (f["u"], f["ant"], f["lat"]):
            assert math.sqrt(sum(c * c for c in v)) == \
                pytest.approx(1.0, abs=1e-9)
        assert probe._dot(f["u"], f["ant"]) == pytest.approx(0.0, abs=1e-9)
        assert probe._dot(f["u"], f["lat"]) == pytest.approx(0.0, abs=1e-9)
        assert probe._dot(f["ant"], f["lat"]) == pytest.approx(0.0, abs=1e-9)
        # lateral points AWAY from the midline on both sides
        assert f["lat"][0] * side_sign > 0
        # anterior is the character's forward, which is -Y
        assert f["ant"][1] < 0


# ---------------------------------------------------------------------
# 6. Occlusion, and the ratios that must refuse to use it
# ---------------------------------------------------------------------


def test_the_welded_jewellery_stations_are_marked_not_measured():
    rows = [{"s": s, "state": "MEASURED", "lateral_mm": 70.0,
             "medial_mm": 70.0, "anterior_mm": 70.0,
             "posterior_mm": 70.0}
            for s in (0.00, 0.10, 0.20, 0.40, 0.55, 0.80, 1.00)]
    probe.mark_occluded(rows)
    by_s = {r["s"]: r for r in rows}
    assert by_s[0.20]["state"] == "OCCLUDED"
    assert by_s[0.20]["lateral_mm"] is None
    assert by_s[0.20]["raw_lateral_mm"] == 70.0
    assert by_s[0.80]["state"] == "OCCLUDED"
    assert by_s[1.00]["state"] == "OCCLUDED"
    assert by_s[0.00]["state"] == "MEASURED"
    assert by_s[0.40]["state"] == "MEASURED"
    assert by_s[0.55]["state"] == "MEASURED"


def test_a_ratio_over_an_occluded_station_is_None_and_not_a_number():
    """The armband covers s 0.15-0.30 and the cuff s 0.75-1.00, so
    `biceps/supracondylar` and `forearm belly/wrist` cannot be quoted
    on the welded original. Reporting them anyway would be quoting the
    jewellery's ratio as the arm's."""
    rows = [{"s": s, "state": "MEASURED", "lateral_mm": 70.0,
             "medial_mm": 70.0, "anterior_mm": 70.0,
             "posterior_mm": 70.0}
            for s in probe.S_VALUES]
    clean = probe.station_ratios(rows)
    assert clean["biceps_over_supracondylar"]["measured"] == 1.0
    assert clean["a_tube_reads"] == 1.00
    probe.mark_occluded(rows)
    occluded = probe.station_ratios(rows)
    assert occluded["deltoid_over_supracondylar"]["measured"] == 1.0
    assert occluded["biceps_over_supracondylar"]["measured"] is None
    assert occluded["forearm_belly_over_wrist"]["measured"] is None


def test_the_spec_ratios_are_carried_unaltered():
    assert probe.SPEC_STATION_RATIOS == {
        "deltoid_over_supracondylar": 1.75,
        "biceps_over_supracondylar": 1.45,
        "forearm_belly_over_wrist": 1.85,
    }


# ---------------------------------------------------------------------
# 7. Cross-sections: hull area and the separability fact
# ---------------------------------------------------------------------


def test_the_hull_area_is_an_area():
    assert probe.convex_hull_area(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
         (0.5, 0.5)]) == pytest.approx(1.0)
    assert probe.convex_hull_area([(0.0, 0.0), (1.0, 0.0)]) == 0.0
    assert probe.convex_hull_area(
        [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]) == 0.0


def test_separability_is_measured_before_any_digit_is_named():
    """A length taken across a fusion is not a digit. Two clumps 50 mm
    apart are two; the same two clumps linked at 60 mm are one."""
    a = [(0.000, 0.000), (0.002, 0.001), (0.001, 0.002)]
    b = [(0.050, 0.000), (0.052, 0.001), (0.051, 0.002)]
    assert probe.cluster_count(a + b, 0.004)["clusters"] == 2
    assert probe.cluster_count(a + b, 0.060)["clusters"] == 1
    assert probe.cluster_count(a + b, 0.004)["points"] == 6


def test_the_connected_cluster_rejects_a_second_body_in_the_slab():
    """In an A-pose a plane cut near s = 0 also crosses the torso."""
    arm = [(0.00, 0.00), (0.01, 0.01), (-0.01, 0.01)]
    torso = [(0.00, -0.12), (0.01, -0.13), (-0.01, -0.13)]
    keep = probe._connected_cluster(arm + torso, 0.012)
    assert sorted(keep) == sorted(arm)


# ---------------------------------------------------------------------
# 8. The pixel path — the same fit, on the sheet
# ---------------------------------------------------------------------


def _drawn_disc(w, h, cx, cy, r):
    return [[255 if (x - cx) ** 2 + (y - cy) ** 2 <= r * r else 0
             for x in range(w)] for y in range(h)]


def test_the_pixel_path_and_the_mesh_path_share_one_circle_fit():
    """Two fits from two implementations are not comparable, and
    comparability is the entire job.

    Fed analytic contour points the fit is exact; fed a RASTERISED disc
    it is off by about a pixel, which is quantisation and is stated
    here rather than absorbed into a loose tolerance everywhere else.
    """
    cx, cy, r = 60.0, 60.0, 40.0
    exact = [{"x": cx + r * math.cos(t * math.pi / 36.0),
              "y": cy + r * math.sin(t * math.pi / 36.0)}
             for t in range(24)]
    fit = probe.pixel_circle_fit(exact, 2.67083)
    assert fit["radius_px"] == pytest.approx(r, abs=1e-9)
    assert fit["centre_px"] == [pytest.approx(cx, abs=1e-9),
                                pytest.approx(cy, abs=1e-9)]
    assert fit["radius_mm"] == pytest.approx(r * 2.67083, abs=1e-6)
    assert fit["quoted_radius_px"] == 40.21
    assert fit["n_points"] == 24

    mask = _drawn_disc(140, 140, cx, cy, r)
    contour = probe.pixel_lateral_contour(
        mask, 40, 80, 24, midline_x=0.0, side_sign=+1)
    raster = probe.pixel_circle_fit(contour, 2.67083)
    assert raster["radius_px"] == pytest.approx(r, abs=1.5)
    assert raster["n_points"] == 24


def test_the_midline_side_selects_the_right_figure_arm():
    mask = [[False] * 400 for _ in range(400)]
    for x in (60, 300):
        for y in range(100, 200):
            mask[y][x] = True
    left = probe.pixel_outer_x(mask, 150, midline_x=173.0, side_sign=-1)
    right = probe.pixel_outer_x(mask, 150, midline_x=173.0, side_sign=+1)
    assert left["x"] == 60
    assert left["half_width_px"] == pytest.approx(113.0)
    assert right["x"] == 300
    assert probe.pixel_outer_x(
        mask, 150, midline_x=173.0, side_sign=-1,
        x_window=(0, 30)) is None


def test_the_luminance_threshold_is_an_argument_not_a_constant():
    """section 3 records the sheet's threshold sensitivity as luminance
    60..120 moving bideltoid by 196-200 px. A single hard-coded
    threshold would silently drop that sensitivity."""
    image = [[(0, 0, 0), (90, 90, 90), (255, 255, 255)]]
    assert probe.binary_mask(image, 60) == [[False, True, True]]
    assert probe.binary_mask(image, 120) == [[False, False, True]]


# ---------------------------------------------------------------------
# 9. Read-only is a property of the file
# ---------------------------------------------------------------------


def test_the_module_contains_no_route_that_writes_a_blend():
    """Z2-R's scope: if it writes a `.blend`, the lane has failed
    regardless of what else it produced. The subject blends are listed
    under `next_stage_must_not_overwrite`, are not reproducible, and
    exist in two copies.

    Checked on the PARSED module, not on its text. A text grep here
    fails on the module's own docstring — which has to name the three
    operators in order to say it does not call them — and this
    repository has already spent two lanes on a grep that could not
    tell a citation from a call.
    """
    src = Path(probe.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"save_mainfile", "save_as_mainfile", "save_homefile",
                 "save_as_render", "quit_blender"}
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in forbidden:
                called.add(ast.unparse(fn))
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            called.add(ast.unparse(node))
    assert called == set(), (
        f"the read-only probe references {sorted(called)}")

    # And the operators it DOES use are read-only ones, named here so
    # a new one has to be added deliberately.
    ops = {ast.unparse(n.func) for n in ast.walk(tree)
           if isinstance(n, ast.Call)
           and isinstance(n.func, ast.Attribute)
           and ast.unparse(n.func).startswith("bpy.ops.")}
    assert ops <= {"bpy.ops.wm.open_mainfile",
                   "bpy.ops.render.render"}, (
        f"unexpected bpy operators in a read-only probe: {sorted(ops)}")


def test_the_probe_imports_without_blender():
    """Every measurement function above the driver takes plain
    sequences, so the whole layer is testable off-Blender."""
    assert probe.bpy is None or hasattr(probe.bpy, "app")
    assert callable(probe.half_width_rows)
    assert callable(probe.fit_circle)
    assert probe.S_VALUES[0] == 0.0 and probe.S_VALUES[-1] == 1.0
    assert len(probe.S_VALUES) == 21


# ---------------------------------------------------------------------
# 10. The skeleton-free arm axis, and the landmarks found on it
# ---------------------------------------------------------------------


def test_the_axis_is_recovered_from_cross_section_centroids():
    """On a subject with no armature the arm's axis is the only thing
    that can stand in for `UpperArm.head -> Hand.head`, and it has to
    come from the arm's own geometry."""
    direction = probe.normalise((0.6, 0.05, -0.8))
    origin = (0.2, 0.0, 1.1)
    pts = [tuple(origin[i] + direction[i] * t for i in range(3))
           for t in [x / 100.0 for x in range(0, 60)]]
    fit = probe.line_through(pts)
    dot = abs(probe._dot(fit["direction"], direction))
    assert dot == pytest.approx(1.0, abs=1e-9)
    assert fit["rms_residual_mm"] == pytest.approx(0.0, abs=1e-6)
    assert fit["n"] == 60


def test_a_line_fit_reports_the_residual_that_would_condemn_it():
    scattered = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.4, 0.0),
                 (0.5, -0.4, 0.0)]
    fit = probe.line_through(scattered)
    assert fit["rms_residual_mm"] > 100.0


def test_principal_axes_orders_by_variance_and_stays_orthonormal():
    """The hand's frame: longest axis wrist -> fingertip, then across
    the MCP row, then the palm plane normal."""
    pts = []
    for i in range(-20, 21):
        for j in range(-8, 9):
            for k in range(-2, 3):
                pts.append((i * 0.010, j * 0.004, k * 0.001))
    pca = probe.principal_axes(pts)
    a, b, c = pca["axes"]
    assert pca["variances"][0] > pca["variances"][1] > pca["variances"][2]
    assert abs(a[0]) == pytest.approx(1.0, abs=1e-6)
    assert abs(b[1]) == pytest.approx(1.0, abs=1e-6)
    assert abs(c[2]) == pytest.approx(1.0, abs=1e-6)
    for u, v in ((a, b), (b, c), (a, c)):
        assert probe._dot(u, v) == pytest.approx(0.0, abs=1e-6)


def test_capture_saturation_is_a_categorical_fact_not_a_size():
    """A cross-section that touches the capture disc is no longer
    bounded by the arm, whatever its size."""
    rows = [{"state": "MEASURED", "d_m": 0.1, "max_radius_mm": 60.0},
            {"state": "MEASURED", "d_m": 0.2, "max_radius_mm": 115.0},
            {"state": "MEASURED", "d_m": 0.3, "max_radius_mm": 159.6}]
    hit = probe.find_capture_saturation(rows, 0.16)
    assert hit["d_m"] == 0.3
    assert probe.find_capture_saturation(rows[:2], 0.16) is None


def test_a_tube_reports_no_constriction_and_an_arm_reports_one():
    """The pose-invariant form of section 5.3's supracondylar
    requirement, and the measurement that separates the two answers."""
    tube = [{"state": "MEASURED", "d_m": i / 100.0,
             "max_radius_mm": 60.0 + i * 0.1} for i in range(20, 60)]
    assert probe.deepest_constriction(tube, 0.20, 0.59)["prominence"] \
        == pytest.approx(0.0, abs=1e-9)
    arm = []
    for i in range(20, 60):
        r = 60.0 + i * 0.1
        if 34 <= i <= 42:
            r -= 25.0                       # a supracondylar well
        arm.append({"state": "MEASURED", "d_m": i / 100.0,
                    "max_radius_mm": r})
    well = probe.deepest_constriction(arm, 0.20, 0.59)
    assert well["prominence"] > 20.0
    assert 0.34 <= well["d_m"] <= 0.42


def test_a_profile_that_cannot_be_measured_says_so():
    """A convex hull is undefined below three points; a station that
    reports zero area while holding vertices is the slab being thinner
    than the mesh's own vertex spacing, not a flat arm."""
    dense = [{"state": "MEASURED", "hull_area_mm2": 5000.0,
              "cluster_points": 400} for _ in range(10)]
    assert probe.profile_validity(dense)["comparable"] is True
    sparse = dense[:8] + [{"state": "MEASURED", "hull_area_mm2": 0.0,
                           "cluster_points": 2} for _ in range(2)]
    v = probe.profile_validity(sparse)
    assert v["comparable"] is False
    assert v["stations_degenerate"] == 2
    assert v["degenerate_fraction"] == 0.2


# ---------------------------------------------------------------------
# 11. The arc sampler — the difference between reproducing 3b and not
# ---------------------------------------------------------------------


def _disc_mask(w, h, cx, cy, r):
    return [[(x - cx) ** 2 + (y - cy) ** 2 <= r * r
             for x in range(w)] for y in range(h)]


def test_the_arc_sampler_places_points_the_row_sampler_cannot():
    """A row-wise sampler cannot put a single point on a near-
    horizontal superior contour: many columns share one row."""
    mask = _disc_mask(300, 300, 150.0, 150.0, 100.0)
    contour = probe.superior_and_lateral_contour(
        mask, (50, 250), (150, 290), +1)
    assert contour["superior_n"] > 0
    assert contour["lateral_n"] > 0
    ys = [p[1] for p in contour["points"]]
    assert min(ys) < 60          # the superior run, which rows miss
    assert max(ys) > 240         # and the lateral run


def test_resampling_is_even_in_arc_length():
    line = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    arc = probe.resample_by_arc_length(line, 5)
    assert arc["arc_length"] == pytest.approx(20.0)
    steps = [math.dist(arc["points"][i], arc["points"][i + 1])
             for i in range(4)]
    for s in steps:
        assert s == pytest.approx(5.0, abs=1e-9)
    assert arc["points"][0] == pytest.approx((0.0, 0.0))
    assert arc["points"][-1] == pytest.approx((10.0, 10.0))


def test_a_zero_length_contour_is_refused():
    with pytest.raises(probe.SilhouetteProbeError):
        probe.resample_by_arc_length([(1.0, 1.0), (1.0, 1.0)], 4)
    with pytest.raises(probe.SilhouetteProbeError):
        probe.resample_by_arc_length([(0.0, 0.0), (1.0, 0.0)], 2)


def test_the_arc_fit_recovers_a_drawn_circle_far_better_than_rows():
    """Both samplers on ONE rasterised disc. The arc fit is close; the
    row fit is not, because it only ever sees a quarter of the arc."""
    mask = _disc_mask(500, 500, 250.0, 250.0, 120.0)
    arc = probe.arc_circle_fit(mask, (130, 370), (250, 499), +1, 24, 1.0)
    assert arc["radius_px"] == pytest.approx(120.0, abs=2.0)
    assert arc["rms_residual_px"] < 2.0
    assert arc["contour_superior_points"] > 0
    assert len(arc["sampled"]) == 24


def test_signed_offsets_distinguish_a_concave_face_from_a_convex_one():
    """The palm is concave and the dorsum convex; that is the evidence
    reported beside a palmar assignment rather than instead of it."""
    pts = [(x / 100.0, 0.0, (x / 100.0) ** 2) for x in range(-50, 51)]
    off = probe.signed_offsets(pts, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert off["negative_n"] == 0
    assert off["positive_mean_mm"] > 0


# --------------------------------------------------------------------
# Pose — the confound the arithmetic could not see
# --------------------------------------------------------------------


def test_the_committed_records_are_hang_and_this_module_is_rest():
    """The fixture must carry the pose, or the numbers travel without it.

    Every committed record says `pose: "hang"` in its own JSON and has
    all along. This module measures at REST. Nothing read the field, and
    the re-derivation test above cannot see a pose because it is
    arithmetic on a crest half-width and a joint separation.
    """
    for name, rec in COMMITTED_P3_RECORDS.items():
        assert rec["pose"] == probe.COMMITTED_P3_POSE == "hang", name
    assert probe.POSE == "rest"
    assert probe.POSE != probe.COMMITTED_P3_POSE, (
        "if these ever agree, delete this test rather than weakening it")


def test_comparing_rest_against_hang_is_refused():
    """50.370 mm of bideltoid on the shipped master, in the direction of
    the very failure this campaign is chasing."""
    v = probe.compare_poses(probe.POSE, probe.COMMITTED_P3_POSE)
    assert v["comparable"] is False
    assert v["verdict"] == "POSE_CONFOUNDED"
    assert "50.370" in v["why"]


def test_same_pose_compares_and_unknown_pose_refuses():
    assert probe.compare_poses("rest", "rest")["comparable"] is True
    assert probe.compare_poses("hang", "hang")["comparable"] is True
    # An unlabelled record is not a rest record by default.
    for bad in (None, "", "   "):
        v = probe.compare_poses(probe.POSE, bad)
        assert v["comparable"] is False
        assert v["verdict"] == "POSE_UNKNOWN"


def test_the_pose_verdict_survives_the_probe_s_own_verbose_label():
    """The module records its pose as a sentence, not a token."""
    verbose = "REST — nothing in this module poses anything"
    assert probe.compare_poses(verbose, "rest")["comparable"] is True
    assert probe.compare_poses(verbose, "hang")["verdict"] == "POSE_CONFOUNDED"
