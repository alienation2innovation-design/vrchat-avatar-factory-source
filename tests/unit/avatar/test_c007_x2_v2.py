"""X2 v1 -> v2 (rev 6): the controls that encode the lesson.

PURPOSE of X2 (c005): the under-garment zone carries no baked wrinkle relief; it is as smooth as exposed skin.  LIMIT: ratio <= 0.5.
v1 measured a one-ring high-pass on the mesh's OWN triangulation and so also measured how regular that triangulation was
(rev 5 D2: the same sheet read 0.200 mm raw, 0.190 mm smoothed, 0.403 mm after decimation).  The four controls:

    1  wrinkled zone, regular triangulation    -> FAIL      (v1 FAIL, v2 FAIL)
    2  smooth zone,   regular triangulation    -> PASS      (v1 PASS, v2 PASS)
    3  smooth zone,   IRREGULAR triangulation  -> PASS      (v1 FAIL  <- the lesson, v2 PASS)
    4  wrinkled zone, irregular triangulation  -> FAIL      (v1 FAIL, v2 FAIL)

Each surface is a cylindrical patch of torso radius whose skin half carries gentle real relief; the irregular mesh is a
jittered, anisotropic Delaunay triangulation of the SAME analytic surface at about the loft density."""
import numpy as np
import pytest

from factory.avatar import c007_seamless as C

scipy_spatial = pytest.importorskip("scipy.spatial")

RADIUS = 0.15
SPACING = 6.31e-3                 # the loft density rule's target_edge for the c007 plan
LIMIT = 0.5


def height(s, z, wrinkled):
    skin = 0.00015 * np.sin(2 * np.pi * z / 0.011 + 1.3) * np.cos(2 * np.pi * s / 0.017)       # gentle real relief, ~0.1 mm
    wrinkle = 0.0006 * np.sin(2 * np.pi * z / 0.014) if wrinkled else 0.0                      # baked wrinkle, 0.6 mm
    return np.where(z < 0, wrinkle, skin)


def patch(irregular, wrinkled, seed=1):
    rng = np.random.default_rng(seed)
    ds, dz = (0.006, 0.0025) if irregular else (0.003, 0.003)
    s_axis = np.arange(0.0, 0.090 + 1e-9, ds)
    z_axis = np.arange(-0.060, 0.060 + 1e-9, dz)
    ss, zz = (a.ravel() for a in np.meshgrid(s_axis, z_axis))
    if irregular:
        ss = ss + rng.uniform(-0.3, 0.3, ss.shape) * ds
        zz = zz + rng.uniform(-0.3, 0.3, zz.shape) * dz
    simplices = scipy_spatial.Delaunay(np.c_[ss, zz]).simplices
    plane = np.c_[ss, zz]
    longest = np.max([np.linalg.norm(plane[simplices[:, a]] - plane[simplices[:, b]], axis=1)
                      for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    faces = simplices[longest < 3.2 * ds + 0.006].astype(np.int64)      # drop the hull slivers: not surface
    radius = RADIUS + height(ss, zz, wrinkled)
    phi = ss / RADIUS
    points = np.c_[radius * np.cos(phi), radius * np.sin(phi), zz]
    zones = np.where(zz[faces].mean(axis=1) < 0.0, C.AUTHORED_UNDER_GARMENT_LOFT, C.EXPOSED_ZONE).astype(object)
    return points, faces, zones


def v1(points, faces, zones):
    return C.garment_zone_smoothness_metrics_v1(points, faces, zones, boundary_rings=3)["ratio"]


def v2(points, faces, zones):
    return C.garment_zone_smoothness_metrics(points, faces, zones, spacing_m=SPACING)["ratio"]


CONTROLS = {                       # name: (irregular, wrinkled, v1 should FAIL, v2 should FAIL)
    "1 wrinkled / regular": (False, True, True, True),
    "2 smooth / regular": (False, False, False, False),
    "3 smooth / IRREGULAR (the lesson)": (True, False, True, False),
    "4 wrinkled / irregular": (True, True, True, True),
}


@pytest.mark.parametrize("name", list(CONTROLS))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_v2_passes_every_control_in_the_right_direction(name, seed):
    irregular, wrinkled, _v1_fails, v2_fails = CONTROLS[name]
    ratio = v2(*patch(irregular, wrinkled, seed))
    assert (ratio > LIMIT) is v2_fails, f"{name}: v2 ratio {ratio:.3f} vs limit {LIMIT}"


def test_v1_fails_the_lesson_control_it_is_the_proof_that_v1_conflated_regularity_with_relief():
    for seed in range(1, 8):
        ratio = v1(*patch(True, False, seed))                  # a SMOOTH zone on an irregular mesh
        assert ratio > LIMIT, f"seed {seed}: v1 read {ratio:.3f} on a smooth zone -- the lesson no longer reproduces"


def test_v1_agrees_with_the_other_three_controls_so_only_the_lesson_separates_v1_from_v2():
    assert v1(*patch(False, True)) > LIMIT          # 1
    assert v1(*patch(False, False)) <= LIMIT        # 2
    assert v1(*patch(True, True)) > LIMIT           # 4


def test_the_smooth_irregular_ratio_is_not_a_lucky_mesh():
    ratios = [v2(*patch(True, False, seed)) for seed in range(1, 8)]
    assert max(ratios) <= LIMIT * 0.6, ratios       # a margin, so the control is not passing by a hair


def test_the_resample_does_not_depend_on_the_triangulation():
    """The same analytic surface, regular and irregular: the sample COUNT per area agrees (area-uniform), unlike vertices."""
    counts, vertices = [], []
    for irregular in (False, True):
        points, faces, zones = patch(irregular, False)
        samples, _owner = C.uniform_surface_samples(points, faces, SPACING, zones != C.EXPOSED_ZONE)
        counts.append(len(samples))
        vertices.append(len(points))
    assert abs(counts[0] - counts[1]) / max(counts) < 0.15, counts
    assert abs(vertices[0] - vertices[1]) / max(vertices) > 0.3, "the two meshes must differ in vertex count for this to mean anything"


def test_spacing_is_required_and_must_be_positive():
    points, faces, zones = patch(False, False)
    with pytest.raises(TypeError):
        C.garment_zone_smoothness_metrics(points, faces, zones)
    with pytest.raises(ValueError, match="spacing_m"):
        C.garment_zone_smoothness_metrics(points, faces, zones, spacing_m=0.0)


def test_the_limit_is_unchanged_and_the_problem_text_still_names_the_ratio():
    problems = C.garment_zone_smoothness_problems({"garment_zone_smoothness": {
        "zone_highpass_rms_mm": 0.6, "hem_adjacent_exposed_rms_mm": 0.3}})
    assert problems and "0.5" in problems[0]
    assert C.garment_zone_smoothness_problems({"garment_zone_smoothness": {
        "zone_highpass_rms_mm": 0.15, "hem_adjacent_exposed_rms_mm": 0.3}}) == []
