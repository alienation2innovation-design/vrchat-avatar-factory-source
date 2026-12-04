"""Regression for resolve_crossings_displacement (tools.phase.
elbow_corrective_math), the elbow-pinch correction mechanism added
2026-11-03 after Codex found the prior fold detector was a sharp-angle
proxy, not intersection evidence, and the mechanism built on it
(unfold_displacement) was tuned against the wrong signal and retracted.

This mechanism is gated and accepted by factory.qa.crossings.find_crossings
-- the REAL, exact, already-existing self-intersection instrument (Gary's
2026-09-20 ruling) -- not by any proxy metric.

CORRECTED ATTRIBUTION (2026-11-03, same session, later Codex pass): an
earlier pass on this file replaced T1/T2 below with a different, tilted
pair, on the theory that T1/T2 only ever "read as a crossing" because of
a plane-incidence degeneracy (T1's apex sits exactly on T2's plane)
coincidentally masked by the then-current scale-dependence bug in
factory.qa.crossings._plane. That theory was WRONG and has been
retracted. The actual cause, which Codex found by giving a vertex-order
swap of the SAME triangle (same winding, same normal) that flipped
triangles_cross's verdict, was a separate bug in _interval: its
odd-vertex-to-index-0 branch selection had no case for a vertex sitting
EXACTLY on the other triangle's plane (an exact 0.0, which
triangles_cross's own eps-snapping produces), and silently collapsed
the interval depending on which vertex that happened to be. T1/T2 is a
genuine transversal crossing -- confirmed independent of vertex order
once _interval was fixed -- and is restored here. It needs more
clearance (max_disp_m / iterations) than the production default to
fully resolve under the real, now-correct predicate, which is disclosed
per-test below rather than silently loosened in the production code.
"""
import numpy as np

from tools.phase.elbow_corrective_math import resolve_crossings_displacement
from factory.qa.crossings import find_crossings

T1 = np.array([[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.0, 0.01, 0.0]])
T2 = np.array([[0.0, -0.01, -0.01], [0.0, -0.01, 0.01], [0.0, 0.01, 1e-9]])


def test_zero_crossings_gives_zero_displacement_and_no_iterations():
    """A flat, non-intersecting patch must be left completely alone."""
    v = np.array([
        [0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0],
        [0.02, 0.0, 0.0], [0.03, 0.0, 0.0], [0.02, 0.01, 0.0],
    ])
    faces = [[0, 1, 2], [3, 4, 5]]
    disp, detail = resolve_crossings_displacement(v, faces, [0, 1])
    assert np.allclose(disp, 0.0)
    assert detail == {"baseline_crossings": 0, "final_crossings": 0, "iterations_used": 0}


def test_a_genuine_crossing_is_measurably_reduced():
    """T1/T2 genuinely cross in 3D (not merely coplanar-touching, which
    this instrument deliberately does not count). Their TRUE crossing
    count (re-measured with the same real instrument, not assumed) must
    go from 1 to 0 after the correction. This fixture's near-coincident
    face centroids (see test_coincident_centroid_crossing_still_resolves_
    via_normal_fallback below) make the push-apart direction shallow, so
    it needs a larger max_disp_m than the production default (0.004 m)
    to fully resolve inside 15 iterations -- a property of this specific
    synthetic geometry, not of the production default."""
    v = np.vstack([T1, T2])
    faces = [[0, 1, 2], [3, 4, 5]]
    before = find_crossings(v, faces)
    assert before.unique_nonadjacent == 1

    disp, detail = resolve_crossings_displacement(v, faces, [0, 1], step_m=0.0005,
                                                    iterations=15, max_disp_m=0.01)
    after = find_crossings(v + disp, faces)
    assert after.unique_nonadjacent == 0
    assert detail["final_crossings"] == 0
    assert detail["iterations_used"] > 0


def test_displacement_never_exceeds_max_disp_m():
    """However many iterations it takes, no single vertex may move further
    than the requested hard cap."""
    v = np.vstack([T1, T2])
    faces = [[0, 1, 2], [3, 4, 5]]
    disp, detail = resolve_crossings_displacement(v, faces, [0, 1], step_m=0.002,
                                                    iterations=15, max_disp_m=0.001)
    assert np.linalg.norm(disp, axis=1).max() <= 0.001 + 1e-9


def test_final_crossings_matches_the_actual_capped_returned_displacement():
    """Codex found (2026-11-03) that final_crossings was measured on the
    UNCAPPED best iterate, not on the displacement actually returned
    after the max_disp_m cap -- so a tight cap could make the function
    report 0 while find_crossings on the real returned geometry still
    found 1. Reproduced on exactly this repo's own crossing fixture
    (step_m=0.002, iterations=15, max_disp_m=0.001) by Codex's own
    repro recipe. The reported count must always match reality, whether
    or not the cap happens to prevent full resolution."""
    v = np.vstack([T1, T2])
    faces = [[0, 1, 2], [3, 4, 5]]
    disp, detail = resolve_crossings_displacement(v, faces, [0, 1], step_m=0.002,
                                                    iterations=15, max_disp_m=0.001)
    actual = find_crossings(v + disp, faces)
    assert detail["final_crossings"] == actual.unique_nonadjacent


def test_coincident_centroid_crossing_still_resolves_via_normal_fallback():
    """T1/T2's own face centroids already coincide to float precision --
    the naive centroid-difference separating axis is undefined
    (zero-length) -- so the function must fall back to a face normal
    rather than silently leaving the pair untouched."""
    v = np.vstack([T1, T2])
    faces = [[0, 1, 2], [3, 4, 5]]
    centroid_a = v[faces[0]].mean(axis=0)
    centroid_b = v[faces[1]].mean(axis=0)
    assert np.linalg.norm(centroid_a - centroid_b) < 1e-9  # confirms the degenerate setup

    disp, detail = resolve_crossings_displacement(v, faces, [0, 1], step_m=0.0005,
                                                    iterations=15, max_disp_m=0.01)
    assert not np.allclose(disp, 0.0), "the normal-fallback must still move something"
    assert detail["final_crossings"] < detail["baseline_crossings"]
