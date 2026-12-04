"""The grid index must agree with brute force, exactly.

The point of this module is that it replaces a SUBSAMPLED brute-force
comparison, so the tests that matter are the one proving it agrees with
full brute force and the one proving that subsampling does not.
"""
from __future__ import annotations

import math
import random
import time

from factory.connector.nearest import NearestPoints


def _brute(points, probe):
    best = min(sum((a - b) ** 2 for a, b in zip(p, probe)) for p in points)
    return math.sqrt(best)


def test_it_agrees_with_brute_force_on_a_random_cloud():
    rng = random.Random(20260909)
    points = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
              for _ in range(800)]
    index = NearestPoints(points)
    for _ in range(200):
        probe = (rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4),
                 rng.uniform(-1.4, 1.4))
        got, _i = index.query(probe)
        assert math.isclose(got, _brute(points, probe), rel_tol=1e-12,
                            abs_tol=1e-12)


def test_it_agrees_on_a_thin_surface_which_is_the_real_shape():
    """Two nearly-coincident sheets, which is what this actually indexes.

    A cloud filling a cube is the easy case. The real inputs are two
    copies of one surface a fraction of a millimetre apart, where every
    cell is either crowded or empty.
    """
    rng = random.Random(7)
    points = [(rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0002 * rng.random())
              for _ in range(900)]
    index = NearestPoints(points)
    for _ in range(150):
        probe = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 0.01))
        got, _i = index.query(probe)
        assert math.isclose(got, _brute(points, probe), rel_tol=1e-12,
                            abs_tol=1e-12)


def test_an_exact_hit_is_zero():
    points = [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (-4.0, 0.5, 0.25)]
    index = NearestPoints(points)
    for p in points:
        got, where = index.query(p)
        assert got == 0.0
        assert points[where] == p


def test_subsampling_the_targets_inflates_the_answer():
    """The negative fixture: why this module exists at all.

    Comparing against every seventh target is not a cheaper version of
    this measurement. It reports a surface as having moved when it has
    not moved at all -- which is exactly what it did, twice, on this
    campaign's own numbers.
    """
    rng = random.Random(11)
    points = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
              for _ in range(700)]
    index = NearestPoints(points)

    exact, _at = index.max_distance(points)
    assert exact == 0.0, "every probe IS a target; the true answer is zero"

    thinned = points[::7]
    inflated = max(_brute(thinned, p) for p in points)
    assert inflated > 0.05, (
        "subsampling invented %.6f of drift in a set that did not move"
        % inflated)


def test_max_distance_reports_where():
    points = [(0.0, 0.0, 0.0)]
    index = NearestPoints(points)
    worst, at = index.max_distance([(0.0, 0.0, 0.0), (3.0, 4.0, 0.0)])
    assert math.isclose(worst, 5.0)
    assert at == (3.0, 4.0, 0.0)


def test_an_empty_index_is_refused():
    try:
        NearestPoints([])
    except ValueError as error:
        assert "at least one point" in str(error)
    else:
        raise AssertionError("an empty index should refuse")


def test_a_far_probe_is_answered_not_survived():
    """The negative fixture for 2026-09-13's twelve-minute hang.

    A sparse target set makes the cell size LARGE, a dense one makes it
    small, and neither has anything to do with how far the probe is. The
    loop that stood here widened one shell at a time until the best hit
    beat `radius * cell`, so a probe a metre from a hand-sized index
    needed tens of shells -- each one walked as a full cube. With 4,543
    targets it never finished.

    A far probe is not a pathology to route around. **The large distance
    IS the answer**: it is a preservation probe reporting that the part
    was placed wrong, and a measurement that hangs instead of reporting
    it hides exactly the defect it exists to catch.
    """
    rng = random.Random(20260913)
    # A hand-sized cloud, the size that hung.
    targets = [(rng.uniform(0, 0.19), rng.uniform(0, 0.09),
                rng.uniform(0, 0.05)) for _ in range(4543)]
    index = NearestPoints(targets)

    far = (12.0, -7.0, 30.0)
    started = time.time()
    got, where = index.query(far)
    elapsed = time.time() - started

    assert math.isclose(got, _brute(targets, far), rel_tol=1e-12)
    assert where >= 0
    assert elapsed < 2.0, (
        "one far query took %.3f s; the cost of this index must not grow "
        "with the distance it is reporting" % elapsed)


def test_the_grid_and_the_array_path_agree():
    """`max_distance` has two exact implementations. They are one answer.

    Small sets go through numpy because the grid's cost grows with
    distance; large ones go through the grid because the array does not
    fit. Neither samples anything, so they must not disagree -- and a
    test that only ever exercised one of them would not know.
    """
    rng = random.Random(4)
    targets = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
               for _ in range(300)]
    probes = [(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3))
              for _ in range(200)]
    index = NearestPoints(targets)

    array_worst, array_at = index.max_distance(probes)
    grid_worst = max(index.query(p)[0] for p in probes)

    assert math.isclose(array_worst, grid_worst, rel_tol=1e-12)
    assert math.isclose(array_worst, max(_brute(targets, p) for p in probes),
                        rel_tol=1e-12)
    assert array_at in [tuple(p) for p in probes]


def test_an_empty_probe_set_is_refused():
    """0.0 from "nothing was compared" beat the run that measured 0.000103."""
    index = NearestPoints([(0.0, 0.0, 0.0)])
    try:
        index.max_distance([])
    except ValueError as error:
        assert "initialiser" in str(error)
    else:
        raise AssertionError("an empty probe set should refuse")
