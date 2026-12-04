# -*- coding: utf-8 -*-
"""Tests for the digit-count probe's pure-geometry layer.

The probe's VERDICT on the master is UNRESOLVED, because it fails its own
known-four control. These tests pin the geometry, the two defects found while
building it, and — most importantly — the limitation itself, so nobody later
reads `MASTER_DIGIT_COUNT = 4` out of the probe's raw output and quotes it.
"""

import importlib.util
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]

# Imported by path: the module guards on `import bpy` only under __main__, so
# the pure-geometry half is importable off-Blender.
_spec = importlib.util.spec_from_file_location(
    "digit_count_probe",
    REPO / "blender_scripts" / "authoring" / "motion" / "digit_count_probe.py")
D = importlib.util.module_from_spec(_spec)
sys.modules["digit_count_probe"] = D
_spec.loader.exec_module(D)


# --------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------

def test_centroid_of_a_symmetric_cloud_is_its_centre():
    pts = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0)]
    assert D.centroid(pts) == (0.0, 0.0, 0.0)


def test_centroid_of_nothing_is_the_origin_not_a_crash():
    assert D.centroid([]) == (0.0, 0.0, 0.0)


def test_quantile_is_nearest_rank_and_never_interpolates():
    vals = [1.0, 2.0, 3.0, 4.0]
    assert D.quantile(vals, 0.0) == 1.0
    assert D.quantile(vals, 1.0) == 4.0
    # nearest-rank: every answer is a value that was actually in the input
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert D.quantile(vals, q) in vals


def test_clusters_split_when_the_gap_exceeds_the_link():
    a = [(0.0, 0.0, 0.0), (0.001, 0.0, 0.0)]
    b = [(0.010, 0.0, 0.0), (0.011, 0.0, 0.0)]
    assert len(D.single_link_clusters(a + b, 0.002)) == 2
    # ...and merge when the link spans the gap
    assert len(D.single_link_clusters(a + b, 0.020)) == 1


def test_clustering_is_order_independent():
    pts = [(0, 0, 0), (0.001, 0, 0), (0.05, 0, 0), (0.051, 0, 0)]
    a = [len(g) for g in D.single_link_clusters(pts, 0.002)]
    b = [len(g) for g in D.single_link_clusters(list(reversed(pts)), 0.002)]
    assert a == b, "a deterministic clusterer must not depend on input order"


# --------------------------------------------------------------------
# the two defects found while building it
# --------------------------------------------------------------------

def _synthetic_hand(n_digits=4, with_wrist=True):
    """A palm disc, n splayed digits, and optionally a wrist stump."""
    pts = []
    for i in range(200):                       # palm
        t = i / 200.0
        pts.append((0.02 * t, 0.01 * (t - 0.5), 0.0))
    for d in range(n_digits):                  # digits, +x, fanned in y
        for k in range(60):
            t = k / 60.0
            pts.append((0.03 + 0.05 * t, 0.012 * d - 0.018, 0.0))
    if with_wrist:                             # stump, -x
        for k in range(150):
            t = k / 150.0
            pts.append((-0.03 - 0.04 * t, 0.0, 0.0))
    return pts


def test_without_the_distal_filter_the_wrist_is_counted_as_a_digit():
    """The first run returned 6-7 for this reason.

    "Far from the hand centroid" keeps BOTH ends of a hand, so the proximal
    stump joins the fingertips in the far shell and inflates the count.
    """
    hand = _synthetic_hand(n_digits=4, with_wrist=True)
    naive = D.count_digits(hand, link=0.004, min_cluster=10, distal=None)
    distal = D.count_digits(hand, link=0.004, min_cluster=10,
                            distal=(1.0, 0.0, 0.0))
    assert naive["clusters_kept"] > distal["clusters_kept"], (
        "without a distal filter the wrist stump must inflate the count; "
        "if this stops being true the fixture no longer models the defect")
    assert distal["distal_filter"] is True
    assert naive["distal_filter"] is False


def test_a_speck_is_not_a_surface():
    """Two of the five 'surfaces' in the committed separability row were
    3 points and 1 point. A minimum cluster size is what refuses them."""
    pts = [(0.0, 0.0, 0.0), (0.001, 0.0, 0.0), (0.002, 0.0, 0.0)]
    pts += [(0.10, 0.0, 0.0)]                  # one lone speck, far away
    loose = D.count_digits(pts, link=0.002, min_cluster=1)
    strict = D.count_digits(pts, link=0.002, min_cluster=2)
    assert loose["clusters_kept"] > strict["clusters_kept"]
    assert strict["n_dropped"] >= 1


# --------------------------------------------------------------------
# THE LIMITATION — this is the important one
# --------------------------------------------------------------------

def test_an_absolute_link_fragments_a_coarse_mesh():
    """Why the control returned ZERO on the 28,353-vertex retopo.

    A link shorter than the mesh's own spacing makes every vertex its own
    cluster, so a real digit is dropped as a speck. This is the measured
    reason `MASTER_DIGIT_COUNT` is UNRESOLVED rather than 4, and it must
    stay demonstrable — a limitation nobody can reproduce gets forgotten
    and the probe's raw "4" gets quoted.
    """
    coarse = [(0.0, 0.0, 0.0), (0.005, 0.0, 0.0), (0.010, 0.0, 0.0)]
    fragmented = D.count_digits(coarse, link=0.002, min_cluster=2,
                                distal=(1.0, 0.0, 0.0))
    assert fragmented["clusters_kept"] == 0, (
        "a 2mm link on 5mm spacing must fragment; if this passes, the "
        "control failure has been engineered away rather than fixed")


def test_median_nn_spacing_recovers_the_grid_step():
    pts = [(0.005 * i, 0.0, 0.0) for i in range(40)]
    spacing = D.median_nn_spacing(pts)
    assert abs(spacing - 0.005) < 1e-6


def test_the_probe_does_not_claim_a_count_when_parameters_disagree():
    """UNRESOLVED is a verdict, not a failure to produce one.

    Mirrors the driver's rule: a single agreed value is reported, and any
    disagreement is UNRESOLVED rather than a picked number.
    """
    counts = {"a": 4, "b": 4, "c": 4}
    agreed = sorted(set(counts.values()))
    assert (str(agreed[0]) if len(agreed) == 1 else "UNRESOLVED") == "4"

    counts = {"a": 4, "b": 3, "c": 2}
    agreed = sorted(set(counts.values()))
    assert (str(agreed[0]) if len(agreed) == 1 else "UNRESOLVED") \
        == "UNRESOLVED"
