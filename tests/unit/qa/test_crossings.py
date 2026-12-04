# -*- coding: utf-8 -*-
"""The self-intersection instrument, pinned (Gary's ruling, 2026-09-20).

Four fixtures, each a NEGATIVE or a POSITIVE the old raw-count reading
got wrong:

  1. ordered duplicates count once;
  2. faces sharing a vertex or an edge are excluded from self-intersections
     (they are folded-neighbour diagnostics);
  3. a genuine non-adjacent crossing is detected;
  4. different topology is compared through location attribution, never by
     raw-count equality.
"""
import numpy as np
import pytest

from factory.qa import crossings as cx


def _square_sheet(z=0.0, n=3, size=1.0):
    """An n x n grid of quads split into triangles, in the plane z."""
    xs = np.linspace(0.0, size, n + 1)
    verts = [(x, y, z) for y in xs for x in xs]
    faces = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i; b = a + 1; c = a + (n + 1); d = c + 1
            faces += [(a, b, d), (a, d, c)]
    return np.array(verts), np.array(faces)


def test_ordered_duplicates_count_once():
    V, F = _square_sheet()
    # a spike triangle that pierces the sheet between faces
    V = np.vstack([V, [(0.5, 0.15, -0.3), (0.55, 0.2, 0.3), (0.45, 0.2, 0.3)]])
    F = np.vstack([F, [(len(V) - 3, len(V) - 2, len(V) - 1)]])
    spike = len(F) - 1
    hits = [k for k in range(spike) if cx.triangles_cross(V[F[k]], V[F[spike]])]
    assert hits, "the fixture spike must cross the sheet"
    raw = [(k, spike) for k in hits] + [(spike, k) for k in hits] + [(k, spike) for k in hits]
    result = cx.find_crossings(V, F, candidate_pairs=raw)
    assert result.raw_overlap_total == len(raw)
    assert result.unique_nonadjacent == len(hits)
    assert all(a < b for a, b in result.crossings)


def test_vertex_or_edge_sharing_pairs_are_not_self_intersections():
    V, F = _square_sheet()
    # fold one triangle over its neighbour: move its free vertex across the shared edge
    V = V.astype(float)
    V[8] = (0.15, 0.15, 0.0)   # vertex shared by several triangles, pulled to fold them onto neighbours
    n = len(F)
    raw = [(a, b) for a in range(n) for b in range(n) if a != b and set(F[a]) & set(F[b])]
    result = cx.find_crossings(V, F, candidate_pairs=raw)
    assert result.unique_nonadjacent == 0
    assert result.folded_neighbour_pairs == len(raw)
    assert result.raw_overlap_total == len(raw)


def test_genuine_nonadjacent_crossing_is_detected():
    V, F = _square_sheet()
    V = np.vstack([V, [(0.5, 0.5, -0.4), (0.6, 0.55, 0.4), (0.4, 0.55, 0.4)]])
    F = np.vstack([F, [(len(V) - 3, len(V) - 2, len(V) - 1)]])
    result = cx.find_crossings(V, F)          # brute force, no broad phase
    assert result.unique_nonadjacent >= 1
    spike = len(F) - 1
    assert all(spike in p for p in result.crossings)
    # and a clean sheet has none
    V0, F0 = _square_sheet()
    assert cx.find_crossings(V0, F0).unique_nonadjacent == 0


def test_triangles_cross_is_scale_invariant():
    """Codex found (2026-11-03) that triangles_cross's old unnormalized
    plane normal made the signed-distance epsilon test scale-dependent:
    these two triangles properly cross at every scale, but the bug lost
    the crossing once the triangles shrank to real-mesh dimensions
    (sub-centimetre). A fixed-size avatar region has triangles far closer
    to .001-scale than to the 1.0-scale fixtures elsewhere in this file,
    so this is not a hypothetical edge case."""
    A = np.array([[-1, -1, 0], [1, -1, 0], [.2, 1, 0]], dtype=np.float64)
    B = np.array([[0, -.5, -1], [0, -.5, 1], [0, .5, .8]], dtype=np.float64)
    for scale in (1.0, .1, .01, .001, .0001):
        assert cx.triangles_cross(A * scale, B * scale), "lost the crossing at scale %s" % scale


def test_triangles_cross_is_vertex_order_invariant():
    """Codex found (2026-11-03) that relabelling a triangle's own vertices
    cyclically -- same winding, same normal, same triangle -- flipped
    triangles_cross's verdict. Root cause was in _interval: its
    odd-vertex-to-index-0 branch selection had no case for a vertex
    sitting EXACTLY on the other triangle's plane (an exact 0.0, which
    triangles_cross's own eps-snapping produces), so which vertex
    happened to be "at index 0" after relabelling changed which branch
    ran and collapsed the interval. A real crossing's verdict must not
    depend on vertex order."""
    A = np.array([[-.01, -.01, 0], [.01, -.01, 0], [0, .01, 0]], dtype=np.float64)
    B = np.array([[0, -.005, -.01], [0, -.005, .01], [0, .005, .008]], dtype=np.float64)
    for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        assert cx.triangles_cross(A[list(perm)], B), "lost the crossing under vertex order %s" % (perm,)


def test_different_topology_is_compared_by_location_not_raw_count():
    # source: coarse sheet with one spike crossing near (0.5, 0.15)
    Vs, Fs = _square_sheet(n=2)
    Vs = np.vstack([Vs, [(0.5, 0.15, -0.3), (0.55, 0.2, 0.3), (0.45, 0.2, 0.3)]])
    Fs = np.vstack([Fs, [(len(Vs) - 3, len(Vs) - 2, len(Vs) - 1)]])
    source = cx.find_crossings(Vs, Fs)
    assert source.unique_nonadjacent >= 1
    # candidate: FINER sheet (different topology, more raw pairs) with the same spike,
    # plus a second, NEW spike far away
    Vc, Fc = _square_sheet(n=6)
    Vc = np.vstack([Vc, [(0.5, 0.15, -0.3), (0.55, 0.2, 0.3), (0.45, 0.2, 0.3)],
                        [(0.85, 0.85, -0.3), (0.9, 0.9, 0.3), (0.8, 0.9, 0.3)]])
    k = len(Vc)
    Fc = np.vstack([Fc, [(k - 6, k - 5, k - 4)], [(k - 3, k - 2, k - 1)]])
    candidate = cx.find_crossings(Vc, Fc)
    att = cx.attribute_by_location(candidate, source, radius=0.12)
    assert att["inherited_count"] >= 1, "the shared spike must be attributed to the source"
    assert att["added_count"] >= 1, "the new spike must be reported as added"
    assert all(np.linalg.norm(np.array(a["centre"][:2]) - np.array([0.85, 0.85])) < 0.2 for a in att["added"])
    # raw totals differ because the topology differs -- they are reported, not gated
    assert candidate.raw_overlap_total != source.raw_overlap_total
    assert "raw_totals_reported_not_gated" in att
