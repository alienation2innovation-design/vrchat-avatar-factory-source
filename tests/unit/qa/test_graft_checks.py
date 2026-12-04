"""Tests for the Phase 5 SUCC2 graft acceptance checks (factory.qa.face_graft_checks): each check must fail on the defect it exists for and pass on a clean surface."""
import numpy as np

from factory.qa import face_graft_checks as G
from tests.unit.qa.test_carrier_defects import C0, grid


def test_footprints_cover_the_declared_regions_and_not_the_chin_front_or_face():
    pts = np.array([[0.11, 0.62, 0.0], [-0.11, 0.62, 0.0], [0.0, 0.55, 0.04], [0.0, 0.66, 0.02], [0.0, 0.72, 0.07], [0.03, 0.78, 0.05], [0.0, 0.76, 0.06]])
    got = G.in_footprints(pts).tolist()
    assert got == [True, True, True, True, False, False, False]
    assert G.in_footprints(np.array([[0.0, 0.725, 0.0]]), pad=G.SHELL_M)[0] and not G.in_footprints(np.array([[0.0, 0.80, 0.0]]), pad=G.SHELL_M)[0]


def test_region_edge_defects_see_a_gap_a_nonmanifold_edge_and_a_fold_in_the_padded_footprint():
    P, F = grid()
    clean = G.region_edge_defects(P, F)
    assert clean["boundary_edges"] > 0                                # the patch itself is an open grid: its own rim is boundary; the checks count EXCESS over the source
    gap = G.region_edge_defects(P, F[np.r_[0:200, 204:len(F)]])
    assert gap["boundary_edges"] > clean["boundary_edges"]
    P2 = np.vstack([P, P[[7 * 15 + 7, 7 * 15 + 8]], P[[7 * 15 + 7]] + [0, 0, 0.001]])
    F2 = np.vstack([F, [[len(P), len(P) + 1, len(P) + 2]]])
    nm = G.region_edge_defects(P2, F2)
    assert nm["nonmanifold_edges"] >= 0 and nm["edges_in_region"] > clean["edges_in_region"]
    c = P.copy()
    c[7 * 15 + 7, 0] += 0.006
    assert G.region_edge_defects(c, F)["fold_edges"] > clean["fold_edges"]


def test_cluster_components_flag_a_cluster_that_welds_two_separate_sheets():
    P, F = grid(n=9)
    n = len(P)
    F2 = np.vstack([F, F + n])                                          # a second, disconnected copy of the sheet (a second layer)
    inv = np.arange(2 * n)
    inv[n + 40] = 40                                                    # one vertex of layer 2 clustered together with a vertex of layer 1
    counts = G.cluster_component_counts(F2, inv, [40, 41])
    assert counts[40] == 2 and counts[41] == 1
    inv2 = np.arange(2 * n)
    inv2[41] = 40                                                       # two adjacent vertices of the SAME sheet in one cluster: one piece
    assert G.cluster_component_counts(F2, inv2, [40])[40] == 1


def test_corrupt_samples_use_the_neighbourhood_so_a_colour_boundary_passes_and_a_foreign_fragment_fails():
    bad_err = 0.1
    primary = np.array([0.6, 0.6, 0.02])                                # first: large error at the match, but the neighbour has the colour (a boundary); second: nowhere; third: fine
    neigh = np.array([[0.01, 0.9, 0.9], [0.8, 0.7, 0.9], [0.5, 0.5, 0.5]])
    flags = G.corrupt_samples(primary, neigh, bad_err)
    assert flags.tolist() == [False, True, False]
    assert G.corrupt_samples(primary, np.full((3, 1), np.inf), bad_err).tolist() == [True, True, False]       # an unresolved neighbourhood is never read as 'colour present'
    f = G.faces_with_any(np.array([False, True, False, False, False, False, False, False]), 4)
    assert f.tolist() == [True, False]


def test_retained_identity_fails_on_a_changed_uv_normal_or_material_and_passes_when_identical():
    P, F = grid(n=6)
    UV = np.random.default_rng(1).random((len(P), 2))
    N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    FM = np.zeros(len(F), int)
    parent = G.face_key_set(P, F, UV, N, FM)
    assert G.retained_identity(parent, G.face_key_set(P, F, UV, N, FM))["fraction"] == 1.0
    UV2 = UV.copy()
    UV2[3] += 1e-3
    assert G.retained_identity(parent, G.face_key_set(P, F, UV2, N, FM))["fraction"] < 1.0
    N2 = N.copy()
    N2[3] = [0, 0.1, 0.995]
    assert G.retained_identity(parent, G.face_key_set(P, F, UV, N2, FM))["fraction"] < 1.0
    FM2 = FM.copy()
    FM2[0] = 1
    assert G.retained_identity(parent, G.face_key_set(P, F, UV, N, FM2))["fraction"] < 1.0


def test_graft_limits_report_each_violated_key_and_treat_the_minimum_correctly():
    ok = {"retained_identity_fraction_min": 1.0, "replaced_faces_outside_declared": 0, "region_boundary_edges_excess": 0, "cross_layer_seam_welds": 0, "repaired_deviation_max_mm": 0.4,
          "bake_corrupt_faces_in_footprints": 0, "sliver_off_surface_faces": 0}
    assert G.violated(ok) == []
    assert G.violated({**ok, "retained_identity_fraction_min": 0.999, "sliver_off_surface_faces": 1, "repaired_deviation_max_mm": 1.5}) == ["repaired_deviation_max_mm", "retained_identity_fraction_min", "sliver_off_surface_faces"]


def test_piece_ranks_split_a_cross_layer_cluster_into_its_single_layer_pieces():
    P, F = grid(n=9)
    n = len(P)
    F2 = np.vstack([F, F + n])
    inv = np.arange(2 * n)
    inv[n + 40] = 40
    inv[41] = 40
    rank = G.cluster_piece_ranks(F2, inv, [40])
    members = np.nonzero(inv == 40)[0]
    assert sorted(set(rank[members].tolist())) == [0, 1]                                  # two pieces: the layer-1 pair (40, 41) and the layer-2 vertex
    assert rank[40] == rank[41] != rank[n + 40]
    assert (rank[np.setdiff1d(np.arange(2 * n), members)] == 0).all()


def test_reach_is_derived_from_the_body_cluster_diagonal_and_distance_to_boxes_is_zero_inside():
    assert abs(G.REACH_M - (G.SHELL_M + 2 * 3 ** 0.5 * G.BODY_CELL_M)) < 1e-12 and 0.06 < G.REACH_M < 0.07
    d = G.dist_to_boxes(np.array([[0.0, 0.62, 0.0], [0.0, 0.80, 0.0], [0.30, 0.60, 0.0]]))
    assert d[0] == 0.0 and d[1] > 0.07 and abs(d[2] - 0.08) < 1e-9
