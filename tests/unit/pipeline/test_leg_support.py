"""Leg evidence for the trousers ring families (2026-10-25): the crotch is measured from the body's topology, the upper legs the labels call torso become leg evidence, the body surface (not its sparse vertices) is
sampled, bounded ring gaps are bridged between measured neighbours, and the two families' fades can be set apart.  Synthetic bodies plus the real Lord Z body (skip when absent)."""
import numpy as np
import pytest

from tests.unit.pipeline import trousers_fixtures as X
from tests.unit.pipeline.test_s6_hybrid import tube
from tools.phase import deformation_integrity as DI
from tools.phase import garment_support as GS
from tools.phase import s6_profile as PR


def two_legs_one_pelvis(z_crotch=0.8):
    """Two leg tubes up to z_crotch, one pelvis tube above it; returns (V, F, parts)."""
    lv, lf = tube(0.09, 0.0, z_crotch, nz=17, nth=24, cx=0.12)
    rv, rf = tube(0.09, 0.0, z_crotch, nz=17, nth=24, cx=-0.12)
    pv, pf = tube(0.22, z_crotch, 1.2, nz=9, nth=48)
    V = np.vstack([lv, rv, pv])
    F = np.vstack([lf, rf + len(lv), pf + len(lv) + len(rv)])
    z = V[:, 2]
    parts = {"thighs": (z > 0.3) & (z < 0.6), "lower-legs": z <= 0.3, "torso": z >= 0.6, "tail": np.zeros(len(V), bool)}
    return V, F, parts


def test_crotch_height_is_the_height_where_the_two_leg_sections_become_one():
    V, F, parts = two_legs_one_pelvis(0.8)
    assert 0.795 <= GS.crotch_height(V, F, parts) <= 0.801


def test_crotch_is_not_read_from_the_labels_the_torso_label_may_start_far_below_it():
    V, F, parts = two_legs_one_pelvis(0.8)
    parts2, crotch = GS.with_upper_legs(V, F, parts)
    upper = parts2["upper-legs"]
    assert upper.sum() > 0 and V[upper, 2].max() < crotch
    assert (parts["torso"] & (V[:, 2] < 0.79)).any(), "fixture: the torso label does reach below the crotch"
    assert upper[parts["torso"] & (V[:, 2] < 0.79)].all(), "every torso-labelled vertex below the crotch is leg evidence"
    assert not upper[V[:, 2] > crotch].any()
    assert parts2["torso"] is parts["torso"] or (parts2["torso"] == parts["torso"]).all(), "the anatomical labels are never rewritten"


def test_garment_fork_is_measured_from_its_own_sections_and_windows_must_fit_it():
    V, F, _ = two_legs_one_pelvis(0.8)
    z_two, z_one = GS.garment_fork(V, F, z_lo=0.5, z_hi=1.0, step=0.01)
    assert 0.79 <= z_two <= 0.82 and z_two <= z_one <= 0.84
    GS.require_windows_fit_fork((0.70, 0.78), (0.84, 0.92), z_two, z_one)
    with pytest.raises(ValueError, match="two legs"):
        GS.require_windows_fit_fork((0.70, 0.86), (0.90, 0.95), z_two, z_one)
    with pytest.raises(ValueError, match="one tube"):
        GS.require_windows_fit_fork((0.70, 0.78), (0.70, 0.92), z_two, z_one)


def test_a_body_whose_legs_never_merge_or_never_separate_refuses():
    lv, lf = tube(0.09, 0.0, 1.2, nz=30, nth=24, cx=0.12)
    rv, rf = tube(0.09, 0.0, 1.2, nz=30, nth=24, cx=-0.12)
    V, F = np.vstack([lv, rv]), np.vstack([lf, rf + len(lv)])
    parts = {"thighs": V[:, 2] > 0.3, "lower-legs": V[:, 2] <= 0.3, "torso": np.zeros(len(V), bool)}
    with pytest.raises(ValueError, match="do not merge"):
        GS.crotch_height(V, F, parts)
    pv, pf = tube(0.22, 0.0, 1.2, nz=30, nth=48)
    parts = {"thighs": pv[:, 2] > 0.3, "lower-legs": pv[:, 2] <= 0.3, "torso": np.zeros(len(pv), bool)}
    with pytest.raises(ValueError, match="never shows two"):
        GS.crotch_height(pv, pf, parts)


def test_surface_points_lie_on_the_faces_and_are_no_further_apart_than_the_spacing():
    V = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    F = np.array([[0, 1, 2]])
    P = GS.surface_points(V, F, np.ones(3, bool), spacing=0.004)
    assert len(P) > 100 and np.allclose(P[:, 2], 0.0)
    assert (P[:, 0] >= -1e-12).all() and (P[:, 1] >= -1e-12).all() and (P[:, 0] + P[:, 1] <= 0.1 + 1e-9).all()
    # every point has a neighbour within the spacing (a gap is a missing measurement)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(P).query(P, k=2)
    assert d[:, 1].max() <= 0.0045
    assert len(GS.surface_points(V, F, np.array([True, True, False]))) == 0, "a face with a vertex outside the mask is not body evidence"


def test_bridge_spans_a_short_run_between_two_measured_sectors_and_records_it():
    row = np.full((1, 24), np.nan)
    row[0, [0, 1, 2, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]] = 0.10
    row[0, 9] = 0.20                                                       # a run of 6 (3..8) between 0.10 and 0.20
    out, bridged = PR.bridge_circular(row, max_gap=8)
    assert bridged[0, 3:9].all() and not bridged[0, [0, 1, 2, 9]].any()
    assert np.all(np.diff(out[0, 2:10]) > 0) and 0.10 < out[0, 5] < 0.20


def test_bridge_leaves_a_wide_run_and_a_nearly_empty_row_unmeasured_and_never_crosses_rows():
    row = np.full((3, 24), np.nan)
    row[0, [0, 12]] = 0.1                                                  # two runs of 11: wider than the cap
    row[1, 4] = 0.1                                                        # a single measured sector
    out, bridged = PR.bridge_circular(row, max_gap=8)
    assert np.isnan(out[0, 1:12]).all() and np.isnan(out[1, [0, 1, 5]]).all() and np.isnan(out[2]).all() and not bridged.any()


def test_bridged_gap_in_a_ring_model_keeps_the_fit_and_is_reported_as_interpolated_not_measured():
    angle = (np.arange(192) + 0.5) * 2 * np.pi / 192
    ring = lambda z, r: np.column_stack((r * np.cos(angle), r * np.sin(angle), np.full(192, z)))
    zs = np.arange(0.005, 0.100, 0.01)
    body = np.vstack([ring(z, 0.05) for z in zs])
    garment = np.vstack([ring(z, 0.07) for z in zs])
    keep = ~((np.degrees(np.arctan2(body[:, 1], body[:, 0])) > 80) & (np.degrees(np.arctan2(body[:, 1], body[:, 0])) < 110))   # a 30 degree opening in every row (the excluded tail root)
    params = dict(clear_m=0.01, cuff_m=0.004, f_min=0.5, f_max=2.2, z_smooth=0, z_smooth_cuff=0, th_dilate=0, th_smooth=0, refine_iters=0)
    model = PR.ring_model(garment, body[keep], 0.0, 0.10, params, 0.0)
    ev = model["body_support"]
    assert ev["bridged_cells"].any() and (ev["supported_cells"][ev["active_rows"]]).all()
    assert not (ev["bridged_cells"] & ev["measured_cells"]).any()


def fake_models(monkeypatch):
    shifts = {"L": np.array([0.01, 0.0, 0.0]), "R": np.array([0.01, 0.0, 0.0]), "P": np.array([0.0, 0.02, 0.0])}
    monkeypatch.setattr(PR, "_lookup", lambda m, V: V + shifts[m])
    return {"L": "L", "R": "R", "P": "P"}


def test_default_fades_are_the_original_blend_weights_sum_to_one(monkeypatch):
    ms = fake_models(monkeypatch)
    P = {"z_pel_lo": 0.76, "z_leg_hi": 0.84, "z_lo": 0.1, "z_hi": 1.1}
    V = np.array([[0.2, 0.0, 0.70], [0.2, 0.0, 0.80], [0.2, 0.0, 0.90]])
    out = PR.apply(V, {"models": ms, "params": P})
    assert np.allclose(out[0] - V[0], [0.01, 0, 0]) and np.allclose(out[2] - V[2], [0, 0.02, 0])
    assert np.allclose(out[1] - V[1], [0.005, 0.01, 0], atol=1e-9)         # the middle of the window: half and half


def test_disjoint_fades_leave_the_surface_alone_between_the_families(monkeypatch):
    ms = fake_models(monkeypatch)
    P = {"z_pel_lo": 0.82, "z_leg_hi": 0.70, "z_lo": 0.1, "z_hi": 1.1, "leg_fade": (0.62, 0.70), "pel_fade": (0.82, 0.90)}
    V = np.array([[0.2, 0.0, 0.50], [0.2, 0.0, 0.75], [0.2, 0.0, 0.95]])
    out = PR.apply(V, {"models": ms, "params": P})
    assert np.allclose(out[0] - V[0], [0.01, 0, 0]) and np.allclose(out[1], V[1]) and np.allclose(out[2] - V[2], [0, 0.02, 0])


def test_a_fade_window_outside_its_family_interval_is_refused():
    with pytest.raises(ValueError, match="outside the interval"):
        PR.fade_windows({"z_pel_lo": 0.82, "z_leg_hi": 0.70, "leg_fade": (0.62, 0.78), "pel_fade": (0.82, 0.90)})
    with pytest.raises(ValueError, match="outside the interval"):
        PR.fade_windows({"z_pel_lo": 0.82, "z_leg_hi": 0.70, "leg_fade": (0.62, 0.70), "pel_fade": (0.78, 0.90)})


def sheet(n=6):
    """a strip of small triangles in a fan so some can be collapsed independently."""
    V = [[0.0, 0.0, 0.96]]
    F = []
    for i in range(n):
        V += [[0.0008 * (i + 1), 0.0, 0.96], [0.0008 * (i + 1), 0.0008, 0.96]]
    for i in range(n):
        F.append([0, 1 + 2 * i, 2 + 2 * i])
    return np.array(V, float), np.array(F)


ON_SURFACE = lambda P: np.full(len(P), 0.004)                                  # a body-offset surface every point already lies 4 mm from


def test_small_faces_flattened_onto_the_declared_surface_are_counted_not_ignored():
    V, F = sheet()
    A = V.copy()
    A[:, 1] *= 0.001                                                          # every face collapses to a sliver
    r = DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)
    assert r["pass"] and r["flatten_zone_collapsed_faces"] > 0 and r["newly_collapsed_faces"] == 0


def test_a_flatten_zone_without_the_surface_it_flattens_onto_is_not_accepted():
    V, F = sheet()
    A = V.copy()
    A[:, 1] *= 0.001
    with pytest.raises(ValueError, match="flatten_surface"):
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1))


def test_the_same_collapse_outside_the_zone_or_off_the_surface_or_on_a_large_face_still_refuses():
    V, F = sheet()
    A = V.copy()
    A[:, 1] *= 0.001
    with pytest.raises(DI.DeformationError):
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.5, 0.9), flatten_surface=ON_SURFACE)           # the faces lie above the zone
    with pytest.raises(DI.DeformationError):
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=lambda P: np.full(len(P), 0.06))   # they did not end on the surface
    big = V * np.array([20.0, 20.0, 1.0])                                         # 40 mm faces: not a sub-6 mm fold facet
    big[:, 2] = 0.96
    B = big.copy()
    B[:, 1] *= 0.001
    with pytest.raises(DI.DeformationError):
        DI.require_intact(big, B, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)


def test_stretch_is_never_exempted_by_the_flatten_zone():
    V, F = sheet()
    A = V.copy()
    A[1:, 0] *= 50.0
    with pytest.raises(DI.DeformationError, match="stretch"):
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)


def flat_patch(side=0.1, step=0.002, z=0.96):
    n = int(round(side / step))
    xs = np.arange(n + 1) * step
    V = np.array([[x, y, z] for y in xs for x in xs])
    idx = lambda i, j: j * (n + 1) + i
    F = []
    for j in range(n):
        for i in range(n):
            F += [[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)], [idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]]
    return V, np.array(F)


def test_a_whole_flat_patch_collapsed_to_a_line_inside_the_height_range_is_refused():
    """Codex reproduction, 2026-10-25: 100 x 100 mm patch at z 0.96, 2 mm triangles, y -> 0 passed with all 5,000 faces exempt."""
    V, F = flat_patch()
    assert len(F) == 5000
    A = V.copy()
    A[:, 1] = 0.0
    with pytest.raises(DI.DeformationError) as e:                           # even a surface that vouches for every point: the group is 100 mm across
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)
    assert e.value.report["flatten_zone_collapsed_faces"] == 0 and e.value.report["newly_collapsed_faces"] == 5000
    with pytest.raises(DI.DeformationError) as e2:                          # and an honest surface, which the collapsed patch does not lie on
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=lambda P: np.full(len(P), 0.06))
    assert e2.value.report["flatten_zone_collapsed_faces"] == 0


def test_a_widespread_collapse_with_small_vertex_motion_is_refused_by_the_group_extent():
    V, F = flat_patch()
    A = V.copy()
    A[:, 1] = np.round(A[:, 1] / 0.004) * 0.004                               # every vertex moves at most 2 mm, half the rows land on their neighbours
    with pytest.raises(DI.DeformationError) as e:
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)
    info = e.value.report["flatten_zone_groups"]
    assert info["refused_groups"] >= 1 and info["largest_extent_m"] > 0.03


def test_preserved_cloth_and_a_small_local_fold_inside_the_zone_pass_and_only_the_fold_is_counted():
    V, F = flat_patch()
    r0 = DI.require_intact(V, V + np.array([0.0, 0.0, 0.01]), F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)
    assert r0["pass"] and r0["flatten_zone_collapsed_faces"] == 0
    A = V.copy()
    near = (np.abs(V[:, 0] - 0.05) < 0.0021) & (np.abs(V[:, 1] - 0.05) < 0.0021)          # one 4 mm neighbourhood pulled onto a line
    A[near, 1] = 0.05
    r = DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)
    assert r["pass"] and 0 < r["flatten_zone_collapsed_faces"] <= 16 and r["flatten_zone_groups"]["largest_extent_m"] <= 0.03


def test_a_localized_tear_inside_the_zone_still_refuses_on_stretch():
    V, F = flat_patch()
    A = V.copy()
    A[(V[:, 0] > 0.0499) & (V[:, 0] < 0.0501) & (V[:, 1] > 0.0499) & (V[:, 1] < 0.0501)] += np.array([0.06, 0.0, 0.0])      # one vertex dragged 60 mm
    with pytest.raises(DI.DeformationError, match="stretch"):
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE)


UP = lambda P: np.tile([0.0, 0.0, 1.0], (len(P), 1))                           # the surface normal of a horizontal body offset surface


def wall_faces(height=0.02, n=4):
    """n tall vertical triangles (a standing lip's side wall) over a horizontal surface z = 0.9, 20 mm tall, 5 mm wide."""
    V, F = [], []
    for i in range(n):
        x = i * 0.01
        k = len(V)
        V += [[x, 0.0, 0.9], [x + 0.005, 0.0, 0.9], [x, 0.0, 0.9 + height]]
        F.append([k, k + 1, k + 2])
    return np.array(V, float), np.array(F)


def test_a_tall_wall_flattened_along_the_surface_normal_is_exempt_when_it_lands_on_the_surface():
    V, F = wall_faces()
    A = V.copy()
    A[:, 2] = 0.9 + 0.0038                                                    # the wall is compressed to the offset surface: its extent along the surface (5 mm) survives
    A[V[:, 2] > 0.9, 2] = 0.9 + 0.0038
    A[V[:, 2] > 0.9, 0] += 0.0001
    r = DI.require_intact(V, A, F, stage="envelope", flatten_zone=(0.5, 1.5), flatten_surface=lambda P: P[:, 2] - 0.9, flatten_normal=UP)
    assert r["pass"] and r["flatten_zone_collapsed_faces"] == len(F)           # 20 mm faces: far above the 6 mm size rule, accepted on the evidence of the operation


def test_the_same_faces_crushed_sideways_in_the_surface_are_refused_even_when_they_end_on_it():
    V, F = wall_faces()
    A = V.copy()
    A[:, 0] = np.repeat(np.arange(4) * 0.01, 3)                                # every vertex of a face collapses to one x: the in-plane extent is gone
    A[:, 2] = 0.9 + 0.0038
    with pytest.raises(DI.DeformationError) as e:
        DI.require_intact(V, A, F, stage="envelope", flatten_zone=(0.5, 1.5), flatten_surface=lambda P: P[:, 2] - 0.9, flatten_normal=UP)
    assert e.value.report["flatten_zone_collapsed_faces"] == 0


def test_the_codex_patch_stays_refused_with_the_normal_evidence_too():
    V, F = flat_patch()
    A = V.copy()
    A[:, 1] = 0.0
    with pytest.raises(DI.DeformationError):
        DI.require_intact(V, A, F, stage="fit", flatten_zone=(0.95, 1.1), flatten_surface=ON_SURFACE, flatten_normal=UP)


def test_body_offset_standoff_is_signed_distance_from_the_body_surface():
    from tools.phase.s6_hybrid import BodyOffset
    V, F = tube(0.10, 0.0, 0.4, nz=21, nth=48)                                # an open cylinder of radius 0.10 about the z axis
    bo = BodyOffset(V, F)
    P = np.array([[0.104, 0.0, 0.2], [0.095, 0.0, 0.2], [0.0, 0.11, 0.2]])
    sd = bo.standoff(P)
    assert np.allclose(sd, [0.004, -0.005, 0.01], atol=5e-4), "outside positive, inside negative"


@pytest.mark.skipif(not X.real_available(), reason="real Lord Z body absent")
def test_real_body_the_crotch_is_measured_and_the_labelled_torso_below_it_is_leg_evidence():
    BV, BF, parts, _ = X.load_body()
    parts2, crotch = GS.with_upper_legs(BV, BF, parts)
    assert 0.82 < crotch < 0.84
    upper = parts2["upper-legs"]
    assert BV[upper, 2].max() < crotch
    thigh_label_top = BV[parts["thighs"], 2].max()
    assert thigh_label_top < 0.73 and (upper & parts["torso"] & (BV[:, 2] > thigh_label_top)).sum() > 200, "the evidence the labels left out"


# ---- strain judged against the local mesh scale (cycle 3): sliver edges are not tears, tears and widespread stretch still are ----------------------------------------
def test_a_sliver_edge_that_returns_to_the_mesh_scale_is_not_a_tear():
    V, F = flat_patch(side=0.05, step=0.001)
    n = 51
    k = 25 * n + 25
    before = V.copy()
    before[k, 0] -= 0.0008                                                     # vertex k sits 0.2 mm from its left neighbour: a sliver edge of a 1 mm mesh
    after = V.copy()                                                           # ... and ends where the mesh scale puts it: 1 mm, a 5x ratio on that edge
    r = DI.require_intact(before, after, F, stage="fit")
    assert r["pass"] and r["max_edge_stretch"] > 4.0, "the raw ratio is above the limit; against the local scale it is not strain"


def test_a_tear_uniform_inflation_and_a_stretched_band_still_refuse_against_the_local_scale():
    V, F = flat_patch(side=0.05, step=0.001)
    torn = V.copy()
    torn[25 * 51 + 25] += np.array([0.03, 0.0, 0.0])                           # one vertex dragged 30 mm: edges 30x the mesh scale
    with pytest.raises(DI.DeformationError, match="stretch"):
        DI.require_intact(V, torn, F, stage="fit")
    inflated = V * np.array([5.0, 5.0, 1.0])                                   # the whole patch 5x: every edge 5 mm in a 1 mm mesh
    with pytest.raises(DI.DeformationError, match="stretch"):
        DI.require_intact(V, inflated, F, stage="fit")
    band = V.copy()
    band[:, 0] = np.where(V[:, 1] > 0.025, V[:, 0] * 8.0, V[:, 0])             # half the patch stretched 8x along x: the shear line and the stretched half
    with pytest.raises(DI.DeformationError, match="stretch"):
        DI.require_intact(V, band, F, stage="fit")


def test_smooth_inflation_below_the_limit_passes():
    V, F = flat_patch(side=0.05, step=0.001)
    r = DI.require_intact(V, V * np.array([3.0, 3.0, 1.0]), F, stage="fit")
    assert r["pass"]


# ---- the product-resolution collapse budget (cycle 3) -----------------------------------------------------------------------------------------------------------------
def test_a_few_sliver_collapses_below_one_product_triangle_are_counted_and_not_called_folds():
    V, F = flat_patch(side=0.05, step=0.001)
    A = V.copy()
    k = 25 * 51 + 25
    A[k] = A[k + 1]                                                            # one vertex onto its neighbour: its incident faces collapse
    plain = None
    with pytest.raises(DI.DeformationError):
        DI.require_intact(V, A, F, stage="fit")                               # without a budget the guard refuses, as always
    r = DI.require_intact(V, A, F, stage="fit", collapse_budget_m2=1.3e-4)     # 130 mm2: one triangle of a 1.4 m2 garment over ~10,500
    assert r["pass"] and r["newly_collapsed_faces"] == 0 and r["sub_resolution_collapsed_faces"] > 0 and r["flatten_zone_collapsed_faces"] == 0
    assert 0 < r["sub_resolution_collapsed_area_m2"] <= 1.3e-4


def test_a_collapse_larger_than_the_budget_still_refuses_and_so_does_the_codex_patch():
    V, F = flat_patch()
    A = V.copy()
    A[:, 1] = 0.0
    with pytest.raises(DI.DeformationError) as e:
        DI.require_intact(V, A, F, stage="fit", collapse_budget_m2=1.3e-4)
    assert e.value.report["newly_collapsed_faces"] == 5000 and e.value.report["sub_resolution_collapsed_faces"] == 0
    V2, F2 = flat_patch(side=0.05, step=0.001)
    B = V2.copy()
    even = np.flatnonzero(np.arange(51 * 51) % 51 % 2 == 0)[:-25]
    B[even, 0] = V2[even + 1, 0]                                               # every second column of vertices onto its neighbour column: thousands of faces, 1,200 mm2, nine product triangles
    with pytest.raises(DI.DeformationError):
        DI.require_intact(V2, B, F2, stage="fit", collapse_budget_m2=1.3e-4)
