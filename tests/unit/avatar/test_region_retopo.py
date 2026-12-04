"""Region-retopology core: matched rings first, staggered isolated reduction sites, explicit strips, a measurable report (must-fail cases included)."""
import numpy as np
import pytest

from factory.avatar import region_retopo as RR
from factory.avatar import region_derive as RD
from factory.avatar.repair_quality import repair_topology_problems


def test_schedule_respects_the_step_ratio_and_holds_between_changes():
    c = RR.count_schedule(281, 133, 1.10, hold=1)
    assert c[0] == 281 and c[-1] == 133
    steps = [(a, b) for a, b in zip(c, c[1:])]
    assert all(max(a, b) / min(a, b) <= 1.10 + 1e-9 for a, b in steps)
    assert any(a == b for a, b in steps)                         # holds exist: those strips are pure quads
    assert len(c) - 1 >= 7                                        # a 2.1x change cannot be one step
    assert c[-1] == c[-2] == 133 and c[0] == c[1] == 281         # equal-count quad strips at both interfaces


def test_schedule_one_step_is_refused_when_the_ratio_would_break():
    assert RR.count_schedule(100, 100) == [100, 100]
    assert all(a == b for a, b in zip(RR.count_schedule(281, 133)[:2], [281, 281]))
    with pytest.raises(ValueError):
        RR.count_schedule(0, 10)


def test_sites_are_isolated_spread_and_shift_between_steps():
    s0 = RR.reduction_sites(240, 24, 0)
    s1 = RR.reduction_sites(240, 24, 1)
    assert len(s0) == 24 and all(b - a >= 2 for a, b in zip(s0, s0[1:])) and max(s0) <= 238
    assert set(s0).isdisjoint(s1)                                  # the next step's sites are elsewhere: no vertical zipper
    with pytest.raises(ValueError):
        RR.reduction_sites(30, 20, 0)                              # cannot remove that many in isolation


@pytest.mark.parametrize("na,nb", [(120, 120), (120, 108), (281, 252), (60, 55)])
def test_strip_is_a_closed_annulus_with_exactly_the_needed_triangles(na, nb):
    faces, merged = RR.strip_faces(na, nb, 3)
    assert RR.validate_strip(faces, na, nb) == []
    assert sum(1 for f in faces if len(f) == 3) == na - nb
    assert len(merged) == nb and sum(len(m) for m in merged) == na


def test_equal_counts_make_only_quads_and_a_shift_keeps_them_valid():
    faces, _ = RR.strip_faces(90, 90, 0, shift=7)
    assert all(len(f) == 4 for f in faces) and RR.validate_strip(faces, 90, 90) == []


def test_scheduled_rim_bridge_refuses_opposite_loop_direction():
    """M8: a reversed rim must never silently create a twisted strip."""
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    upper = np.c_[0.20 * np.cos(theta), 0.16 * np.sin(theta),
                  np.full(len(theta), 0.50)]
    lower = np.c_[0.19 * np.cos(theta), 0.15 * np.sin(theta),
                  np.full(len(theta), 0.47)]
    with pytest.raises(ValueError, match="loop_direction_mismatch"):
        RD.scheduled_rim_bridge(upper, lower[::-1])


def test_scheduled_rim_bridge_accepts_matching_back_midline_seams():
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    upper = np.c_[0.20 * np.cos(theta), 0.16 * np.sin(theta),
                  np.full(len(theta), 0.50)]
    lower = np.c_[0.19 * np.cos(theta), 0.15 * np.sin(theta),
                  np.full(len(theta), 0.47)]
    upper = np.roll(upper, -6, axis=0)
    lower = np.roll(lower, -6, axis=0)
    report = RD.scheduled_rim_bridge(upper, lower)
    assert report["same_direction"] is True
    assert report["upper_s0"][1] > 0.0
    assert report["lower_s0"][1] > 0.0
    assert abs(report["upper_s0"][0]) < 1e-12
    assert abs(report["lower_s0"][0]) < 1e-12


def test_successive_strips_never_stack_triangles_into_a_vertical_zipper():
    c = RR.count_schedule(281, 133, 1.10, hold=1)
    history, near_last, near_any, total = [], 0, 0, 0
    for k, (a, b) in enumerate(zip(c, c[1:])):
        if b < a:
            sites = RR.reduction_sites(a, a - b, k, avoid=history)
            assert all(y - x >= 3 for x, y in zip(sites, sites[1:]))          # isolated inside the step
            for s in sites:
                f = s / a
                if history:
                    total += 1
                    near_last += min(abs(f - g) for g in history[-1]) * a < 1.5
                    near_any += min(abs(f - g) for fr in history[-2:] for g in fr) * a < 1.0
            history.append([s / a for s in sites])
    assert near_last / total <= 0.05 and near_any / total <= 0.12             # adjacent / last-two steps: a fixed golden phase gave ~0.20 (comb beats); farthest-point gives ~0.02


def test_validate_strip_rejects_broken_strips():
    faces, _ = RR.strip_faces(40, 36, 0)
    assert RR.validate_strip(faces[:-1], 40, 36)                    # a missing face leaves an open boundary
    assert RR.validate_strip(faces + [faces[0]], 40, 36)            # a duplicated face


def test_step_report_feeds_the_quality_guard_and_a_zipper_jump_is_refused():
    th = np.linspace(0, 2 * np.pi, 281, endpoint=False)
    rings = [np.c_[np.cos(th[:: int(round(281 / n)) or 1][:n]) * 0.1, np.sin(th[:: int(round(281 / n)) or 1][:n]) * 0.1, np.zeros(min(n, len(th[:: int(round(281 / n)) or 1][:n])))] for n in (281, 270)]
    good = RR.step_report(rings, "demo", 0.0)
    assert repair_topology_problems(good) == []
    big = RR.step_report([rings[0], rings[1][::2]], "zipper", 0.0)  # 281 -> 135 in one strip
    assert repair_topology_problems(big)
    assert repair_topology_problems(RR.step_report(rings, "moved", 12.0))   # survivors moved 12 mm


def test_strips_stay_near_vertical_while_triangles_still_avoid_each_other():
    c = RR.count_schedule(281, 133, 1.10, hold=1)
    history, worst, near_last, total = [], 0.0, 0, 0
    for k, (a, b) in enumerate(zip(c, c[1:])):
        if b < a:
            faces, merged = RR.strip_faces(a, b, k, 0, avoid=history)
            worst = max(worst, RR.strip_slant(merged, a, b))
            sites = RR.reduction_sites(a, a - b, k, avoid=history)
            for s_ in sites:
                if history:
                    total += 1
                    near_last += min(abs(s_ / a - g) for g in history[-1]) * a < 1.5
            history.append([s_ / a for s_ in sites])
    assert worst <= 1.6                                         # farthest-point alone drifted to 3.9 vertices
    assert near_last / total <= 0.12


def test_hold_strips_have_no_slant():
    _, merged = RR.strip_faces(100, 100, 0)
    assert RR.strip_slant(merged, 100, 100) == 0.0


# ---- seam instruments (nk3 REJECTED_VISUAL_NECK_LEDGE regression) -----------------------------------------------------------------------------------------------------------------------
def _tube(zs, radii, n=24):
    co = np.array([[r * np.cos(2 * np.pi * i / n), r * np.sin(2 * np.pi * i / n), z] for z, r in zip(zs, radii) for i in range(n)])
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(zs) - 1) for i in range(n)]
    return co, faces


def test_smooth_seam_passes_and_ledge_seam_fails():
    n = 24
    co, faces = _tube([0, 1, 2, 3, 4], [1.0, 1.0, 1.0, 1.0, 1.0], n)
    new = np.array([f[0] // n in (1, 2) for f in faces])           # rows 1-2 are 'new'
    assert RR.seam_problems(RR.seam_measures(co, faces, new)) == []
    # LEDGE: the new rows fold back over the surviving surface (what nk3 did at the front of the neck)
    co2, f2 = _tube([0, 1, 2, 1.2, 4], [1.0, 1.0, 1.0, 1.0, 1.0], n)
    co2[2 * n:3 * n, 2] = 0.2
    rep = RR.seam_measures(co2, f2, np.array([f[0] // n in (1, 2) for f in f2]))
    assert RR.seam_problems(rep), rep


def test_nk3_measured_seam_is_refused_though_the_topology_guard_passes():
    from factory.avatar.repair_quality import repair_topology_problems
    nk3_bands = {"bands": {"neck_head:0": {"boundary_loops": [281, 281], "edge_lower_mm": 1.9074, "edge_upper_mm": 1.8750, "max_displacement_of_survivors_mm": 0.0}}}
    assert repair_topology_problems(nk3_bands) == []             # every count/spacing/survivor check passes ...
    nk3_seam = {"seam_edges": 414, "dihedral_p95_deg": 151.74, "dihedral_max_deg": 178.27, "tangent_kink_p95_deg": 73.33, "tangent_kink_max_deg": 178.75}
    assert len(RR.seam_problems(nk3_seam)) == 4                  # ... and the seam instruments refuse it on all four limits


def test_unfrozen_limits_refuse_rather_than_pass():
    assert RR.seam_problems({"dihedral_p95_deg": 0}, {"dihedral_p95_deg": None})


def test_endpoint_plan_error_is_epsilon_for_shared_rows_and_catches_substitution():
    P = np.random.RandomState(1).rand(20, 3)
    assert RR.endpoint_plan_error_mm(P, P.copy()) <= RR.ENDPOINT_EPS_MM
    smoothed = P.copy()
    smoothed[3] += 0.0005                                          # a 0.5 mm smoothing substitution
    assert RR.endpoint_plan_error_mm(smoothed, P) > RR.ENDPOINT_EPS_MM
    assert RR.endpoint_plan_error_mm(P, P[:-1]) == float("inf")


def test_cross_boundary_tangent_has_no_circumference_component():
    c = np.array([[1.0, 0, 0]] * 4)
    t = np.array([[1, 1, 0.0], [0.5, 0, 1], [2, 2, 2], [0, 1, 0]])
    out = RR.project_off_circumference(t, c)
    assert np.allclose((out * c).sum(1), 0, atol=1e-12) and np.allclose(np.linalg.norm(out, axis=1), 1)


def test_count_schedule_survives_rounding_cases():
    for lo, hi in [(134, 235), (133, 281), (100, 123), (146, 160), (60, 500)]:
        c = RR.count_schedule(lo, hi)
        pairs = [(c[i], c[i + 1]) for i in range(len(c) - 1) if c[i] != c[i + 1]]
        assert c[0] == lo and c[-1] == hi and all(max(a, b) / min(a, b) <= 1.10 + 1e-9 for a, b in pairs)


def test_interior_of_a_smooth_replacement_passes():
    co, faces = _tube([0.0, 0.01, 0.02, 0.03, 0.04], [0.05, 0.052, 0.054, 0.056, 0.058])
    m = RR.interior_measures(co, faces, [True] * len(faces))
    assert RR.interior_problems(m) == [], m


def test_a_folded_interior_is_refused_though_every_seam_edge_could_be_clean():
    """nkH3-style: the replacement's own rows fold over each other (a zipper inside the loft), which no seam measurement sees"""
    co, faces = _tube([0.0, 0.01, 0.02, 0.03, 0.04], [0.05, 0.052, 0.054, 0.056, 0.058])
    co = co.copy()
    n = 24
    for i in range(0, n, 2):                                  # one row pushed back through the previous one: alternate vertices fold over the surface
        co[2 * n + i, 2] -= 0.035
    m = RR.interior_measures(co, faces, [True] * len(faces))
    assert m["dihedral_max_deg"] > 75.0
    assert RR.interior_problems(m)
    assert RR.interior_outliers(co, faces, [True] * len(faces))


def test_unfrozen_interior_limits_refuse_rather_than_pass():
    assert RR.interior_problems({"dihedral_p95_deg": 1.0}, {"dihedral_p95_deg": None})


def test_interior_ignores_seam_edges_so_a_survivor_fold_cannot_hide_in_or_blame_the_replacement():
    co, faces = _tube([0.0, 0.01, 0.02], [0.05, 0.052, 0.054])
    mask = [False] * 24 + [True] * 24                         # only the upper strip is new: its edges to the survivors are seam edges, not interior edges
    m = RR.interior_measures(co, faces, mask)
    assert m["interior_edges"] == 24                          # the 24 vertical edges inside the single new strip's own ring


STAIRCASE = {"turn_deg_p95": 130.84, "turn_deg_max": 146.93, "survivor_angle_sum_min": 33.67, "survivor_angle_sum_max": 325.32, "survivor_corner_min_deg": 13.78, "edge_neighbor_ratio_p95": 6.0, "edge_neighbor_ratio_max": 13.5,
             "edge_mm_min": 0.894, "survivor_fold_edges_near": 0, "survivor_sliver_faces_near": 0, "lower_survivor_fold_edges_near": 0, "lower_survivor_sliver_faces_near": 0, "self_intersections": 0,
             "pre_existing_vertices_moved": 0, "cut_vertex_surface_deviation_mm_max": 0.0}
KNIFE_CUT = dict(STAIRCASE, turn_deg_p95=25.43, turn_deg_max=58.36, survivor_angle_sum_min=151.29, survivor_angle_sum_max=237.92, survivor_corner_min_deg=11.74, edge_neighbor_ratio_p95=2.518,
                 edge_neighbor_ratio_max=3.482, edge_mm_min=0.845)


def test_the_mask_staircase_interface_is_refused_and_the_knife_cut_loop_passes():
    bad = RR.interface_problems(STAIRCASE)
    assert any("turn_deg" in p for p in bad) and any("survivor_angle_sum" in p for p in bad) and any("neighbor_ratio" in p for p in bad), bad
    assert RR.interface_problems(KNIFE_CUT) == []


def test_interface_refuses_survivor_folds_self_intersection_and_moved_survivors():
    for k, v in (("survivor_fold_edges_near", 1), ("survivor_sliver_faces_near", 1), ("self_intersections", 1), ("pre_existing_vertices_moved", 3), ("cut_vertex_surface_deviation_mm_max", 0.5)):
        assert RR.interface_problems(dict(KNIFE_CUT, **{k: v})), k


def test_interface_missing_metric_or_unfrozen_limit_refuses_rather_than_passes():
    partial = {k: v for k, v in KNIFE_CUT.items() if k != "survivor_angle_sum_min"}
    assert any("not measured" in p for p in RR.interface_problems(partial))
    assert any("not frozen" in p for p in RR.interface_problems(KNIFE_CUT, {"turn_deg_p95": ("max", None)}))


def _fail(v, metric="seam.dihedral_max_deg", seg=(0.02, -0.078, 1.50), val=165.0):
    return {"variant": v, "metric": metric, "segment": list(seg), "value": val}


def test_stall_rule_routes_three_same_metric_same_segment_failures_to_interface_construction():
    out = RR.stall_rule([_fail("nkD1", val=165.3), _fail("nkD2", val=160.5, seg=(0.03, -0.077, 1.505)), _fail("nkD3", val=164.0)])
    assert out["stalled"] and out["classification"] == "DEFECTIVE_INTERFACE" and out["variants"] == ["nkD1", "nkD2", "nkD3"]


def test_stall_rule_does_not_fire_on_improvement_other_metrics_other_segments_or_too_few_variants():
    assert not RR.stall_rule([_fail("a", val=165), _fail("b", val=120), _fail("c", val=60)])["stalled"]                 # real improvement
    assert not RR.stall_rule([_fail("a"), _fail("b", metric="seam.kink_max_deg"), _fail("c")])["stalled"]               # different metric in the middle
    assert not RR.stall_rule([_fail("a"), _fail("b", seg=(0.09, 0.0, 1.55)), _fail("c")])["stalled"]                    # a different segment
    assert not RR.stall_rule([_fail("a"), _fail("b")])["stalled"]                                                      # fewer than three
