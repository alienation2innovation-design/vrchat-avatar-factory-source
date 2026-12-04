"""Gates of the eye TOPOLOGY lane: must-pass controls and one fixture per known failure mode."""
import numpy as np
import pytest

from factory.qa import eye_semantics as QS
from factory.qa import eye_topology as Q


# --------------------------------------------------------------- layer identity

def test_layer_rule_separates_facial_horn_and_hidden_shells():
    assert list(Q.layer_of([0.0, 2.9, -2.9, 27.0, 8.1, -9.0])) == ["facial", "facial", "facial", "other_shell", "other_shell", "behind"]


def test_horn_shell_mistaken_for_facial_layer_is_refused():
    # the repair must never delete a horn / hair triangle
    assert Q.check_shell_untouched(["facial", "facial"]) == []
    assert any("other-shell" in p for p in Q.check_shell_untouched(["facial", "other_shell"]))
    # shell-aware layer gap: a horn 27 mm in front of an eyebrow sample is REPORTED, not a facial layer defect ...
    gap, other = Q.shell_aware_gap(sample_z=0.0, facial_front_z=0.0, full_front_z=0.027)
    assert gap == 0.0 and other == pytest.approx(0.027)
    # ... whereas treating the horn as the facial front surface gives the false 27 mm layer the earlier lane flagged
    arr = dict(residual_mm=np.array([0.2]), normal_cos=np.array([1.0]), normal_cos_face=np.array([1.0]), layer_gap_mm=np.array([27.4]))
    problems, _ = Q.check_correspondence_groups({"polygon_eyebrow": arr})
    assert problems and "budget layer" in problems[0]


def test_false_layer_left_in_place_fails_correspondence_with_unchanged_tolerances():
    assert Q.TOLERANCES_CORRESPONDENCE == dict(residual_mm=1.0, normal_cos_min=pytest.approx(np.cos(np.radians(35))),
                                               normal_cos_face_min=pytest.approx(np.cos(np.radians(60))), layer_gap_mm=0.4)
    ok = dict(residual_mm=np.full(4, 0.2), normal_cos=np.ones(4), normal_cos_face=np.ones(4), layer_gap_mm=np.zeros(4))
    assert Q.check_correspondence_groups({"g": ok})[0] == []
    flap = {k: v.copy() for k, v in ok.items()}
    flap["layer_gap_mm"][2] = 2.2                       # the 2.1-2.3 mm skin sheet over the pit
    flap["residual_mm"][3] = 2.0
    problems, per = Q.check_correspondence_groups({"g": flap})
    assert len(problems) == 2 and per["g"]["flagged"] == 2


def test_defects_remaining_after_repair_fail():
    clean = dict(defective=0, defective_by_reason=dict(off_original=0, visible_fold=0))
    assert Q.check_no_defects(clean) == []
    dirty = dict(defective=3, defective_by_reason=dict(off_original=2, visible_fold=1))
    assert any("3 defective" in p for p in Q.check_no_defects(dirty))


# ----------------------------------------------------------------- stitching

def _mesh():
    pos = np.arange(30, dtype=np.float32).reshape(10, 3)
    nrm = np.ones((10, 3), np.float32)
    uv = np.zeros((10, 2), np.float32)
    tris = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]], np.int64)
    return pos, nrm, uv, tris


def _merged(pos, nrm, uv, tris, removed=(1,), ring_old=None):
    keep = np.ones(len(tris), bool)
    keep[list(removed)] = False
    new_pos = np.vstack([pos, pos[[2, 3, 4]]])
    return dict(positions=new_pos, normals=np.vstack([nrm, nrm[[2, 3, 4]]]), uv_budget=np.vstack([uv, uv[[2, 3, 4]]]),
                budget_tris=tris[keep], removed=np.array(list(removed)))


def test_stitch_exact_prefix_and_ring_pass_and_each_violation_fails():
    pos, nrm, uv, tris = _mesh()
    m = _merged(pos, nrm, uv, tris)
    ring = {"left:0": (m["positions"][10:13], pos[[2, 3, 4]])}
    assert Q.check_stitch(pos, nrm, uv, tris, m, ring) == []
    bad = _merged(pos, nrm, uv, tris)
    bad["positions"][0, 0] += 1e-3                                       # a vertex outside the region moved
    assert any("prefix" in p for p in Q.check_stitch(pos, nrm, uv, tris, bad, ring))
    bad2 = _merged(pos, nrm, uv, tris)
    bad2["budget_tris"] = bad2["budget_tris"][::-1].copy()               # retained triangles reordered
    assert any("retained triangles" in p for p in Q.check_stitch(pos, nrm, uv, tris, bad2, ring))
    ring_bad = {"left:0": (m["positions"][10:13] + 1e-4, pos[[2, 3, 4]])}
    assert any("ring positions differ" in p for p in Q.check_stitch(pos, nrm, uv, tris, m, ring_bad))


def test_ring_edges_manifold_and_footprint():
    tris = np.array([[0, 1, 3], [1, 2, 3]])
    assert Q.check_ring_edges(tris, 3) != []                              # ring edge (2, 0) is not an edge of this patch
    sq = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    assert Q.check_ring_edges(sq, 4) == [] and Q.check_patch_manifold(sq, 4, 5) == []
    assert Q.check_patch_manifold(sq[:3], 4, 5)                           # an open fan is not a closed patch
    zone = np.zeros((20, 20), bool)
    zone[5:15, 5:15] = True
    poly = zone.copy()
    assert Q.check_footprint_covers(zone, poly) == []
    hairline = poly.copy()
    hairline[:, 9] = False                                                # a 1 px seam is rasterisation, not a gap
    assert Q.check_footprint_covers(zone, hairline) == []
    gap = poly.copy()
    gap[6:12, 6:12] = False
    assert any("not covered" in p for p in Q.check_footprint_covers(zone, gap))


def test_patch_resolution_and_provenance():
    p, m = Q.check_patch_resolution(np.full(50, 0.8), 3000)
    assert p == [] and m["fine_mean_mm"] == pytest.approx(0.8)
    assert any("mean edge" in x for x in Q.check_patch_resolution(np.full(50, 1.3), 3000)[0])
    assert any("p95" in x for x in Q.check_patch_resolution(np.r_[np.full(90, 0.6), np.full(10, 3.0)], 3000)[0])
    assert any("triangles >" in x for x in Q.check_patch_resolution(np.full(50, 0.8), 9000)[0])
    assert Q.check_provenance(np.arange(3), np.full((3, 3), 1 / 3), np.zeros(3)) == []
    assert Q.check_provenance(np.array([-1, 1, 2]), np.full((3, 3), 1 / 3), np.zeros(3))
    assert Q.check_provenance(np.arange(3), np.full((3, 3), 1 / 3), np.array([0, 0, 0.5]))


# --------------------------------------------------------------- iris / pupil

def _fit(cx, cy, r):
    return dict(centre_local_mm=[cx, cy], mean_radius_mm=r, semi_axes_mm=[r, r], axis_ratio=1.0, occluded_fraction=0.3, points=100, method="t")


def test_iris_pupil_centres_gate_in_mm_and_fraction_of_radius():
    gen = dict(iris=_fit(1.0, 1.0, 7.0), pupil=_fit(1.0, 1.0, 2.5))
    ok = dict(iris=_fit(1.2, 1.1, 7.2), pupil=_fit(1.3, 1.1, 2.6))
    problems, m = Q.check_iris_pupil(gen, ok)
    assert problems == [] and m["iris"]["centre_difference_mm"] < 0.6
    off = dict(iris=_fit(1.0, 1.0, 7.0), pupil=_fit(2.0, 1.0, 2.5))       # pupil centre off by 1.0 mm (40 % of its radius)
    problems, _ = Q.check_iris_pupil(gen, off)
    assert any("pupil centre differs by 1.00 mm" in p for p in problems) and any("% of the radius" in p for p in problems)
    small = dict(iris=_fit(1.0, 1.0, 7.0), pupil=_fit(1.0, 1.0, 5.0))      # radius mismatch alone
    assert any("pupil radius" in p for p in Q.check_iris_pupil(gen, small)[0])
    assert any("could not fit" in p for p in Q.check_iris_pupil(dict(iris=None, pupil=_fit(1, 1, 2)), ok)[0])


# --------------------------------------------------------------------- arch

def _row(i, margin, paint=0.5, in_paint=False, exempt=False):
    return dict(index=i, x_mm=float(i), margin_to_occlusion_boundary_mm=margin, clearance_to_visible_paint_mm=paint, in_paint=in_paint, anchor_exempt=exempt)


def test_hidden_arch_must_stay_inside_the_occlusion_and_clear_of_visible_paint():
    good = [_row(i, 0.8) for i in range(6)]
    assert Q.check_arch_margins(good)[0] == []
    leaves = good + [_row(9, -0.4)]
    assert any("leave the connected occlusion" in p for p in Q.check_arch_margins(leaves)[0])
    crosses = good + [_row(10, 0.3, paint=-0.2, in_paint=True)]
    assert any("cross visible sclera / iris" in p for p in Q.check_arch_margins(crosses)[0])
    anchors = good + [_row(11, -0.3, exempt=True)]                         # the anchors meet the paint by construction
    assert Q.check_arch_margins(anchors)[0] == []
    p, m = Q.check_arch_margins(good)
    assert m["min_margin_mm"] == pytest.approx(0.8)


# ----------------------------------------------------------- Blink contract

def test_lid_artwork_left_on_the_stationary_surface_still_fails_the_blink_contract():
    cls = np.zeros((60, 60), np.uint8)
    cls[10:30, 5:55] = QS.CLASS["upper_lid"]
    jj, ii = np.mgrid[:60, :60]
    tri = ((jj // 10) * 10 + ii // 10).astype(np.int64)
    edge_only = {int(t): "upper_lid" for t in np.unique(tri[(cls == QS.CLASS["upper_lid"]) & (jj >= 20)])}     # moves only the thin lower edge
    problems, m = QS.check_blink_contract(cls, tri, edge_only, [], np.zeros((5, 3)), 1e-4)
    assert m["lid_on_stationary"] > 0 and any("stationary face" in p for p in problems)
    assign, split = QS.plan_lid_set(cls, tri)
    assert QS.check_blink_contract(cls, tri, assign, split, np.zeros((5, 3)), 1e-4)[0] == []


# ===================================================== v2: accounting / arch rule / observability

from factory.qa import eye_observability as QO   # noqa: E402


def test_accounting_missing_samples_are_hard_failures_with_the_requested_denominator():
    # the REAL omissions of 9ceef98b: 16 left eyebrow vertices, 32 right eyebrow vertices, 1 right iris vertex
    for requested, missing in ((dict(eyebrow=143, iris=72), dict(eyebrow=16)),
                               (dict(eyebrow=125, iris=106), dict(eyebrow=32, iris=1))):
        table, problems = Q.account_samples(requested, missing, {})
        assert table["eyebrow"]["requested"] == requested["eyebrow"] and table["eyebrow"]["evaluated"] == requested["eyebrow"] - missing["eyebrow"]
        assert table["eyebrow"]["missing"] == missing["eyebrow"] and table["eyebrow"]["passed"] == table["eyebrow"]["evaluated"]
        assert any("NO destination facial surface" in p and "requested" in p for p in problems)
    table, problems = Q.account_samples(dict(eyebrow=143, iris=72), {}, {})            # a fully covered control passes
    assert problems == [] and table["eyebrow"]["evaluated"] == 143
    table, problems = Q.account_samples(dict(iris=106), {}, dict(iris=1))                 # evaluated-but-failed is counted separately
    assert table["iris"]["failed"] == 1 and table["iris"]["missing"] == 0 and any("fail a correspondence tolerance" in p for p in problems)


def test_declared_arch_rule_decides_bridged_versus_measured_and_flipping_it_changes_the_outcome():
    info = [dict(mode="C2-quintic", width_mm=7.8), dict(mode="measured-edge", width_mm=3.4)]
    assert Q.check_arch_declared(info, 5.0) == []
    assert any("requires measured-edge" in p for p in Q.check_arch_declared(info, 10.0))      # a 7.8 mm span must now be MEASURED
    assert any("requires C2-quintic" in p for p in Q.check_arch_declared(info, 2.0))          # a 3.4 mm span must now be BRIDGED
    assert any("no recorded width" in p for p in Q.check_arch_declared([dict(mode="C2-quintic")], 5.0))


def test_open_interior_loops_are_a_hard_failure():
    assert Q.check_open_loops(0, 0) == []
    assert any("created 2 open interior" in p for p in Q.check_open_loops(2, 0))
    assert any("remain inside the eye zone" in p for p in Q.check_open_loops(0, 1))


_PARAMS = dict(min_points=40, angular_bin_deg=10.0, min_angular_coverage_fraction=0.30, max_angular_gap_deg=210.0, max_centre_sigma_mm=0.25,
               max_radius_sigma_mm=0.5, max_rms_residual_mm=0.25, min_jacobian_singular_ratio=0.001, bootstrap_resamples=20, bootstrap_block_deg=30.0,
               bootstrap_seed=1, max_bootstrap_centre_std_mm=0.25, max_estimator_centre_difference_mm=0.6,
               max_estimator_centre_difference_iris_fraction_of_radius=0.08, max_estimator_centre_difference_pupil_fraction_of_radius=0.20,
               plausible_semi_axis_mm=dict(iris=[3.0, 12.0], pupil=[0.8, 6.0]))


def _fitm(cx=0.0, cy=0.0, r=7.0, **kw):
    m = dict(points=300, finite=True, centre_local_mm=[cx, cy], semi_axes_mm=[r, r * 0.95], mean_radius_mm=r, coverage_fraction=0.8, max_gap_deg=70.0,
             centre_sigma_mm=0.05, radius_sigma_mm=0.05, singular_ratio=0.2, rms_residual_mm=0.1, bootstrap_centre_std_mm=0.05, occluded_fraction=0.3)
    m.update(kw)
    return m


def test_observable_centre_is_measured_and_emitted():
    r = QO.judge_centre(_fitm(0.0, 0.0), _fitm(0.1, 0.0), [0.05, 0.0], _PARAMS, "iris")
    assert r["status"] == "MEASURED" and r["centre_local_mm"] == [0.0, 0.0]
    assert QO.check_centres_required(dict(iris=r)) == []


def test_short_arc_centre_is_unmeasured_and_no_number_is_emitted():
    short = _fitm(coverage_fraction=0.12, max_gap_deg=300.0, centre_sigma_mm=3.0, singular_ratio=1e-5, bootstrap_centre_std_mm=40.0)
    r = QO.judge_centre(short, _fitm(), None, _PARAMS, "iris")
    assert r["status"] == "UNMEASURED" and r["centre_local_mm"] is None
    assert any("covers" in x for x in r["reasons"]) and any("ill-conditioned" in x for x in r["reasons"]) and any("bootstrap" in x for x in r["reasons"])
    assert QO.check_centres_required(dict(iris=dict(status="UNMEASURED", centre_local_mm=[1.0, 1.0], reasons=[]))) != []       # a number for an unobservable centre is refused


def test_each_observability_criterion_alone_withholds_the_centre():
    for key, bad in (("coverage_fraction", 0.2), ("max_gap_deg", 250.0), ("centre_sigma_mm", 0.4), ("radius_sigma_mm", 0.9), ("singular_ratio", 1e-4),
                     ("rms_residual_mm", 0.4), ("bootstrap_centre_std_mm", 0.4)):
        assert QO.judge_centre(_fitm(**{key: bad}), _fitm(), None, _PARAMS, "iris")["status"] == "UNMEASURED", key
    assert QO.judge_centre(_fitm(), _fitm(1.0, 0.0), None, _PARAMS, "iris")["status"] == "UNMEASURED"       # estimators disagree by 1.0 mm
    assert QO.judge_centre(_fitm(), _fitm(), [2.0, 0.0], _PARAMS, "iris")["status"] == "UNMEASURED"          # direct vs geometric disagree


def test_implausible_or_underdetermined_fits_are_refused_not_constrained():
    assert QO.judge_centre(_fitm(semi_axes_mm=[1000.0, 40.0]), _fitm(), None, _PARAMS, "pupil")["status"] == "REFUSED"
    assert QO.judge_centre(_fitm(points=12), _fitm(), None, _PARAMS, "iris")["status"] == "REFUSED"
    assert QO.judge_centre(None, _fitm(), None, _PARAMS, "iris")["status"] == "REFUSED"
    assert QO.judge_centre(_fitm(finite=False), _fitm(), None, _PARAMS, "iris")["status"] == "REFUSED"


def test_pivot_authoring_is_blocked_by_unmeasured_centres_but_mapping_is_not_failed():
    ok = QO.judge_centre(_fitm(), _fitm(), None, _PARAMS, "iris")
    un = QO.judge_centre(_fitm(coverage_fraction=0.1), _fitm(), None, _PARAMS, "pupil")
    assert QO.blocks_pivot_authoring({"left": dict(iris=ok, pupil=ok), "right": dict(iris=ok, pupil=ok)}) == []
    blockers = QO.blocks_pivot_authoring({"left": dict(iris=ok, pupil=un), "right": dict(iris=ok, pupil=ok)})
    assert len(blockers) == 1 and "left pupil" in blockers[0]
    assert QO.check_centres_required(dict(iris=ok, pupil=un)) == []                      # UNMEASURED never fails the required gates
    pc = QO.provisional_constraints("left", [0.0, 0.8, 0.04], [0, 0, 1], 1.4, ok, un)
    assert pc["status"] == "PROVISIONAL" and pc["authoritative"] is False and pc["pivot_status"] == "UNMEASURED"
    assert pc["visible_arc_pupil_centre_local_mm"] is None and pc["visible_arc_iris_centre_local_mm"] == [0.0, 0.0]


def test_frozen_parameters_changed_during_a_run_are_refused(tmp_path):
    f = tmp_path / "frozen.json"
    f.write_text('{"rules": {"face_tol_mm": 1.0}}', "utf-8")
    params, sha = QO.load_frozen(f)
    live = {"face_tol_mm": 1.0}
    QO.verify_unchanged(f, sha, params["rules"], live)
    with pytest.raises(QO.FrozenParametersChanged):
        QO.verify_unchanged(f, sha, params["rules"], {"face_tol_mm": 1.5})                  # live rule mutated
    f.write_text('{"rules": {"face_tol_mm": 1.5}}', "utf-8")
    with pytest.raises(QO.FrozenParametersChanged):
        QO.verify_unchanged(f, sha, params["rules"], live)                                  # file edited after the run started


# --------------------------------------------------- ruling 1: the declared socket opening (must-fail controls)

def _opening_polygon(scale=1.0, n=64):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([16e-3 * scale * np.cos(th), 4.5e-3 * scale * np.sin(th)], 1)


def test_opening_equal_to_the_declared_polygon_passes():
    d = _opening_polygon()
    problems, m = Q.check_opening_loop(d, np.roll(d, 7, axis=0))
    assert problems == [] and m["max_vertex_deviation_mm"] < 1e-9


def test_oversized_opening_is_rejected():
    d = _opening_polygon()
    problems, _ = Q.check_opening_loop(d, _opening_polygon(scale=1.03))          # 3 % larger
    assert any("departs" in p for p in problems) and any("oversized" in p for p in problems)
    problems, _ = Q.check_opening_loop(d, d + np.array([0.3e-3, 0.0]))          # moved 0.3 mm
    assert problems


def test_deleted_or_cut_eyeliner_is_rejected():
    assert Q.check_eyeliner_preserved(0, 24000, 0) == []
    assert any("cut into" in p for p in Q.check_eyeliner_preserved(120, 24000, 0))
    assert any("removed" in p for p in Q.check_eyeliner_preserved(0, 24000, 5000))


def test_off_source_exterior_surface_is_rejected():
    assert Q.check_exterior_on_source(np.array([0.1, 0.9, 0.99])) == []
    assert any("exterior" in p for p in Q.check_exterior_on_source(np.array([0.1, 2.0, 0.3])))


def test_exactly_one_opening_loop_and_no_extra_loop():
    assert Q.check_one_opening_loop_per_eye(1, 0) == []
    assert Q.check_one_opening_loop_per_eye(0, 0) and Q.check_one_opening_loop_per_eye(2, 0) and Q.check_one_opening_loop_per_eye(1, 1)


def test_opening_interior_samples_stay_in_the_denominator():
    table, problems = Q.account_opening_interior({"sclera": 100}, {"sclera": 100}, {})
    assert problems == [] and table["sclera"]["requested"] == table["sclera"]["evaluated"] == 100
    table, problems = Q.account_opening_interior({"iris": 100}, {"iris": 97}, {"iris": 2})
    assert table["iris"]["failed"] == 5 and len(problems) == 2


def test_facet_waiver_is_only_for_samples_on_the_loop():
    lim = np.cos(np.radians(60))
    cf = np.array([np.cos(np.radians(70)), np.cos(np.radians(70)), 0.9])
    new, waived = Q.waive_facet_on_loop(cf, np.array([True, False, False]), lim)
    assert list(waived) == [True, False, False] and new[0] == 1.0 and new[1] == cf[1]


def test_patch_manifold_accepts_one_hole_and_refuses_an_open_one():
    # ring 0-1-2-3 (square), hole 4-5-6 (triangle) -> annulus triangulated by hand is long; use two triangles sharing the hole edges
    tris = np.array([[0, 1, 4], [1, 5, 4], [1, 2, 5], [2, 6, 5], [2, 3, 6], [3, 4, 6], [3, 0, 4], [4, 5, 6]])
    # edge (4,5),(5,6),(6,4) of the hole are used twice here (hole filled): the check must flag them
    problems = Q.check_patch_manifold(tris, 4, 7, n_hole=3)
    assert any("opening edges" in p for p in problems)


def test_shell_refinement_proof_flags_moved_vertices_flips_and_overreach():
    ok = dict(prefix_positions_identical=True, prefix_normals_identical=True, prefix_uv_identical=True, existing_vertices_moved=0, untouched_triangles_identical=True,
              untouched_triangle_vertex_positions_sha256_before="a", untouched_triangle_vertex_positions_sha256_after="a", positions_prefix_sha256_before="b",
              positions_prefix_sha256_after="b", max_new_vertex_displacement_mm=1.5, min_child_normal_dot_parent=0.4, original_triangles_touched=79)
    assert Q.check_shell_refinement(ok, 2.0, 200) == []
    assert Q.check_shell_refinement(dict(ok, existing_vertices_moved=3), 2.0, 200)
    assert Q.check_shell_refinement(dict(ok, untouched_triangle_vertex_positions_sha256_after="c"), 2.0, 200)
    assert Q.check_shell_refinement(dict(ok, max_new_vertex_displacement_mm=2.5), 2.0, 200)
    assert Q.check_shell_refinement(dict(ok, min_child_normal_dot_parent=-0.2), 2.0, 200)
    assert Q.check_shell_refinement(ok, 2.0, 50)


# --------------------------------------------------- appearance fidelity (must-fail fixtures reproduce the real black-triangle artefact)

def _atlas_with_black_border():
    img = np.full((40, 40, 3), (196, 140, 110), np.float32)          # skin
    img[:3] = 0                                                       # unfilled rows at the chart border (what the old chart had)
    return img


def test_black_triangle_from_uv_outside_the_chart_is_caught():
    from factory.dcc import relay_eye_boundary as E
    atlas = _atlas_with_black_border()
    uv_bad = np.array([[0.30, 0.02], [0.35, 0.05], [0.33, -0.07]])      # the real artefact: v < 0 / on the unfilled border
    dest = E._bilinear(atlas, uv_bad)[None]
    orig = np.full((1, 3, 3), (196, 140, 110), np.float32)
    st, fail, _ = Q.appearance_stats(dest, orig, 25.0)
    assert st["failed_black"] == 1 and fail[0] and Q.check_appearance(st, "patch")


def test_uninitialised_texel_and_wrong_colour_are_caught_and_matching_colour_passes():
    skin = np.full((1, 4, 3), (196, 140, 110), np.float32)
    st, fail, _ = Q.appearance_stats(np.zeros((1, 4, 3), np.float32), skin, 25.0)
    assert st["failed"] == 1
    blue = np.full((1, 4, 3), (40, 90, 200), np.float32)
    st, fail, _ = Q.appearance_stats(blue, skin, 25.0)
    assert st["failed_delta_e"] == 1 and st["failed_black"] == 0
    st, fail, med = Q.appearance_stats(skin + 3.0, skin, 25.0)
    assert st["failed"] == 0 and med[0] < 5 and Q.check_appearance(st, "patch") == []


def test_a_black_original_texel_is_not_a_black_triangle():
    black = np.zeros((1, 4, 3), np.float32)                          # the original is black there (eyeliner): matching it is correct
    st, _, _ = Q.appearance_stats(black, black, 25.0)
    assert st["failed"] == 0
