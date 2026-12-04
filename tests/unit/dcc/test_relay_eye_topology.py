"""Eye TOPOLOGY repair: synthetic polygon triangulation / edge recovery (must pass) and the real Relay run (skipped if absent)."""
import hashlib
import json

import numpy as np
import pytest

from factory.dcc import relay_eye_topology as TP


# ------------------------------------------------------------- synthetic

def _poly_area(p):
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _concave_ring():
    # a spiky, non-convex CCW ring like the budget's boundaries (long thin spikes)
    return np.array([[0, 0], [10, 1], [6, 4], [12, 9], [5, 7], [3, 14], [1, 7], [-6, 9], [-2, 4], [-8, 1]], float) / 1000.0


def test_triangulate_polygon_keeps_every_ring_edge_and_tiles_the_polygon():
    ring = _concave_ring()
    assert _poly_area(ring) > 0
    rng = np.random.default_rng(4)
    cand = rng.uniform([-6e-3, 0.5e-3], [11e-3, 12e-3], (300, 2))
    inside = TP.point_in_polygon(cand, ring) & (TP._dist_to_ring(cand, ring) > 4e-4)
    inner = cand[inside]
    tri = TP.triangulate_polygon(ring, inner)
    xy = np.vstack([ring, inner])
    areas = 0.5 * ((xy[tri[:, 1], 0] - xy[tri[:, 0], 0]) * (xy[tri[:, 2], 1] - xy[tri[:, 0], 1]) -
                   (xy[tri[:, 1], 1] - xy[tri[:, 0], 1]) * (xy[tri[:, 2], 0] - xy[tri[:, 0], 0]))
    assert (areas > 0).all()                                              # all CCW
    assert areas.sum() == pytest.approx(_poly_area(ring), rel=1e-9)       # tiles the polygon: no gap, no overlap
    edges = {(min(a, b), max(a, b)) for t in tri for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    n = len(ring)
    assert all((min(k, (k + 1) % n), max(k, (k + 1) % n)) in edges for k in range(n))


def test_recover_edges_flips_across_many_crossing_edges():
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 1, (60, 2))
    pts[0], pts[1] = [0.0, 0.5], [1.0, 0.5]                               # a long constraint across the whole point cloud
    from scipy.spatial import Delaunay
    tri = Delaunay(pts).simplices.copy()
    edges0 = {(min(a, b), max(a, b)) for t in tri for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert (0, 1) not in edges0
    rec = TP.recover_edges(tri, pts, [(0, 1)])
    edges1 = {(min(a, b), max(a, b)) for t in rec for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert (0, 1) in edges1 and len(rec) == len(tri)


def test_quadric_reference_and_layer_offsets_are_predeclared():
    assert TP.RULES["facial_window_mm"] == (-3.0, 3.0) and TP.RULES["horn_offset_mm"] == 8.0
    assert TP.RULES["face_tol_mm"] == 1.0 and "UNCHANGED" in TP.RULES["correspondence_tolerances"]
    assert TP.RULES["fine_edge_mm"] <= 0.75 and TP.RULES["max_patch_triangles_per_eye"] == 6000


# ------------------------------------------------------------ real data

@pytest.fixture(scope="module")
def real(tmp_path_factory):
    from tools import relay_eye_boundary as T
    if not all(p.exists() for p in (T.SOURCE, T.TARGET, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)):
        pytest.skip("Relay source/budget models or eye parameters are not present")
    from tools import relay_eye_topology as R
    out, report = R.run(tmp_path_factory.mktemp("topology"))
    return out, report


def test_real_repaired_mesh_is_written_hashed_and_referenced_by_the_overlay(real):
    out, report = real
    glb = out / "repaired-working-mesh.glb"
    sha = hashlib.sha256(glb.read_bytes()).hexdigest()
    ov = json.loads((out / "eye-overlay3.json").read_text("utf-8"))
    assert report["repaired_mesh"]["glb_sha256"] == sha and ov["destination"]["sha256"] == sha
    assert ov["schema"] == "af-relay-eye-overlay/3" and set(ov["eyes"]) == {"left", "right"} == set(ov["source_eyes"])
    assert set(ov["eyes"]["left"]["regions"]) == {"eyebrow", "upper_lid", "sclera", "iris", "pupil"}
    rm = report["repaired_mesh"]
    assert rm["vertices_prefix_budget"] >= 45557 and rm["budget_triangles_original"] >= 46652          # the original 45,557 / 46,652 plus the ruling-2 shell splits
    assert rm["budget_triangles_retained"] + rm["budget_triangles_removed"] == rm["budget_triangles_original"]
    import trimesh
    sc = trimesh.load(str(glb), force="scene")
    assert sum(len(g.faces) for g in sc.geometry.values()) == rm["budget_triangles_retained"] + rm["patch_triangles"] + rm["cap_triangles"]


def test_real_stitching_is_exact_and_patches_are_bounded(real):
    _, report = real
    for side, e in report["eyes"].items():
        assert not [p for p in e["problems"] if p.startswith(("stitch", "patch: ring", "patch: no", "provenance", "footprint"))], (side, e["problems"])
        assert e["patch"]["triangles"] <= 6000
        assert e["patch"]["resolution"]["fine_mean_mm"] <= 1.0


def test_real_classification_before_and_after(real):
    _, report = real
    for side, e in report["eyes"].items():
        b, a = e["defects"]["before"], e["defects"]["after"]
        assert b["in_zone_facial"] > 20 and b["defective"] >= 1
        assert "defective_list" in b and "pit" in e["defects"]["explanation"]["defective_layer"]
    horn = report["eyes"]["right"]["defects"]["explanation"]["other_shell_in_front_of_flagged_samples_mm"]
    assert horn["eyebrow"] > 20                                          # the '27 mm' layer at the right eyebrow IS the horn shell


def test_real_left_correspondence_is_clean_and_unrepaired_budget_is_not(real):
    out, report = real
    assert report["eyes"]["left"]["correspondence"]["flagged_total"] == 0
    assert report["eyes"]["right"]["correspondence"]["flagged_total"] <= 3
    # control: the SAME samples against the UNREPAIRED budget fail at the unchanged tolerances (73122918)
    from factory.dcc import relay_eye_boundary as E
    from factory.dcc import relay_eye_semantics as S
    from factory.qa import eye_boundary as QB
    from tools import relay_eye_boundary as T
    world = E.load_world(T.SOURCE, T.SOURCE_SHA, T.TARGET, T.TARGET_SHA, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)
    flagged = {}
    for side in ("left", "right"):
        r = S.analyze_semantics(world, side)
        items = [i for k in r["mapped"] for i in r["mapped"][k]] + list(r["curves_mapped"].values())
        arr = {k: np.concatenate([np.asarray(i["bud"][k]) for i in items]) for k in ("residual_mm", "normal_cos", "normal_cos_face", "layer_gap_mm")}
        flagged[side] = len(QB.check_correspondence(arr)[1]["bad_samples"])
    assert flagged["left"] >= 5 and flagged["right"] >= 20


def test_real_blink_contract_on_the_repaired_topology(real):
    _, report = real
    for side, e in report["eyes"].items():
        m = e["blink_contract"]["planned_with_splits"]["metrics"]
        assert m["lid_transfer_coverage"] >= 0.9999 and m["eyebrow_in_moving_set"] == 0 and m["unplanned_partial_count"] == 0
        assert e["blink_contract"]["planned_with_splits"]["problems"] == []
        assert e["blink_contract"]["naive_majority_plan"]["problems"]                     # the naive no-split plan still fails
        assert m["partial_count"] > 20 and len(e["cut_path"]["upper_lid_polygons_destination"]) >= 1


def test_real_hidden_arch_and_eye_centres_follow_the_frozen_rules(real):
    _, report = real
    for side, e in report["eyes"].items():
        assert e["hidden_arch"]["summary"]["min_margin_mm"] >= 0 and e["hidden_arch"]["summary"]["min_paint_clearance_mm"] >= 0
        assert not [p for p in e["problems"] if p.startswith("arch:")]
        for part in ("iris", "pupil"):
            c = e["eye_centres"][part]
            assert c["status"] in ("MEASURED", "UNMEASURED", "REFUSED")
            assert (c["centre_local_mm"] is not None) == (c["status"] == "MEASURED")          # no number unless observable
        pc = e["provisional_pivot_constraints"]
        assert pc["status"] == "PROVISIONAL" and pc["authoritative"] is False
    assert report["eyeball_pivot"]["authoritative"] is False


def test_real_run_records_the_frozen_parameters_hash_and_reports_the_accounting_table(real):
    out, report = real
    from factory.qa import eye_observability as QO
    from tools import relay_eye_topology as R
    assert report["frozen_parameters"]["sha256"] == QO.sha256_file(R.FROZEN) and report["frozen_parameters"]["verified_unchanged_at_end"] is True
    for side, e in report["eyes"].items():
        acct = e["correspondence_accounting"]
        for cls in ("eyebrow", "upper_lid", "aperture", "lid_upper_boundary", "lower_lid", "canthi", "controls_upper", "controls_lower"):
            row = acct[cls]
            assert row["requested"] == row["evaluated"] + row["missing"] and row["passed"] == row["evaluated"] - row["failed"]
        if sum(r["missing"] for r in acct.values()):                          # a missing sample is never silently dropped
            assert e["status"] == "FAIL" and any(p.startswith("accounting") for p in e["problems"])


def test_tool_has_no_unconditional_arch_filter_and_follows_the_declared_rule():
    from tools import relay_eye_topology as R
    src = open(R.__file__, encoding="utf-8").read()
    assert " or True" not in src
    assert "check_arch_declared" in src and "min_bridge_width_mm" in src


def _synthetic_fused_eye():
    import cv2
    from factory.dcc import relay_eye_boundary as E
    n, half, res = 720, 0.036, 1e-4
    g = (np.arange(n) + 0.5) * res * 1000 - half * 1000
    X, Y = np.meshgrid(g, g)

    def up(x):
        return 5.0 * (1 - (x / 14.0) ** 2) - 1.0 * np.exp(-(x / 3.5) ** 2)

    def lo(x):
        return -4.0 * (1 - (x / 14.0) ** 2)
    paint = (np.abs(X) <= 14) & (Y <= up(X)) & (Y >= lo(X))
    lid = (np.abs(X) <= 17.5) & (Y > up(X) - (np.abs(X) > 14) * 1.5) & (Y <= up(X) + 3.5) & ~paint
    img = np.empty((n, n, 3), np.float32)
    img[:] = (190, 140, 110)
    img[lid] = (10, 10, 15)
    img[paint] = (245, 245, 245)
    img[paint & (np.hypot(X - 1, Y) < 4.4)] = (50, 130, 180)
    img[(np.hypot(X - 1, Y - 1.6) < 3.4) & (Y <= up(X) + 0.6) & (Y >= lo(X))] = (10, 10, 15)
    img = cv2.GaussianBlur(img, (0, 0), 3.0) + np.random.default_rng(5).normal(0, 1.5, img.shape).astype(np.float32)
    chart = dict(rgb=img, valid=np.ones((n, n), bool), half=half, res=res, n=n)
    return chart, E.extract_generator(chart, None)


def test_declared_bridge_width_rule_changes_the_handling_of_the_same_span():
    from factory.dcc import relay_eye_topology_dest as DW
    from factory.qa import eye_topology as Q
    chart, gen = _synthetic_fused_eye()
    wide = DW.arch_upper_declared(gen, chart, 0.005)             # frozen rule: a >= 5 mm span is a pupil -> bridged
    strict = DW.arch_upper_declared(gen, chart, 0.020)           # flipped rule: nothing narrower than 20 mm is bridged -> measured
    assert wide["info"] and wide["info"][0]["mode"] == "C2-quintic" and wide["bridged"].any()
    assert strict["info"] and all(i["mode"] == "measured-edge" for i in strict["info"]) and not strict["arch_mask"].any()
    assert Q.check_arch_declared(wide["info"], 5.0) == [] and Q.check_arch_declared(strict["info"], 20.0) == []
    assert Q.check_arch_declared(wide["info"], 20.0) and Q.check_arch_declared(strict["info"], 5.0)           # each outcome fails the OTHER rule


def _arc_points(coverage_deg, cx=300.0, cy=300.0, a=80.0, b=70.0, n=400, noise=0.4, seed=3):
    rng = np.random.default_rng(seed)
    t = np.radians(np.linspace(-coverage_deg / 2, coverage_deg / 2, n))
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], 1) + rng.normal(0, noise, (n, 2))


def test_fit_diagnostics_measure_coverage_conditioning_and_bootstrap():
    from factory.dcc import relay_eye_observability as RO
    from factory.qa import eye_observability as QO
    from tools import relay_eye_topology as R
    params = json.load(open(R.FROZEN, encoding="utf-8"))["observability"]
    chart = dict(half=0.036, res=1e-4, n=720)
    ap = np.ones((720, 720), bool)
    full = RO.diagnostics(_arc_points(340), chart, ap, 0.1, params)
    short = RO.diagnostics(_arc_points(70), chart, ap, 0.1, params)
    assert full["coverage_fraction"] > 0.9 and full["singular_ratio"] > short["singular_ratio"]
    assert short["coverage_fraction"] < 0.3 and short["centre_sigma_mm"] > full["centre_sigma_mm"]
    st, why = QO.judge_fit(short, params, "iris")
    assert st in ("UNMEASURED", "REFUSED") and why


def test_real_opening_loop_shell_edit_and_accounting_groups(real):
    out, report = real
    for side, e in report["eyes"].items():
        op = e["opening"]
        assert op["boundary_loops_in_mesh"] == 1 and op["offset_mm"] == 0.0
        assert op["mesh_check"]["max_vertex_deviation_mm"] <= 0.001 and op["mesh_check"]["area_relative_difference"] <= 1e-6
        assert (out / op["polyline_file"]).exists() and (out / ("removed-triangles-%s.json" % side)).exists()
        inter = e["opening_interior_accounting"]
        assert set(inter) == {"sclera", "iris", "pupil"} and all(r["requested"] == r["evaluated"] for r in inter.values())
        assert e["eyeliner_band"]["inside_opening"] == 0 and e["eyeliner_band"]["without_destination_facial_surface"] == 0
    sh = report["shell_edit"]
    assert sh["report"]["existing_vertices_moved"] == 0 and sh["report"]["untouched_triangles_identical"]
    assert sh["final_mesh"]["other_shell"]["identical"] and sh["final_mesh"]["behind"]["identical"]
    for side, d in sh["depth_map_before_after"].items():
        assert d["max_abs_depth_difference_outside_touched_footprint_mm"] <= 1e-3 and d["pixels_with_different_coverage_outside_footprint"] == 0


def test_real_appearance_fidelity_has_no_failing_new_or_changed_triangle(real):
    out, report = real
    ap = report["appearance_fidelity"]
    assert ap["bound_delta_e"] == 25.0 and ap["problems"] == []
    for name in ("patch", "shell_split_triangles", "cap_triangles"):
        assert ap["groups"][name]["failed"] == 0 and ap["groups"][name]["max_median_delta_e"] <= 25.0
    assert ap["groups"]["patch"]["triangles"] > 1000 and ap["groups"]["reference_untouched_budget_in_zone"]["triangles"] > 100
