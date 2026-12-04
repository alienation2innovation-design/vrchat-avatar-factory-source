"""Neck-shoulders host detectors (opening order amendment A2): the control is a jittered-collar cylinder with two outgoing rings."""
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import neck_region as N


def _rings(V, F):
    loops = N.boundary_loops(F)
    return loops, [N.ring_report(V, lp, name=str(i)) for i, lp in enumerate(loops)]


def test_clean_collar_has_four_planar_clean_rings_and_they_are_named_from_the_mesh():
    V, F = N.synthetic_collar(rim_jitter_m=0.0)
    loops, reps = _rings(V, F)
    assert len(loops) == 4
    named = N.classify_rings(reps)
    assert set(named) >= {"input", "head", "shoulder-left", "shoulder-right"} and named["unclassified"] == []
    assert named["shoulder-left"]["centre"][0] > 0 > named["shoulder-right"]["centre"][0]
    assert named["head"]["centre"][2] > named["input"]["centre"][2]
    for r in reps:
        assert N.ring_problems(r) == [], r["name"]


def test_jittered_collar_rim_fires_the_zigzag_detector_and_only_on_the_head_ring():
    V, F = N.synthetic_collar(rim_jitter_m=0.0012)                    # +-1.2 mm alternating on the head rim: a ragged top edge
    _loops, reps = _rings(V, F)
    named = N.classify_rings(reps)
    head = N.ring_problems(named["head"])
    assert any("zigzag" in x for x in head), head
    assert named["head"]["zigzag"]["alternating_fraction"] > 0.9
    for key in ("input", "shoulder-left", "shoulder-right"):
        assert N.ring_problems(named[key]) == [], key


def test_jitter_below_the_limit_does_not_fire():
    V, F = N.synthetic_collar(rim_jitter_m=0.0002)
    named = N.classify_rings(_rings(V, F)[1])
    assert not any("zigzag" in x for x in N.ring_problems(named["head"]))


def test_detector_measures_the_amplitude_not_just_the_presence():
    for a in (0.0008, 0.0016):
        V, F = N.synthetic_collar(rim_jitter_m=a)
        head = N.classify_rings(_rings(V, F)[1])["head"]
        assert head["zigzag"]["radial_amp_max_mm"] == pytest.approx(a * 1000, rel=0.1)


def test_a_sharp_corner_in_a_ring_is_reported_as_a_corner():
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    sq = np.c_[np.cos(t), np.sin(t), 0 * t] * 0.05
    sq[:, 0] = np.clip(sq[:, 0], -0.03, 0.03)                         # squared-off rim: corners
    sq[:, 1] = np.clip(sq[:, 1], -0.03, 0.03)
    rep = N.ring_report(sq, list(range(len(sq))), name="clipped")
    assert rep["turn_deg"]["max"] > 20.0
    assert not N.ring_problems(N.ring_report(np.c_[np.cos(t), np.sin(t), 0 * t] * 0.05, list(range(64)), name="round"))


def test_a_fifth_ring_is_not_ignored():
    V, F = N.synthetic_collar()
    loops, reps = _rings(V, F)
    extra = dict(reps[0], name="extra", centre=[0.0, 0.0, 0.06])
    named = N.classify_rings(reps + [extra])
    assert len(named["unclassified"]) == 1


def test_a_pinched_boundary_is_refused_not_ringed():
    F = np.array([[0, 1, 2], [0, 3, 4]])                              # two triangles sharing only vertex 0
    with pytest.raises(N.RegionRingError):
        N.boundary_loops(F)


# ---------------------------------------------------------------------------------------------------------------- region extraction and the other host detectors
def _tube(radius_of_z, z0, z1, n=64, rows=60):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = np.linspace(z0, z1, rows + 1)
    V = np.array([[radius_of_z(z) * np.cos(t), radius_of_z(z) * np.sin(t), z] for z in zs for t in th])
    F = []
    for r in range(rows):
        for k in range(n):
            a, b, c, d = r * n + k, r * n + (k + 1) % n, (r + 1) * n + (k + 1) % n, (r + 1) * n + k
            F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, np.int64)


def test_extract_region_makes_exactly_the_four_declared_rings_on_the_control():
    V, F = N.synthetic_collar(rows=24, height=0.12)
    out = N.extract_region(V, F, girdle_z=0.03, shoulder_x=0.2, head_plane=([0, 0, 0.10], [0, 0, 1]))
    reps = [N.ring_report(out["vertices"], lp, name=str(k)) for k, lp in enumerate(out["loops"])]
    assert len(reps) == 4 and out["ledger"]["region_components"] == 1
    named = N.classify_rings(reps)
    assert abs(named["input"]["centre"][2] - 0.03) < 1e-9 and abs(named["head"]["centre"][2] - 0.10) < 1e-9
    assert named["input"]["planarity_mm"] < 1e-6 and named["head"]["planarity_mm"] < 1e-6


def test_narrowest_plane_finds_the_waist_of_an_hourglass_and_its_tilt():
    V, F = _tube(lambda z: 0.05 + 0.2 * (z - 0.5) ** 2, 0.2, 0.8)
    best = N.narrowest_plane(V, F, z_range=(0.4, 0.6), tilt_deg_range=(-20, 20), z_step=0.02, tilt_step_deg=10.0)["best"]
    assert abs(best["z_m"] - 0.5) <= 0.02 and best["tilt_deg"] == 0.0


def test_narrowest_plane_refuses_a_window_with_no_single_loop_plane():
    V, F = _tube(lambda z: 0.05, 0.2, 0.3)
    with pytest.raises(N.RegionRingError):
        N.narrowest_plane(V, F, z_range=(0.5, 0.6), tilt_deg_range=(0, 0))


def test_ring_source_distance_sees_a_ring_that_is_off_the_source_cut():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    src = np.c_[np.cos(t), np.sin(t), 0 * t] * 0.1
    ring = src[::5]
    assert N.ring_source_distance(ring, src)["max_mm"] < 1e-6
    assert N.ring_source_distance(ring * 1.01, src)["max_mm"] == pytest.approx(1.0, rel=0.05)


def test_a_corner_on_a_plane_intersection_is_a_composite_cut_corner_and_elsewhere_a_defect():
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    ring = np.c_[0.05 * np.cos(t), 0.05 * np.sin(t), 0 * t]
    ring[:, 0] = np.minimum(ring[:, 0], 0.03)                        # chord x = 0.03 on the circle: a corner where it meets the arc
    planes_here = [([0.03, 0, 0], [1, 0, 0]), ([0, 0, 0], [0, 0, 1])]
    planes_away = [([0.20, 0, 0], [1, 0, 0]), ([0, 0, 0], [0, 0, 1])]
    here = N.corner_vs_cut_planes(ring, planes_here, min_turn_deg=5)
    away = N.corner_vs_cut_planes(ring, planes_away, min_turn_deg=5)
    assert here and all(r["kind"] == "COMPOSITE_CUT_CORNER" for r in here)
    assert away and all(r["kind"] == "CONSTRUCTION_DEFECT" for r in away)
    assert N.corner_vs_cut_planes(np.c_[0.05 * np.cos(t), 0.05 * np.sin(t), 0 * t], planes_here, min_turn_deg=20) == []


def test_mirror_asymmetry_is_zero_for_a_symmetric_mesh_and_sees_a_3mm_shift():
    V, F = _tube(lambda z: 0.05, 0.0, 0.2, n=64, rows=40)
    assert N.mirror_asymmetry(V)["p95_mm"] < 1e-6
    W = V.copy()
    W[W[:, 0] > 0, 0] += 0.003
    assert N.mirror_asymmetry(W)["p95_mm"] > 2.0


def _export(tmp_path, z=0.5, name="ex.npz", shift=0.0):
    V, F = _tube(lambda zz: 0.1, z - 0.1, z, n=32, rows=4)
    V = V.copy()
    V[np.abs(V[:, 2] - z) < 1e-12, 0] += shift
    p = tmp_path / name
    np.savez(p, V=V, F=F.ravel().astype(np.int32), F_len=np.full(len(F), 3, np.int32))
    return p


def test_input_pin_is_a_detector_a_rebuilt_torso_or_a_changed_ring_invalidates_the_plan(tmp_path):
    import hashlib
    p = _export(tmp_path)
    pts, _ = N.input_ring_from_export(p, plane_z=0.5)
    pin = {"candidate_sha256": "a" * 64, "export_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "ring_sha256": N.ring_sha256(pts), "ring_vertices": len(pts)}
    assert N.input_pin_problems(pin, current_candidate_sha256="a" * 64, export_path=p, plane_z=0.5) == []
    assert any("re-read" in x for x in N.input_pin_problems(pin, current_candidate_sha256="b" * 64, export_path=p, plane_z=0.5))      # torso sent back and rebuilt
    q = _export(tmp_path, name="ex2.npz", shift=0.001)                                                                                    # same sha claimed, other bytes
    assert any("export on disk" in x for x in N.input_pin_problems(pin, current_candidate_sha256="a" * 64, export_path=q, plane_z=0.5))
    assert N.input_pin_problems({}, current_candidate_sha256="a" * 64)


def test_allocation_follows_the_neighbours_density_window():
    a = N.allocation_from_neighbour((20000, 35000), 0.5635, 0.3530)
    assert a["window"] == (round(20000 / 0.5635 * 0.3530), round(35000 / 0.5635 * 0.3530))
    assert a["window"][0] < a["target_tris"] < a["window"][1] and 0.003 < a["target_edge_m"] < 0.02


def test_resample_ring_is_even_and_stays_on_the_polyline():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ring = np.c_[0.1 * np.cos(t), 0.06 * np.sin(t), 0 * t]
    r = N.resample_ring(ring, 60)
    assert len(r) == 60
    e = np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1)
    assert e.max() / e.min() < 1.02
    assert N.ring_source_distance(r, ring)["max_mm"] < 1e-6


# ---------------------------------------------------------------------------------------------------------------------------- the region gate and its negative controls
LIMITS = {"reverse_p90_skin_mm": 2.0, "silhouette_p95_mm": 5.0, "iface_planar_mm": 1.0, "min_skin_targets": 500,
          "authored_seam_dihedral_p95_deg": 100.0, "authored_seam_dihedral_max_deg": 120.0}      # the control's side tubes leave the collar at 90 deg by construction; the frozen 30/60 apply to the real region


def _good():
    V, F = N.synthetic_collar(rows=24, n=64, height=0.12)
    lo = N.classify_rings([N.ring_report(V, lp, name=str(k)) for k, lp in enumerate(N.boundary_loops(F))])["input"]
    inp = V[np.asarray(lo["ids"])]
    return V, F, inp


def _measure(V, F, sv, sf, inp, window=None):
    return N.neck_metrics(V, F, sv, sf, allocation_window=window or (len(F) - 10, len(F) + 10), input_ring_points=inp)


def test_gate_passes_the_clean_control_and_every_row_has_a_negative_control():
    V, F, inp = _good()
    m = _measure(V, F, V, F, inp)
    assert N.neck_problems(m, LIMITS) == [], N.neck_problems(m, LIMITS)

    def fails(fragment, mm):
        probs = N.neck_problems(mm, LIMITS)
        assert any(fragment in x for x in probs), (fragment, probs)

    shifted = V + np.array([0.0, 0.006, 0.0])                                   # a 6 mm displaced candidate: coverage both ways, silhouette
    ms = _measure(shifted, F, V, F, inp)
    fails("source->candidate", ms)
    fails("candidate->source", ms)
    fails("silhouette", ms)
    jv, jf = N.synthetic_collar(rows=24, n=64, height=0.12, rim_jitter_m=0.0012)
    fails("zigzag", _measure(jv, jf, V, F, inp))                                 # the jittered head rim
    bad_window = _measure(V, F, V, F, inp, window=(10, 20))
    fails("triangle allocation", bad_window)
    asym = V.copy()
    asym[asym[:, 0] > 0.02, 0] += 0.004
    fails("symmetry", _measure(asym, F, V, F, inp))
    other = inp.copy()
    other[0, 0] += 0.001
    fails("input ring", _measure(V, F, V, F, other))
    two = np.vstack([F, F[:1] + 0])                                              # a doubled face: a non-manifold edge
    two = np.vstack([F, np.array([[F[0][0], F[0][1], F[5][2]]])])
    fails("non-manifold", _measure(V, two, V, F, inp))
    far = np.vstack([V, V[:3] + 0.5])                                            # a stray triangle far away: a second component
    sf2 = np.vstack([F, [[len(V), len(V) + 1, len(V) + 2]]])
    mm = _measure(far, sf2, V, F, inp)
    fails("stray geometry", mm)
    few = _measure(V, F, V, F[:40], inp)                                          # a source with too few measurable points
    fails("source points measured", few)
    ring_face = int(np.flatnonzero(np.isin(F, np.arange(64)).any(axis=1))[5])
    inner_vertex = next(int(x) for x in F[ring_face] if int(x) >= 64)                    # the row-1 vertex of a ring-adjacent face, pushed 5 cm: the strip folds sharply (topology intact)
    pushed = V.copy()
    pushed[inner_vertex] += np.array([0.0, 0.0, 0.05])
    fails("transition strip dihedral max", _measure(pushed, F, V, F, inp))
    holed = np.delete(F, 700, axis=0)                                           # a missing face in the middle: a fifth ring
    fails("rings: need exactly", _measure(V, holed, V, F, inp))


def test_missing_measurement_fails_closed():
    assert N.neck_problems({}, LIMITS)


def test_web_closure_reports_the_first_height_where_a_stub_merges_into_the_trunk(monkeypatch):
    seq = {}
    def fake(vertices, faces, centre, normal, min_points=20):
        z = round(float(centre[2]), 4)
        n = 3 if z < 1.2700 else 2 if z < 1.2770 else 1
        xs = {3: [-0.26, 0.0, 0.26], 2: [-0.26, 0.13], 1: [0.0]}[n]
        return [(0.01, np.array([x, 0.0, z])) for x in xs]
    monkeypatch.setattr(N, "_slice_loops", fake)
    V = np.zeros((3, 3))
    F = np.array([[0, 1, 2]])
    out = N.web_closure(V, F, girdle_z=1.266, search_m=0.02, step_m=0.0005)
    assert out["closures"][0]["side"] == "x>0" and abs(out["lowest_closure_above_girdle_mm"] - 4.0) < 0.6
    assert len(out["closures"]) == 2 and out["closures"][1]["side"] == "x<0"


def test_web_closure_is_none_when_the_stubs_never_merge(monkeypatch):
    monkeypatch.setattr(N, "_slice_loops", lambda *a, **k: [(0.01, np.array([-0.2, 0, 0])), (0.01, np.array([0.2, 0, 0]))])
    out = N.web_closure(np.zeros((3, 3)), np.array([[0, 1, 2]]), girdle_z=1.0, search_m=0.01)
    assert out["lowest_closure_above_girdle_mm"] is None and out["closures"] == []


# ------------------------------------------------------------------------------------------------------------------ R1: the ring rows measure the build, not the sculpt (lesson 202 on the ring rows)
def _grooved_source(n=900, radius=0.16, depth=0.007, width=0.014):
    """A torso-girdle-like ring: a circle with a V groove at the back midline (the spine) and one at the front (the sternum), at the source's own 1.2 mm sampling."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = np.full(n, radius)
    for centre in (np.pi / 2, -np.pi / 2):
        arc = radius * np.abs(((t - centre) + np.pi) % (2 * np.pi) - np.pi)
        r -= depth * np.maximum(0.0, 1.0 - arc / width)
    return np.c_[r * np.cos(t), r * np.sin(t), np.zeros(n)]


def test_a_ring_carried_exactly_from_a_grooved_source_is_red_by_the_old_rows_and_green_by_the_new():
    src = _grooved_source()
    ring = N.resample_ring(src, 240)
    rep = N.ring_report(ring, list(range(len(ring))), name="girdle")
    old = N.ring_problems(rep)                                         # the absolute definition: it measures the sculpt's grooves
    assert any("corner" in x or "zigzag" in x for x in old), old
    rep["excess"] = N.ring_excess(ring, src)
    assert rep["excess"]["turn_source_deg"] > 30 and rep["excess"]["zigzag_excess_mm"] < 0.05 and rep["excess"]["turn_excess_deg"] < 1.0
    assert N.ring_problems(rep) == []


def test_jitter_the_build_adds_to_a_grooved_ring_is_still_caught():
    src = _grooved_source()
    ring = N.resample_ring(src, 240)
    c = ring.mean(axis=0)
    radial = (ring - c) / np.linalg.norm(ring - c, axis=1)[:, None]
    jittered = ring + 0.0012 * np.where(np.arange(240) % 2 == 0, 1.0, -1.0)[:, None] * radial
    rep = N.ring_report(jittered, list(range(240)), name="girdle")
    rep["excess"] = N.ring_excess(jittered, src)
    assert rep["excess"]["zigzag_excess_mm"] > 0.5
    assert any("build-introduced zigzag" in x for x in N.ring_problems(rep))


def test_a_smoothed_ring_adds_nothing_and_a_ring_without_a_source_keeps_the_absolute_rows():
    src = _grooved_source()
    smooth = N.resample_ring(src, 240)
    for _ in range(6):
        smooth = 0.25 * np.roll(smooth, 1, 0) + 0.5 * smooth + 0.25 * np.roll(smooth, -1, 0)
    rep = N.ring_report(smooth, list(range(240)), name="girdle")
    rep["excess"] = N.ring_excess(smooth, src)
    assert N.ring_problems(rep) == []
    jv, jf = N.synthetic_collar(rim_jitter_m=0.0012)                  # no source cut to compare with: the absolute row still fires (the control of the first commit)
    head = N.classify_rings([N.ring_report(jv, lp, name=str(k)) for k, lp in enumerate(N.boundary_loops(jf))])["head"]
    assert any("zigzag" in x for x in N.ring_problems(head))


# ------------------------------------------------------------------------------------------------------------------ R3: the symmetry row measures what the BUILD adds (lesson: symmetry gates measured the sculpt, not the build)
def _lopsided_tube(shift_m):
    V, F = _tube(lambda z: 0.05, 0.0, 0.2, n=96, rows=40)
    V = V.copy()
    right = V[:, 0] > 0
    V[right, 0] += shift_m * (V[right, 0] / 0.05)                                  # the +x half bulges by shift_m: an asymmetric SOURCE
    return V, F


def test_a_faithful_copy_of_an_asymmetric_source_is_red_by_the_old_row_and_green_by_the_new():
    sv, sf = _lopsided_tube(0.006)
    old = N.mirror_asymmetry(sv)
    new = N.mirror_asymmetry_vs_source(sv, sf, sv, sf)
    assert old["p95_mm"] > N.SYMMETRY_P95_LIMIT_MM                                  # the sculpt's own 6 mm bulge fails the self-comparison
    assert new["p95_mm"] < 0.5 and new["judged_vertices"] > 1000                    # the build added nothing (0.5 mm is the sampling noise floor at 0.8 mm spacing)


def test_asymmetry_the_build_introduces_is_still_caught_and_a_symmetric_source_agrees_with_itself():
    sv, sf = _lopsided_tube(0.006)
    cv = sv.copy()
    cv[cv[:, 0] > 0, 0] += 0.004                                                    # the build pushes the +x half out another 4 mm
    assert N.mirror_asymmetry_vs_source(cv, sf, sv, sf)["p95_mm"] > N.SYMMETRY_P95_LIMIT_MM
    sym_v, sym_f = _lopsided_tube(0.0)
    new = N.mirror_asymmetry_vs_source(sym_v, sym_f, sym_v, sym_f)
    assert new["p95_mm"] < 0.5 and new["source_self_p95_mm"] < 1.0                   # symmetric in, symmetric out: both definitions agree there is nothing to report


def test_the_old_vertex_to_vertex_row_was_dominated_by_the_meshs_own_spacing():
    rng = np.random.default_rng(1)
    V, F = _tube(lambda z: 0.05, 0.0, 0.2, n=40, rows=10)                         # a coarse, perfectly symmetric surface
    V = V.copy()
    V[:, 2] += rng.normal(0, 0.002, len(V)) * (V[:, 0] > 0)                       # irregular vertex placement on one side only: still the same symmetric tube shape
    old = N.mirror_asymmetry(V)["p95_mm"]
    new = N.mirror_asymmetry_vs_source(V, F, V, F)["p95_mm"]
    assert old > 1.0 and new < 1.0 and new < old / 2                                # vertex spacing alone read as asymmetry


# ------------------------------------------------------------------------------------------------------------------ rev 2 R1: the grazing row (a cut plane must not run along the surface)
def test_grazing_fraction_is_one_when_the_surface_runs_along_the_plane_and_zero_when_it_crosses_it():
    plane = np.array([1.0, 0.0, 0.0])
    along = np.tile([0.99, 0.1, 0.0], (50, 1))                      # surface normal parallel to the plane normal: the plane runs ALONG the surface
    across = np.tile([0.0, 0.7, 0.7], (50, 1))                      # the surface stands across the plane
    assert N.grazing_fraction(along, plane)["fraction"] == 1.0
    assert N.grazing_fraction(across, plane)["fraction"] == 0.0


def test_the_ns2_shoulder_rings_fail_the_grazing_row_and_the_head_ring_passes():
    import json
    fx = json.loads((Path(__file__).resolve().parents[2] / "fixtures/neck/ns2-ring-surface-normals.json").read_text("utf-8"))["rings"]
    for nm in ("shoulder-left", "shoulder-right"):
        g = N.grazing_fraction(np.asarray(fx[nm]["surface_normals"]), fx[nm]["plane_normal"])
        assert g["fraction"] > N.GRAZING_LIMIT_FRACTION, nm          # 22 % and 20 % at 40 deg
        assert g["fraction_at_15_deg"] == 0.0 and g["max_angle_to_plane_normal_deg"] < 30   # the order's literal 15 deg could not fail them: the reason the row uses 40
    assert N.grazing_fraction(np.asarray(fx["head"]["surface_normals"]), fx["head"]["plane_normal"])["fraction"] <= N.GRAZING_LIMIT_FRACTION


def test_the_gate_refuses_a_ring_set_whose_grazing_was_not_measured_or_is_too_high():
    V, F, inp = _good()
    m = _measure(V, F, V, F, inp)
    assert not any("grazes" in x for x in N.neck_problems(m, LIMITS))
    bad = dict(m, grazing={**m["grazing"], "shoulder-left": {**m["grazing"]["shoulder-left"], "fraction": 0.22}})
    assert any("shoulder-left" in x and "grazes" in x for x in N.neck_problems(bad, LIMITS))
    assert any("grazing" in x for x in N.neck_problems(dict(m, grazing=None), LIMITS))


def test_arm_axis_finds_the_axis_of_a_tilted_tube():
    ax = np.array([0.7, 0.0, -0.7]); ax /= np.linalg.norm(ax)
    u = np.cross(ax, [0, 1, 0]); u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rows = np.arange(0.0, 0.5, 0.01)
    V = np.array([r * ax + 0.04 * (np.cos(t) * u + np.sin(t) * w) + [0.2, 0, 1.3] for r in rows for t in th])
    F = []
    for i in range(len(rows) - 1):
        for k in range(48):
            a, b, c, d = i * 48 + k, i * 48 + (k + 1) % 48, (i + 1) * 48 + (k + 1) % 48, (i + 1) * 48 + k
            F += [[a, b, c], [a, c, d]]
    out = N.arm_axis(V, np.asarray(F), near_point=np.array([0.2, 0, 1.3]) + 0.05 * ax, outward=[1, 0, 0], band_m=(0.02, 0.2))
    got = np.asarray(out["axis"])
    assert abs(float(got @ ax)) > 0.999 and out["fit_residual_max_mm"] < 1.0


def test_the_ns3_shoulder_rings_pass_the_grazing_row_at_40_degrees_and_ns2_fails_it():
    import json
    root = Path(__file__).resolve().parents[2] / "fixtures/neck"
    ns3 = json.loads((root / "ns3-ring-surface-normals.json").read_text("utf-8"))["rings"]
    ns2 = json.loads((root / "ns2-ring-surface-normals.json").read_text("utf-8"))["rings"]
    assert N.GRAZING_ANGLE_DEG == 40.0                                       # overnight order A1: 15 deg in rev 2 passed the negative control it had to fail
    for nm in ("shoulder-left", "shoulder-right"):
        assert N.grazing_fraction(np.asarray(ns3[nm]["surface_normals"]), ns3[nm]["plane_normal"])["fraction"] <= N.GRAZING_LIMIT_FRACTION, nm       # the positive control: 0 % / 0 %
        assert N.grazing_fraction(np.asarray(ns2[nm]["surface_normals"]), ns2[nm]["plane_normal"])["fraction"] > N.GRAZING_LIMIT_FRACTION, nm       # the negative control: 22 % / 20 %
