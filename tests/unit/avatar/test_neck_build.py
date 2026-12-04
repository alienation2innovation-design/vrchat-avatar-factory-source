"""Neck-shoulders host construction pieces (opening order A2/M8): each helper has a synthetic case where it acts and one where it must not."""
import numpy as np

from factory.avatar import neck_build as NB
from factory.avatar import neck_region as N


def _ring(n=240, radius=0.06, jitter=0.0, z=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = radius + jitter * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)]


def test_planned_ring_removes_a_zigzag_and_stays_close_to_the_raw_cut():
    raw = _ring(jitter=0.0009)
    pts, drift = NB.planned_ring(raw, np.array([0.0, 0.0, 1.0]), 60, zigzag_limit_mm=0.3)
    rep = N.ring_report(pts, list(range(len(pts))))
    assert rep["zigzag"]["amp_max_mm"] <= 0.3 and rep["planarity_mm"] < 1e-9 and len(pts) == 60
    assert drift["max_mm"] < 1.5                                       # a low-pass of a 0.9 mm zigzag moves the ring by less than the zigzag


def test_planned_ring_leaves_a_clean_ring_alone():
    raw = _ring(jitter=0.0)
    pts, drift = NB.planned_ring(raw, np.array([0.0, 0.0, 1.0]), 60)
    assert drift["max_mm"] < 1e-6


def test_ring_strip_joins_two_loops_of_different_counts_without_gaps():
    n = np.array([0.0, 0.0, 1.0])
    outer = _ring(250, 0.06, z=0.0)
    inner = _ring(120, 0.06, z=-0.003)
    oo, io, tris = NB.ring_strip(outer, inner, n)
    assert len(tris) == 250 + 120
    V = np.vstack([outer, inner])
    F = np.array([[(oo[i % 250] if k == "a" else 250 + io[i % 120]) for k, i in t] for t in tris])
    ec = {}
    for a, b, c in F:
        for x, y in ((a, b), (b, c), (c, a)):
            ec[(min(x, y), max(x, y))] = ec.get((min(x, y), max(x, y)), 0) + 1
    boundary = [e for e, c in ec.items() if c == 1]
    assert len(boundary) == 250 + 120 and max(ec.values()) == 2        # exactly the two rings are open, every other edge is shared by two triangles


def test_weld_near_merges_a_ring_vertex_with_its_neighbour_and_never_two_ring_vertices():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1.00001, 0, 0], [1, 1, 0]], float)
    F = np.array([[0, 1, 2], [3, 4, 2]])
    v, f, remap, merged = NB.weld_near(V, F, protected={1}, tol_m=1e-4)
    assert merged == 1 and remap[3] == remap[1]
    assert any(np.allclose(p, [1, 0, 0]) for p in v)                    # the protected vertex kept its position
    _v, _f, _r, merged2 = NB.weld_near(V, F, protected={1, 3}, tol_m=1e-4)
    assert merged2 == 0                                                 # two ring vertices are never merged


def test_flip_for_ratio_lowers_the_worst_ratio_and_never_makes_a_non_manifold_edge():
    V = np.array([[0, 0, 0], [0.2, 0, 0], [0.1, 5, 0], [0.1, -5, 0]], float)                # two slivers sharing a short edge; the long diagonal c-d makes two fat triangles
    F = np.array([[0, 1, 2], [1, 0, 3]])
    def worst(T):
        r = []
        for t in T:
            e = [np.linalg.norm(V[t[i]] - V[t[(i + 1) % 3]]) for i in range(3)]
            r.append(max(e) / min(e))
        return max(r)
    T, flips = NB.flip_for_ratio(V, F, [True, True])
    assert flips == 1 and worst(T) < worst(F)
    again, flips2 = NB.flip_for_ratio(V, T, [True, True])
    assert flips2 == 0                                                  # already better: a second pass changes nothing
    _same, none = NB.flip_for_ratio(V, F, [False, True])
    assert none == 0                                                    # only strip faces are flippable


# ------------------------------------------------------------------------------------------------------------------------------------ R2: the ring-to-interior strip is a matched-count loft
def _ratio_max(V, F):
    tri = V[F]
    L = np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=1)
    return float((L.max(axis=1) / np.maximum(L.min(axis=1), 1e-12)).max())


def _ring_at(n, z, r=0.05):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)]


def test_the_old_arclength_strip_between_mismatched_counts_is_red_and_the_loft_is_green():
    normal = np.array([0.0, 0.0, 1.0])
    outer = _ring_at(64, 0.0)
    mism = _ring_at(12, -0.0025)                                       # an interior row decimated to a different count, 2.5 mm below the ring
    oo, io, tris = NB.ring_strip(outer, mism, normal)
    V = np.vstack([outer, mism])
    F = np.array([[(oo[i % 64] if k == "a" else 64 + io[i % 12]) for k, i in t] for t in tris])
    assert _ratio_max(V, F) > 4.0                                      # red on the old strip
    inner = _ring_at(64, -0.0025)                                      # the loft's row: the same count by construction (locked vertices)
    lf = NB.matched_loft(outer, inner, normal, K=1)
    rows = lf["rows"]
    ids = [np.arange(64), 64 + np.arange(64)]
    F2 = NB.loft_faces(rows, ids)
    V2 = np.vstack(rows)
    assert len(F2) == 2 * 64 and _ratio_max(V2, F2) <= 4.0             # green on the loft
    assert abs(lf["pairing_rms_mm"] - 2.5) < 1e-6                       # every vertex is paired with the one directly beneath it: the pairing distance is the span


def test_matched_loft_refuses_unequal_counts_and_aligns_a_rotated_row():
    outer = _ring_at(64, 0.0)
    try:
        NB.matched_loft(outer, _ring_at(40, -0.003), [0, 0, 1], K=1)
        raise AssertionError("unequal counts must be refused")
    except ValueError:
        pass
    inner = np.roll(_ring_at(64, -0.003), 7, axis=0)[::-1]            # rotated and reversed: the loft must still pair each vertex with the one beneath it
    assert abs(NB.matched_loft(outer, inner, [0, 0, 1], K=1)["pairing_rms_mm"] - 3.0) < 1e-6


def test_loft_row_count_is_capped_by_the_ratio_limit_and_says_so():
    tight = NB.loft_rows(0.0025, 0.0069, 0.0069)                       # the armpit-web span: 2.5 mm under 6.9 mm edges
    assert tight["K"] == 1 and tight["limited_by_ratio"] and tight["wanted_by_order"] == 5
    roomy = NB.loft_rows(0.05, 0.0069, 0.0069)
    assert roomy["K"] == 7 and not roomy["limited_by_ratio"]


def test_collapse_boundary_to_locks_keeps_exactly_the_locked_boundary_vertices():
    from factory.avatar import c5_derive as D
    n = 120
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.vstack([np.c_[0.05 * np.cos(t), 0.05 * np.sin(t), np.zeros(n)], [[0, 0, 0]]])
    F = np.array([[i, (i + 1) % n, n] for i in range(n)], np.int64)   # a fan: every boundary vertex touches the centre
    lock = np.zeros(len(V), bool)
    lock[NB.even_lock_indices(V[:n], 40)] = True
    f2, left, collapses = NB.collapse_boundary_to_locks(V, F, lock)
    loops = D.boundary_loops_tri(f2)
    assert len(loops) == 1 and len(loops[0]) == 40 and left == [] and collapses == 80


# ------------------------------------------------------------------------------------------------------------------------------------ rev 2 R2: decimate first, then cut the rings and loft
def _jittered_collar_case():
    V, F = N.synthetic_collar(rows=24, n=96, height=0.12, rim_jitter_m=0.0012)
    loops = N.boundary_loops(F)
    named = N.classify_rings([N.ring_report(V, lp, name=str(k)) for k, lp in enumerate(loops)])
    inp = V[np.asarray(named["input"]["ids"])]
    sh = [(named[nm]["centre"], [1.0 if named[nm]["centre"][0] > 0 else -1.0, 0, 0]) for nm in ("shoulder-left", "shoulder-right")]
    head = (named["head"]["centre"], [0, 0, 1.0])
    extract = lambda v, f, off: N.extract_region_planes(v, f, girdle_z=0.0, shoulder_planes=sh, head_plane=head, offsets=off, snap_epsilon_m=0.0008)
    alloc = {"target_tris": 1400, "target_edge_m": 0.006, "window": (1000, 4000)}
    return V, F, loops, inp, extract, alloc


def test_decimate_first_keeps_every_ring_matched_to_its_first_row_and_is_manifold_with_four_rings():
    V, F, loops, inp, extract, alloc = _jittered_collar_case()
    b = NB.build_candidate(V, F, loops, big=(V, F), extract=extract, input_ring_points=inp, allocation=alloc, k_rows=5, inner_offsets={"input": 0.0025, "shoulder": 0.0025, "head": 0.005}, match_input=True)
    rows = b["report"]["rows"]
    for nm in ("head", "shoulder-left", "shoulder-right"):
        assert rows[nm]["method"] == "matched loft" and rows[nm]["ring_vertices"] == rows[nm]["first_row_vertices"], nm      # the ring keeps the decimated row's count
    assert rows["input"]["method"] == "graded rows along the surface" and rows["input"]["ring_vertices"] == len(inp)          # the torso's 96 vertices are kept as they are
    m = N.neck_metrics(b["vertices"], b["faces"], V, F, allocation_window=(1000, 4000), input_ring_points=inp)
    assert m["non_manifold_edges"] == 0 and m["connected_components"] == 1 and m["ring_error"] is None and set(m["rings"]) >= set(N.DECLARED_RINGS)
    assert m["input_ring_vs_torso"]["max_mm"] < 1e-6 and m["input_ring_vs_torso"]["vertex_count_equal"]


def test_cut_first_loses_the_input_ring_match_that_decimate_first_keeps():
    V, F, loops, inp, extract, alloc = _jittered_collar_case()
    df = NB.build_candidate(V, F, loops, big=(V, F), extract=extract, input_ring_points=inp, allocation=alloc, k_rows=5, inner_offsets={"input": 0.0025, "shoulder": 0.0025, "head": 0.005}, match_input=True)
    cf = NB.build_candidate_cut_first(V, F, loops, master=(V, F), params={"girdle_z": 0.0, "shoulder_x": 0.056, "head_plane": ([0, 0, 0.12], [0, 0, 1.0]), "window_z": (None, None)}, input_ring_points=inp, allocation=alloc)
    assert cf["report"]["strips"]["input"]["method"].startswith("arclength (fallback")                      # cut first: the input row's count differs from the torso ring, the mismatched strip
    assert df["report"]["rows"]["input"]["ring_vertices"] == len(inp) and "fallback" not in df["report"]["rows"]["input"]["method"]            # decimate first: the torso ring is kept whole and joined by rows (the exact-count thinning is tested on its own)


def test_graded_rows_run_from_the_fixed_ring_to_the_row_by_the_count_schedule():
    from factory.avatar import region_retopo
    ring, row = _ring_at(96, 0.0), _ring_at(60, -0.0025)
    sched = region_retopo.count_schedule(96, 60, max_step_ratio=1.45, hold=0)
    g = NB.graded_rows(ring, row, np.array([0.0, 0.0, 1.0]), sched)
    assert [len(r) for r in g["rows"]] == sched and np.allclose(g["rows"][0], ring[g["ring_order"]]) and np.allclose(g["rows"][-1], row[g["inner_order"]])
    ids = [np.arange(len(r)) + 1000 * j for j, r in enumerate(g["rows"])]
    F = NB.graded_faces(g["rows"], ids, g["fractions"])
    ec = {}
    for a, b2, c in F:
        for x, y in ((a, b2), (b2, c), (c, a)):
            ec[(min(x, y), max(x, y))] = ec.get((min(x, y), max(x, y)), 0) + 1
    assert max(ec.values()) == 2 and sum(1 for v in ec.values() if v == 1) == 96 + 60        # watertight between the two loops: only the ring and the row stay open


# ------------------------------------------------------------------------------------------------------------------------------------ overnight A3: the first row carries exactly the ring's count; the spine groove is checked
def _fan(n, r=0.05):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.zeros(n)], [[0, 0, 0]]])
    F = np.array([[i, (i + 1) % n, n] for i in range(n)], np.int64)
    return V, F


def test_match_row_count_thins_a_long_row_to_exactly_n_without_moving_a_kept_vertex():
    from factory.avatar import c5_derive as D
    V, F = _fan(120)
    v2, f2, row, rep = NB.match_row_count(V, F, np.arange(120), 100)
    assert rep["after"] == 100 and len(row) == 100 and len(D.boundary_loops_tri(f2)[0]) == 100
    assert np.allclose(v2[row], V[row])                                                  # every kept row vertex is where it was: nothing slid


def test_match_row_count_grows_a_short_row_by_splitting_boundary_edges():
    V, F = _fan(60)
    v2, f2, row, rep = NB.match_row_count(V, F, np.arange(60), 90)
    assert rep["after"] == 90 and rep["splits"] > 0
    assert np.allclose(np.hypot(v2[row][:, 0], v2[row][:, 1]) / 0.05, 1.0, atol=0.05)        # new vertices sit on the chord of the old edge: on the cut


def test_groove_deviation_is_zero_for_a_faithful_copy_and_sees_a_build_introduced_bump():
    n = 41
    g = np.linspace(-0.04, 0.04, n)
    X, Z = np.meshgrid(g, np.linspace(1.26, 1.5, 25))
    V = np.c_[X.ravel(), np.full(X.size, 0.1), Z.ravel()]
    F = []
    for r in range(24):
        for c in range(n - 1):
            a, b = r * n + c, r * n + c + 1
            F += [[a, b, (r + 1) * n + c + 1], [a, (r + 1) * n + c + 1, (r + 1) * n + c]]
    F = np.asarray(F)
    assert N.groove_deviation(V, F, V, F)["max_mm"] < 0.1
    bumped = V.copy()
    bumped[np.abs(bumped[:, 0]) < 0.004, 1] += 0.0012                                   # the build lifts the groove 1.2 mm
    d = N.groove_deviation(bumped, F, V, F)
    assert d["max_mm"] > 0.5 and d["samples"] > 100
