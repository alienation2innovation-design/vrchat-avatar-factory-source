"""c007 seam order rev 3: the strip ratio repair (R2), the groove-aware ring phase (R3), the tail ring ratio flips (R4), the whole-torso bake continuity detector (R1)."""
import numpy as np

from factory.avatar import c007_seamless as C

H = 0.0063


def flat_grid(n=14, spacing=0.005):
    """A flat triangulated sheet in the z=0 plane; the lower half is EXPOSED, the upper half authored (so the transition strip runs through the middle)."""
    pts = np.array([[i * spacing, j * spacing, 0.0] for j in range(n) for i in range(n)])
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            faces += [[a, b, d], [a, d, c]]
    zones = np.array([C.EXPOSED_ZONE if (k // n) < n // 2 else "AUTHORED" for k in range(n * n)], object)
    return pts, np.array(faces, np.int64), zones


def test_strip_ratio_repair_takes_a_sliver_edge_out_of_the_transition_strip():
    pts, faces, zones = flat_grid()
    n = 14
    # drag one interior vertex of the strip within 0.8 mm of its right neighbour: its edges now run 0.8 .. 5 mm
    v = (n // 2) * n + 6
    pts = pts.copy()
    pts[v] = pts[v + 1] + np.array([-0.0008, 0.0, 0.0])
    before = C.strip_vertex_ratios(pts, faces, np.array([all(zones[t] != C.EXPOSED_ZONE) for t in faces]))
    assert before["max"] > 4.0
    out = C.repair_strip_vertex_ratio(pts, faces, zones, project=lambda q: np.c_[np.asarray(q)[:, :2], np.zeros(len(q))])
    rep = out["report"]
    assert rep["ratio_after"] <= 4.0, rep
    assert rep["offenders_after"] == 0
    # nothing that survived moved: a kept vertex sits exactly where it started; a split vertex descends from one that did
    kept = out["kept_vertex_ids"]
    assert out["report"]["flips"] + out["report"]["collapses"] + out["report"]["splits"] > 0
    moved = [i for i, k in enumerate(kept) if i < len(pts) and k == i and not np.allclose(out["vertices"][i], pts[k])]
    assert moved == [] or out["report"]["collapses"] > 0      # indices shift after a collapse; positions are checked below
    assert len({tuple(np.round(p, 9)) for p in out["vertices"]} - {tuple(np.round(p, 9)) for p in pts}) <= out["report"]["splits"]


def test_strip_ratio_repair_on_a_clean_sheet_changes_nothing():
    pts, faces, zones = flat_grid()
    out = C.repair_strip_vertex_ratio(pts, faces, zones)
    assert out["report"]["flips"] == 0 and out["report"]["collapses"] == 0 and out["report"]["splits"] == 0
    assert np.array_equal(out["vertices"], pts) and len(out["faces"]) == len(faces)


def groove_cylinder(n_around=180, rows=40, row_h=0.0025, radius=0.12, depth=0.012, width=0.012):
    """A cylinder with a V groove running up its length at angle 0: the sculpt's spine groove."""
    pts, faces = [], []
    for k in range(rows):
        z = k * row_h
        for i in range(n_around):
            a = 2 * np.pi * i / n_around
            arc = radius * ((a + np.pi) % (2 * np.pi) - np.pi)
            r = radius - depth * max(0.0, 1.0 - abs(arc) / width)
            pts.append([r * np.cos(a), r * np.sin(a), z])
    for k in range(rows - 1):
        for i in range(n_around):
            a, b = k * n_around + i, k * n_around + (i + 1) % n_around
            c, d = (k + 1) * n_around + i, (k + 1) * n_around + (i + 1) % n_around
            faces += [[a, b, d], [a, d, c]]
    return np.array(pts), np.array(faces, np.int64)


def test_ring_phase_scan_keeps_the_phase_with_the_gentlest_row_across_a_groove():
    from factory.avatar import c5_derive as D
    from factory.avatar import region_derive as RD
    v, f = groove_cylinder()
    zt = 0.0475
    v1, f1, _i, _r, _rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0, 0, zt], normal=[0, 0, 1.0], keep="neg", snap_epsilon_m=0.0)
    surf = D.SourceSurface(v, f)
    zone = np.array([C.EXPOSED_ZONE] * len(f1), object)
    out = C.clean_interface_ring(v1, f1, zone, plane_z=zt, keep="neg", spacing_m=0.7 * H, row_h_m=0.7 * H, project=lambda q: surf.closest(np.asarray(q, float), k=24)[0],
                                 phases=(0.0, 0.25, 0.5, 0.75))
    tried = [t for t in out["report"]["phases_tried"] if "dihedral_max_deg" in t]
    assert len(tried) >= 2
    chosen = out["report"]["phase"]
    best = min(t["dihedral_max_deg"] for t in tried if t["clean"])
    assert [t["dihedral_max_deg"] for t in tried if t["phase"] == chosen][0] == best


def test_face_ratio_flip_replaces_a_thin_diagonal_and_leaves_vertices_alone():
    # a rectangle: either diagonal leaves thin triangles, so nothing may be flipped just to move the problem
    pts = np.array([[0, 0, 0], [0.020, 0, 0], [0.020, 0.0035, 0], [0, 0.0035, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    assert C.flip_edges_to_reduce_face_ratio(pts, faces, np.ones(2, bool), ratio_limit=4.0)["flips"] == 0
    # a kite whose short diagonal is the shared edge: the long diagonal gives two fair triangles
    k = np.array([[0, 0, 0], [0.004, -0.0005, 0], [0.008, 0, 0], [0.004, 0.0005, 0]], float)
    kf = np.array([[0, 1, 3], [1, 2, 3]], np.int64)

    def worst(tris):
        r = []
        for t in tris:
            e = [np.linalg.norm(k[t[i]] - k[t[(i + 1) % 3]]) for i in range(3)]
            r.append(max(e) / min(e))
        return max(r)

    assert worst(kf) > 4.0
    out = C.flip_edges_to_reduce_face_ratio(k, kf, np.ones(2, bool), ratio_limit=4.0)
    assert out["flips"] == 1 and worst(out["faces"]) <= 4.0
    not_flippable = C.flip_edges_to_reduce_face_ratio(k, kf, np.array([True, False]), ratio_limit=4.0)
    assert not_flippable["flips"] == 0 and np.array_equal(not_flippable["faces"], kf)


def two_triangle_sheet(step_deg):
    """A flat quad of two triangles on a 4x4 texel map; the map is neutral on one side of the shared edge and tilted by `step_deg` on the other."""
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.1], [0.9, 0.9], [0.1, 0.9]], float)
    res = 64
    img = np.zeros((res, res, 3))
    img[...] = [0.5, 0.5, 1.0]
    t = np.radians(step_deg)
    tilted = [0.5 + 0.5 * np.sin(t), 0.5, 0.5 + 0.5 * np.cos(t)]
    for y in range(res):
        for x in range(res):
            if x > (res - 1) * 0.5 and (1.0 - y / (res - 1)) < x / (res - 1):        # the lower-right triangle's half of the map
                img[y, x] = tilted
    return v, f, uv, img


def test_normal_map_discontinuity_flags_a_step_and_passes_a_smooth_map():
    v, f, uv, img = two_triangle_sheet(25.0)
    r = C.normal_map_discontinuity(v, f, uv, img)
    assert r["edges_evaluated"] == 1 and r["edges_over_limit"] == 1 and r["max_step_deg"] > 10.0 and r["problems"]
    v, f, uv, img = two_triangle_sheet(0.0)
    r = C.normal_map_discontinuity(v, f, uv, img)
    assert r["edges_evaluated"] == 1 and r["edges_over_limit"] == 0 and r["problems"] == []


def test_normal_map_discontinuity_skips_uv_seams_and_creases():
    v, f, uv, img = two_triangle_sheet(25.0)
    seam = uv.copy()
    seam[3:] += 0.0
    seam[[3, 4]] += 0.2                                        # the second triangle's shared-edge corners sit elsewhere on the map: a UV seam
    assert C.normal_map_discontinuity(v, f, seam, img)["edges_evaluated"] == 0
    folded = v.copy()
    folded[3] = [0, 1, 1.5]                                    # a sharp fold along the shared edge: a geometry crease, so its two sides legitimately differ
    assert C.normal_map_discontinuity(folded, f, uv, img)["edges_evaluated"] == 0


def test_bake_at_assembly_region_gates_drop_the_bake_rows_and_assembly_gets_them():
    from factory.avatar import build_order as B
    from factory.avatar import c5_compat
    assert any(x.startswith("bake:") for x in c5_compat.torso_problems({}))
    assert not any(x.startswith("bake:") for x in c5_compat.torso_problems({}, bake_gates=False))
    ok = {"invalid_normal_fraction": 0.0, "wrap_bound_reached_fraction": 1.0, "normal_map_step": {"edges_over_limit": 0, "max_step_deg": 4.0}}
    assert B.assembly_bake_problems(ok) == []
    per_region = {**ok, "normal_map_step": {"edges_over_limit": 69, "max_step_deg": 32.8}}      # seam8's single-region bake
    assert any("69 edges" in x for x in B.assembly_bake_problems(per_region))
    assert B.assembly_bake_problems({**ok, "normal_map_step": None})                          # unmeasured is not a pass
    assert "normal_map_step" in B.ASSEMBLY_GATE_ROWS and B.NORMAL_MAP_STEP_LIMIT_DEG == 10.0


def test_region_board_has_no_baked_normal_row_and_the_prompt_says_so():
    from factory.avatar import torso_board as TB
    from factory.supervisor import torso_job
    assert [m for m, _ in TB.ROWS] == ["source", "cand_geo"] and TB.RELIEF_ROW == "cand_normal"
    prompt = torso_job.prescreen_prompt(["a.png"])
    assert "TWO identical-camera rows" in prompt and "no baked normal map" in prompt and "THREE" not in prompt
