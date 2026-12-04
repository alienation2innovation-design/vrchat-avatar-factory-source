"""c007 rev 7 O2-O4: `orient_sheet`, the `sheet_orientation` detector and its controls (synthetic open tubes)."""
from __future__ import annotations

import numpy as np
import pytest

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D


def tube(radius=0.1, height=0.3, n_around=48, n_up=20, centre=(0.0, 0.0), z0=0.0):
    """Open cylinder, wound so the normals point OUTWARD."""
    ang = np.linspace(0.0, 2.0 * np.pi, n_around, endpoint=False)
    zs = np.linspace(z0, z0 + height, n_up)
    v = np.array([[centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a), z] for z in zs for a in ang])
    f = []
    for j in range(n_up - 1):
        for i in range(n_around):
            a, b = j * n_around + i, j * n_around + (i + 1) % n_around
            c, d = a + n_around, b + n_around
            f.append([a, b, d]); f.append([a, d, c])
    return v, np.asarray(f, np.int64)


def join(*parts):
    vs, fs, base = [], [], 0
    for v, f in parts:
        vs.append(v); fs.append(f + base); base += len(v)
    return np.vstack(vs), np.vstack(fs)


def flip_patch(v, f, *, z_lo, z_hi, angle_lo, angle_hi):
    c = v[f].mean(axis=1)
    ang = np.arctan2(c[:, 1], c[:, 0])
    m = (c[:, 2] >= z_lo) & (c[:, 2] <= z_hi) & (ang >= angle_lo) & (ang <= angle_hi)
    g = f.copy()
    g[m] = g[m][:, ::-1]
    return g, m


def radial_change(before, after):
    return C.offset_radial_change_m(before, after)


def test_the_tube_is_clean_and_the_report_counts_nothing():
    v, f = tube()
    r = C.sheet_orientation_report(v, f)
    assert (r["faces_disagreeing"], r["same_direction_edges"], r["components"]) == (0, 0, 1)
    assert r["per_component"][0]["outward_fraction"] > 0.99
    assert C.sheet_orientation_problems(r) == []


def test_one_flipped_patch_fires_before_and_passes_after_and_the_offset_moves_every_vertex_inward():
    v, f = tube()
    bad, mask = flip_patch(v, f, z_lo=0.10, z_hi=0.20, angle_lo=0.0, angle_hi=0.8)
    assert mask.sum() > 20
    before = C.sheet_orientation_report(v, bad)
    assert before["faces_disagreeing"] == int(mask.sum()) and before["disagreeing_patches"] == 1
    assert C.sheet_orientation_problems(before)
    ls = D.boundary_loops_tri(bad)
    zs = [float(v[np.asarray(lp), 2].mean()) for lp in ls]
    hem, hip = ls[int(np.argmin(zs))], [ls[int(np.argmax(zs))]]

    # the offset refuses an unoriented sheet (the detector is the gate, not a hope)
    with pytest.raises(RuntimeError, match="not oriented"):
        C.offset_cloth_sheet(v, bad, hem_loop=hem, hip_loops=hip, t_mm=3.0, iterations=0, feather_rings=3, radial_only=True)

    out = C.orient_sheet(v, bad)
    assert out["report"]["faces_reversed_for_consistent_winding"] == int(mask.sum())
    assert out["report"]["problems_after"] == []
    assert C.sheet_orientation_report(v, out["faces"])["faces_disagreeing"] == 0
    assert np.array_equal(np.sort(out["faces"], axis=1), np.sort(f, axis=1))     # same triangles, only winding changed
    moved = C.offset_cloth_sheet(v, out["faces"], hem_loop=hem, hip_loops=hip, t_mm=3.0, iterations=0, feather_rings=3, radial_only=True)
    change = radial_change(v, moved["vertices"])
    assert change.max() <= 1e-9, "every vertex moves inward or not at all"
    assert change.min() < -2.9e-3


def test_two_components_are_oriented_and_reported_separately():
    a = tube(centre=(-0.4, 0.0))
    b = tube(centre=(0.4, 0.0))
    v, f = join(a, b)
    bad2 = f.copy()                                                                    # flip a half-belt on the second tube only
    n_a = len(a[1])
    c = v[f[n_a:]].mean(axis=1)
    belt = (c[:, 2] > 0.1) & (c[:, 2] < 0.2) & (np.arctan2(c[:, 1], c[:, 0] - 0.4) > 0.0)
    sub = bad2[n_a:].copy(); sub[belt] = sub[belt][:, ::-1]; bad2[n_a:] = sub
    out = C.orient_sheet(v, bad2)
    assert out["report"]["before"]["components"] == 2
    assert len(out["components"]) == 2
    assert out["report"]["problems_after"] == []
    assert out["report"]["after"]["faces_disagreeing"] == 0
    assert out["report"]["faces_reversed_for_consistent_winding"] == int(belt.sum())


def test_a_globally_inverted_sheet_is_corrected_and_the_c003_whole_mesh_dot_agrees():
    v, f = tube()
    inv = f[:, ::-1].copy()
    before = C.sheet_orientation_report(v, inv, source=(v, f))
    assert before["per_component"][0]["outward_fraction"] < 0.01
    assert before["whole_mesh_source_normal_dot_mean"] < -0.9
    assert C.sheet_orientation_problems(before)
    out = C.orient_sheet(v, inv, source=(v, f))
    assert out["components"][0]["decision"] == "reverse_component"
    assert out["components"][0]["c003"]["source_says_flip"] is True
    after = out["report"]["after"]
    assert after["per_component"][0]["outward_fraction"] > 0.99
    assert after["whole_mesh_source_normal_dot_mean"] > 0.9
    assert out["report"]["problems_after"] == []


def test_the_two_global_sign_tests_disagreeing_refuses_instead_of_guessing():
    v, f = tube()
    with pytest.raises(RuntimeError, match="disagree about the global sign"):
        C.orient_sheet(v, f, source=(v, f[:, ::-1].copy()))      # geometry says outward, the 'source' says the opposite


def test_a_consistently_wound_sheet_is_left_exactly_alone():
    """Negative control for the O1 finding: facing against the axis in places is geometry, not an orientation fault."""
    v, f = tube()
    out = C.orient_sheet(v, f)
    assert out["report"]["faces_changed_total"] == 0
    assert np.array_equal(out["faces"], f)


def test_two_legs_close_together_keep_their_outward_majority():
    """Below the crotch the sheet is two tubes; one global axis would read the inner thigh as inward."""
    v, f = join(tube(radius=0.07, centre=(-0.09, 0.0)), tube(radius=0.07, centre=(0.09, 0.0)))
    r = C.sheet_orientation_report(v, f)
    assert r["components"] == 2 and all(p["outward_fraction"] > 0.9 for p in r["per_component"])
    assert C.sheet_orientation_problems(r) == []


def test_fold_back_edges_count_only_adjacent_faces_that_oppose():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0.0]], float)
    faces = np.array([[0, 1, 2], [0, 3, 1]], np.int64)               # a flat, consistently wound pair
    assert C.fold_back_edge_count(v, faces) == 0
    v[3] = [0.5, 0.5, 0.0]                                           # the flap folds back over the first face
    assert C.fold_back_edge_count(v, faces) == 1
    assert C.sheet_orientation_report(v, faces)["same_direction_edges"] == 0     # a fold is not a winding fault


def test_the_offset_report_carries_the_fold_back_counts():
    v, f = tube()
    ls = D.boundary_loops_tri(f)
    zs = [float(v[np.asarray(lp), 2].mean()) for lp in ls]
    r = C.offset_cloth_sheet(v, f, hem_loop=ls[int(np.argmin(zs))], hip_loops=[ls[int(np.argmax(zs))]], t_mm=3.0,
                             iterations=0, feather_rings=3, radial_only=True)["report"]
    assert r["fold_back_edges_before"] == 0 and r["fold_back_edges_after"] == 0


def test_c003_whole_mesh_dot_cannot_see_a_flipped_patch_but_the_generalised_gate_can():
    """The rev 7 gap: one mean dot over the whole mesh stays above c003's 0.9 limit with a patch inverted."""
    from factory.avatar import c5_compat, c5_torso

    v, f = tube(n_around=96, n_up=40)
    bad, mask = flip_patch(v, f, z_lo=0.10, z_hi=0.14, angle_lo=0.0, angle_hi=0.5)
    assert 0 < mask.sum() < 0.02 * len(f)
    m = c5_torso.source_orientation_metrics(v, [list(map(int, x)) for x in bad], np.zeros(len(bad), bool), v, f, {})
    assert m["derived_source_normal_mean_dot"] >= 0.9                       # the old gate: PASS
    assert m["derived_source_normal_patches_dot_lt_0"] == 1                 # the patch count it never reported
    assert m["winding_disagreeing_faces"] == int(mask.sum()) and m["winding_disagreeing_patches"] == 1
    clean = c5_torso.source_orientation_metrics(v, [list(map(int, x)) for x in f], np.zeros(len(f), bool), v, f, {})
    assert clean["winding_disagreeing_faces"] == 0 and clean["derived_source_normal_patches_dot_lt_0"] == 0
    flagged = c5_compat.torso_problems({**clean, "winding_disagreeing_faces": m["winding_disagreeing_faces"],
                                        "winding_disagreeing_patches": m["winding_disagreeing_patches"]})
    assert any("disagree with their edge neighbours" in p for p in flagged)
    assert not any("disagree with their edge neighbours" in p for p in c5_compat.torso_problems(clean))
