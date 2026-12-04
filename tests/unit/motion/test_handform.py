"""z37 -- the instruments Part A's verdicts and Part B's repair rest on.

Every test here is aimed at a way this lane could be WRONG, and four of
them exist because it WAS wrong first and the test is the fix pinned
down:

  * `test_conformal_energy_is_zero_for_a_similarity` -- the solver's
    first version weighted the signed-area term by 1 instead of 2. That
    makes the energy `area * (s1^2 + s2^2 - s1*s2)`, which is positive
    definite in the SIZE of the map, so the minimiser collapses the
    island. It converged beautifully to a relative residual of 1e-13
    and took a synthetic fingertip cap from median anisotropy 2.52 to
    19.09. A convergence check cannot catch a wrong energy; only
    evaluating the energy against a case whose answer is known can.

  * `test_a_free_solve_is_independent_of_the_starting_uvs` -- the
    conformal minimiser is a property of the 3D geometry alone. If the
    answer moves when the input UVs move, something is leaking the
    defect into the repair.

  * `test_a_mirrored_solution_is_flipped_before_the_similarity_fit` --
    `similarity_fit` is orientation-preserving on purpose, so fitting a
    mirrored island does not fail, it silently collapses the scale. It
    came back thirty times too small on a cap whose UVs were already
    correct.

  * `test_a_closed_surface_slices_into_closed_loops` -- the segment
    chainer bucketed endpoints on a grid without probing neighbouring
    cells, so a loop that IS closed reported as several open chains
    whenever a point landed near a cell boundary. A cross-section is
    the instrument that settles penetration versus attachment; one that
    breaks loops at random is not evidence of anything.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from blender_scripts.authoring.hand import handform as hf

MODULE = Path(hf.__file__)


# ---------------------------------------------------------------------
# fixtures: a hemispherical cap, which is what a fingertip dome is
# ---------------------------------------------------------------------

def _cap(rings=6, per=16, radius=0.01):
    pts, idx = [], {}
    for i in range(rings + 1):
        theta = (math.pi / 2) * i / rings
        for j in range(per):
            if i == 0:
                if j:
                    continue
                idx[(0, j)] = len(pts)
                pts.append((0.0, 0.0, radius))
            else:
                phi = 2 * math.pi * j / per
                idx[(i, j)] = len(pts)
                pts.append((radius * math.sin(theta) * math.cos(phi),
                            radius * math.sin(theta) * math.sin(phi),
                            radius * math.cos(theta)))
    tri = []
    for j in range(per):
        tri.append((idx[(0, 0)], idx[(1, j)], idx[(1, (j + 1) % per)]))
    for i in range(1, rings):
        for j in range(per):
            a, b = idx[(i, j)], idx[(i, (j + 1) % per)]
            c, d = idx[(i + 1, (j + 1) % per)], idx[(i + 1, j)]
            tri.append((a, b, c))
            tri.append((a, c, d))
    tri_pos = [(pts[t[0]], pts[t[1]], pts[t[2]]) for t in tri]
    rim = sorted(idx[(rings, j)] for j in range(per))
    return pts, tri, tri_pos, rim


def _polar_uv(pts, gain=40.0):
    out = []
    for p in pts:
        r = math.hypot(p[0], p[1])
        a = math.atan2(p[1], p[0])
        out.append((0.5 + r * gain * math.cos(a),
                    0.5 + r * gain * math.sin(a)))
    return out


def _sphere(nu=20, nv=40, radius=1.0, offset=(0.0, 0.0, 0.0)):
    tris = []

    def P(i, j):
        th = math.pi * i / nu
        ph = 2 * math.pi * j / nv
        return (offset[0] + radius * math.sin(th) * math.cos(ph),
                offset[1] + radius * math.sin(th) * math.sin(ph),
                offset[2] + radius * math.cos(th))

    for i in range(nu):
        for j in range(nv):
            a, b, c, d = P(i, j), P(i, j + 1), P(i + 1, j + 1), P(i + 1, j)
            tris.append((a, b, c))
            tris.append((a, c, d))
    return tris


# ---------------------------------------------------------------------
# the energy -- the one that was wrong
# ---------------------------------------------------------------------

def _conformal_energy(tri_pos, tri_idx, uvs):
    """`E = 1/2 sum cot|d_uv|^2 - 2 * signed_uv_area`, evaluated
    directly rather than through the assembled matrix, so the matrix
    and the definition can disagree in a test instead of in a
    candidate."""
    total = 0.0
    for pos, idx in zip(tri_pos, tri_idx):
        cots, _ = hf.cot_weights(*pos)
        for w, (a, b) in zip(cots, ((idx[1], idx[2]), (idx[2], idx[0]),
                                    (idx[0], idx[1]))):
            total += 0.5 * w * ((uvs[a][0] - uvs[b][0]) ** 2
                                + (uvs[a][1] - uvs[b][1]) ** 2)
        a, b, c = (uvs[i] for i in idx)
        total -= 2.0 * 0.5 * ((b[0] - a[0]) * (c[1] - a[1])
                              - (c[0] - a[0]) * (b[1] - a[1]))
    return total


def _flat_patch(n=6, step=0.01):
    """A FLAT triangulated patch. It is developable, so an exactly
    conformal UV map for it exists and the energy's floor is a KNOWN
    zero. On a curved cap that floor is some unknown positive number,
    and a test written there can only compare one unknown against
    another."""
    pts = [(i * step, j * step, 0.0)
           for j in range(n + 1) for i in range(n + 1)]
    tri = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            tri.append((a, a + 1, a + n + 2))
            tri.append((a, a + n + 2, a + n + 1))
    return pts, tri, [(pts[t[0]], pts[t[1]], pts[t[2]]) for t in tri]


@pytest.mark.parametrize("scale,rot_deg", [(1.0, 0.0), (7.5, 0.0),
                                           (1.0, 37.0), (0.13, 210.0)])
def test_conformal_energy_is_zero_for_a_similarity(scale, rot_deg):
    """A rotation and a uniform scale is the ONE class of UV map that
    cannot stripe, so on a developable patch it must sit at EXACTLY
    zero -- at any scale and any rotation.

    This is the test the factor of 2 lives or dies by. With the area
    term weighted 1 instead of 2 the energy here is `area * s^2`: not
    zero, growing with the map's size, and minimised by collapsing the
    island to nothing.
    """
    pts, tri, tri_pos = _flat_patch()
    th = math.radians(rot_deg)
    uv = [(scale * (p[0] * math.cos(th) - p[1] * math.sin(th)),
           scale * (p[0] * math.sin(th) + p[1] * math.cos(th)))
          for p in pts]
    assert abs(_conformal_energy(tri_pos, tri, uv)) < 1e-12


def test_conformal_energy_rises_with_anisotropy_and_not_with_size():
    """The distinction the factor of 2 exists for. A similarity costs
    zero at ANY scale; a 3:1 squash costs the 3D area times
    (3 - 1/3) squared, which is the closed form of `area * (s1 - s2)^2`
    and pins the weighting rather than merely observing that it went
    up."""
    pts, tri, tri_pos = _flat_patch()
    for scale in (1.0, 2.0, 17.0):
        uv = [(scale * p[0], scale * p[1]) for p in pts]
        assert abs(_conformal_energy(tri_pos, tri, uv)) < 1e-12
    squashed = [(3.0 * p[0], p[1] / 3.0) for p in pts]
    area3d = sum(0.5 * hf.norm(hf.cross(hf.sub(b, a), hf.sub(c, a)))
                 for a, b, c in tri_pos)
    assert _conformal_energy(tri_pos, tri, squashed) == pytest.approx(
        area3d * (3.0 - 1.0 / 3.0) ** 2, rel=1e-9)


# ---------------------------------------------------------------------
# the solver
# ---------------------------------------------------------------------

def test_a_free_solve_lowers_anisotropy_on_an_affine_uv_cap():
    """The actual defect: ONE `uv = A p + c` over a dome, which is what
    `handshell.affine_uv_fit` produces and what z34 named as the
    striping's producer."""
    pts, tri, tri_pos, rim = _cap()
    affine = [(60.0 * p[0] + 2.0 * p[2], 3.0 * p[1] + 55.0 * p[2])
              for p in pts]
    before = hf.patch_anisotropy(tri_pos, tri, affine)
    solved, _, res, _ = hf.solve_conformal_patch(
        tri_pos, tri, len(pts), affine, rim, mode="free")
    after = hf.patch_anisotropy(tri_pos, tri, solved)
    assert res < 1e-8
    assert after["median"] < 1.5 < before["median"]
    assert after["over_2.0"] < before["over_2.0"] / 5
    assert after["degenerate"] == 0


def test_a_free_solve_is_independent_of_the_starting_uvs():
    """The conformal minimiser is a property of the geometry. If two
    very different defects converge to two different answers, the
    repair is carrying the defect rather than removing it."""
    pts, tri, tri_pos, rim = _cap()
    good = _polar_uv(pts)
    inputs = {
        "already good": good,
        "squashed 6:1": [(0.5 + (u - 0.5) * 6.0, 0.5 + (v - 0.5) / 6.0)
                         for u, v in good],
        "affine": [(60.0 * p[0] + 2.0 * p[2], 3.0 * p[1] + 55.0 * p[2])
                   for p in pts],
    }
    medians = []
    for uv in inputs.values():
        solved, _, _, _ = hf.solve_conformal_patch(
            tri_pos, tri, len(pts), uv, rim, mode="free")
        medians.append(hf.patch_anisotropy(tri_pos, tri, solved)["median"])
    assert max(medians) - min(medians) < 1e-6


def test_a_mirrored_solution_is_flipped_before_the_similarity_fit():
    """A cap whose UVs are ALREADY a sane unwrap must come back the
    same size. Without the orientation match it came back 30x small,
    silently, because an orientation-preserving similarity fitted to a
    mirrored island answers by collapsing the scale."""
    pts, tri, tri_pos, rim = _cap()
    for mirror in (False, True):
        good = _polar_uv(pts)
        if mirror:
            good = [(-u, v) for u, v in good]
        solved, _, _, _ = hf.solve_conformal_patch(
            tri_pos, tri, len(pts), good, rim, mode="free")
        span_in = max(u for u, _ in good) - min(u for u, _ in good)
        span_out = max(u for u, _ in solved) - min(u for u, _ in solved)
        assert 0.5 < span_out / span_in < 2.0


def test_pinning_the_whole_boundary_cannot_reach_conformality():
    """WHY the solver runs free. A conformal map onto a given domain
    has three real degrees of freedom on its boundary, so prescribing
    where every rim vertex lands over-determines it and the solver can
    only answer by distorting the interior. This is recorded as a test
    so nobody 'fixes' the free boundary back to a pinned one to remove
    the seam it costs."""
    pts, tri, tri_pos, rim = _cap()
    good = _polar_uv(pts)
    squashed = [(0.5 + (u - 0.5) * 6.0, 0.5 + (v - 0.5) / 6.0)
                for u, v in good]
    hard, _, _, _ = hf.solve_conformal_patch(
        tri_pos, tri, len(pts), squashed, rim, mode="hard")
    free, _, _, _ = hf.solve_conformal_patch(
        tri_pos, tri, len(pts), squashed, rim, mode="free")
    assert hf.patch_anisotropy(tri_pos, tri, hard)["median"] > 3.0
    assert hf.patch_anisotropy(tri_pos, tri, free)["median"] < 1.5


def test_uv_injectivity_counts_a_fold_that_anisotropy_cannot_see():
    """A flipped triangle has no inverse and folds the texture back on
    itself; its anisotropy can be perfectly ordinary. The two numbers
    are reported separately for that reason."""
    tri_pos = [((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]
    tri = [(0, 1, 2)]
    ok = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    folded = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)]
    assert hf.uv_injectivity(tri_pos, tri, ok)["negative"] == 0
    assert hf.uv_injectivity(tri_pos, tri, folded)["negative"] == 1
    assert hf.patch_anisotropy(tri_pos, tri, folded)["median"] == \
        pytest.approx(hf.patch_anisotropy(tri_pos, tri, ok)["median"])


def test_similarity_fit_never_reflects():
    """A reflection would mirror the texture. That is a visual-design
    change and this repair is not permitted to make one."""
    def signed(q):
        return ((q[1][0] - q[0][0]) * (q[2][1] - q[0][1])
                - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]))

    src = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    # a rotated, scaled and translated target is reproduced exactly
    ok = [(2.0 + 0.5 * (u - v), -1.0 + 0.5 * (u + v)) for u, v in src]
    out = [hf.apply_similarity(hf.similarity_fit(src, ok), p) for p in src]
    for got, want in zip(out, ok):
        assert got[0] == pytest.approx(want[0])
        assert got[1] == pytest.approx(want[1])
    # a MIRRORED target: the fit must not reflect to reach it. It
    # answers by collapsing the scale instead, which is exactly why
    # `solve_conformal_patch` matches orientation BEFORE it fits -- see
    # test_a_mirrored_solution_is_flipped_before_the_similarity_fit.
    mirrored = [(-u, v) for u, v in src]
    bad = [hf.apply_similarity(hf.similarity_fit(src, mirrored), p)
           for p in src]
    assert signed(bad) >= 0.0
    assert abs(signed(bad)) < 1e-9 * abs(signed(src))


# ---------------------------------------------------------------------
# the scope derivation
# ---------------------------------------------------------------------

def test_an_affine_map_is_reproduced_to_float_precision():
    """The scope is DERIVED by refitting the map that wrote the UVs. If
    the fit cannot reproduce an affine map exactly, `AFFINE_TOL` is
    measuring the solver instead of the artifact."""
    pts, _, _, _ = _cap()
    samples = [(p, (3.1 * p[0] - 0.7 * p[1] + 12.0 * p[2] + 0.25,
                    0.4 * p[0] + 9.0 * p[1] - 2.5 * p[2] - 0.75))
               for p in pts]
    sol = hf.fit_affine_uv(samples)
    assert max(hf.affine_residuals(sol, samples)) < hf.AFFINE_TOL / 100.0


def test_a_non_affine_map_is_rejected_by_the_same_tolerance():
    """The tolerance has to separate, not merely admit."""
    pts, _, _, _ = _cap()
    samples = [(p, (3.1 * p[0] + 900.0 * p[0] * p[1], 9.0 * p[1]))
               for p in pts]
    sol = hf.fit_affine_uv(samples)
    assert max(hf.affine_residuals(sol, samples)) > hf.AFFINE_TOL * 10.0


def test_the_naming_audit_reports_a_swap_rather_than_assuming_one():
    """This is a FOUR-digit hand and a viewer counting fingers from the
    outside cannot know which one the rig dropped, so the audit has to
    be able to say NO."""
    basis = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    good = {"LeftThumbProximal": (0.09, -0.01, 0.02),
            "LeftIndexProximal": (0.12, 0.04, 0.01),
            "LeftMiddleProximal": (0.12, 0.00, 0.02),
            "LeftLittleProximal": (0.11, -0.03, 0.01)}
    audit = hf.digit_naming_audit(good, "Left", basis, (0.0, 0.0, 0.0))
    assert audit["rig_name_matches_position"] is True
    assert audit["finger_count"] == 3 and audit["digit_count"] == 4
    swapped = dict(good)
    swapped["LeftIndexProximal"], swapped["LeftLittleProximal"] = \
        good["LeftLittleProximal"], good["LeftIndexProximal"]
    assert hf.digit_naming_audit(
        swapped, "Left", basis, (0.0, 0.0, 0.0))[
            "rig_name_matches_position"] is False


# ---------------------------------------------------------------------
# penetration versus attachment
# ---------------------------------------------------------------------

def test_two_triangles_that_cross_report_a_segment():
    a = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    b = ((0.2, 0.2, -1.0), (0.2, 0.2, 1.0), (0.6, 0.2, 0.0))
    hit = hf.tri_tri_intersect(a, b)
    assert hit is not None and hit != "coplanar"
    assert hit[0] == pytest.approx(0.2) and hit[1] == pytest.approx(0.6)


def test_a_vertex_exactly_on_the_plane_does_not_hide_a_crossing():
    """The textbook lone-vertex interval collapses onto the on-plane
    vertex here and turns a real crossing into a clean miss -- the one
    direction of error a penetration test cannot afford."""
    a = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    b = ((0.2, 0.2, -1.0), (0.2, 0.2, 1.0), (0.6, 0.2, 0.0))
    assert hf.tri_tri_intersect(a, b) is not None


def test_coplanar_triangles_only_report_when_they_overlap():
    """This hand carries flat panels whose faces are coplanar by the
    hundred. Reporting coplanarity alone would drown the real
    crossings."""
    a = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert hf.tri_tri_intersect(
        a, ((5.0, 5.0, 0.0), (6.0, 5.0, 0.0), (5.0, 6.0, 0.0))) is None
    assert hf.tri_tri_intersect(
        a, ((0.1, 0.1, 0.0), (0.9, 0.1, 0.0),
            (0.1, 0.9, 0.0))) == "coplanar"


def test_triangles_that_merely_touch_do_not_report():
    a = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert hf.tri_tri_intersect(
        a, ((2.0, 0.0, 0.0), (3.0, 0.0, 1.0), (3.0, 0.0, -1.0))) is None


def test_a_closed_surface_slices_into_closed_loops():
    """A slice of a closed manifold has no open chains, so an open
    chain has to MEAN something. It cannot be allowed to mean that the
    endpoint grid was unlucky."""
    segs = hf.plane_slice(_sphere(), (0.0, 0.0, 0.3), (0.0, 0.0, 1.0))
    lines = hf.chain_segments(segs)
    assert len(lines) == 1
    assert hf.norm(hf.sub(lines[0][0], lines[0][-1])) < 1e-6


def test_two_disjoint_shells_slice_into_two_closed_loops():
    tris = _sphere() + _sphere(offset=(5.0, 0.0, 0.0))
    lines = hf.chain_segments(
        hf.plane_slice(tris, (0.0, 0.0, 0.3), (0.0, 0.0, 1.0)))
    assert len(lines) == 2
    assert all(hf.norm(hf.sub(ln[0], ln[-1])) < 1e-6 for ln in lines)


def test_section_crossings_finds_where_two_outlines_cross():
    station = {"polylines": [
        {"lines": [[(-1.0, 0.0), (1.0, 0.0)]]},
        {"lines": [[(0.0, -1.0), (0.0, 1.0)]]}]}
    hits = hf.section_crossings(station)
    assert len(hits) == 1
    assert hits[0][0] == pytest.approx(0.0)


def test_ray_tri_misses_behind_the_origin():
    tri = ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0))
    assert hf.ray_tri((0.2, 0.2, 0.0), (0.0, 0.0, 1.0), tri) == \
        pytest.approx(1.0)
    assert hf.ray_tri((0.2, 0.2, 0.0), (0.0, 0.0, -1.0), tri) is None


def test_plane_fit_recovers_a_known_plane():
    pts = [(x * 0.01, y * 0.01, 0.5 * x * 0.01 + 2.0)
           for x in range(-4, 5) for y in range(-4, 5)]
    centre, normal, rms = hf.plane_fit(pts)
    assert rms < 1e-9
    assert abs(abs(hf.dot(normal, hf.unit((-0.5, 0.0, 1.0)))) - 1.0) < 1e-6


def test_summarise_keeps_non_finite_values_out_of_the_average():
    """A folded triangle returns inf. Averaging it in would quietly
    hide it, so it is counted as `degenerate` and excluded from every
    quantile."""
    stats = hf.summarise([1.0, 1.0, 3.0, float("inf")])
    assert stats["degenerate"] == 1
    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(5.0 / 3.0, abs=1e-5)
    assert stats["over_2.0"] == 2


# ---------------------------------------------------------------------
# what the module is allowed to write
# ---------------------------------------------------------------------

def test_only_the_repair_mode_saves_a_blend():
    """`probe`, `score`, `boards`, `sectionpng` and `label` measure.
    A save reachable from any of them would make a measuring mode an
    authoring one."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    saves = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Attribute) and \
                        inner.attr in ("save_as_mainfile", "save_mainfile"):
                    saves.append(node.name)
    assert saves == ["uvrepair_main"], saves


def test_the_module_never_exports_or_bakes():
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    banned = {"fbx", "obj", "gltf", "bake"}
    seen = [n.attr for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr in banned]
    assert seen == []


def test_the_repair_refuses_before_it_writes_anything():
    """Every refusal in `uvrepair_main` has to be raised BEFORE the
    first UV is assigned, so a refused run leaves a file identical to
    the one it opened."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "uvrepair_main")
    lines_raise = [n.lineno for n in ast.walk(fn)
                   if isinstance(n, ast.Raise)]
    lines_assign = [n.lineno for n in ast.walk(fn)
                    if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Attribute) and t.attr == "uv"
                            for t in n.targets)]
    assert lines_assign, "the repair assigns no UV at all"
    first_write = min(lines_assign)
    before = [ln for ln in lines_raise if ln < first_write]
    assert len(before) >= 2, (lines_raise, first_write)


def test_the_fingerprint_covers_everything_a_uv_pass_may_not_touch():
    """The claim is 'only UVs changed'. These are the things that claim
    is about, and a fingerprint that omitted one would make the claim
    unfalsifiable in exactly that place."""
    src = MODULE.read_text(encoding="utf-8")
    fn = src.split("def _mesh_fingerprint(")[1].split("\ndef ")[0]
    for key in ("vertex_coordinates", "topology_and_materials",
                "vertex_group_weights", "shape_keys", "armature_rest",
                "uvs"):
        assert '"{0}"'.format(key) in fn, key
