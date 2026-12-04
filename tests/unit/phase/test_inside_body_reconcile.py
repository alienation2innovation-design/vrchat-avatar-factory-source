"""tools/phase/inside_body_reconcile: three inside-body tests on one pose, and where they disagree.  Synthetic dump: a closed box body and a handful of garment vertices."""
import json

import numpy as np

from tools.phase import inside_body_reconcile as IBR

# a long closed box, x in [-0.5, 0.5], y and z in [-0.1, 0.1], outward-facing triangles
BOX_V = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.1, 0.1) for z in (-0.1, 0.1)], float)
BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)


def _dump(tmp_path, pts):
    (tmp_path / "geometry.json").write_text(json.dumps({"vertices": len(pts), "triangles": [], "host": list(range(len(pts))), "body_triangles": BOX_F.ravel().tolist()}), encoding="utf-8")
    np.asarray(pts, np.float32).tofile(tmp_path / "pose_V.f32")
    BOX_V.astype(np.float32).tofile(tmp_path / "pose_body.f32")
    return tmp_path


def test_the_solid_test_finds_what_the_nearest_vertex_test_misses_and_both_agree_on_the_clear_cases(tmp_path):
    pts = [[0.0, 0.0, 0.0],        # deep inside, far from every vertex of a coarse body
           [0.0, 0.0, 0.3],        # clearly outside
           [0.45, 0.05, 0.05],     # inside, next to a corner
           [0.6, 0.0, 0.0]]        # outside, beyond the end cap
    res = IBR.measure(_dump(tmp_path, pts), "pose")
    assert res["C_winding_number"]["inside"] == 2 and res["host_vertices"] == 4
    assert res["agreement"]["only_A"] + res["agreement"]["only_C"] >= 1     # the nearest-vertex test misjudges at least one point on a coarse body (a far corner's normal decides)
    assert res["B_nearest_triangle_side"]["inside"] == 2                     # the exact local test agrees with the solid test on this convex body
    assert res["depth_mm_of_C_inside"]["max"] >= 50.0
