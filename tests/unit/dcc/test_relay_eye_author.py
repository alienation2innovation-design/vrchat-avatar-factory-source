"""Eye authoring construction: mesh cutting, sphere, frozen-v6 consistency and (when present) the real run's exported contract."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import gltf
from factory.dcc import relay_blink_frames as BF
from factory.dcc import relay_eye_author as A
from factory.dcc.relay_eye_author_cut import cut_triangles
from factory.qa import eye_author as Q

ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT / "contracts/eye/relay-eye-author-frozen-v10.json"


def _grid(n=6):
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    xy = np.stack([xs.ravel(), ys.ravel()], 1) * 1e-3
    idx = np.arange(n * n).reshape(n, n)
    tris = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = idx[j, i], idx[j, i + 1], idx[j + 1, i + 1], idx[j + 1, i]
            tris += [(a, b, c), (a, c, d)]
    P = np.concatenate([xy, np.zeros((len(xy), 1))], 1)
    return P, np.tile([0, 0, 1.0], (len(xy), 1)), xy.copy(), xy, np.array(tris)


def _area(tris, xy):
    a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def test_cut_preserves_area_orientation_and_attributes():
    P, N, UV, xy, tris = _grid()
    path = np.array([[0.13e-3, 0.21e-3], [0.55e-3, 0.47e-3], [0.9e-3, 0.38e-3]])
    r = cut_triangles(P, N, UV, tris, xy, [path])
    assert r["new_vertices"] > 0
    a = _area(r["tris"], r["xy"])
    assert (a > 0).all()
    assert abs(a.sum() - _area(tris, xy).sum()) < 1e-15
    # the barycentric UV of every new vertex equals its chart position (UV == xy here)
    assert np.allclose(r["UV"], r["xy"])


def test_cut_path_vertex_on_an_edge_attaches():
    """A path that starts exactly ON a mesh edge (the foot on the opening loop) is cut, not skipped."""
    P, N, UV, xy, tris = _grid()
    path = np.array([[0.5e-3 + 1e-4 * 0, 0.0], [0.5e-3, 0.5e-3]])           # starts on the mesh boundary edge y = 0
    r = cut_triangles(P, N, UV, tris, xy, [path])
    ends = {tuple(np.round(v, 12)) for v in r["xy"]}
    assert (0.5e-3, 0.5e-3) in ends or any(np.allclose(v, (0.5e-3, 0.5e-3), atol=1e-12) for v in r["xy"])
    a = _area(r["tris"], r["xy"])
    assert (a > 0).all() and abs(a.sum() - 1e-6) < 1e-15


def test_icosphere_is_a_closed_unit_sphere():
    v, f = A.icosphere(2)[:2]
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, cnt = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    assert (cnt == 2).all()


def test_frozen_v6_equals_code_defaults():
    doc = json.loads(FROZEN.read_text("utf-8"))
    assert doc["version"] == "relay-eye-author-frozen/10" and doc["frozen_before_run"] is True
    for k, v in doc["author_rules"].items():
        live = A.RULES[k]
        assert (list(live) if isinstance(live, tuple) else live) == (list(v) if isinstance(v, (list, tuple)) else v), k
    assert set(doc["author_rules"]) == set(A.RULES)
    assert doc["thresholds"] == Q.THRESHOLDS
    for k in A.RULES:
        assert k in doc["rules_basis"] or k in ("collar_conform_profile", "collar_relax_iterations", "collar_relax_weight", "collar_start_tangent", "collar_end_tangent",
                                                "socket_extra_angle_deg", "lower_lid_fraction", "margin_smoothing_mm", "seam_radial_smoothing_mm", "seam_arch_fraction",
                                                "lid_clearance_bound_mm"), k
    for k in Q.THRESHOLDS:
        assert k in doc["thresholds_basis"], k


def test_blink_fractions_match_contract_names():
    assert len(A.RULES["blink_fractions"]) == len(BF.NAMES) == 4


def _latest_run():
    runs = sorted((ROOT / "builds/_work/relay-v1").glob("eye-author-*"))
    runs = [r for r in runs if (r / "relay-eye-author.glb").exists() and (r / "eye-author-views.json").exists()]
    return runs[-1] if runs else None


@pytest.mark.skipif(_latest_run() is None, reason="no eye-author run present")
def test_real_run_export_contract():
    run = _latest_run()
    d, binary = gltf._read_container(run / "relay-eye-author.glb")
    names = [n["name"] for n in d["nodes"]]
    assert sum("LeftEye" in n for n in names) == 1 and sum("RightEye" in n for n in names) == 1
    body = [m for m in d["meshes"] if "targetNames" in m.get("extras", {})]
    assert len(body) == 1 and tuple(body[0]["extras"]["targetNames"]) == tuple(BF.NAMES)
    views = json.loads((run / "eye-author-views.json").read_text("utf-8"))
    for side, key in (("left", "LeftEye"), ("right", "RightEye")):
        node = next(n for n in d["nodes"] if key in n["name"])
        pivot = views["eyes"][side]["pivot"]
        assert np.allclose(node["translation"], pivot, atol=1e-9)
        mesh = d["meshes"][node["mesh"]]
        acc = d["accessors"][mesh["primitives"][0]["attributes"]["POSITION"]]
        centre = (np.array(acc["min"]) + np.array(acc["max"])) / 2
        assert np.abs(centre).max() < 2e-4                                  # mesh centred on its own origin (the pivot)
        fwd, up, ax = (np.array(views["eyes"][side][k]) for k in ("forward", "up", "axis"))
        assert abs(fwd @ up) < 1e-6 and abs(fwd @ ax) < 1e-6 and abs(up @ ax) < 1e-6
        assert set(views["eyes"][side]["look_limits_deg"]) == {"up", "down", "inward", "outward"}
    rep = json.loads((run / "eye-author.json").read_text("utf-8"))
    assert hashlib.sha256((run / "relay-eye-author.glb").read_bytes()).hexdigest() == rep["glb"]["sha256"] if "sha256" in rep.get("glb", {}) else True
