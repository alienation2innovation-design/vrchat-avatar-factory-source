"""Deriving the foundation from a raw measurement receipt.

The Blender probe emits cross-sections; the host derives stations from
them here, where the derivation is testable on a synthetic figure with
KNOWN stations. Every derived value carries a method and a confidence,
and a station the slices do not support comes out UNMEASURED rather
than guessed.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from factory.components import catalog, foundation as F
from factory.components.contracts import (
    load_component_plans,
    load_foundation,
    require_foundation,
)

REPO_ROOT = F.REPO_ROOT


def _circle(cx, cy, r, n=48):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def _comp(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return {"count": int(len(points)),
            "centroid": [float(v) for v in points.mean(axis=0)],
            "min": [float(v) for v in lo], "max": [float(v) for v in hi],
            "extent": [float(v) for v in hi - lo]}


def synthetic_figure(height=1.9, arms="A", tail=True, ears=False,
                     fused_legs=False):
    """A stick figure in the GLB frame: +Z up, -Y forward, left = +X.

    Known stations (as fractions of height): neck narrowest 0.84, base
    of neck 0.80, shoulders separate at 0.72, wrists 0.50, crotch 0.46,
    knees 0.24; the tail leaves the pelvis at 0.44.
    """
    rows = []
    zmin = 0.0
    for t in np.linspace(0.0, 1.0, 201):
        comps = []
        if ears and t > 0.95:
            for side in (+1, -1):        # two upright ears, off-centre
                comps.append(_comp(_circle(side * 0.12, 0.0, 0.03, 16)))
        elif t > 0.88:
            r = 0.11 * math.sqrt(max(0.0, 1 - ((t - 0.94) / 0.06) ** 2)) + 0.01
            comps.append(_comp(_circle(0, 0, r)))
        elif t > 0.80:
            r = 0.05 + 0.03 * abs(t - 0.84) / 0.04
            comps.append(_comp(_circle(0, 0, r)))
        elif t > 0.72:
            w = 0.16 + (0.80 - t) / 0.08 * 0.24
            comps.append(_comp(_circle(0, 0, w / 2, 64)))
        elif t > 0.46:
            comps.append(_comp(_circle(0, 0, 0.17, 64)))
            if arms == "A":
                for side in (+1, -1):
                    span = (0.72 - t) / 0.26
                    x = side * (0.22 + 0.30 * span)
                    if t > 0.50:
                        r = 0.045 if abs(t - 0.61) > 0.015 else 0.040
                    elif t > 0.49:
                        r = 0.028                       # wrist
                    else:
                        r = 0.05                        # hand
                    comps.append(_comp(_circle(x, 0.0, r, 24)))
            if tail and 0.40 < t <= 0.46:
                comps.append(_comp(_circle(0.0, 0.28, 0.03, 16)))
        elif fused_legs and t > 0.21:
            comps.append(_comp(_circle(0.0, 0.0, 0.26, 64)))   # trousers
            if tail and 0.38 < t <= 0.46:
                comps.append(_comp(_circle(0.0, 0.30, 0.03, 16)))
        elif t > 0.03:
            for side in (+1, -1):
                r = 0.08 if abs(t - 0.24) > 0.02 else 0.06
                comps.append(_comp(_circle(side * 0.12, 0.0, r, 32)))
            if tail and 0.38 < t <= 0.46:
                comps.append(_comp(_circle(0.0, 0.30, 0.03, 16)))
        else:
            for side in (+1, -1):
                comps.append(_comp(_circle(side * 0.12, -0.05, 0.10, 32)))
        comps.sort(key=lambda c: (c["centroid"][0], c["centroid"][1]))
        rows.append({"level": zmin + t * height, "t": float(t),
                     "components": comps})
    return {"axis": [0, 0, 1], "plane_axes": [[1, 0, 0], [0, 1, 0]],
            "min": zmin, "max": zmin + height, "span": height,
            "cell": 0.02, "count": 201, "rows": rows}


def _ring(cx, cy, cz, r, n=61):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return [[float(cx + r * math.cos(v)), float(cy + r * math.sin(v)),
             float(cz)] for v in a]


def synthetic_receipt(**figure_kw):
    figure = synthetic_figure(**figure_kw)
    whole = {"min": [-0.6, -0.3, 0.0], "max": [0.6, 0.35, 1.9],
             "extent": [1.2, 0.65, 1.9], "centroid": [0.0, 0.0, 0.95],
             "vertices": 1000}

    def p8k(side, x_sign):
        ring = _ring(x_sign * 0.55, 0.0, 1.0, 0.04)
        return {"source_id": f"p1-ladder-v4-p-8k/{side}/candidate.blend",
                "sha256": "7" * 64, "bytes": 1,
                "measurement": {"armatures": [{"name": "Arm", "bones": {
                    "Hips": {"head": [0, 0, 1.0], "tail": [0, 0, 1.1],
                             "parent": None}}}],
                    "meshes": [{"name": "Body", "triangles": 100,
                                "hand_regions": {side: {
                                    "label_bones": [f"{side.capitalize()}Hand"],
                                    "vertices": 4031,
                                    "boundary_vertices": 61,
                                    "boundary_indices": list(range(61)),
                                    "boundary_coords": ring,
                                    "region_centroid": [x_sign * 0.62, 0.0, 0.95],
                                    "region_min": [0, 0, 0],
                                    "region_max": [0, 0, 0]}},
                                "vertex_groups": {
                                    f"{side.capitalize()}Hand": {
                                        "count": 4031,
                                        "centroid": [x_sign * 0.62, 0.0, 0.95],
                                        "min": [0, 0, 0], "max": [0, 0, 0],
                                        "extent": [0, 0, 0]},
                                    f"{side.capitalize()}ThumbProximal": {
                                        "count": 90,
                                        "centroid": [x_sign * 0.58, -0.05, 0.97],
                                        "min": [0, 0, 0], "max": [0, 0, 0],
                                        "extent": [0, 0, 0]},
                                }}]}}

    return {
        "schema": F.RECEIPT_SCHEMA, "avatar_id": "lord-z",
        "lineage_id": "lord-z-full-rebuild-v1", "action": "measure-foundation",
        "component": "foundation", "blender_version": "4.5.12",
        "snapshots": [], "seconds": 1.0, "mutated_sources": False,
        "wrote_blend": False,
        "measured": {
            "full_body": {"source_id": "meshy-full-body/model.glb",
                          "sha256": "5" * 64, "bytes": 1,
                          "measurement": {"whole": whole, "triangles": 300000,
                                          "objects": [], "slices_z": figure,
                                          "principal_axes": [[0, 0, 1], [1, 0, 0], [0, 1, 0]]}},
            "hand4a_right": {"source_id": "meshy-hand4a-right/model.glb",
                             "sha256": "6" * 64, "bytes": 1,
                             "measurement": {"whole": whole, "triangles": 50000,
                                             "objects": [],
                                             "slices_principal": {"rows": []}}},
            "p8k_left": p8k("left", +1),
            "p8k_right": p8k("right", -1),
        },
    }


def test_the_synthetic_figure_yields_the_known_stations():
    receipt = synthetic_receipt()
    doc = F.derive_foundation(receipt, receipt_path="r.json",
                              receipt_sha256="9" * 64)
    st = {iid: row["station"] for iid, row in doc["interfaces"].items()}
    H = 1.9
    assert abs(st["neck-torso"]["z_m"] / H - 0.80) < 0.03
    assert abs(st["head-neck"]["z_m"] / H - 0.865) < 0.03
    assert abs(st["shoulder-left"]["z_m"] / H - 0.72) < 0.03
    assert abs(st["wrist-left"]["z_m"] / H - 0.495) < 0.03
    assert abs(st["wrist-right"]["z_m"] / H - 0.495) < 0.03
    assert abs(st["hip-left"]["z_m"] / H - 0.46) < 0.03
    assert abs(st["knee-left"]["z_m"] / H - 0.24) < 0.03
    assert abs(st["tail-root"]["z_m"] / H - 0.46) < 0.04
    assert st["neck-torso"]["confidence"] in ("HIGH", "MEDIUM")
    assert st["knee-left"]["confidence"] in ("MEDIUM", "LOW")
    for iid in ("shoulder-left", "wrist-left", "hip-left", "knee-left"):
        assert doc["interfaces"][iid]["local_frame"]["origin_m"][0] > 0
        assert doc["interfaces"][iid.replace("left", "right")][
            "local_frame"]["origin_m"][0] < 0


def test_the_p8k_seam_ring_gives_a_high_confidence_wrist_loop():
    doc = F.derive_foundation(synthetic_receipt(), receipt_path="r.json",
                              receipt_sha256="9" * 64)
    ring = doc["interfaces"]["wrist-left"]["measured"]["p8k_seam_ring"]
    assert ring["confidence"] == "HIGH"
    assert ring["vertices"] == 61
    assert abs(ring["perimeter_m"] - 2 * math.pi * 0.04) < 0.01
    assert abs(abs(ring["normal"][2]) - 1.0) < 1e-6
    assert ring["frame"]["origin_m"][0] > 0
    assert doc["chirality"]["character_left_is"] == "+X"


def test_a_t_pose_figure_leaves_the_arm_stations_unmeasured():
    doc = F.derive_foundation(synthetic_receipt(arms="T"),
                              receipt_path="r.json", receipt_sha256="9" * 64)
    for iid in ("shoulder-left", "elbow-left", "wrist-right"):
        assert doc["interfaces"][iid]["station"]["z_m"] == "UNMEASURED"
        assert doc["interfaces"][iid]["station"]["confidence"] == "UNMEASURED"
    # the P-8k loop is still measured, because it is not derived from slices
    assert doc["interfaces"]["wrist-left"]["measured"]["p8k_seam_ring"][
        "confidence"] == "HIGH"


def test_no_tail_means_an_unmeasured_tail_root_not_a_guess():
    doc = F.derive_foundation(synthetic_receipt(tail=False),
                              receipt_path="r.json", receipt_sha256="9" * 64)
    assert doc["interfaces"]["tail-root"]["station"]["z_m"] == "UNMEASURED"


def test_the_derived_document_is_a_valid_foundation_and_derives_plans(tmp_path):
    receipt = synthetic_receipt()
    doc = F.derive_foundation(receipt, receipt_path="r.json",
                              receipt_sha256="9" * 64)
    require_foundation(doc, repo_root=REPO_ROOT)
    assert doc["scale"]["target_stature_m"] == 2.1
    assert abs(doc["scale"]["scale_factor"] - 2.1 / 1.9) < 1e-9
    assert doc["measurement"]["receipt_sha256"] == "9" * 64
    assert {s["source_id"] for s in doc["measurement"]["sources"]} >= {
        "meshy-full-body/model.glb", "meshy-hand4a-right/model.glb"}
    written = F.write_contract_tree(doc, tmp_path)
    assert set(written) == {"foundation", "assembly"} | set(catalog.COMPONENT_IDS)
    foundation = load_foundation(tmp_path)
    plans = load_component_plans(tmp_path, foundation)
    assert len(plans) == 12
    raw = (tmp_path / "contracts/components/lord-z/foundation.json").read_bytes()
    assert b"\r\n" not in raw


def test_derivation_is_deterministic():
    a = F.derive_foundation(synthetic_receipt(), receipt_path="r.json",
                            receipt_sha256="9" * 64)
    b = F.derive_foundation(synthetic_receipt(), receipt_path="r.json",
                            receipt_sha256="9" * 64)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_a_receipt_of_the_wrong_schema_refuses():
    bad = synthetic_receipt()
    bad["schema"] = "something-else"
    with pytest.raises(F.FoundationError, match="schema"):
        F.derive_foundation(bad, receipt_path="r.json", receipt_sha256="9" * 64)


def test_upright_ears_above_the_skull_do_not_become_the_neck():
    doc = F.derive_foundation(synthetic_receipt(ears=True),
                              receipt_path="r.json", receipt_sha256="9" * 64)
    st = doc["interfaces"]["neck-torso"]["station"]
    assert abs(st["z_m"] / 1.9 - 0.80) < 0.03
    assert doc["landmarks"]["neck"]["head_t"] > 0.88


def test_trousers_that_fuse_the_legs_leave_hips_and_knees_unmeasured():
    doc = F.derive_foundation(synthetic_receipt(fused_legs=True),
                              receipt_path="r.json", receipt_sha256="9" * 64)
    for iid in ("hip-left", "hip-right", "knee-left", "knee-right"):
        st = doc["interfaces"][iid]["station"]
        assert st["z_m"] == "UNMEASURED", iid
        assert "fuse" in st["why"]
    assert doc["landmarks"]["legs"]["separate_to_t"] < 0.35
    # the tail behind the trousers is still found
    assert doc["interfaces"]["tail-root"]["station"]["z_m"] != "UNMEASURED"
