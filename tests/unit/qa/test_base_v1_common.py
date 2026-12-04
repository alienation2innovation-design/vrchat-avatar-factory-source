"""BASE-v1 retarget helper (blender_scripts/authoring/base_v1_common.py): pure numpy, no Blender."""
import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("base_v1_common", REPO / "blender_scripts/authoring/base_v1_common.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def two_bone_fixture():
    bones = ["Hips", "Spine"]
    skel = {"Hips": {"head": [0, 0, 0], "tail": [0, 0, 1]}, "Spine": {"head": [0, 0, 1], "tail": [0, 0, 2]}}
    V = np.array([[0.1, 0, 0.2], [0.1, 0, 0.9], [0.1, 0, 1.2], [0.1, 0, 1.8]], float)
    W = np.array([[1, 0], [0.5, 0.5], [0.2, 0.8], [0, 1]], np.float32)
    return V, W, bones, skel


def test_identity_target_leaves_the_mesh_unchanged():
    V, W, bones, skel = two_bone_fixture()
    target = {"Hips": {"head": np.array([0, 0, 0.0]), "tail": np.array([0, 0, 1.0])}, "Spine": {"head": np.array([0, 0, 1.0]), "tail": np.array([0, 0, 2.0])}}
    out, info, missing = C.retarget(V, W, bones, skel, target, lateral={"Hips": 1.0, "Spine": 1.0})
    assert np.allclose(out, V, atol=1e-9) and missing == 0 and set(info) == {"Hips", "Spine"}


def test_a_stretched_target_scales_along_the_bone_and_laterally_as_declared():
    V, W, bones, skel = two_bone_fixture()
    target = {"Hips": {"head": np.array([0, 0, 0.0]), "tail": np.array([0, 0, 2.0])}, "Spine": {"head": np.array([0, 0, 2.0]), "tail": np.array([0, 0, 4.0])}}
    out, info, _ = C.retarget(V, W, bones, skel, target, lateral={"Hips": 1.5, "Spine": 1.5})
    assert np.allclose(out[0], [0.15, 0, 0.4]) and info["Hips"]["s_len"] == 2.0 and info["Hips"]["s_lat"] == 1.5


def test_a_zero_length_or_unmapped_bone_is_ignored_and_unweighted_vertices_stay_put():
    V, W, bones, skel = two_bone_fixture()
    target = {"Hips": {"head": np.array([0, 0, 0.0]), "tail": np.array([0, 0, 0.0])}, "Spine": {"head": np.array([0, 0, 1.0]), "tail": np.array([0, 0, 2.0])}}
    out, info, missing = C.retarget(V, W, bones, skel, target)
    assert "Hips" not in info and missing == 1 and np.allclose(out[0], V[0])


def test_every_weighted_template_bone_has_a_lord_z_name():
    topo = json.loads((REPO / "docs/r14/evidence/base-v1/template-topology.json").read_text("utf-8"))
    weighted = topo["weights"]["bones_with_weights"]
    body = set(topo["weights"]["body_bones_weighted"])
    fingers = set(topo["weights"]["finger_bones_weighted"])
    assert len(weighted) == 46 and len(body) == 22 and len(fingers) == 24 and body | fingers == set(weighted)
    assert body <= set(C.NAME_MAP) and not (fingers & set(C.NAME_MAP))                # the 22 body bones are mapped; the 24 finger bones are deliberately not
    assert all(v for v in C.NAME_MAP.values()) and topo["rig_compatibility"]["all_body_bones_have_a_lordz_counterpart"] is True


def test_the_template_proof_matches_the_approved_witness():
    proof = json.loads((REPO / "docs/r14/evidence/base-v1/template-proof.json").read_text("utf-8"))
    assert proof["match"] is True
    assert proof["derived_mesh_hash"] == proof["witness_mesh_hash"] == "05120cd79be5446a7955aa83d7cc52a2c9b1e49bd1fea53f5abf949e65d19016"
    assert proof["vector_digest"] == proof["witness_vector_digest"]
    topo = json.loads((REPO / "docs/r14/evidence/base-v1/template-topology.json").read_text("utf-8"))
    assert topo["closed_manifold"] is True and topo["boundary_edges"] == 0 and topo["nonmanifold_edges"] == 0
