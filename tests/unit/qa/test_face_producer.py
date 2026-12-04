"""Relay complete-face producer core (GAP-3): positive SYNTHETIC control and named must-fail behaviours.  Host only; no application; never Relay evidence."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_assembly as FA
from factory.qa import face_producer as FP
from factory.qa import packet_guard as PG
from tests.unit.qa import face_fixtures as FX


@pytest.fixture(params=FX.LAYOUTS)
def layout(request):
    """Every behaviour below runs against BOTH synthetic worlds: `shared` (named groups, one TEXCOORD_0) and `per_primitive` (the REAL interface's layout)."""
    return request.param


@pytest.fixture()
def world(tmp_path, layout):
    return FX.build_world(tmp_path / "repo", layout=layout)


def run(w, **over):
    return FP.produce(w["root"], **FX.produce_kwargs(w, **over))


def refused(w, match, **over):
    with pytest.raises(FP.ProducerRefused, match=match):
        run(w, **over)
    for stray in (FP.CANDIDATE_NAME, FP.RECON_EVIDENCE_NAME, FP.RECON_HITS_NAME):
        assert not (Path(w["out_dir"]) / stray).exists(), "a refused production must not leave a candidate or reconstruction evidence"


def bits_equal(a, b):
    return a.shape == b.shape and np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


# ------------------------------------------------------------------ positive synthetic control
def test_synthetic_control_positive(world):
    w = world
    per_prim = w["layout"] == "per_primitive"
    calls = []
    res = run(w, eligibility=lambda side, sha: calls.append((side, sha)) or [])
    assert sorted(c[0] for c in calls) == ["left", "right"]
    cand = Path(res["candidate_path"])
    assert cand.name == "candidate.glb" and FX.sha_file(cand) == res["candidate_sha256"]
    assert res["synthetic_control"] is True and res["control_set_hash"] == w["control"]
    assert res["result_kind"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
    assert res["appearance_authority"] == "meshy_source" and res["interface_role"] == "derivative_topology_carrier"
    assert res["source"] == {"path": str(w["source"]), "sha256": w["source_sha"]}
    assert res["interface_sha256"] == FX.sha_file(w["interface"])
    for side in ("left", "right"):
        p = res["packets"][side]
        assert p["sha256"] == FX.sha_file(w[side]) and p["index_map_sha256"] == FX.sha_file(Path(w[side]).with_name(FP.INDEX_MAP_NAME))
        assert Path(p["index_map_path"]).is_file()
    # nodes exactly Relay_Body / Relay_LeftEye / Relay_RightEye, validated by face_assembly
    names = FA.glb_node_names(cand)
    assert names == ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"]
    assert FA.assembly_problems(names, operation="BASELINE_CONSTRUCTION") == []
    g = FP._Glb(cand)
    assert "region_packet" not in g.extras and g.extras["relay_face_metadata"]["verified"] is False
    assert g.extras["relay_face_metadata"]["source"]["sha256"] == w["source_sha"]
    assert PG.read_marker(cand) is None                              # a complete candidate is not a REGION_ONLY artefact
    proof = res["protected_region_proof"]
    assert proof["vertices_outside_windows"] == FX.N - 2 * 36
    assert proof["faces_outside_windows"] > 0
    assert proof["max_abs_position_delta"] == 0.0
    assert proof["uv_identical"] and proof["normals_as_declared_identical"] and proof["window_normals_identical"] and proof["material_assignment_identical"] and proof["reconstructed_images_identical"]
    # independent check of the bytes: outside the windows bit-identical to the interface, inside = the packet's values
    iface = FP._Glb(w["interface"]).face(FP._Glb(w["interface"]).mesh_nodes()[0])
    body = g.face([n for n in g.js["nodes"] if n["name"] == "Relay_Body"][0])
    inw = np.zeros(FX.N, bool)
    inw[FX.window_verts("left") + FX.window_verts("right")] = True
    assert bits_equal(body["pos"][:FX.N][~inw], iface["pos"][~inw])            # positions are KEPT (policy keep_reviewed_carrier_positions_with_measured_distance)
    # normals outside the windows are RECONSTRUCTED from the source (not the interface's): they equal the source's analytic smooth normal mapped into the carrier frame
    used = np.unique(np.concatenate([gr[1].ravel() for gr in body["groups"] if gr[0] in ("budget", "patch", "primitive_0", "primitive_1")]))
    chk = used[(used < FX.N) & ~inw[np.minimum(used, FX.N - 1)]]
    M = np.array(FX.MATRIX)
    ps = body["pos"][chk].astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    gx, gy = -0.0006 * 50.0 * np.cos(ps[:, 0] * 50.0) * np.cos(ps[:, 1] * 50.0), 0.0006 * 50.0 * np.sin(ps[:, 0] * 50.0) * np.sin(ps[:, 1] * 50.0)
    ns = np.stack([gx, gy, np.ones(len(ps))], 1)
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    want = ns @ M[:3, :3]
    want /= np.linalg.norm(want, axis=1, keepdims=True)
    assert (np.einsum("ij,ij->i", want, body["nrm"][chk].astype(np.float64)) > np.cos(np.radians(3.0))).all()
    assert not bits_equal(body["nrm"][chk], iface["nrm"][chk]), "the interface's split/faceted normals must have been replaced"
    assert proof["interface_normals_replaced_outside_windows"] > 0
    wids = FX.window_verts("left") + FX.window_verts("right")
    dl, dr = FX.packet_data("left", w["layout"]), FX.packet_data("right", w["layout"])
    for dd in (dl, dr):
        e = dd["map"] < FX.N
        assert bits_equal(body["nrm"][dd["map"][e]], dd["nrm"][:int(e.sum())]), "packet-authored window normals are kept bit for bit"
    rec = res["reconstruction"]
    assert rec["totals"]["exterior_miss"] == 0 and rec["position_policy"] == FP.RECON_POLICY["position"] and rec["source_sha256"] == w["source_sha"]
    assert {"base", "mr", "normal", "emissive"} <= set(rec["channels_baked"])
    if per_prim:                      # each interface primitive keeps its OWN TEXCOORD_0, bit for bit, outside the windows and on every vertex a preserved face uses
        assert iface["uv_layout"] == body["uv_layout"] == "per_primitive"
        names = [gr[0] for gr in body["groups"]]
        for q, nm in enumerate(["primitive_0", "primitive_1"]):
            keep = body["groups"][names.index(nm)][1]
            assert bits_equal(body["uv_sets"][names.index(nm)][:FX.N][~inw], iface["uv_sets"][q][~inw])
            assert bits_equal(body["uv_sets"][names.index(nm)][np.unique(keep[:len(iface["groups"][q][1]) - 1])], iface["uv_sets"][q][np.unique(keep[:len(iface["groups"][q][1]) - 1])])
    else:
        assert bits_equal(body["uv"][:FX.N][~inw], iface["uv"][~inw])
    d = FX.packet_data("left", w["layout"])
    ids = d["map"][d["map"] < FX.N]
    assert bits_equal(body["pos"][ids], d["pos"][:len(ids)])
    assert len(body["pos"]) == FX.N + 8                              # 4 added vertices per packet, packet-local ids
    assert body["target_names"] == ["Blink"]
    assert {gr[0] for gr in body["groups"]} == ({"primitive_0", "primitive_1", "collar", "shell"} if per_prim else {"budget", "patch", "collar", "shell"})
    assert len(g.mesh_nodes()) == 3


def test_result_is_never_verified_and_carries_no_authority(world):
    res = run(world)
    assert "VERIFIED" not in json.dumps({k: v for k, v in res.items() if k != "candidate_path"}).replace("verified", "")
    assert res["result_kind"] in FA.ASSEMBLY_STATES and res["result_kind"] != "VERIFIED_COMPLETE_BASELINE"
    assert FA.authority_of(res["result_kind"]) == {"current": False, "certified": False, "promoted": False}


def test_deterministic_same_inputs_same_bytes(world):
    a = run(world)
    b = run(world, out_dir=Path(world["out_dir"]).parent / "out2")
    assert a["candidate_sha256"] == b["candidate_sha256"]
    assert a["protected_region_proof"] == b["protected_region_proof"]


def test_registration_identity_is_carried_and_recomputed(tmp_path, layout):
    w = FX.build_world(tmp_path / "a", layout=layout)
    res = run(w)
    r = res["registration"]
    want = FX.registration(w["source_sha"])["registration_id"]
    assert r["available"] is True and r["registration_id"] == want and res["registration_id"] == want and r["role"] == "budget_to_source_registration"
    assert r["transform"]["target_to_source_gltf"] == FX.MATRIX
    meta = FP._Glb(res["candidate_path"]).extras["relay_face_metadata"]
    assert meta["registration_id"] == want and meta["packets"]["left"]["index_map_content_sha256"] == res["packets"]["left"]["index_map_content_sha256"]
    # a matching interface-GLB declaration and a matching ratified record are accepted and named in the origin
    w2 = FX.build_world(tmp_path / "b", interface_registration=FX.registration(FX.sha_file(tmp_path / "a" / "inputs" / "source.glb")), layout=layout)
    assert "interface_glb.asset.extras.registration" in run(w2)["registration"]["origin"]


def test_interface_shape_keys_outside_windows_are_preserved(tmp_path, layout):
    w = FX.build_world(tmp_path / "r", interface_target_names=["Blink"], layout=layout)
    res = run(w)
    assert res["protected_region_proof"]["material_assignment_identical"]
    w2 = FX.build_world(tmp_path / "r2", interface_target_names=["Other"], layout=layout)
    refused(w2, "shape keys")


# ------------------------------------------------------------------ packet binding must-fails
def test_must_fail_packet_index_map_hash_mismatch(world):
    w = world
    npz = Path(w["left"]).with_name(FP.INDEX_MAP_NAME)
    a = FX.npz_arrays(w, "left")
    a["vertex_index_map"] = a["vertex_index_map"][::-1].copy()
    np.savez_compressed(npz, **a)                                    # different bytes, report still records the old hash
    refused(w, "index map hash mismatch")


def test_must_fail_packet_index_map_size_mismatch(world):
    w = world
    npz = Path(w["right"]).with_name(FP.INDEX_MAP_NAME)
    a = FX.npz_arrays(w, "right")
    a["rest_positions"], a["vertex_index_map"] = a["rest_positions"][:-1], a["vertex_index_map"][:-1]
    np.savez_compressed(npz, **a)
    FX.rebind(w, "right")                                            # hash now matches: only the SIZE is wrong
    refused(w, "index map size mismatch")


def test_must_fail_packet_source_sha_differs_from_source_file(world):
    w = world
    shutil.copyfile(w["source"], Path(w["root"]) / "inputs" / "other.glb")
    FX.write_simple_glb(Path(w["root"]) / "inputs" / "other.glb", np.zeros((3, 3), np.float32), np.zeros((3, 3), np.float32), np.zeros((3, 2), np.float32),
                        [(None, np.array([[0, 1, 2]]), 0)], [{"name": "x"}], mesh_name="")
    refused(w, "differs from the source file", source_path=Path(w["root"]) / "inputs" / "other.glb")


def test_must_fail_packet_from_another_product(world):
    FX.edit_sidecar(world, "left", product="lord-z")
    refused(world, "another product|product is 'lord-z'")


def test_must_fail_packet_from_another_lineage(world):
    FX.edit_marker(world, "right", lineage="relay-r1")
    refused(world, "lineage is 'relay-r1'")


def test_must_fail_both_packets_same_side(world):
    refused(world, "same file", right_packet=world["left"])
    # a different file that is also a LEFT packet in the right slot
    FX.write_packet(dict(world, left=world["right"]), "left")       # a genuine LEFT packet written into the right slot
    refused(world, "authored_sides")


def test_must_fail_side_authored_sides_mismatch(world):
    FX.edit_marker(world, "left", authored_sides=["right"])
    FX.edit_sidecar(world, "left", authored_sides=["right"])
    refused(world, "authored_sides")


def test_must_fail_packet_windows_overlap(world):
    d = FX.packet_data("left", world["layout"])
    d["eye"]["name"] = "Relay_RightEye"
    FX.write_packet(world, "right", d)                               # a right packet occupying the LEFT window
    refused(world, "overlap")


def test_must_fail_packet_marked_certifiable(world):
    FX.edit_sidecar(world, "left", certifiable=True)
    refused(world, "certifiable")
    FX.edit_sidecar(world, "left", certifiable=False)
    FX.edit_marker(world, "right", certifiable=True)
    refused(world, "certifiable")


def test_must_fail_packet_without_region_only_marker(world):
    w = world
    FX.rewrite_glb(w["left"], lambda js: js["asset"]["extras"].pop("region_packet"))
    FX.rebind(w, "left")
    refused(w, "REGION_ONLY")
    sc = Path(w["right"]).with_name(FP.SIDECAR_NAME)
    sc.unlink()
    refused(w, "no region-packet.json|REGION_ONLY")


def test_must_fail_missing_eye_object(world):
    def drop(js):
        js["nodes"] = [n for n in js["nodes"] if n["name"] != "Relay_LeftEye"]
        js["scenes"][0]["nodes"] = list(range(len(js["nodes"])))
    FX.rewrite_glb(world["left"], drop)
    FX.rebind(world, "left")
    refused(world, "Relay_LeftEye")


def test_must_fail_other_sides_eye_in_packet(world):
    FX.rewrite_glb(world["left"], lambda js: js["nodes"][1].__setitem__("name", "Relay_RightEye"))
    FX.rebind(world, "left")
    refused(world, "Relay_RightEye|Relay_LeftEye")


def test_must_fail_empty_aperture(world):
    d = FX.packet_data("left", world["layout"])
    d["groups"]["collar"] = np.zeros((0, 3), np.int64)
    FX.write_packet(world, "left", d)
    refused(world, "empty aperture")


def test_must_fail_packet_with_hole_at_the_seam(world):
    d = FX.packet_data("right", world["layout"])
    d["groups"]["budget"] = d["groups"]["budget"][2:]                # a window face the packet failed to carry
    FX.write_packet(world, "right", d)
    refused(world, "boundary")


# ------------------------------------------------------------------ protected exterior
@pytest.mark.parametrize("what", ["position", "normal", "uv"])
def test_must_fail_altered_protected_exterior(world, what):
    d = FX.packet_data("left", world["layout"])
    ring = [k for k, g in enumerate(d["map"][:36]) if (g % FX.NX in (3, 8)) or (g // FX.NX in (3, 8))]
    k = ring[0]
    if what == "position":
        d["pos"][k, 0] += np.float32(1e-6)
    elif what == "normal":
        d["nrm"][k] = np.array([0, 1, 0], np.float32)
    else:                                   # per_primitive: a ring vertex's UV is protected only in the primitive its declared set names, so alter all of them
        d["uv"][ring, 1] += np.float32(0.001)
    FX.write_packet(world, "left", d)
    refused(world, "protected exterior")


def test_must_fail_altered_protected_exterior_material(world):
    d = FX.packet_data("left", world["layout"])
    w = world
    # the packet's `budget` faces draw with the (differently defined) `patch` material: the interface says budget -> budget
    def swap(js):
        for pr in js["meshes"][0]["primitives"]:
            if pr["extras"]["group"] == "budget":
                pr["material"] = 1
    FX.write_packet(w, "left", d)
    FX.rewrite_glb(w["left"], swap)
    FX.rebind(w, "left")
    refused(w, "materials changed")


def test_must_fail_changed_shared_material_definition(world):
    def recolour(js):
        js["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"] = [0.1, 0.1, 0.1, 1.0]
    FX.rewrite_glb(world["right"], recolour)
    FX.rebind(world, "right")
    refused(world, "materials changed")


# ------------------------------------------------------------------ interface, source, eligibility
def test_must_fail_interface_hash_not_in_contract(world):
    c = Path(world["root"]) / FP.ASSEMBLY_CONTRACT
    doc = json.loads(c.read_text("utf-8"))
    doc["interface_inputs"][0]["sha256"] = "0" * 64
    c.write_text(json.dumps(doc), "utf-8")
    refused(world, "not the exact Codex-reviewed topology interface")


def test_must_fail_interface_used_as_appearance_source(world):
    refused(world, "never the appearance source", source_path=world["interface"])
    shutil.copyfile(world["interface"], Path(world["root"]) / "inputs" / "interface-copy.glb")     # same bytes under another name
    refused(world, "never the appearance source", source_path=Path(world["root"]) / "inputs" / "interface-copy.glb")


def test_must_fail_eligibility_reports_rejected_or_superseded_packet(world):
    refused(world, "not eligible: REJECTED by ruling", eligibility=lambda side, sha: ["REJECTED by ruling"] if side == "right" else [])
    refused(world, "left packet .* not eligible: superseded", eligibility=lambda side, sha: ["superseded"] if side == "left" else [])


def test_must_fail_no_eligibility_resolver_unless_synthetic(world):
    refused(world, "no eligibility resolver", synthetic_control=False, eligibility=None)


def test_must_fail_bad_control_set_hash(world):
    refused(world, "control_set_hash", control_set_hash="xyz")
    refused(world, "another control set", control_set_hash="1" * 64)


def test_candidate_inventory_is_validated_with_face_assembly(world, monkeypatch):
    seen = []
    real = FA.assembly_problems

    def spy(names, **kw):
        seen.append(list(names))
        return real(names, **kw)
    monkeypatch.setattr(FP.FA, "assembly_problems", spy)
    run(world)
    assert ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"] in seen
    assert len(seen) >= 2                                            # once before writing, once on the written bytes
    shutil.rmtree(world["out_dir"])
    monkeypatch.setattr(FP.FA, "assembly_problems", lambda names, **kw: ["Relay_LeftEye is missing"])
    refused(world, "Relay_LeftEye is missing")


def test_existing_candidate_is_never_overwritten(world):
    run(world)
    with pytest.raises(FP.ProducerRefused, match="already exists"):
        run(world)


def test_candidate_cannot_sit_beside_a_region_only_marker(world):
    out = Path(world["out_dir"])
    out.mkdir(parents=True)
    (out / FP.SIDECAR_NAME).write_text("{}", "utf-8")
    with pytest.raises(FP.ProducerRefused, match="REGION_ONLY marker"):
        run(world)
