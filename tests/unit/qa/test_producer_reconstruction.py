"""Source reconstruction of the producer's derivative carrier (Codex ruling: NO normals-only repair).  Host only; numpy + PIL; no Blender, no Unity.

The splice alone leaves the interface's faceted split normals, its own UV layout and its re-baked textures.  After the splice the producer restores the carrier's channels from the approved
Meshy source with hit evidence: positions KEPT with a measured distance, normals from the source barycentrics, base colour, metallic/roughness, normal map, emission, alpha, and the material
images, while the packet-native groups and eye nodes are left exactly as the packets authored them.  An unresolved exterior miss refuses and writes nothing.  Every source here is SYNTHETIC
(never Relay evidence); the reference real-data finding lives in docs/afgen/relay-baseline/RECONSTRUCTION-LANE.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_carrier_bake as CB
from factory.qa import face_producer as FP
from factory.qa import face_producer_record as REC
from tests.unit.qa import face_fixtures as FX
from tests.unit.qa import test_face_producer_record as PR
from tests.unit.qa.test_face_producer_record import good  # noqa: F401  (fixture)
from tests.unit.qa.test_face_records_live import repo  # noqa: F401  (fixture used by `good`)


@pytest.fixture(params=FX.LAYOUTS)
def layout(request):
    return request.param


def run(w, **over):
    return FP.produce(w["root"], **FX.produce_kwargs(w, **over))


def refused(w, match, **over):
    with pytest.raises(FP.ProducerRefused, match=match):
        run(w, **over)
    for stray in (FP.CANDIDATE_NAME, FP.RECON_EVIDENCE_NAME, FP.RECON_HITS_NAME):
        assert not (Path(w["out_dir"]) / stray).exists(), f"a refused production must not leave {stray}"


def body_of(path):
    g = FP._Glb(path)
    return g, g.face([n for n in g.js["nodes"] if n["name"] == "Relay_Body"][0])


def decode(img_bytes):
    import io

    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(img_bytes)))


def material_images(g, name):
    """{channel: decoded RGBA/RGB array} of the written material `name`."""
    idx = [m.get("name") for m in g.js["materials"]].index(name)
    canon, out = g.canon_material(idx), {}
    pbr = canon.get("pbrMetallicRoughness", {})
    for ch, tex in (("base", pbr.get("baseColorTexture")), ("mr", pbr.get("metallicRoughnessTexture")), ("normal", canon.get("normalTexture")), ("emissive", canon.get("emissiveTexture"))):
        if tex:
            out[ch] = decode(g.blob(tex["$image_sha256"])[0])
    return canon, out


# ------------------------------------------------------------------ every channel reaches the candidate
def test_every_source_channel_is_restored_into_the_interface_atlas(tmp_path, layout):
    w = FX.build_world(tmp_path / "w", layout=layout)
    res = run(w)
    rec = res["reconstruction"]
    assert set(rec["channels_baked"]) == {"base", "mr", "normal", "emissive"} and rec["totals"]["exterior_miss"] == 0 and rec["totals"]["texel_hit"] > 0
    assert rec["reconstructed_groups"] == (["budget", "patch"] if layout == "shared" else ["primitive_0", "primitive_1"]) and rec["native_groups_untouched"] == ["collar", "shell"]
    g, body = body_of(res["candidate_path"])
    mname = "budget" if layout == "shared" else FX.REAL_MATERIALS[0]
    canon, imgs = material_images(g, mname)
    assert set(imgs) == {"base", "mr", "normal", "emissive"} and imgs["base"].shape[:2] == (FX.TEX_PX, FX.TEX_PX)
    # a budget-group vertex well outside both windows: the texel under its UV carries the SOURCE at the registered position (gradients: red = source u, green = source v)
    M = np.array(FX.MATRIX)
    inw = np.zeros(FX.N, bool)
    inw[FX.window_verts("left") + FX.window_verts("right")] = True
    gnames = [gr[0] for gr in body["groups"]]
    tris = body["groups"][gnames.index("budget" if layout == "shared" else "primitive_0")][1]
    used = np.unique(tris[~inw[tris].any(1)])
    uvb = body["uv"] if layout == "shared" else body["uv_sets"][gnames.index("primitive_0")]
    checked = 0
    for v in used[::7]:
        i, j = v % FX.NX, v // FX.NX
        if not (2 <= i <= 18 and 2 <= j <= 10) or (i, j) == (10, 6):
            continue
        ps = body["pos"][v].astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        us, vs = (ps[0] + FX.SRC_EXTENT[0]) / (2 * FX.SRC_EXTENT[0]), 1.0 - (ps[1] + FX.SRC_EXTENT[1]) / (2 * FX.SRC_EXTENT[1])
        px, py = int(np.clip(uvb[v][0] * FX.TEX_PX, 0, FX.TEX_PX - 1)), int(np.clip(uvb[v][1] * FX.TEX_PX, 0, FX.TEX_PX - 1))
        assert abs(int(imgs["base"][py, px, 0]) - 255 * us) < 14 and abs(int(imgs["base"][py, px, 1]) - 255 * vs) < 14, "base colour comes from the source"
        assert abs(int(imgs["mr"][py, px, 1]) - (40 + 160 * vs)) < 18 and abs(int(imgs["mr"][py, px, 2]) - (20 + 200 * us)) < 18, "metallic / roughness come from the source"
        nz = imgs["normal"][py, px].astype(np.float64) / 255.0 * 2 - 1
        assert nz[2] > 0.6 and abs(nz[0] - (60 * np.sin(us * 6.0)) / 128.0) < 0.2, "the normal map is the source's, re-expressed in the carrier frame"
        if abs(us - 0.5) > 0.08:
            assert (imgs["emissive"][py, px, 0] > 100) == (us > 0.5), "emission comes from the source"
        checked += 1
    assert checked >= 5
    assert canon["pbrMetallicRoughness"]["baseColorTexture"]["$image_sha256"] in rec_images(res)


def rec_images(res):
    ev = json.loads((Path(res["candidate_path"]).parent / res["reconstruction"]["evidence_path"]).read_text("utf-8"))["evidence"]
    return set(ev["outputs"]["material_images_sha256"])


def test_alpha_reaches_the_candidate_material_and_the_base_image(tmp_path):
    w = FX.build_world(tmp_path / "w", source_kwargs={"alpha": True})
    res = run(w)
    g, body = body_of(res["candidate_path"])
    canon, imgs = material_images(g, "budget")
    assert canon["alphaMode"] == "BLEND" and imgs["base"].shape[2] == 4 and imgs["base"][..., 3].min() < 120 and imgs["base"][..., 3].max() > 180, "the source alpha is restored"
    assert "alpha_mode" in json.dumps(json.loads((Path(res["candidate_path"]).parent / FP.RECON_EVIDENCE_NAME).read_text("utf-8"))["evidence"]["source"]) and \
        json.loads((Path(res["candidate_path"]).parent / FP.RECON_EVIDENCE_NAME).read_text("utf-8"))["evidence"]["source"]["alpha_mode"] == "BLEND"


def test_a_source_without_a_channel_does_not_get_one_invented(tmp_path):
    w = FX.build_world(tmp_path / "w", source_kwargs={"base_only": True})
    res = run(w)
    g, _b = body_of(res["candidate_path"])
    canon, imgs = material_images(g, "budget")
    assert set(imgs) == {"base"} and "normalTexture" not in canon and "emissiveTexture" not in canon
    assert res["reconstruction"]["channels_baked"] == ["base"]


# ------------------------------------------------------------------ exterior misses refuse and write nothing
def test_a_source_that_does_not_cover_the_carrier_refuses_with_no_output(tmp_path, layout):
    w = FX.build_world(tmp_path / "w", layout=layout, source_kwargs={"extent": (0.02, 0.10)})
    refused(w, "UNRESOLVED_EXTERIOR_MISS.*no source surface within")


def test_a_source_far_from_the_carrier_refuses(tmp_path):
    w = FX.build_world(tmp_path / "w", source_kwargs={"shift_z": 0.5})
    refused(w, "UNRESOLVED_EXTERIOR_MISS")


def test_an_in_chart_texel_miss_refuses_and_writes_nothing(tmp_path, monkeypatch):
    real = CB.bake_textures

    def with_a_miss(src, mat, mesh, tri_uv, st):
        maps, ev, cover = real(src, mat, mesh, tri_uv, st)
        ev["would_refuse"], ev["would_refuse_reasons"] = True, ["group 'budget': 1 in-chart texel(s) with no admissible source surface within 0.02 m"]
        return maps, ev, cover
    monkeypatch.setattr(CB, "bake_textures", with_a_miss)
    refused(FX.build_world(tmp_path / "w"), "UNRESOLVED_EXTERIOR_MISS.*in-chart texel")


def test_the_texture_size_override_is_for_synthetic_controls_only(tmp_path):
    w = FX.build_world(tmp_path / "w")
    with pytest.raises(FP.ProducerRefused, match="only be overridden by a synthetic control"):
        FP.produce(w["root"], **FX.produce_kwargs(w, synthetic_control=False, eligibility=lambda *a: [], texture_sizes={"budget": 8}))


# ------------------------------------------------------------------ the mini carrier: orientation, ambiguity, kept policy (FP._reconstruct directly)
def mini(tmp_path, *, lift=0.0, reverse=False, double_sided=True, source_kwargs=None, keep=False, normals=(0.0, 0.0, 1.0)):
    src = tmp_path / "mini-source.glb"
    FX.write_source(src, **(source_kwargs or {}))
    xy = np.array([[0.010, 0.020], [0.025, 0.020], [0.010, 0.035]])
    pos = np.column_stack([xy, FX.source_z(xy[:, 0], xy[:, 1]) + lift]).astype(np.float32)
    tris = np.array([[0, 2, 1] if reverse else [0, 1, 2]], np.int64)
    uv = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8]], np.float32)
    reg = {"registration_id": "7" * 64, "transform": {"target_to_source_gltf": np.eye(4).tolist()}}
    nrm = np.tile(np.array([normals], np.float32), (3, 1))
    out = FP._reconstruct(src, FX.sha_file(src), reg, pos=pos, nrm=nrm, uv_shared=uv, groups=[("budget", tris, "budget", None)], g_mat={"budget": "budget"},
                          keep=np.full(3, keep, bool), iface_canon={"budget": {"doubleSided": True} if double_sided else {}}, texture_sizes={"budget": 32})
    return out, pos, nrm


def test_a_carrier_on_the_source_has_no_misses_and_keeps_its_positions(tmp_path):
    out, pos, _nrm = mini(tmp_path)
    ev = out["evidence"]
    assert ev["totals"]["exterior_miss"] == 0 and ev["vertex_correspondence"]["facing_opposite"]["nearest_surface_opposite"] == 0
    assert ev["vertex_correspondence"]["distance_m"]["max"] < 5e-5, "the measured distance of the kept positions is recorded"
    assert ev["outputs"]["positions_sha256"] == FP._arr_sha(np.ascontiguousarray(pos)) and ev["policy"]["position"] == "keep_reviewed_carrier_positions_with_measured_distance"
    assert ev["source"]["triangle_array_sha256"] and len(ev["hits"]["vertex_source_triangles_sha256"]) == 64
    n = out["nrm"]
    assert (n[:, 2] > 0.999).all() and np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6)


def test_packet_authored_normals_are_kept_and_everything_else_comes_from_the_source(tmp_path):
    out, _pos, nrm = mini(tmp_path, keep=True, normals=(0.6, 0.0, 0.8))
    assert out["nrm"].tobytes() == nrm.tobytes() and out["evidence"]["carrier"]["normals_packet_authored_kept"] == 3
    out2, _p, _n = mini(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, keep=False, normals=(0.6, 0.0, 0.8))
    assert (out2["nrm"][:, 2] > 0.99).all() and out2["evidence"]["carrier"]["normals_reconstructed"] == 3


def test_facing_mismatch_on_the_surface_is_recorded_not_hidden_and_kept_on_a_double_sided_material(tmp_path):
    out, _p, _n = mini(tmp_path, reverse=True)
    vc = out["evidence"]["vertex_correspondence"]
    assert vc["facing_opposite"]["nearest_surface_opposite"] == 3 and vc["facing_opposite"]["kept_opposite_within_1mm"] == 3
    assert vc["facing_opposite"]["opposite_touching_a_reversed_winding_triangle"] == 3 and vc["facing_dot"]["negative"] == 3
    assert vc["carrier_triangles_with_winding_opposing_the_source"]["count"] == 1 and vc["carrier_triangles_with_winding_opposing_the_source"]["materials_double_sided"] == {"budget": True}
    assert (out["nrm"][:, 2] > 0.99).all(), "the orientation of the shading normal comes from the source, not from the reversed carrier winding"


def test_a_reversed_triangle_on_a_single_sided_material_refuses(tmp_path):
    with pytest.raises(FP.ProducerRefused, match="single-sided.*holes"):
        mini(tmp_path, reverse=True, double_sided=False)


def test_a_facing_mismatch_beyond_the_declared_bound_refuses(tmp_path):
    with pytest.raises(FP.ProducerRefused, match="UNRESOLVED_EXTERIOR_MISS.*face away from every source surface within"):
        mini(tmp_path, reverse=True, lift=0.005)


def test_a_miss_in_the_mini_carrier_refuses(tmp_path):
    with pytest.raises(FP.ProducerRefused, match="UNRESOLVED_EXTERIOR_MISS.*no source surface within"):
        mini(tmp_path, lift=0.5)


def test_ambiguity_is_recorded_for_a_two_layer_source(tmp_path):
    out, _p, _n = mini(tmp_path, source_kwargs={"layers": "front_first"})
    ev = out["evidence"]
    assert ev["vertex_correspondence"]["ambiguous"] == 3 and ev["totals"]["texel_ambiguous"] > 0, "a coincident back layer is AMBIGUOUS and counted, not hidden"
    assert ev["totals"]["exterior_miss"] == 0 and (out["nrm"][:, 2] > 0.99).all()


def test_a_back_layer_nearest_triangle_is_reoriented_to_the_compatible_layer(tmp_path):
    out, _p, _n = mini(tmp_path, source_kwargs={"layers": "back_first"})
    fo = out["evidence"]["vertex_correspondence"]["facing_opposite"]
    assert fo["nearest_surface_opposite"] == 3 and fo["reoriented_to_compatible_layer_within_1mm"] == 3 and fo["kept_opposite_within_1mm"] == 0
    assert out["evidence"]["vertex_correspondence"]["facing_dot"]["negative"] == 0 and (out["nrm"][:, 2] > 0.99).all()
    assert fo["opposite_on_no_reversed_triangle_back_layer_or_thin_sheet"] == 3


# ------------------------------------------------------------------ native packet content is untouched; protected proofs are exact
def test_packet_native_groups_eyes_and_window_geometry_are_exactly_the_packets(tmp_path, layout):
    w = FX.build_world(tmp_path / "w", layout=layout)
    res = run(w)
    g, body = body_of(res["candidate_path"])
    names = [gr[0] for gr in body["groups"]]
    for side in ("left", "right"):
        d = FX.packet_data(side, layout)
        new_ids = d["map"][d["map"] >= FX.N] - FX.N + (FX.N if side == "left" else FX.N + 4)
        for grp in ("collar", "shell"):
            t = body["groups"][names.index(grp)][1]
            assert len(t) > 0
        assert np.array_equal(body["pos"][new_ids].view(np.uint8), d["pos"][-4:].view(np.uint8)) and np.array_equal(body["nrm"][new_ids].view(np.uint8), d["nrm"][-4:].view(np.uint8))
        eye = [n for n in g.js["nodes"] if n["name"] == d["eye"]["name"]][0]
        e = g.eye(eye)
        assert np.array_equal(e["pos"].view(np.uint8), np.asarray(d["eye"]["vertices"], np.float32).view(np.uint8)), "the eye node geometry is the packet's"
    proof = res["protected_region_proof"]
    assert all(proof[k] is True for k in proof if k.endswith("_identical")) and proof["identical"] and proof["max_abs_position_delta"] == 0.0
    assert proof["interface_normals_replaced_outside_windows"] > 0 and proof["window_normals_identical"] and proof["normals_as_declared_identical"]


def test_the_collar_and_shell_materials_are_the_packets_not_the_source(tmp_path):
    w = FX.build_world(tmp_path / "w")
    res = run(w)
    g, _b = body_of(res["candidate_path"])
    names = [m["name"] for m in g.js["materials"]]
    assert "socket_interior" in names or any(n not in ("budget", "patch") for n in names)
    for n in names:
        if n not in ("budget", "patch"):
            canon = g.canon_material(names.index(n))
            assert "meshy" not in json.dumps(canon).lower()


def test_deterministic_output_hash_and_evidence(tmp_path, layout):
    w = FX.build_world(tmp_path / "w", layout=layout)
    a = run(w)
    b = run(w, out_dir=Path(w["out_dir"]).parent / "out2")
    assert a["candidate_sha256"] == b["candidate_sha256"]
    assert a["reconstruction"]["evidence_sha256"] == b["reconstruction"]["evidence_sha256"]
    assert a["reconstruction"]["evidence_file_sha256"] == b["reconstruction"]["evidence_file_sha256"] and a["reconstruction"]["hits_file_sha256"] == b["reconstruction"]["hits_file_sha256"]


def test_the_evidence_file_is_complete_and_recomputes(tmp_path):
    w = FX.build_world(tmp_path / "w")
    res = run(w)
    d = Path(res["candidate_path"]).parent
    doc = json.loads((d / FP.RECON_EVIDENCE_NAME).read_text("utf-8"))
    ev = doc["evidence"]
    assert doc["candidate_sha256"] == res["candidate_sha256"] and doc["interface_sha256"] == res["interface_sha256"] and doc["source_sha256"] == w["source_sha"]
    assert FP._canon_sha({k: v for k, v in ev.items() if k != "evidence_sha256"}) == ev["evidence_sha256"] == res["reconstruction"]["evidence_sha256"]
    for key in ("hit", "miss", "ambiguous", "distance_m", "facing_dot", "facing_opposite"):
        assert key in ev["vertex_correspondence"]
    bk = ev["bake"]["budget"]
    for key in ("hit_texels", "miss_texels", "ambiguous_texels", "distance_m", "facing_dot", "chart_texels", "miss_texels_sha256"):
        assert key in bk
    assert ev["totals"]["exterior_miss"] == 0 and ev["source"]["triangles"] > 100 and ev["source"]["triangle_array_sha256"]
    z = np.load(d / FP.RECON_HITS_NAME)
    assert {"unique_position_source_triangle", "unique_position_barycentric", "unique_position_distance_m", "unique_position_facing_dot", "unique_position_ambiguous"} <= set(z.files)
    assert len(z["unique_position_source_triangle"]) == ev["vertex_correspondence"]["unique_positions"] and (z["unique_position_source_triangle"] >= 0).all()
    assert FP.reconstruction_policy_sha256() == ev["policy_sha256"]


def test_a_written_receipt_pair_validates_the_real_producer_output(tmp_path):
    """The full chain on REAL producer output: produce -> records -> reader (receipt_extension_problems re-reads the evidence file and the candidate bytes)."""
    w = FX.build_world(tmp_path / "w" / "synthetic-control" / "repo")
    res = run(w, out_dir=Path(w["root"]) / "builds" / "synthetic-control" / "out")
    assert REC.result_problems(res) == []
    base = Path(w["root"]) / "builds" / "synthetic-control" / "recs"
    refs = REC.write_producer_records(w["root"], res, interface_path=w["interface"], product="relay", lineage="relay-v1", plan_id="p", writer_id="w", operation_id="o",
                                      record_path=base / "op.json", invocation_path=base / "inv.json", receipt_path=base / "receipt.json", tool=PR.TOOL)
    assert REC.receipt_extension_problems(w["root"], Path(w["root"]) / refs["receipt"]["path"]) == []


# ------------------------------------------------------------------ the record / receipt require, bind and re-verify the evidence
def _rewrite(good, mutate_result=None):
    r = good.repo
    res = PR.make_result(r, good.pair, tag="n")
    if mutate_result:
        mutate_result(res)
    return res


def test_a_result_without_the_bake_evidence_is_refused_and_writes_nothing(good):
    res = PR.make_result(good.repo, good.pair, tag="n")
    del res["reconstruction"]
    with pytest.raises(REC.RecordRefused, match="lacks 'reconstruction'"):
        PR.write(good.repo, res, tag="neg")
    res = PR.make_result(good.repo, good.pair, tag="n2", reconstruction={})
    with pytest.raises(REC.RecordRefused, match="evidence block is missing"):
        PR.write(good.repo, res, tag="neg")
    assert not (Path(good.repo) / PR.BASE / "neg").exists()


@pytest.mark.parametrize("totals,match", [
    ({"exterior_miss": 1}, "exterior_miss"), ({"vertex_miss": 2, "exterior_miss": 2}, "vertex_miss"), ({"texel_miss": 6, "exterior_miss": 6}, "texel_miss"),
    ({"texel_hit": 0}, "nothing was baked"), ({"chart_texels": 0}, "nothing was baked")])
def test_an_unresolved_exterior_miss_or_an_empty_bake_cannot_be_recorded(good, totals, match):
    res = PR.make_result(good.repo, good.pair, tag="n")
    cand = Path(good.repo) / res["candidate_path"]
    res["reconstruction"] = FX.scaffold_reconstruction(cand, source_sha=PR.T.SRC, interface_sha=PR.T.IFACE, registration_id=PR.REGISTRATION["registration_id"], totals=totals)
    with pytest.raises(REC.RecordRefused, match=match):
        PR.write(good.repo, res, tag="neg")


def test_the_receipt_schema_requires_the_reconstruction_block(good):
    rcp = json.loads(json.dumps(good.rcp))
    del rcp["reconstruction"]
    assert any("reconstruction" in m for m in REC.receipt_problems(rcp, good.rec))
    rcp2 = json.loads(json.dumps(good.rcp))
    rcp2["reconstruction"]["totals"]["exterior_miss"] = 3
    assert REC.receipt_problems(rcp2, good.rec), "an exterior miss in the receipt block is refused"


def _extension(good, receipt=None):
    r = good.repo
    return REC.receipt_extension_problems(r, r / (receipt or good.refs["receipt"]["path"]))


def _evidence_paths(good):
    cand = Path(good.repo) / good.result["candidate_path"]
    return cand.parent / FP.RECON_EVIDENCE_NAME, cand.parent / FP.RECON_HITS_NAME


def test_edited_evidence_is_stale(good):
    ev_path, _h = _evidence_paths(good)
    doc = json.loads(ev_path.read_text("utf-8"))
    doc["evidence"]["totals"]["texel_hit"] = 1
    ev_path.write_text(json.dumps(doc, indent=1, sort_keys=True), "utf-8")
    assert any("stale evidence" in m or "hashes" in m for m in _extension(good))


def test_a_missing_evidence_or_hit_file_is_unmeasured(good):
    ev_path, hit_path = _evidence_paths(good)
    hit_path.unlink()
    assert any("hit-array file" in m and "missing" in m for m in _extension(good))
    ev_path.unlink()
    assert any("evidence file" in m and "missing" in m for m in _extension(good))


def test_evidence_of_another_candidate_is_foreign(good):
    """Evidence that is internally valid (hashes recomputed, file re-bound in a fresh result) but made for OTHER bytes is refused by the reader."""
    r = good.repo
    res = PR.make_result(r, good.pair, tag="other")
    cand = Path(r) / res["candidate_path"]
    other = Path(r) / PR.BASE / "other"
    FX.scaffold_candidate(other / "face2.glb", tag=b"z")
    foreign = FX.scaffold_reconstruction(other / "face2.glb", source_sha=PR.T.SRC, interface_sha=PR.T.IFACE, registration_id=PR.REGISTRATION["registration_id"])
    # graft the foreign evidence files next to the real candidate and bind them in a new receipt
    for name in (FP.RECON_EVIDENCE_NAME, FP.RECON_HITS_NAME):
        (cand.parent / name).write_bytes((other / name).read_bytes())
    res["reconstruction"] = foreign
    refs, kw = PR.write(r, res, tag="graft")
    probs = REC.receipt_extension_problems(r, r / refs["receipt"]["path"])
    assert any("foreign or stale evidence" in m or "not the reconstruction the evidence hashes" in m for m in probs), probs


@pytest.mark.parametrize("over,match", [
    (dict(ev_over={"outputs": {"normals_sha256": "e" * 64, "material_images_sha256": []}}), "normals are not the reconstruction"),
    (dict(doc_over={"candidate_sha256": "e" * 64}), "foreign or stale"),
    (dict(doc_over={"source_sha256": "e" * 64}), "foreign or stale"),
    (dict(doc_over={"interface_sha256": "e" * 64}), "foreign or stale"),
    (dict(doc_over={"registration_id": "e" * 64}), "foreign or stale"),
])
def test_foreign_or_inconsistent_evidence_is_refused_by_the_reader(good, over, match):
    r = good.repo
    res = PR.make_result(r, good.pair, tag="forge")
    cand = Path(r) / res["candidate_path"]
    res["reconstruction"] = FX.scaffold_reconstruction(cand, source_sha=PR.T.SRC, interface_sha=PR.T.IFACE, registration_id=PR.REGISTRATION["registration_id"], **over)
    refs, _kw = PR.write(r, res, tag="forge")
    probs = REC.receipt_extension_problems(r, r / refs["receipt"]["path"])
    assert any(re_search(match, m) for m in probs), probs


@pytest.mark.parametrize("over,match", [
    (dict(ev_over={"source": {"sha256": "e" * 64, "triangle_array_sha256": "a" * 64, "channels": ["base"]}}), "different source"),
    (dict(ev_over={"policy_sha256": "e" * 64}), "current reconstruction policy"),
    (dict(ev_over={"registration_id": "e" * 64}), "different registration")])
def test_evidence_of_another_source_registration_or_policy_cannot_even_be_recorded(good, over, match):
    r = good.repo
    res = PR.make_result(r, good.pair, tag="forge2")
    cand = Path(r) / res["candidate_path"]
    res["reconstruction"] = FX.scaffold_reconstruction(cand, source_sha=PR.T.SRC, interface_sha=PR.T.IFACE, registration_id=PR.REGISTRATION["registration_id"], **over)
    with pytest.raises(REC.RecordRefused, match=match):
        PR.write(r, res, tag="neg")
    assert not (Path(r) / PR.BASE / "neg").exists()


def re_search(pattern, text):
    import re
    return re.search(pattern, text) is not None


def test_the_candidate_bytes_must_contain_the_reconstructed_images(good):
    r = good.repo
    res = PR.make_result(r, good.pair, tag="img")
    cand = Path(r) / res["candidate_path"]
    res["reconstruction"] = FX.scaffold_reconstruction(cand, source_sha=PR.T.SRC, interface_sha=PR.T.IFACE, registration_id=PR.REGISTRATION["registration_id"],
                                                       ev_over={"outputs": {"normals_sha256": FP._arr_sha(np.ascontiguousarray(body_of(cand)[1]["nrm"], np.float32)),
                                                                           "material_images_sha256": ["f" * 64]}})
    refs, _kw = PR.write(r, res, tag="img")
    assert any("does not contain the reconstructed material images" in m for m in REC.receipt_extension_problems(r, r / refs["receipt"]["path"]))


def test_the_good_receipt_reads_clean_end_to_end(good):
    assert _extension(good) == []
