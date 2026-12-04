"""The REAL interface layout (docs/afgen/relay-baseline/PACKET-FORMAT.md, "Real interface layout"): two anonymous primitives, each with its OWN TEXCOORD_0 accessor, no
extras.group, materials `BakedMaterial` / `eye_patch_original_chart`.  The synthetic `per_primitive` world mirrors it; the whole must-fail set of test_face_producer.py also runs
against it.  These tests cover what only that layout has: per-primitive UV preservation and the packet UV carried ONLY through the declared `vertex_uv_set`, the explicit
budget/patch -> primitive_0/primitive_1 mapping, and the refusals where the file cannot answer.  A read-only structural check of the real file runs when it is present.
Host only; no application; never Relay evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_producer as FP
from tests.unit.qa import face_fixtures as FX


@pytest.fixture()
def world(tmp_path):
    return FX.build_world(tmp_path / "repo", layout="per_primitive")


def run(w, **over):
    return FP.produce(w["root"], **FX.produce_kwargs(w, **over))


def refused(w, match, **over):
    with pytest.raises(FP.ProducerRefused, match=match):
        run(w, **over)
    assert not (Path(w["out_dir"]) / FP.CANDIDATE_NAME).exists()


def bits(a, b):
    return a.shape == b.shape and np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


def body_of(path):
    g = FP._Glb(path)
    return g, g.face([n for n in g.js["nodes"] if n.get("name") == "Relay_Body"][0])


# ------------------------------------------------------------------ the layout as the producer reads it
def test_interface_layout_is_read_as_the_real_one(world):
    ig = FP._Glb(world["interface"])
    f = ig.face(ig.mesh_nodes()[0])
    assert f["uv_layout"] == "per_primitive" and [g[0] for g in f["groups"]] == ["primitive_0", "primitive_1"]
    assert [g[2] for g in f["groups"]] == list(FX.REAL_MATERIALS)
    assert not bits(f["uv_sets"][0], f["uv_sets"][1])
    names, T, G, n = FP.interface_faces(ig)
    assert names == ["primitive_0", "primitive_1"] and n == FX.N and len(T) == sum(len(g[1]) for g in f["groups"])


def test_every_primitive_keeps_its_own_uv_and_the_packet_uv_travels_only_through_the_declaration(world):
    d = {s: FX.packet_data(s, "per_primitive") for s in ("left", "right")}
    owner = FX.patch_owner()
    # move the UV of every window-INTERIOR vertex (no preserved face touches it): it must land in exactly the primitive the packet declares
    for side, dd in d.items():
        i0, i1, j0, j1 = FX.WINDOWS[side]
        for k, g in enumerate(dd["map"][:36]):
            if i0 < g % FX.NX < i1 and j0 < g // FX.NX < j1:
                dd["uv"][k] += np.float32(0.002)           # small: the reconstruction bakes into this atlas and refuses overlapping charts, so the move must stay inside its cell
        FX.write_packet(world, side, dd)
    res = run(world)
    ig = FP._Glb(world["interface"])
    iface = ig.face(ig.mesh_nodes()[0])
    cg, c = body_of(res["candidate_path"])
    names = [g[0] for g in c["groups"]]
    u0, u1 = c["uv_sets"][names.index("primitive_0")], c["uv_sets"][names.index("primitive_1")]
    saw0 = saw1 = 0
    for side, dd in d.items():
        i0, i1, j0, j1 = FX.WINDOWS[side]
        for k, g in enumerate(dd["map"][:36]):
            if not (i0 < g % FX.NX < i1 and j0 < g // FX.NX < j1):
                continue
            used0 = g in np.unique(c["groups"][names.index("primitive_0")][1])
            used1 = g in np.unique(c["groups"][names.index("primitive_1")][1])
            if owner[g] == 1 and used1:                  # declared set 1: primitive_1 carries the packet UV; primitive_0 keeps the interface's own
                assert bits(u1[g], dd["uv"][k]) and bits(u0[g], iface["uv_sets"][0][g])
                saw1 += 1
            elif owner[g] == 0 and used0:                # declared set 0
                assert bits(u0[g], dd["uv"][k]) and bits(u1[g], iface["uv_sets"][1][g])
                saw0 += 1
    assert saw0 and saw1, "the synthetic windows must exercise both primitives"
    proof = res["protected_region_proof"]
    assert proof["uv_identical"] and proof["identical"] and proof["max_abs_position_delta"] == 0.0
    assert {"primitive_0", "primitive_1", "collar", "shell"} == set(names)
    assert [cg.material_name(p) for p in cg.js["meshes"][0]["primitives"] if p["extras"]["group"] in ("primitive_0", "primitive_1")] == list(FX.REAL_MATERIALS)
    # the interface's own materials (real names) are carried by name and content
    assert [m["name"] for m in cg.js["materials"][:2]] == list(FX.REAL_MATERIALS)


def _split_uv(dd, t):
    """The centroid, in the interface's primitive_0 (budget) UV set, of the split triangle's corners: a point inside that face's own chart."""
    return FX.interface_arrays()[2][dd["map"][t]].mean(0, keepdims=True).astype(np.float32)


def test_a_new_vertex_in_a_mapped_group_carries_its_uv_only_for_the_declared_set(world):
    def split_budget_face(dd, uv_set_of_new):
        t = dd["groups"]["budget"][0]
        x = len(dd["map"])
        dd["pos"] = np.vstack([dd["pos"], dd["pos"][t].mean(0)]).astype(np.float32)
        dd["nrm"] = np.vstack([dd["nrm"], dd["nrm"][t].mean(0)]).astype(np.float32)
        dd["uv"] = np.vstack([dd["uv"], _split_uv(dd, t)])          # inside the split face's own primitive_0 chart: a non-overlapping atlas
        dd["delta"] = np.vstack([dd["delta"], np.zeros((1, 3), np.float32)])
        dd["map"] = np.concatenate([dd["map"], [FX.N + 4]])
        dd["uv_set"] = np.concatenate([dd["uv_set"], [uv_set_of_new]])
        a, b, c = (int(v) for v in t)
        dd["groups"]["budget"] = np.vstack([[[a, b, x], [b, c, x], [c, a, x]], dd["groups"]["budget"][1:]]).astype(np.int64)
        return x
    d = FX.packet_data("left", "per_primitive")
    split_budget_face(d, -1)
    FX.write_packet(world, "left", d)
    refused(world, "declare no UV for that primitive")
    d = FX.packet_data("left", "per_primitive")
    split_budget_face(d, 0)
    FX.write_packet(world, "left", d)
    res = run(world)
    _g, c = body_of(res["candidate_path"])
    names = [g[0] for g in c["groups"]]
    d0 = FX.packet_data("left", "per_primitive")
    want = _split_uv(d0, d0["groups"]["budget"][0])[0]
    assert bits(c["uv_sets"][names.index("primitive_0")][FX.N + 4], want)


# ------------------------------------------------------------------ refusals
def test_must_fail_packet_without_vertex_uv_set(world):
    d = FX.packet_data("left", "per_primitive")
    d.pop("uv_set")
    FX.write_packet(world, "left", d)
    refused(world, "must declare vertex_uv_set")


def test_must_fail_vertex_uv_set_stale_after_the_content_hash(world):
    a = FX.npz_arrays(world, "right")
    a["vertex_uv_set"] = 1 - np.clip(a["vertex_uv_set"], 0, 1)
    FX.rewrite_npz(world, "right", vertex_uv_set=a["vertex_uv_set"])
    refused(world, "stale or foreign index map")


def test_must_fail_vertex_uv_set_claims_the_wrong_primitive(world):
    a = FX.npz_arrays(world, "left")
    swapped = np.where(a["vertex_uv_set"] >= 0, 1 - np.clip(a["vertex_uv_set"], 0, 1), -1)
    FX.rewrite_npz(world, "left", vertex_uv_set=swapped)
    FX.rebind_content(world, "left")                                   # hash bound: only the CLAIM is wrong
    refused(world, "protected exterior")


def test_must_fail_vertex_uv_set_out_of_range(world):
    a = FX.npz_arrays(world, "left")
    bad = a["vertex_uv_set"].copy()
    bad[0] = 5
    FX.rewrite_npz(world, "left", vertex_uv_set=bad)
    FX.rebind_content(world, "left")
    refused(world, "does not exist")


def test_must_fail_packet_group_without_a_declared_mapping(world):
    FX.rewrite_glb(world["left"], lambda js: [p["extras"].__setitem__("group", "mystery") for p in js["meshes"][0]["primitives"] if p["extras"]["group"] == "patch"])
    FX.rebind(world, "left")
    refused(world, "no declared mapping")


def test_must_fail_budget_patch_mapping_does_not_stand_without_the_two_anonymous_primitives(tmp_path):
    w = FX.build_world(tmp_path / "repo", layout="per_primitive")
    pos, nrm, uv, groups = FX.interface_arrays()
    half = len(groups["budget"]) // 2
    FX.write_simple_glb(w["interface"], pos, nrm, uv, [(None, groups["budget"][:half], 0, uv), (None, groups["budget"][half:], 0, uv), (None, groups["patch"], 1, FX.patch_uv())],
                        [{"name": FX.REAL_MATERIALS[0], "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}, {"name": FX.REAL_MATERIALS[1], "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}}],
                        images=[FX.png((1, 2, 3)), FX.png((4, 5, 6))], mesh_name="repaired_working_mesh")
    c = Path(w["root"]) / FP.ASSEMBLY_CONTRACT
    doc = json.loads(c.read_text("utf-8"))
    doc["interface_inputs"][0]["sha256"] = FX.sha_file(w["interface"])
    c.write_text(json.dumps(doc), "utf-8")
    for s in ("left", "right"):
        FX.write_packet(w, s)
    refused(w, "no declared mapping")


def test_must_fail_packet_with_its_own_uv_per_primitive(world):
    def split_uv(js):
        prims = js["meshes"][0]["primitives"]
        js["accessors"].append(dict(js["accessors"][prims[0]["attributes"]["TEXCOORD_0"]]))
        prims[1]["attributes"]["TEXCOORD_0"] = len(js["accessors"]) - 1
    FX.rewrite_glb(world["left"], split_uv)
    FX.rebind(world, "left")
    refused(world, "ONE TEXCOORD_0")


def test_must_fail_patch_material_swapped_for_budget_on_the_real_layout(world):
    def swap(js):
        for pr in js["meshes"][0]["primitives"]:
            if pr["extras"]["group"] == "budget":
                pr["material"] = 1
    FX.rewrite_glb(world["right"], swap)
    FX.rebind(world, "right")
    refused(world, "materials changed")


def test_hash_without_vertex_uv_set_is_unchanged():
    a = np.arange(5)
    base = FP.index_map_content_sha256(a, a, a, np.zeros((0, 2)), 7)
    assert base == FP.index_map_content_sha256(a, a, a, np.zeros((0, 2)), 7, None)
    assert base != FP.index_map_content_sha256(a, a, a, np.zeros((0, 2)), 7, np.zeros(5))
    assert FP.index_map_content_sha256(a, a, a, np.zeros((0, 2)), 7, np.zeros(5)) != FP.index_map_content_sha256(a, a, a, np.zeros((0, 2)), 7, np.ones(5))


# ------------------------------------------------------------------ the real file, read-only (skipped when it is not on this machine)
REAL_DIR = Path(os.environ.get("AF_REAL_INTERFACE_DIR", r"C:\Projects\vrchat-avatar-factory\builds\_work\relay-v1\eye-topology-20261007T145716Z"))


@pytest.mark.skipif(not (REAL_DIR / "repaired-working-mesh.glb").is_file(), reason="the real repaired-working-mesh.glb is not present on this machine")
def test_real_interface_layout_matches_its_own_exporter_data():
    ig = FP._Glb(REAL_DIR / "repaired-working-mesh.glb")
    f = ig.face(ig.mesh_nodes()[0])
    assert f["uv_layout"] == "per_primitive" and [g[0] for g in f["groups"]] == ["primitive_0", "primitive_1"]
    assert [g[2] for g in f["groups"]] == ["BakedMaterial", "eye_patch_original_chart"]
    with np.load(REAL_DIR / "repaired-working-mesh.npz", allow_pickle=False) as z:
        budget = np.concatenate([z["budget_tris"], z["cap_tris"]]).astype(np.int64)
        patch = z["patch_tris"].astype(np.int64)
        ub, up = z["uv_budget"], z["uv_patch"]
    # the mapping budget -> primitive_0 (+ the cap), patch -> primitive_1 is the interface's OWN data, not an inference from sizes alone
    assert np.array_equal(f["groups"][0][1], budget) and np.array_equal(f["groups"][1][1], patch)
    assert bits(f["uv_sets"][0], ub.astype(np.float32)) and bits(f["uv_sets"][1], up.astype(np.float32))
    assert len(f["pos"]) == len(ub) == 50111 and f["deltas"] == []


# ------------------------------------------------------------------ dry run: SYNTHETIC packets against a COPY of the real interface (read-only on the original)
def _grow(adj, seed, count, forbid):
    seen, frontier, order = {seed}, [seed], [seed]
    while frontier and len(order) < count:
        nxt = []
        for v in frontier:
            for u in sorted(adj[v]):
                if u not in seen and u not in forbid:
                    seen.add(u)
                    order.append(u)
                    nxt.append(u)
        frontier = nxt
    return sorted(order[:count])


REAL_SOURCE = Path(os.environ.get("AF_REAL_SOURCE", r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb"))
REGISTRATION_PROPOSAL = Path(__file__).resolve().parents[3] / "docs" / "afgen" / "relay-baseline" / "registration-record-proposal.json"
_HAVE_REAL = (REAL_DIR / "repaired-working-mesh.glb").is_file() and REAL_SOURCE.is_file()


def build_real_dry_run(root, real_dir=REAL_DIR, window_vertices=60):
    """Copy the real interface into a scratch repo, then write two SYNTHETIC packets (the exporter's own writer, one small window each; every window touches faces of BOTH
    primitives; a triangle of each window is split by a new vertex that lines the aperture).  Never uses a real packet; nothing under `real_dir` is written."""
    import shutil
    w = FX.build_world(Path(root) / "repo", layout="per_primitive")           # contract, directories
    shutil.copyfile(real_dir / "repaired-working-mesh.glb", w["interface"])
    # the reconstruction projects the REAL interface onto a source, so this dry run reads the REAL Meshy source (read-only) and the proposed REAL registration transform
    reg_doc = json.loads(REGISTRATION_PROPOSAL.read_text("utf-8"))
    w["source"], w["source_sha"] = REAL_SOURCE, FX.sha_file(REAL_SOURCE)
    regobj = FX.registration(w["source_sha"], matrix=reg_doc["target_to_source_gltf"], target_sha=reg_doc["target_sha256"])
    c = Path(w["root"]) / FP.ASSEMBLY_CONTRACT
    doc = json.loads(c.read_text("utf-8"))
    doc["interface_inputs"][0]["sha256"] = FX.sha_file(w["interface"])
    c.write_text(json.dumps(doc), "utf-8")
    ig = FP._Glb(w["interface"])
    f = ig.face(ig.mesh_nodes()[0])
    _names, T, G, n = FP.interface_faces(ig)
    owner = np.zeros(n, np.int8)
    owner[np.unique(f["groups"][1][1])] = 1
    adj = [set() for _ in range(n)]
    for a, b, cc in T:
        adj[a] |= {b, cc}
        adj[b] |= {a, cc}
        adj[cc] |= {a, b}
    # The REAL interface's two primitives share NO vertex and NO edge (patch vertices are all >= n_prefix): a window that touches both is the union of a budget neighbourhood
    # and a patch neighbourhood, seeded at the extreme-x patch vertex (the two eye regions, well separated) and the nearest budget vertex to it.
    v0, v1 = np.unique(f["groups"][0][1]), np.unique(f["groups"][1][1])
    assert len(np.intersect1d(v0, v1)) == 0
    seeds = []
    for pv in (int(v1[np.argmin(f["pos"][v1][:, 0])]), int(v1[np.argmax(f["pos"][v1][:, 0])])):
        bv = int(v0[np.argmin(np.linalg.norm(f["pos"][v0].astype(np.float64) - f["pos"][pv], axis=1))])
        seeds.append((bv, pv))
    taken, windows = set(), {}
    for side, (bv, pv) in zip(("left", "right"), seeds):
        windows[side] = sorted(set(_grow(adj, bv, window_vertices, taken)) | set(_grow(adj, pv, window_vertices, taken)))
        taken |= set(windows[side])
    uv_p, uv_b = f["uv_sets"][1], f["uv_sets"][0]
    for side in ("left", "right"):
        ids = np.array(windows[side], np.int64)
        inw = np.zeros(n, bool)
        inw[ids] = True
        rep = inw[T].all(1)
        pres_used = np.zeros(n, bool)
        pres_used[np.unique(T[~rep])] = True
        local = {int(g): k for k, g in enumerate(ids)}
        pos, nrm = f["pos"][ids].copy(), f["nrm"][ids].copy()
        uv = np.where((owner[ids] == 1)[:, None], uv_p[ids], uv_b[ids]).astype(np.float32)
        free = ~pres_used[ids]
        pos[free, 2] -= np.float32(0.0005)                                      # interior vertices move; vertices a preserved face uses stay bit-identical
        groups = {"budget": [], "patch": [], "collar": [], "shell": []}
        split = None
        for fi in np.nonzero(rep)[0]:
            tri = [local[int(v)] for v in T[fi]]
            if split is None and free[tri].all() and G[fi] == 0:
                split = tri
                continue
            groups["budget" if G[fi] == 0 else "patch"].append(tri)
        assert split is not None, "no interior budget triangle in the window"
        x = len(ids)
        a, b, cc = split
        groups["collar"] = [[a, b, x], [b, cc, x], [cc, a, x]]
        pos = np.vstack([pos, pos[[a, b, cc]].mean(0) - np.array([0, 0, 0.002], np.float32)]).astype(np.float32)
        nrm = np.vstack([nrm, nrm[[a, b, cc]].mean(0)]).astype(np.float32)
        uv = np.vstack([uv, np.full((1, 2), 0.5, np.float32)])
        eye = dict(FX.packet_data(side, "per_primitive")["eye"])
        eye["centre"] = pos[:len(ids)].mean(0).astype(np.float32)
        d = {"side": side, "pos": pos, "nrm": nrm, "uv": uv, "delta": np.zeros((len(pos), 3), np.float32), "layout": "per_primitive",
             "map": np.concatenate([ids, [n]]).astype(np.int64), "uv_set": np.concatenate([owner[ids].astype(np.int64), [-1]]),
             "groups": {k: np.array(v, np.int64).reshape(-1, 3) for k, v in groups.items()}, "eye": eye}
        FX.write_packet(w, side, d, registration_obj=regobj)
    return w, windows


@pytest.mark.skipif(not _HAVE_REAL, reason="the real repaired-working-mesh.glb and the real Meshy source are not both present on this machine")
def test_synthetic_packets_splice_into_a_copy_of_the_real_interface(tmp_path):
    w, windows = build_real_dry_run(tmp_path)
    res = run(w, texture_sizes={"primitive_0": 64, "primitive_1": 64})         # tiny atlases: the vertex-level correspondence is the real one, the bake is only a smoke here
    proof = res["protected_region_proof"]
    assert proof["identical"] and proof["max_abs_position_delta"] == 0.0 and proof["uv_identical"] and proof["faces_identical"] and proof["material_assignment_identical"]
    assert res["synthetic_control"] is True and res["result_kind"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
    _n, _T, G, _N = FP.interface_faces(w["interface"])
    for side in ("left", "right"):
        assert res["packets"][side]["replaced_interface_faces"] > 0
        rf = FX.npz_arrays(w, side)["replaced_interface_faces"]
        assert (G[rf] == 0).any() and (G[rf] == 1).any(), "each window must replace faces of BOTH real primitives"
    cg, c = body_of(res["candidate_path"])
    assert [g[0] for g in c["groups"]][:2] == ["primitive_0", "primitive_1"] and c["uv_layout"] == "per_primitive" and len(c["pos"]) == 50111 + 2
    assert [m["name"] for m in cg.js["materials"][:2]] == ["BakedMaterial", "eye_patch_original_chart"]
    rec = res["reconstruction"]
    assert rec["totals"]["exterior_miss"] == 0 and rec["totals"]["vertex_miss"] == 0 and rec["totals"]["texel_miss"] == 0       # the 1 vertex / 6 texel misses of the 'require' facing mode are hits here
