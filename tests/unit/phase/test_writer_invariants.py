import copy

import numpy as np
import pytest

from tools.phase import writer_invariants as W


def make_snap(n=30, seed=0, groups=("a", "b", "c")):
    rng = np.random.default_rng(seed)
    verts = rng.normal(size=(n, 3)).astype(np.float32)
    faces = np.array([[i, (i + 1) % n, (i + 2) % n] for i in range(n)], np.int64)
    keys = {"Basis": verts.copy()}
    for k, rows in (("k1", [3, 4, 5]), ("k2", [10, 11])):
        d = verts.copy()
        d[rows] += np.float32(0.01)
        keys[k] = d
    w = rng.random((n, len(groups)))
    w /= w.sum(axis=1, keepdims=True)
    return {"verts": verts, "faces": faces, "basis": keys["Basis"].copy(), "key_names": ["Basis", "k1", "k2"],
            "key_relative": {"Basis": "Basis", "k1": "Basis", "k2": "Basis"}, "key_data": keys, "weights": w, "groups": list(groups),
            "bones": list(groups), "uv": rng.random((n, 2)).astype(np.float32), "uv_vert": np.arange(n),
            "face_mat": np.zeros(n, np.int64), "slot_count": 2,
            "objects": [{"name": "body", "tris": n, "hidden": False, "skinned": True, "material_slots": 2, "drivers": []}]}


def names(res, ok=False):
    return {c["name"] for c in res["checks"] if c["ok"] == ok}


def mutate(snap):
    return copy.deepcopy(snap)


REGION = [3, 4, 5, 6]


def test_topology_clean_pass_and_edit_inside_region_ok():
    a = make_snap()
    b = mutate(a)
    for k in b["key_names"]:
        b["key_data"][k][6] += np.float32(0.5)      # vertex 6 is in the region
    b["verts"][6] += np.float32(0.5)
    b["basis"] = b["key_data"]["Basis"].copy()
    r = W.verify("topology_preserving", a, b, REGION)
    assert r["ok"], r["checks"]
    W.require(r)
    blk = W.report_block(r)
    assert blk["ok"] and blk["profile"] == "topology_preserving"


def test_refuse_mesh_not_equal_basis():
    a = make_snap()
    b = mutate(a)
    b["verts"][20, 0] += np.float32(1e-3)
    r = W.verify("topology_preserving", a, b, REGION)
    assert not r["ok"] and "mesh_equals_basis" in names(r)
    with pytest.raises(W.InvariantRefused):
        W.require(r)


def test_refuse_key_moves_different_vertex_set():
    a = make_snap()
    b = mutate(a)
    b["key_data"]["k1"][4] = b["basis"][4]            # vertex 4 stops moving (inside region): the set still differs
    assert "moved_vertex_set_unchanged" in names(W.verify("topology_preserving", a, b, REGION))
    c = mutate(a)
    c["key_data"]["k2"][5] += np.float32(0.2)         # a NEW vertex starts moving
    assert "moved_vertex_set_unchanged" in names(W.verify("topology_preserving", a, c, REGION))


def test_refuse_unaffected_region_changed():
    a = make_snap()
    for field in ("weights", "uv", "face_mat", "key"):
        b = mutate(a)
        if field == "weights":
            b["weights"][25] = np.array([1.0, 0, 0])
        elif field == "uv":
            b["uv"][25] += np.float32(0.01)
        elif field == "face_mat":
            b["face_mat"][25] = 1
        else:
            b["key_data"]["k1"][25, 0] = np.nextafter(b["key_data"]["k1"][25, 0], np.float32(9))     # one ulp
        r = W.verify("topology_preserving", a, b, REGION)
        assert "outside_region_preserved" in names(r), field


def test_key_inventory_changes_refused_and_count_is_parameter():
    a = make_snap()
    b = mutate(a)
    b["key_names"] = ["Basis", "k2", "k1"]
    assert "key_inventory" in names(W.verify("topology_preserving", a, b, REGION))
    c = mutate(a)
    c["key_relative"]["k1"] = "k2"
    assert "key_inventory" in names(W.verify("topology_preserving", a, c, REGION))
    assert W.verify("topology_preserving", a, mutate(a), REGION, expected_blocks=3)["ok"]          # no hard-coded 62
    assert "key_inventory" in names(W.verify("topology_preserving", a, mutate(a), REGION, expected_blocks=62))


def test_counts_and_weights_refused():
    a = make_snap()
    b = mutate(a)
    b["faces"] = b["faces"][:-1]
    assert "counts_equal" in names(W.verify("topology_preserving", a, b, REGION))
    c = mutate(a)
    c["weights"][4] *= 0.5                                # in region: may change, must stay normalised
    assert "weights_valid" in names(W.verify("topology_preserving", a, c, REGION))
    d = mutate(a)
    d["bones"] = ["a", "b"]
    assert "weights_valid" in names(W.verify("topology_preserving", a, d, REGION))


def test_budget_counts_hidden_objects_and_skinned_meshes():
    a = make_snap()
    b = mutate(a)
    b["objects"] = [{"name": "body", "tris": 40000, "skinned": True, "material_slots": 2},
                    {"name": "hidden_proxy", "tris": 31000, "hidden": True, "skinned": False, "material_slots": 1}]
    assert "budget_triangles" in names(W.verify("topology_preserving", a, b, REGION))
    b["objects"][1]["tris"] = 10
    assert W.verify("topology_preserving", a, b, REGION)["ok"]
    b["objects"] += [{"name": "s2", "tris": 1, "skinned": True}, {"name": "s3", "tris": 1, "skinned": True}]
    assert "budget_skinned_meshes" in names(W.verify("topology_preserving", a, b, REGION))
    assert W.verify("topology_preserving", a, b, REGION, max_skinned_meshes=3)["ok"]
    assert "budget_objects_supplied" in names(W.verify("topology_preserving", a, dict(mutate(a), objects=None), REGION))


def test_contract_limits_match_defaults():
    lim = W.contract_limits()
    assert lim["triangles"] == W.DEFAULT_MAX_TRIANGLES and lim["material_slots"] == W.DEFAULT_MAX_SLOTS


def test_drivers_refused_unless_declared_or_baked():
    a = make_snap()
    b = mutate(a)
    b["objects"][0]["drivers"] = ['key_blocks["k1"].value']
    assert "no_unexported_drivers" in names(W.verify("topology_preserving", a, b, REGION))
    assert W.verify("topology_preserving", a, b, REGION, drivers_exported_equivalent={"body": "unity-clip-sha256:abc"})["ok"]
    b["objects"][0]["drivers_baked"] = True
    assert W.verify("topology_preserving", a, b, REGION)["ok"]


def img(h=8, w=8):
    return np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)


def test_texture_only():
    a = dict(make_snap(), image=img())
    mask = np.zeros((8, 8), bool)
    mask[2:4, 2:4] = True
    b = mutate(a)
    b["image"][2, 2] = 0
    assert W.verify("texture_only", a, b, texel_mask=mask)["ok"]
    c = mutate(a)
    c["image"][7, 7] = 0
    assert "texels_outside_mask_identical" in names(W.verify("texture_only", a, c, texel_mask=mask))
    d = mutate(a)
    d["verts"][0, 0] += np.float32(1e-6)
    assert "texture_only_non_texture_identical" in names(W.verify("texture_only", a, d, texel_mask=mask))
    e = mutate(a)
    e["uv"][0] += np.float32(0.001)
    assert "texture_only_non_texture_identical" in names(W.verify("texture_only", a, e, texel_mask=mask))


def rebuilt(a, drop=(5, 6), extra=3):
    """Remove vertices `drop` (the region) and append `extra` new ones; returns (after, vmap, collapse rules)."""
    n = len(a["verts"])
    survivors = [i for i in range(n) if i not in drop]
    vmap = np.full(n, -1, np.int64)
    vmap[survivors] = np.arange(len(survivors))
    m = len(survivors) + extra
    b = {k: a[k] for k in ("key_names", "key_relative", "groups", "bones", "slot_count")}
    newpos = (np.arange(extra * 3, dtype=np.float32).reshape(extra, 3) * 0.1 + 5).astype(np.float32)
    b["verts"] = np.concatenate([a["verts"][survivors], newpos])
    b["basis"] = b["verts"].copy()
    b["key_data"] = {"Basis": b["verts"].copy()}
    for k in ("k1", "k2"):
        b["key_data"][k] = np.concatenate([a["key_data"][k][survivors], newpos])
    b["key_data"]["k2"][-extra:] = newpos[0]                          # collapse key: every new vertex collapses onto the first new one
    b["weights"] = np.concatenate([a["weights"][survivors], np.tile(a["weights"][0], (extra, 1))])
    keep = ~np.isin(a["faces"], list(drop)).any(axis=1)             # surviving faces are remapped; new faces are appended over the new vertices
    new_ids = np.arange(m - extra, m)
    b["faces"] = np.concatenate([vmap[a["faces"][keep]], np.array([[new_ids[0], new_ids[1], new_ids[2]]]), np.array([[0, 1, new_ids[0]]])])
    b["face_mat"] = np.zeros(len(b["faces"]), np.int64)
    b["uv"] = np.concatenate([a["uv"][survivors], np.full((extra, 2), 0.5, np.float32)]).astype(np.float32)
    b["uv_vert"] = np.arange(m)
    b["objects"] = a["objects"]
    rule = lambda s: np.repeat(s["verts"][-extra:][:1], extra, axis=0)
    return b, vmap, {"k2": rule}


def test_reconstruction_pass_and_negatives():
    a = make_snap()
    b, vmap, rules = rebuilt(a)
    kw = dict(vmap=vmap, collapse_rules=rules)
    r = W.verify("reconstruction", a, b, [5, 6], **kw)
    assert r["ok"], [c for c in r["checks"] if not c["ok"]]
    assert any(c["name"] == "triangle_delta_reported" and "-2 triangles (30 -> 28)" in c["detail"] for c in r["checks"])
    c = mutate(b)
    c["weights"][-1] = 0                                              # new vertex without weights
    assert "weights_valid" in names(W.verify("reconstruction", a, c, [5, 6], **kw))
    d = mutate(b)
    d["key_data"]["k1"] = d["key_data"]["k1"][:-1]                    # missing key row
    assert "every_key_has_a_row_per_new_vertex" in names(W.verify("reconstruction", a, d, [5, 6], **kw))
    e = mutate(b)
    e["key_data"]["k2"][-1] += np.float32(0.01)                       # collapse key off its rule
    assert "collapse_keys_follow_declared_rule" in names(W.verify("reconstruction", a, e, [5, 6], **kw))
    f = mutate(b)
    f["verts"][0] += np.float32(1e-4)                                 # a survivor changed
    f["basis"] = f["verts"].copy()
    f["key_data"]["Basis"] = f["verts"].copy()
    assert "outside_region_preserved" in names(W.verify("reconstruction", a, f, [5, 6], **kw))
    g = mutate(b)
    g["uv"][-1] = [1.5, 0.5]
    assert "new_region_uv_valid" in names(W.verify("reconstruction", a, g, [5, 6], **kw))
    assert W.verify("reconstruction", a, g, [5, 6], uv_range=(0, 2), **kw)["ok"]
    h = mutate(b)
    h["face_mat"][-1] = 7
    assert "material_slots_valid" in names(W.verify("reconstruction", a, h, [5, 6], **kw))
    i = mutate(b)
    i["verts"][-1] += np.float32(0.3)
    assert "mesh_equals_basis" in names(W.verify("reconstruction", a, i, [5, 6], **kw))
    assert not W.verify("reconstruction", a, b, [5, 6])["ok"]         # no explicit old->new map


def test_unknown_profile_and_incomplete_snapshot():
    with pytest.raises(W.InvariantRefused):
        W.verify("nope", {}, {})
    assert not W.verify("topology_preserving", {}, {})["ok"]


def test_extract_from_bpy_is_lazy():
    with pytest.raises(ImportError):
        W.extract_from_bpy("x")


def test_unchanged_unnormalised_rows_are_not_the_writers_to_judge_but_changed_rows_are():
    a = make_snap()
    a["weights"] = np.array(a["weights"], float)
    a["weights"][1] *= 0.9                                  # a pre-existing unnormalised row outside the region
    b = mutate(a)
    assert "weights_valid" not in names(W.verify("topology_preserving", a, b, REGION))        # names() lists the FAILED checks
    c = mutate(a)
    c["weights"][4] *= 0.5                                  # a row the writer changed and left unnormalised
    assert "weights_valid" in names(W.verify("topology_preserving", a, c, REGION))


# --------------------------------------------------------------------------- key_addition
def add_key(snap, name, rows, delta=0.02, relative="Basis"):
    s = mutate(snap)
    d = s["basis"].copy()
    d[rows] += np.float32(delta)
    s["key_data"][name] = d
    s["key_names"] = s["key_names"] + [name]
    s["key_relative"][name] = relative
    return s


def test_key_addition_pass_and_report_block():
    a = make_snap()
    b = add_key(a, "CorrS_Hip90_R", [3, 4])
    r = W.verify("key_addition", a, b, REGION, new_keys=["CorrS_Hip90_R"], expected_blocks=4)
    assert r["ok"], r["checks"]
    assert W.report_block(r)["profile"] == "key_addition"


def test_key_addition_refuses_existing_key_change_and_undeclared_key():
    a = make_snap()
    b = add_key(a, "CorrS_Hip90_R", [3])
    b["key_data"]["k1"][3] += np.float32(0.01)                 # an existing key changed, even inside the region
    assert "existing_keys_bit_identical" in names(W.verify("key_addition", a, b, REGION, new_keys=["CorrS_Hip90_R"]))
    c = add_key(a, "CorrS_Hip90_R", [3])
    assert "key_inventory_extended_only" in names(W.verify("key_addition", a, c, REGION, new_keys=[]))              # added but not declared
    d = mutate(a)
    assert "key_inventory_extended_only" in names(W.verify("key_addition", a, d, REGION, new_keys=["CorrS_Hip90_R"]))  # declared but not added


def test_key_addition_scopes_new_key_to_region_and_relative_key():
    a = make_snap()
    b = add_key(a, "CorrS_Hip90_R", [3, 20])                   # vertex 20 is outside the declared region
    assert "new_keys_scoped_to_region" in names(W.verify("key_addition", a, b, REGION, new_keys=["CorrS_Hip90_R"]))
    c = add_key(a, "CorrS_Hip90_R", [3], relative="k1")
    assert "new_keys_scoped_to_region" in names(W.verify("key_addition", a, c, REGION, new_keys=["CorrS_Hip90_R"]))


def test_key_addition_refuses_prefix_break_basis_or_weight_change():
    a = make_snap()
    b = add_key(a, "CorrS_Hip90_R", [3])
    b["key_names"] = ["Basis", "k2", "k1", "CorrS_Hip90_R"]    # existing order broken
    assert "key_inventory_extended_only" in names(W.verify("key_addition", a, b, REGION, new_keys=["CorrS_Hip90_R"]))
    c = add_key(a, "CorrS_Hip90_R", [3])
    c["weights"] = np.array(c["weights"], float)
    c["weights"][3] *= 0.5
    assert "non_key_data_identical" in names(W.verify("key_addition", a, c, REGION, new_keys=["CorrS_Hip90_R"]))
    d = add_key(a, "CorrS_Hip90_R", [3])
    d["basis"] = d["basis"].copy()
    d["basis"][9, 0] += np.float32(1e-3)
    assert not W.verify("key_addition", a, d, REGION, new_keys=["CorrS_Hip90_R"])["ok"]


def test_region_rekey_allows_in_region_membership_change_only():
    a = make_snap()
    b = mutate(a)
    b["key_data"]["k1"][4] += np.float32(0.3)          # vertex 4 (inside REGION) starts moving: the repair's point
    ok = W.verify("region_rekey", a, b, REGION)
    assert "moved_vertex_set_unchanged" not in names(ok) and "outside_region_preserved" not in names(ok)
    c = mutate(a)
    out_v = max(REGION) + 1                            # a vertex OUTSIDE the region
    c["key_data"]["k2"][out_v] += np.float32(0.2)
    bad = W.verify("region_rekey", a, c, REGION)
    assert "moved_vertex_set_unchanged" in names(bad) or "outside_region_preserved" in names(bad)
