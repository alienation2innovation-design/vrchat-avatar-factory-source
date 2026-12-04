"""Per-component comparison: exact, complete, and refusing what it cannot decide (audit 2026-11-05, Gary's corrections 1 and 2).

Every test here is a NEGATIVE control first: a change that the old whole-file / writer-reported checks let through, asserted to be caught and attributed to the part, data type and rows it touched."""
import copy

import numpy as np
import pytest

from factory.avatar import regional_authority as RA
from tools.phase import component_digest as CD

BODY, GARM = "Body", "Garments"


def _strip(n_quads, x0=0.0, z0=0.0):
    """A strip of quads: 2*(n+1) vertices, polygons wound consistently."""
    verts = []
    for i in range(n_quads + 1):
        verts += [(x0 + i * 0.01, 0.0, z0), (x0 + i * 0.01, 0.0, z0 + 0.01)]
    polys = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n_quads)]
    return np.array(verts, np.float32), polys


def _obj(verts, polys, groups, weights, slots, poly_mat, keys=None):
    loop_vert = np.array([v for p in polys for v in p], np.int32)
    tot = np.array([len(p) for p in polys], np.int32)
    start = np.concatenate([[0], np.cumsum(tot)[:-1]]).astype(np.int32)
    edges = sorted({tuple(sorted((p[k], p[(k + 1) % len(p)]))) for p in polys for k in range(len(p))})
    uv = np.array([[verts[v][0] * 10, verts[v][2] * 10] for v in loop_vert], np.float32)
    keys = dict(keys or {})
    return {"verts": verts.copy(), "loop_vert": loop_vert, "poly_start": start, "poly_total": tot, "poly_mat": np.array(poly_mat, np.int32), "poly_smooth": np.ones(len(polys), bool),
            "edges": np.array(edges, np.int32), "edge_sharp": np.zeros(len(edges), bool), "custom_normals": None, "uv": {"UVMap": uv},
            "keys": keys, "key_order": list(keys), "key_relative": {k: "Basis" for k in keys}, "groups": list(groups), "weights": np.array(weights, np.float32), "slots": list(slots),
            "object": {"matrix_world": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], "parent": "Armature", "modifiers": [{"type": "ARMATURE", "object": "Armature"}]}}


def snapshot():
    """Body: a torso strip (verts 0-5) and a hand strip (verts 6-11), joined by nothing.  Garments: trousers (0-3) and a cuff (4-7).  Vertex 12 of the body is a seam twin of vertex 5: same position, other weights."""
    tv, tp = _strip(2)
    hv, hp = _strip(2, x0=0.5)
    verts = np.vstack([tv, hv, tv[5:6]])
    polys = tp + [tuple(v + 6 for v in p) for p in hp]
    groups = ["Spine", "LeftHand", "LeftIndexIntermediate", "LeftMiddleIntermediate"]
    w = np.zeros((13, 4), np.float32)
    w[0:6, 0] = 1.0
    w[6:8, 1] = 1.0
    w[8:10, 2] = 1.0
    w[10:12, 3] = 1.0
    w[12] = [0.5, 0.5, 0, 0]
    polys.append((4, 12, 5))                                    # the seam twin is used by its own triangle
    blink = verts.copy()
    blink[0:2, 2] += 0.002                                      # a key that moves only torso vertices
    body = _obj(verts, polys, groups, w, ["Skin"], [0] * len(polys), keys={"Basis": verts.copy(), "Blink": blink})
    tr, trp = _strip(1, x0=0.0, z0=-0.5)
    cu, cup = _strip(1, x0=0.5, z0=-0.5)
    gverts = np.vstack([tr, cu])
    gpolys = trp + [tuple(v + 4 for v in p) for p in cup]
    gw = np.zeros((8, 2), np.float32)
    gw[0:4, 0] = 1.0
    gw[4:8, 1] = 1.0
    off = gverts.copy()
    off[4:8] = off[4]                                           # the cuff's own toggle collapses the cuff only
    garm = _obj(gverts, gpolys, ["Spine", "LeftHand"], gw, ["Cloth", "Gold"], [0, 1], keys={"Basis": gverts.copy(), "Toggle_cuffs_off": off})
    bones = {"Spine": {"parent": None, "rest": [0, 0, 1]}, "LeftHand": {"parent": "Spine", "rest": [0.5, 0, 1]},
             "LeftIndexIntermediate": {"parent": "LeftHand", "rest": [0.55, 0, 1]}, "LeftMiddleIntermediate": {"parent": "LeftHand", "rest": [0.56, 0, 1]}, "Tail": {"parent": "Spine", "rest": [0, 0, 0.5]}}
    return {"blend": {"sha256": "a" * 64}, "objects": {BODY: body, GARM: garm},
            "materials": {"Skin": {"base_color": [0.5, 0.3, 0.6, 1], "image_sha256": "s" * 64}, "Cloth": {"base_color": [1, 1, 1, 1], "image_sha256": "c" * 64},
                          "Gold": {"base_color": [1, 0.8, 0.2, 1], "metallic": 1.0, "roughness": 0.3, "image_sha256": None}},
            "rig": {"Armature": {"object": {"matrix_world": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]}, "bones": bones}}}


def membership(snap=None):
    snap = snap or snapshot()
    return {"schema": "af-component-membership/1", "objects": {
        BODY: {"topology_sha256": CD.topology_sha256(snap["objects"][BODY]), "components": {"torso": [0, 1, 2, 3, 4, 5, 12], "hand_left": [6, 7, 8, 9, 10, 11]}},
        GARM: {"topology_sha256": CD.topology_sha256(snap["objects"][GARM]), "components": {"trousers": [0, 1, 2, 3], "cuffs": [4, 5, 6, 7]}}}}


HAND_WEIGHT_JOB = [{"component": "hand_left", "data_types": ["weights"], "rows": {BODY: [8, 9]}}]
TROUSER_JOB = [{"component": "trousers", "data_types": ["positions", "shape_keys"], "rows": "all"}]


def _problems(before, after, scope, vmaps=None):
    return RA.preservation_problems(CD.compare(before, after, membership(before), vmaps), scope)


def test_an_untouched_copy_changes_nothing_and_has_the_same_fingerprint():
    a, b = snapshot(), copy.deepcopy(snapshot())
    assert CD.changed(CD.compare(a, b, membership(a))) == []
    assert CD.digest(a, membership(a))["components"] == CD.digest(b, membership(a))["components"]
    assert _problems(a, b, []) == []


def test_a_clothing_job_that_changes_a_hand_weight_row_is_refused_and_names_the_hand():
    a, b = snapshot(), snapshot()
    b["objects"][GARM]["verts"][0, 0] += 0.001                  # the authorized change
    b["objects"][GARM]["keys"]["Basis"][0, 0] += 0.001
    b["objects"][BODY]["weights"][8] = [0, 0, 0, 1]             # ...and a hand vertex handed to the neighbouring finger
    probs = _problems(a, b, TROUSER_JOB)
    assert len(probs) == 1 and probs[0].startswith("hand_left: weights changed outside the authorized scope")
    b["objects"][BODY]["weights"][8] = a["objects"][BODY]["weights"][8]
    assert _problems(a, b, TROUSER_JOB) == []


def test_a_weights_only_hand_job_may_change_only_its_named_rows():
    a, b = snapshot(), snapshot()
    b["objects"][BODY]["weights"][8] = [0, 0.25, 0.75, 0]
    b["objects"][BODY]["weights"][9] = [0, 0.5, 0.5, 0]
    assert _problems(a, b, HAND_WEIGHT_JOB) == []
    c = copy.deepcopy(b)
    c["objects"][BODY]["weights"][10] = [0, 0, 0.5, 0.5]        # a 15th row
    probs = _problems(a, c, HAND_WEIGHT_JOB)
    assert len(probs) == 1 and "hand_left: weights changed in 1 rows the job did not name" in probs[0] and "[10]" in probs[0]


def test_a_hand_vertex_that_moves_during_a_weights_only_hand_job_is_refused():
    a, b = snapshot(), snapshot()
    b["objects"][BODY]["weights"][8] = [0, 0.25, 0.75, 0]
    b["objects"][BODY]["verts"][8, 1] += 0.0005                 # inside the mutable component, inside the named rows -- but positions were never authorized
    probs = _problems(a, b, HAND_WEIGHT_JOB)
    assert any(p.startswith("hand_left: positions changed outside the authorized scope") for p in probs)


def test_every_other_data_type_inside_the_mutable_hand_is_protected_too():
    a = snapshot()
    edits = {
        "uv": lambda s: s["objects"][BODY]["uv"]["UVMap"].__setitem__((9, 0), 0.123),
        "normals": lambda s: s["objects"][BODY].__setitem__("poly_smooth", np.array([True, True, False, True, True], bool)),
        "shape_keys": lambda s: s["objects"][BODY]["keys"]["Blink"].__setitem__((8, 2), 9.0),
        "material_index": lambda s: (s["objects"][BODY].__setitem__("slots", ["Skin", "Gold"]), s["objects"][BODY]["poly_mat"].__setitem__(2, 1)),
    }
    for want, edit in edits.items():
        b = snapshot()
        edit(b)
        probs = _problems(a, b, HAND_WEIGHT_JOB)
        assert any(p.startswith("hand_left: %s changed outside the authorized scope" % want) for p in probs), (want, probs)


def test_a_change_too_small_for_any_rounding_is_still_a_change():
    a, b = snapshot(), snapshot()
    v = b["objects"][BODY]["verts"]
    v[7, 0] = np.nextafter(v[7, 0], np.float32(9), dtype=np.float32)   # one unit in the last place
    r = CD.compare(a, b, membership(a))
    assert CD.changed(r) == [("hand_left", "positions")] and r["components"]["hand_left"]["positions"]["rows"] == {BODY: [7]}
    assert CD.digest(a, membership(a))["components"]["hand_left"]["positions"] != CD.digest(b, membership(a))["components"]["hand_left"]["positions"]


def test_changed_custom_normals_are_caught():
    a, b = snapshot(), snapshot()
    n = np.tile(np.array([[0, -1, 0]], np.float32), (len(a["objects"][BODY]["loop_vert"]), 1))
    a["objects"][BODY]["custom_normals"] = n.copy()
    b["objects"][BODY]["custom_normals"] = n.copy()
    assert CD.changed(CD.compare(a, b, membership(a))) == []
    b["objects"][BODY]["custom_normals"][9] = [0, 0, 1]         # loop 9 is in the hand strip
    r = CD.compare(a, b, membership(a))
    assert CD.changed(r) == [("hand_left", "normals")]
    c = snapshot()                                              # custom normals removed altogether
    assert ("hand_left", "normals") in CD.changed(CD.compare(a, c, membership(a)))


def test_changed_material_values_with_identical_texture_images_are_caught():
    a, b = snapshot(), snapshot()
    b["materials"]["Gold"]["roughness"] = 0.6                   # same image hash (none), other shading values
    r = CD.compare(a, b, membership(a))
    assert CD.changed(r) == [("cuffs", "materials")]
    assert CD.digest(a, membership(a))["components"]["cuffs"]["materials"] != CD.digest(b, membership(a))["components"]["cuffs"]["materials"]
    assert CD.digest(a, membership(a))["components"]["trousers"]["materials"] == CD.digest(b, membership(a))["components"]["trousers"]["materials"]


def test_object_transform_modifiers_and_rig_are_part_of_a_parts_identity():
    a, b = snapshot(), snapshot()
    b["objects"][GARM]["object"]["modifiers"].append({"type": "SHRINKWRAP", "target": BODY})
    assert CD.changed(CD.compare(a, b, membership(a))) == [("cuffs", "object"), ("trousers", "object")]
    c = snapshot()
    c["rig"]["Armature"]["bones"]["LeftIndexIntermediate"]["rest"] = [0.551, 0, 1]
    assert CD.changed(CD.compare(a, c, membership(a))) == [("hand_left", "rig")]       # only the part weighted to that bone
    d = snapshot()
    d["rig"]["Armature"]["bones"]["Tail"]["rest"] = [0, 0, 0.4]                          # a bone nothing here is weighted to
    assert CD.changed(CD.compare(a, d, membership(a))) == []


def test_a_new_shape_key_that_moves_only_the_garment_leaves_the_body_parts_identical():
    a, b = snapshot(), snapshot()
    k = b["objects"][GARM]["verts"].copy()
    k[0:4, 0] += 0.01
    b["objects"][GARM]["keys"]["Corr_crouch"] = k
    b["objects"][GARM]["key_order"].append("Corr_crouch")
    b["objects"][GARM]["key_relative"]["Corr_crouch"] = "Basis"
    assert CD.changed(CD.compare(a, b, membership(a))) == [("trousers", "shape_keys")]


def _permuted(snap, name, perm):
    """The same object with its vertices stored in another order (perm[new] = old)."""
    o = snap["objects"][name]
    inv = np.empty(len(perm), np.int64)
    inv[np.asarray(perm)] = np.arange(len(perm))
    o["verts"] = o["verts"][perm]
    o["weights"] = o["weights"][perm]
    o["keys"] = {k: v[perm] for k, v in o["keys"].items()}
    o["loop_vert"] = inv[o["loop_vert"]].astype(np.int32)
    o["edges"] = inv[o["edges"]].astype(np.int32)
    return snap


def test_coincident_vertices_with_different_attributes_are_told_apart_when_indices_change():
    a = snapshot()
    perm = [12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]            # the seam twin moves to the front: every index shifts
    b = _permuted(snapshot(), BODY, perm)
    r = CD.compare(a, b, membership(a))
    assert r["mapping"][BODY] == "attributes" and CD.changed(r) == []
    c = _permuted(snapshot(), BODY, perm)                        # now the two coincident vertices trade weights: same positions, different vertices
    w = c["objects"][BODY]["weights"]
    w[[0, 6]] = w[[6, 0]]                                        # new index 0 is old 12, new index 6 is old 5
    r = CD.compare(a, c, membership(a))
    assert ("torso", "topology") in CD.changed(r)                # never silently accepted as "the same vertex at the same place"


def test_an_undecidable_correspondence_refuses_and_an_explicit_map_resolves_it():
    a = snapshot()
    a["objects"][BODY]["weights"][12] = a["objects"][BODY]["weights"][5]     # vertices 5 and 12 are now identical in every attribute
    b = copy.deepcopy(a)
    perm = [0, 1, 2, 3, 4, 12, 6, 7, 8, 9, 10, 11, 5]            # ...and trade places
    _permuted(b, BODY, perm)
    with pytest.raises(CD.AmbiguousMapping):
        CD.compare(a, b, membership(a))
    vmap = {old: new for new, old in enumerate(perm)}
    assert CD.changed(CD.compare(a, b, membership(a), {BODY: vmap})) == []


def test_new_geometry_needs_a_topology_scope_and_must_not_attach_to_a_protected_part():
    a, b = snapshot(), snapshot()
    g = b["objects"][GARM]
    g["verts"] = np.vstack([g["verts"], [[0.9, 0, -0.5]]]).astype(np.float32)
    g["weights"] = np.vstack([g["weights"], [[0, 1]]]).astype(np.float32)
    g["keys"] = {k: np.vstack([v, [[0.9, 0, -0.5]]]).astype(np.float32) for k, v in g["keys"].items()}
    g["loop_vert"] = np.concatenate([g["loop_vert"], [6, 8, 7]]).astype(np.int32)
    g["poly_start"] = np.concatenate([g["poly_start"], [8]]).astype(np.int32)
    g["poly_total"] = np.concatenate([g["poly_total"], [3]]).astype(np.int32)
    g["poly_mat"] = np.concatenate([g["poly_mat"], [1]]).astype(np.int32)
    g["poly_smooth"] = np.ones(3, bool)
    g["edges"] = np.vstack([g["edges"], [[6, 8], [7, 8]]]).astype(np.int32)
    g["edge_sharp"] = np.zeros(len(g["edges"]), bool)
    g["uv"]["UVMap"] = np.vstack([g["uv"]["UVMap"], np.zeros((3, 2), np.float32)])
    assert any("new vertices" in p or "cuffs: topology" in p for p in _problems(a, b, TROUSER_JOB))
    scope = [{"component": "cuffs", "data_types": ["topology"], "rows": "all"}]
    assert _problems(a, b, scope) == []


def test_membership_must_be_a_partition_of_the_pinned_topology():
    a = snapshot()
    m = membership(a)
    m["objects"][BODY]["components"]["torso"] = [0, 1, 2, 3, 4, 5]            # vertex 12 owned by nobody
    with pytest.raises(CD.MembershipError):
        CD.resolve(a, m)
    m = membership(a)
    b = _permuted(snapshot(), BODY, [12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    with pytest.raises(CD.MembershipError):
        CD.resolve(b, m)                                                      # pinned on another topology: never silently re-used
    del m["objects"][GARM]
    with pytest.raises(CD.MembershipError):
        CD.resolve(a, m)


def test_a_malformed_scope_is_a_problem_not_a_blank_cheque():
    a, b = snapshot(), snapshot()
    assert _problems(a, b, [{"component": "hand_left"}])
    assert _problems(a, b, [{"component": "hand_left", "data_types": ["weights"]}])
    assert _problems(a, b, [{"component": "nobody", "data_types": ["weights"], "rows": "all"}])


def test_a_snapshot_survives_being_written_and_read(tmp_path):
    a = snapshot()
    a["objects"][BODY]["custom_normals"] = np.zeros((len(a["objects"][BODY]["loop_vert"]), 3), np.float32)
    CD.save(a, tmp_path / "snap")
    b = CD.load(tmp_path / "snap")
    assert CD.changed(CD.compare(a, b, membership(a))) == []
    assert CD.digest(a, membership(a))["components"] == CD.digest(b, membership(a))["components"]
    assert len(CD.file_identity(tmp_path / "snap")) == 64


# --------------------------------------------------------------------------- pinning vertices to parts (tools/phase/component_membership.py)
PARTS = [{"id": "torso", "selector": {"object": BODY, "bones": ["Spine"]}},
         {"id": "hand_left", "selector": {"object": BODY, "bones": ["LeftHand", "LeftIndexIntermediate", "LeftMiddleIntermediate"]}},
         {"id": "cuffs", "selector": {"object": GARM, "toggle_key": "Toggle_cuffs_off"}},
         {"id": "trousers", "selector": {"object": GARM, "bones": ["Spine"]}}]


def test_a_pin_places_every_vertex_once_and_does_not_follow_later_weight_changes():
    from tools.phase import component_membership as CM
    a = snapshot()
    pin = CM.derive(a, PARTS)
    assert pin["objects"][BODY]["components"]["hand_left"] == [6, 7, 8, 9, 10, 11] and pin["objects"][GARM]["components"]["cuffs"] == [4, 5, 6, 7]
    b = snapshot()
    b["objects"][BODY]["weights"][8] = [1, 0, 0, 0]              # a hand vertex handed entirely to the spine: still a hand vertex, and the change is charged to the hand
    assert CD.changed(CD.compare(a, b, pin)) == [("hand_left", "weights")]


def test_a_pin_refuses_what_no_selector_places():
    from tools.phase import component_membership as CM
    a = snapshot()
    with pytest.raises(CM.PinRefused, match="selected by no component"):
        CM.derive(a, [p for p in PARTS if p["id"] != "trousers"])                       # the trouser island is nobody's
    with pytest.raises(CM.PinRefused, match="selected by no declared component"):
        CM.derive(a, [p for p in PARTS if p["selector"]["object"] == BODY])


def test_a_pin_is_carried_through_an_authorized_topology_change_and_new_vertices_join_that_part(tmp_path):
    from tools.phase import component_membership as CM
    a, b = snapshot(), snapshot()
    g = b["objects"][GARM]
    g["verts"] = np.vstack([g["verts"], [[0.9, 0, -0.5]]]).astype(np.float32)
    g["weights"] = np.vstack([g["weights"], [[0, 1]]]).astype(np.float32)
    g["keys"] = {k: np.vstack([v, [[0.9, 0, -0.5]]]).astype(np.float32) for k, v in g["keys"].items()}
    g["loop_vert"] = np.concatenate([g["loop_vert"], [6, 8, 7]]).astype(np.int32)
    g["poly_start"] = np.concatenate([g["poly_start"], [8]]).astype(np.int32)
    g["poly_total"] = np.concatenate([g["poly_total"], [3]]).astype(np.int32)
    g["poly_mat"] = np.concatenate([g["poly_mat"], [1]]).astype(np.int32)
    g["poly_smooth"] = np.ones(3, bool)
    g["edges"] = np.vstack([g["edges"], [[6, 8], [7, 8]]]).astype(np.int32)
    g["edge_sharp"] = np.zeros(len(g["edges"]), bool)
    g["uv"]["UVMap"] = np.vstack([g["uv"]["UVMap"], np.zeros((3, 2), np.float32)])
    pin = membership(a)
    carried = CM.carry(pin, a, b, CD.compare(a, b, pin))
    assert carried["objects"][GARM]["components"] == {"trousers": [0, 1, 2, 3], "cuffs": [4, 5, 6, 7, 8]}
    assert carried["objects"][BODY]["components"] == pin["objects"][BODY]["components"]
    assert CM.add_pin(tmp_path, "p", pin) and CM.add_pin(tmp_path, "p", carried) and not CM.add_pin(tmp_path, "p", carried)
    assert CM.for_snapshot(tmp_path, "p", b)["objects"][GARM]["components"]["cuffs"] == [4, 5, 6, 7, 8]
    assert CM.for_snapshot(tmp_path, "p", a)["objects"][GARM]["components"]["cuffs"] == [4, 5, 6, 7]
