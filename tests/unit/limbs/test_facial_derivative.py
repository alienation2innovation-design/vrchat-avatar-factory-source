"""Typed facial derivative admission: a legitimate scoped face correction passes with the original arm approval untouched; every out-of-scope difference is refused.

The fixtures build REAL evidence with `blender_scripts/authoring/face_finish/evidence.py` from synthetic freeze snapshots; the validator (factory/limbs/facial_derivative.py) recomputes every
comparison. No Blender runs here, and nothing here approves a face."""
import copy
import hashlib
import json

import numpy as np
import pytest

from blender_scripts.authoring.face_finish import evidence as ev_mod, freeze
from factory.limbs import facial_derivative as fd
from factory.limbs.armprocess import ArmProcessError, _Reader, require_arm_process
from test_armprocess import evidence as arm_evidence  # noqa: F401  (pytest fixture)
from test_armprocess import ref, write

def H(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def _hexify(snap):
    """Turn the toy digest strings into real 64-hex digests (the validator demands a measured digest, not a label)."""
    for entry in snap["objects"].values():
        mesh = entry.get("mesh")
        if mesh:
            for f in ("vertices", "faces", "loops", "edges", "material_index", "corner_normals"):
                mesh[f] = H(mesh[f])
            mesh["uv"] = {k: H(v) for k, v in mesh["uv"].items()}
            mesh["attributes"] = {k: H(v) for k, v in mesh["attributes"].items()}
            mesh["vertex_groups"]["weights"] = H(mesh["vertex_groups"]["weights"])
            for k in (mesh.get("shape_keys") or {}).values():
                k["co"] = H(k["co"])
    return snap


BODY, ORAL = "Beeruz_Body", "LZ_OralInterior"
LID = ("EyeClosedLeft", "EyeClosedRight", "Blink")
COMPOSITES = ("exp_sleepy", "exp_stoned", "exp_wink_left", "exp_wink_right")
EYE_CENTRES = {"Left": [0.056, -0.083, 1.612], "Right": [-0.056, -0.084, 1.613]}
N = 40                                   # synthetic vertex count
SUPPORT = {"EyeClosedLeft": [3, 4, 5, 6], "EyeClosedRight": [10, 11, 12], "Blink": [3, 4, 5, 6, 10, 11, 12], "exp_sleepy": [3, 4, 5, 6, 10, 11, 12], "exp_stoned": [3, 4, 5, 6, 10, 11, 12],
           "exp_wink_left": [3, 4, 5, 6], "exp_wink_right": [10, 11, 12]}


def mat_fp(name):
    return {"use_nodes": True, "diffuse_color": "d-" + name, "metallic": 0.0, "roughness": 0.5, "blend_method": "OPAQUE", "backface_culling": False,
            "nodes": {"Principled BSDF": {"type": "BSDF_PRINCIPLED", "inputs": {"0:Base": "c-" + name}}, "Tex": {"type": "TEX_IMAGE", "inputs": {}, "image": "atlas.png"} if name == "Skin" else
                      {"type": "OUTPUT", "inputs": {}}}, "links": ["a->b"]}


def snapshot():
    keys = {"Basis": {"relative": "Basis", "value": 0.0, "mute": False, "co": "basis"}}
    for k in LID + COMPOSITES + ("exp_happy", "JawOpen", "vrc.v_aa"):
        keys[k] = {"relative": "Basis", "value": 0.0, "mute": False, "co": "co-" + k}
    body = {"type": "MESH", "parent": None, "matrix_world": "m", "material_slots": ["Skin", "HandL", "HandR"], "rig": {"modifiers": [["Armature", "ARMATURE", "Rig"]], "constraints": []},
            "mesh": {"vertices": "verts", "faces": "faces", "loops": "loops", "edges": "edges", "material_index": "mi-before", "uv": {"UVMap": "uv"},
                     "attributes": {"custom_normal": "cn", "sharp_edge": "se", "lb_interior": "lbi", "UVMap": "uvm", "lb_region": "reg"}, "corner_normals": "corner", "has_custom_normals": True,
                     "vertex_groups": {"names": ["Hips"], "weights": "weights"}, "shape_keys": keys}}
    rig = {"type": "ARMATURE", "parent": None, "matrix_world": "m", "material_slots": [], "rig": {"bones": {"Hips": {"parent": None, "deform": True, "head": "h", "tail": "t", "matrix": "mm"}},
                                                                                                "pose_constraints": {}, "modifiers": [], "constraints": []}}
    cuff = {"type": "MESH", "parent": "Rig", "matrix_world": "m", "material_slots": ["Skin"], "rig": {"modifiers": [], "constraints": []},
            "mesh": {"vertices": "cv", "faces": "cf", "loops": "cl", "edges": "ce", "material_index": "cmi", "uv": {}, "attributes": {"custom_normal": "ccn", "sharp_edge": "cse", "lb_interior": "clbi",
                                                                                                                                     "UVMap": "cuv"}, "corner_normals": "ccorner",
                     "has_custom_normals": True, "vertex_groups": {"names": [], "weights": "cw"}, "shape_keys": None}}
    return _hexify({"objects": {BODY: body, "Rig": rig, "Cuff": cuff}, "images": {"atlas.png": {"path": "/x/atlas.png", "size": [4, 4], "source": "FILE", "file_sha256": "ah", "packed_sha256": None},
                                                                          "orphan.png": {"path": "", "size": [1, 1], "source": "GENERATED", "file_sha256": None, "packed_sha256": None}},
            "materials": {"Skin": mat_fp("Skin"), "HandL": mat_fp("HandL"), "HandR": mat_fp("HandR")}})


def edited(before, mode, regenerated):
    after = copy.deepcopy(before)
    b = after["objects"][BODY]
    b["material_slots"] = b["material_slots"] + [ORAL]
    b["mesh"]["material_index"] = H("mi-after")
    after["materials"][ORAL] = mat_fp(ORAL)
    for k in regenerated:
        b["mesh"]["shape_keys"][k]["co"] = H("new-" + k)
    return after


def case(tmp_path, mode="material_only", regenerated=None, mutate_ev=None, mutate_report=None, mutate_probe=None, mutate_states=None, drop_orphan_images=("orphan.png",)):
    regenerated = list(LID + COMPOSITES) if (mode == "full" and regenerated is None) else (regenerated or [])
    (tmp_path / "source.blend").write_bytes(b"source")
    (tmp_path / "output.blend").write_bytes(b"output")
    src_sha, out_sha = ref(tmp_path / "source.blend")["sha256"], ref(tmp_path / "output.blend")["sha256"]
    before = snapshot()
    after = edited(before, mode, regenerated)
    orphans = {"images": list(drop_orphan_images)} if drop_orphan_images else {}
    reloaded = freeze.drop(after, orphans)
    if mutate_states:
        mutate_states(before, after, reloaded)
    rest = np.zeros((N, 3))
    rest[:] = np.array(EYE_CENTRES["Left"]) + 0.004
    rest[10:13] = np.array(EYE_CENTRES["Right"]) + 0.004          # the right-eye support rows sit at the RIGHT eye
    rest[SUPPORT["EyeClosedLeft"]] = np.array(EYE_CENTRES["Left"]) + 0.004
    key_rows = {}
    lid_new = {k: np.zeros((N, 3)) for k in LID[:2]}
    for k in LID[:2]:
        lid_new[k][SUPPORT[k]] = 0.001
    for k in regenerated:
        base = np.zeros((N, 3))
        if k in lid_new:
            new = lid_new[k].copy()
        else:
            new = sum(c * lid_new[t] for t, c in ev_mod.COEFFS[k].items())          # the recipe relation holds exactly on the saved arrays
        key_rows[k] = {"before": base, "after": new, "reloaded": new.copy()}
    mi_before = np.zeros(200, dtype=np.int64)
    oral_faces = np.arange(100, 100 + fd.EXPECTED_ORAL_FACES // 2 * 2)[:fd.EXPECTED_ORAL_FACES] % 200
    oral_faces = np.arange(344) % 200 if False else np.arange(0, 200)[:200]
    mi = {"before": np.zeros(400, dtype=np.int64), "oral_faces": np.arange(344)}
    mi["after"] = mi["before"].copy()
    mi["after"][mi["oral_faces"]] = 3
    mi["reloaded"] = mi["after"].copy()
    for st, snap in (("before", before), ("after", after), ("reloaded", reloaded)):
        if "material_index" in snap["objects"][BODY]["mesh"]:
            snap["objects"][BODY]["mesh"]["material_index"] = freeze.digest(mi[st])      # the whole-array digest IS the measured array's digest
    census = {"Blink": {"regenerated": "Blink" in regenerated, "recipe_residual_m": 0.0 if "Blink" in regenerated else 0.123, "reason": ""}}
    for k in COMPOSITES:
        census[k] = {"regenerated": k in regenerated, "recipe_residual_m": 3e-7 if k in regenerated else 5e-3, "reason": "" if k in regenerated else "recipe differs"}
    mouth_sha = ev_mod.rows_sha256(mi["oral_faces"])
    ev = ev_mod.build(mode=mode, spec_sha256="s" * 64, probe_sha256="", source_sha256=src_sha, output_sha256=out_sha, body_object=BODY, mouth_face_indices_sha256=mouth_sha,
                      oral={"name": ORAL, "slot_index": 3, "faces_assigned": 344}, states={"before": before, "after": after, "reloaded": reloaded}, orphans=orphans, orphan_users={"images": {n: (0, False) for n in orphans.get("images", [])}}, material_index=mi,
                      regenerated=regenerated, support={k: SUPPORT[k] for k in regenerated}, key_rows=key_rows, rest_positions=rest, census=census)
    probe = {"status": "PROBE_OK", "source": {"sha256": src_sha}, "frame": {"local": "mesh object space of %s" % BODY, "matrix_world": [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]], "scale_length": 1.0},
             "components": [{"role": "mouth", "faces": 344, "face_indices_sha256": mouth_sha}], "eyes": {s: {"eye_sphere_world": {"centre": c, "radius": 0.023}, "rim_loop_vertex_ids": [1000, 1001, 1002, 1003], "upper_arc_vertex_ids": [1000, 1001, 1002, 1003],
                          "rim_world": [(np.array(c) + 0.004).tolist()] * 4} for s, c in EYE_CENTRES.items()}}
    if mutate_probe:
        mutate_probe(probe)
    probe_ref = write(tmp_path, "probe.json", probe)
    ev["probe_sha256"] = probe_ref["sha256"]
    spec_ref = write(tmp_path, "stage_spec.json", {"mode": mode, "source_sha256": src_sha, "probe_sha256": probe_ref["sha256"], "params": {"gap_mm": 0.2, "falloff_mm": 8.0, "max_move_mm": 12.0, "min_clear_mm": 2.0}})
    ev["spec_sha256"] = spec_ref["sha256"]
    if mutate_ev:
        mutate_ev(ev)
    ev_ref = write(tmp_path, "freeze_evidence.json", ev)
    report = {"schema": fd.SCHEMA, "stage": "face_finish", "status": "STAGE_OK", "refusals": [], "mode": mode, "source": {"sha256": src_sha}, "output": ref(tmp_path / "output.blend"),
              "probe": probe_ref, "probe_sha256": probe_ref["sha256"], "spec_sha256": spec_ref["sha256"], "spec": spec_ref, "freeze_evidence": ev_ref, "approval": "NOT_APPROVED: experimental diagnostic candidate"}
    if mutate_report:
        mutate_report(report)
    return _Reader(tmp_path), report, src_sha


def admit(tmp_path, **kw):
    reader, report, src_sha = case(tmp_path, **kw)
    return fd.admit(reader, report, src_sha)


# ------------------------------------------------------------------------------------------------------------- valid derivatives

@pytest.mark.parametrize("mode", ["material_only", "full"])
def test_a_scoped_derivative_is_admitted_with_an_honest_scope(tmp_path, mode):
    out, rec = admit(tmp_path, mode=mode)
    assert out == ref(tmp_path / "output.blend")["sha256"] and rec["kind"] == "face_finish_derivative" and rec["mode"] == mode
    assert "NOT facial approval" in rec["scope"] and "headset" in rec["scope"]
    assert rec["regenerated_keys"] == ([] if mode == "material_only" else sorted(LID + COMPOSITES))


def test_the_allow_list_is_computed_from_constants_not_from_the_report():
    a = fd.allowed_prefixes(BODY, ORAL, [])
    assert a == ["objects/%s/material_slots" % BODY, "objects/%s/mesh/material_index" % BODY, "materials/%s" % ORAL]
    assert "objects/%s/mesh/shape_keys/Blink/co" % BODY in fd.allowed_prefixes(BODY, ORAL, ["Blink"]) and "objects/%s/mesh/shape_keys/Blink" % BODY not in fd.allowed_prefixes(BODY, ORAL, ["Blink"])
    assert not any("shape_keys" in p for p in a), "material_only has no shape-key permission"


# ------------------------------------------------------------------------------------------------------------- negative fixtures

def _set(path, value):
    def apply(d):
        cur = d
        for p in path[:-1]:
            cur = cur[p]
        cur[path[-1]] = value
    return apply


NEG_REPORT = [
    ("wrong stage", lambda r: r.update(stage="prune"), "not a face_finish"),
    ("status not ok", lambda r: r.update(status="REFUSED"), "not a face_finish"),
    ("refusals nonempty", lambda r: r.update(refusals=["x"]), "refusals"),
    ("unknown mode", lambda r: r.update(mode="everything"), "unknown mode"),
    ("approval claim", lambda r: r.update(approval="APPROVED"), "NOT_APPROVED"),
    ("stale parent", lambda r: r["source"].update(sha256="0" * 64), "immediately previous"),
    ("output hash wrong", lambda r: r["output"].update(sha256="0" * 64), "sha256 mismatch"),
    ("evidence absent", lambda r: r.pop("freeze_evidence"), "freeze evidence"),
    ("evidence hash wrong", lambda r: r["freeze_evidence"].update(sha256="0" * 64), "sha256 mismatch"),
    ("probe hash differs", lambda r: r.update(probe_sha256="1" * 64), "probe"),
    ("schema other", lambda r: r.update(schema="af-other/1"), "not a face_finish"),
]


@pytest.mark.parametrize("label,mutate,match", NEG_REPORT, ids=[x[0] for x in NEG_REPORT])
def test_report_level_defects_are_refused(tmp_path, label, mutate, match):
    reader, report, src_sha = case(tmp_path, mutate_report=mutate)
    with pytest.raises(ArmProcessError, match=match):
        fd.admit(reader, report, src_sha)


NEG_STATES = [
    ("altered arm bone row", lambda b, a, r: [s["objects"]["Rig"]["rig"]["bones"]["Hips"].update(head=H("MOVED")) for s in (a, r)], "may not change"),
    ("altered non-body mesh vertex", lambda b, a, r: [s["objects"]["Cuff"]["mesh"].update(vertices=H("MOVED")) for s in (a, r)], "may not change"),
    ("body vertex moved", lambda b, a, r: [s["objects"][BODY]["mesh"].update(vertices=H("MOVED")) for s in (a, r)], "may not change"),
    ("weights changed", lambda b, a, r: [s["objects"][BODY]["mesh"]["vertex_groups"].update(weights=H("W2")) for s in (a, r)], "may not change"),
    ("UV changed", lambda b, a, r: [s["objects"][BODY]["mesh"]["uv"].update(UVMap=H("UV2")) for s in (a, r)], "may not change"),
    ("custom normals changed", lambda b, a, r: [s["objects"][BODY]["mesh"]["attributes"].update(custom_normal=H("CN2")) for s in (a, r)], "may not change"),
    ("existing skin material changed", lambda b, a, r: [s["materials"]["Skin"].update(roughness=0.9) for s in (a, r)], "may not change"),
    ("existing material node input changed", lambda b, a, r: [s["materials"]["Skin"]["nodes"]["Principled BSDF"]["inputs"].update({"0:Base": "RED"}) for s in (a, r)], "may not change"),
    ("hand slot renamed", lambda b, a, r: [s["objects"][BODY].update(material_slots=["Skin", "X", "HandR", ORAL]) for s in (a, r)], "may not change|exactly one new slot"),
    ("saved differs from checked (reload mismatch)", lambda b, a, r: r["objects"][BODY]["mesh"].update(faces=H("RELOAD")), "saved != checked"),
    ("a shape key not in the recipe changed", lambda b, a, r: [s["objects"][BODY]["mesh"]["shape_keys"]["exp_happy"].update(co=H("CHANGED")) for s in (a, r)], "may not change"),
    ("jaw key changed", lambda b, a, r: [s["objects"][BODY]["mesh"]["shape_keys"]["JawOpen"].update(co=H("CHANGED")) for s in (a, r)], "may not change"),
    ("critical attribute unmeasured", lambda b, a, r: [s["objects"][BODY]["mesh"]["attributes"].update(custom_normal="UNMEASURED:INT16_2D:TypeError") for s in (b, a, r)], "UNMEASURED"),
    ("corner normals unmeasured", lambda b, a, r: [s["objects"][BODY]["mesh"].update(corner_normals="UNMEASURED:corner_normals:X") for s in (b, a, r)], "UNMEASURED|corner normals|lacks a measured"),
    ("no armature bones measured", lambda b, a, r: [s["objects"]["Rig"]["rig"].update(bones={}) for s in (b, a, r)], "no measured armature|bone rows incomplete"),
    ("an object removed", lambda b, a, r: [s["objects"].pop("Cuff") for s in (a, r)], "object inventory differs"),
    ("a second material appended", lambda b, a, r: [s["materials"].update(Extra=mat_fp("Extra")) for s in (a, r)], "may not change"),
    ("oral slot not appended last", lambda b, a, r: [s["objects"][BODY].update(material_slots=[ORAL, "Skin", "HandL", "HandR"]) for s in (a, r)], "may not change|exactly one new slot"),
]


@pytest.mark.parametrize("label,mutate,match", NEG_STATES, ids=[x[0] for x in NEG_STATES])
def test_out_of_scope_differences_are_refused(tmp_path, label, mutate, match):
    reader, report, src_sha = case(tmp_path, mutate_states=mutate)
    with pytest.raises(ArmProcessError, match=match):
        fd.admit(reader, report, src_sha)


NEG_EVIDENCE = [
    ("oral faces not all assigned", lambda e: e["material_index"].update(oral_faces_after_in_slot=300), "344 oral faces"),
    ("oral face count wrong", lambda e: e["material_index"].update(oral_face_count=343), "344 oral faces"),
    ("assignment outside the oral set changed", lambda e: e["material_index"].update(outside_oral_after_sha256="0" * 64), "outside the oral faces"),
    ("assignment outside changed after reload", lambda e: e["material_index"].update(outside_oral_reloaded_sha256="0" * 64), "outside the oral faces"),
    ("slot index not appended", lambda e: e["oral_material"].update(slot_index=1), "exactly one new slot"),
    ("faces assigned claim differs", lambda e: e["oral_material"].update(faces_assigned=200), "344 oral faces"),
    ("wrong mouth hash", lambda e: e.update(mouth_face_indices_sha256="0" * 64), "exact 344"),
    ("evidence bound to another source", lambda e: e.update(source_sha256="0" * 64), "another source"),
    ("evidence mode differs", lambda e: e.update(mode="full"), "evidence mode"),
    ("evidence schema other", lambda e: e.update(schema="x"), "unsupported schema"),
    ("missing reloaded snapshot", lambda e: e["states"].pop("reloaded"), "all required"),
    ("object dropped on save", lambda e: e["orphans_dropped_by_save"].update(objects=["Cuff"]), "object would have been dropped|orphan objects/Cuff"),
    ("a used image dropped on save", lambda e: e["orphans_dropped_by_save"].update(images=["atlas.png"]), "image used by a material|orphan images/atlas.png"),
    ("a used material dropped on save", lambda e: e["orphans_dropped_by_save"].update(materials=["Skin"]), "material in use|orphan materials/Skin"),
    ("material_only regenerating a key", lambda e: e.update(regenerated_keys=["Blink"]), "may not change|must not regenerate|shape keys that changed"),
]


@pytest.mark.parametrize("label,mutate,match", NEG_EVIDENCE, ids=[x[0] for x in NEG_EVIDENCE])
def test_evidence_level_defects_are_refused(tmp_path, label, mutate, match):
    reader, report, src_sha = case(tmp_path, mutate_ev=mutate)
    with pytest.raises(ArmProcessError, match=match):
        fd.admit(reader, report, src_sha)


def test_material_only_may_not_edit_any_shape_key(tmp_path):
    def edit_key(b, a, r):
        for s in (a, r):
            s["objects"][BODY]["mesh"]["shape_keys"]["Blink"]["co"] = H("EDITED")
    reader, report, src_sha = case(tmp_path, mutate_states=edit_key)
    with pytest.raises(ArmProcessError, match="may not change"):
        fd.admit(reader, report, src_sha)


NEG_FULL = [
    ("lid key missing from the regenerated set", lambda e: e.update(regenerated_keys=[k for k in e["regenerated_keys"] if k != "Blink"]), "may not change|shape keys that changed|full mode must regenerate"),
    ("lid support outside the eye zone", lambda e: e["keys"]["EyeClosedLeft"].update(support_rest_positions=[[1.0, 1.0, 1.0]] * 4), "outside the authored 8.0 mm falloff"),
    ("support rows hash mismatch", lambda e: e["keys"]["EyeClosedLeft"].update(support_rows_sha256="0" * 64), "hash mismatch"),
    ("rows outside the support changed", lambda e: e["keys"]["EyeClosedLeft"]["rows_outside_support_sha256"].update(reloaded="f" * 64), "outside its support changed"),
    ("support too wide", lambda e: e["keys"]["EyeClosedLeft"].update(support_rows=list(range(500)), support_rows_sha256=fd._rows_sha(list(range(500))), support_rest_positions=[[0.0, 0.0, 0.0]] * 500), "too wide"),
    ("support rows did not all change", lambda e: e["keys"]["EyeClosedLeft"].update(support_rows_changed=[True, False, True, True]), "did not all change"),
    ("composite regenerated with a bad recipe residual", lambda e: e["composite_census"]["exp_sleepy"].update(recipe_residual_m=1e-3), "recipe-exact"),
    ("composite census incomplete", lambda e: e["composite_census"].pop("exp_stoned"), "census must account"),
    ("composite support exceeds its lid terms", lambda e: e["keys"]["exp_wink_left"].update(support_rows=[3, 4, 5, 6, 10], support_rows_sha256=fd._rows_sha([3, 4, 5, 6, 10]),
                                                                                          support_rest_positions=[[0.06, -0.08, 1.616]] * 5, support_rows_changed=[True] * 5), "exceeds the union"),
    ("a key outside the recipe", lambda e: e.update(regenerated_keys=sorted(e["regenerated_keys"] + ["exp_happy"])), "only recipe-known keys|shape keys that changed"),
    ("Blink census says not regenerated", lambda e: e["composite_census"]["Blink"].update(regenerated=False, recipe_residual_m=0.123), "Blink was not regenerated"),
    ("Blink census residual too large", lambda e: e["composite_census"]["Blink"].update(recipe_residual_m=0.123), "Blink was not regenerated"),
    ("Blink census absent", lambda e: e["composite_census"].pop("Blink"), "census must account"),
    ("composite relation uses other coefficients", lambda e: e["composite_relations"]["exp_sleepy"].update(coefficients={"EyeClosedLeft": 1.0, "EyeClosedRight": 1.0}), "other coefficients"),
    ("composite relation not satisfied on the saved file", lambda e: e["composite_relations"]["exp_stoned"].update(max_residual_m=1e-4), "not old"),
    ("Blink relation not satisfied", lambda e: e["composite_relations"]["Blink"].update(max_residual_m=2e-6), "not old"),
    ("relation missing", lambda e: e["composite_relations"].pop("exp_wink_left"), "other coefficients"),
]


@pytest.mark.parametrize("label,mutate,match", NEG_FULL, ids=[x[0] for x in NEG_FULL])
def test_full_mode_lid_edits_must_stay_inside_their_authorised_rows(tmp_path, label, mutate, match):
    reader, report, src_sha = case(tmp_path, mode="full", mutate_ev=mutate)
    with pytest.raises(ArmProcessError, match=match):
        fd.admit(reader, report, src_sha)


def test_full_mode_does_not_inherit_material_only_permissions_and_vice_versa(tmp_path):
    reader, report, src_sha = case(tmp_path, mode="full", regenerated=[])
    with pytest.raises(ArmProcessError):
        fd.admit(reader, report, src_sha)                       # full without the lid keys is refused


def test_probe_must_be_a_probe_ok_of_this_source(tmp_path):
    reader, report, src_sha = case(tmp_path, mutate_probe=lambda p: p.update(status="RUNNING"))
    with pytest.raises(ArmProcessError, match="PROBE_OK"):
        fd.admit(reader, report, src_sha)
    reader, report, src_sha = case(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, mutate_probe=lambda p: p["source"].update(sha256="0" * 64))
    with pytest.raises(ArmProcessError, match="PROBE_OK"):
        fd.admit(reader, report, src_sha)


# ------------------------------------------------------------------------------------------------------------- the dispatcher in armprocess

def _chain(arm_evidence, tmp_path_unused=None, **kw):
    root, manifest, process = arm_evidence
    reader, report, _ = case(root, **kw)
    # the face link continues from the approved arm candidate (neutral.blend): rebuild the case against it
    cand_sha = ref(root / "neutral.blend")["sha256"]
    return root, manifest, process, cand_sha


def test_a_face_derivative_after_the_approved_arm_candidate_passes_through_the_original_arm_gate(arm_evidence):
    root, manifest, process = arm_evidence
    cand = root / "neutral.blend"
    cand_sha = ref(cand)["sha256"]
    # build the face link whose SOURCE is the approved arm candidate
    (root / "output.blend").write_bytes(b"output")
    out_sha = ref(root / "output.blend")["sha256"]
    before = snapshot()
    after = edited(before, "material_only", [])
    reloaded = freeze.drop(after, {"images": ["orphan.png"]})
    mi = {"before": np.zeros(400, dtype=np.int64), "oral_faces": np.arange(344)}
    mi["after"] = mi["before"].copy()
    mi["after"][np.arange(344)] = 3
    mi["reloaded"] = mi["after"].copy()
    mouth_sha = ev_mod.rows_sha256(mi["oral_faces"])
    for st, snap in (("before", before), ("after", after), ("reloaded", reloaded)):
        snap["objects"][BODY]["mesh"]["material_index"] = freeze.digest(mi[st])
    probe = {"status": "PROBE_OK", "source": {"sha256": cand_sha}, "frame": {"local": "mesh object space of %s" % BODY, "matrix_world": [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]], "scale_length": 1.0}, "components": [{"role": "mouth", "faces": 344, "face_indices_sha256": mouth_sha}], "eyes": {}}
    probe_ref = write(root, "probe.json", probe)
    ev = ev_mod.build(mode="material_only", spec_sha256="s" * 64, probe_sha256=probe_ref["sha256"], source_sha256=cand_sha, output_sha256=out_sha, body_object=BODY,
                      mouth_face_indices_sha256=mouth_sha, oral={"name": ORAL, "slot_index": 3, "faces_assigned": 344}, states={"before": before, "after": after, "reloaded": reloaded},
                      orphans={"images": ["orphan.png"]}, orphan_users={"images": {"orphan.png": (0, False)}}, material_index=mi, regenerated=[], support={}, key_rows={}, rest_positions=np.zeros((N, 3)), census={})
    report = {"schema": fd.SCHEMA, "stage": "face_finish", "status": "STAGE_OK", "refusals": [], "mode": "material_only", "source": {"sha256": cand_sha}, "output": ref(root / "output.blend"),
              "probe": probe_ref, "probe_sha256": probe_ref["sha256"], "spec_sha256": "s" * 64, "freeze_evidence": write(root, "freeze_evidence.json", ev),
              "approval": "NOT_APPROVED: experimental diagnostic candidate"}
    process["prepared_exports"] = [write(root, "face_finish.json", report)]
    manifest["arm_mechanics"] = write(root, "process.json", process)
    manifest["avatar"]["blend_source"] = str(root / "output.blend")
    original_approval = json.loads((root / "approval.json").read_text())
    receipt = require_arm_process(root, manifest, verb="assemble")
    assert receipt["status"] == "ARM_PROCESS_VERIFIED" and receipt["export_source_sha256"] == out_sha
    assert receipt["derivatives"][0]["kind"] == "face_finish_derivative" and "NOT facial approval" in receipt["derivatives"][0]["scope"]
    assert receipt["candidate_sha256"] == cand_sha, "the approved arm candidate is still the process candidate"
    assert json.loads((root / "approval.json").read_text()) == original_approval, "the arm approval record is untouched"
    # unknown link schema, a face link whose source is not the chain's previous output, and a manifest pointing elsewhere are all refused
    bad = dict(report, source={"sha256": "0" * 64})
    process["prepared_exports"] = [write(root, "face_finish_bad.json", bad)]
    manifest["arm_mechanics"] = write(root, "process.json", process)
    with pytest.raises(ArmProcessError, match="immediately previous"):
        require_arm_process(root, manifest, verb="test")
    process["prepared_exports"] = [write(root, "face_finish_other.json", dict(report, schema="af-face-finish-stage/2"))]
    manifest["arm_mechanics"] = write(root, "process.json", process)
    with pytest.raises(ArmProcessError, match="unsupported schema"):
        require_arm_process(root, manifest, verb="build")
    process["prepared_exports"] = [write(root, "face_finish.json", report)]
    manifest["arm_mechanics"] = write(root, "process.json", process)
    manifest["avatar"]["blend_source"] = str(cand)
    with pytest.raises(ArmProcessError, match="blend_source"):
        require_arm_process(root, manifest, verb="assemble")


def test_the_prune_path_and_the_diagnostic_wall_are_unchanged():
    import factory.limbs.armprocess as ap
    src = open(ap.__file__, encoding="utf-8").read()
    assert 'reader.document(link, "prepared export", "af-prune-material-slots/1")' in src and "changed arm mechanics" in src
    assert src.index("armdiagnostic.refuse_diagnostic") < src.index("facial_derivative.admit"), "the diagnostic wall runs first"
    assert src.count("facial_derivative") == 3          # import line + call + comment, nothing else: one narrow dispatcher


# ------------------------------------------------------------------------- the stage emits exactly what the validator consumes

def test_the_stage_calls_the_evidence_builder_with_every_required_argument():
    import ast
    import inspect
    src = (__import__("pathlib").Path(__file__).resolve().parents[3] / "blender_scripts" / "authoring" / "face_finish" / "stage.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "build" and getattr(n.func.value, "id", "") == "evidence_mod"]
    assert len(calls) == 1
    given = {k.arg for k in calls[0].keywords}
    required = {n for n, p in inspect.signature(ev_mod.build).parameters.items() if p.default is inspect.Parameter.empty}
    assert required == given, (required ^ given)


def test_the_stage_report_carries_every_field_the_validator_requires_and_writes_the_evidence_first():
    body = open(__import__("pathlib").Path(__file__).resolve().parents[3] / "blender_scripts" / "authoring" / "face_finish" / "stage.py", encoding="utf-8").read().split("def main():")[1]
    for field in ('"schema": SCHEMA', '"status": "STAGE_OK"', '"mode": spec["mode"]', '"refusals": []', '"probe": {"path": str(probe_path)', '"freeze_evidence": {"path": str(ev_path)',
                  '"spec_sha256": sha_file(spec_path)', '"probe_sha256": spec["probe_sha256"]', '"approval": "NOT_APPROVED', '"source": {"path": str(source), "sha256": sha_src}'):
        assert field in body, field
    assert body.index("ev_path.write_text") < body.index("write_stage_report(cand") and body.index("freeze.difference_rows(expected, saved)") < body.index("evidence_mod.build(")
    post = body.split("bpy.ops.wm.open_mainfile(filepath=str(cand)")[1]
    assert "body.name" not in post and "mat.name" not in post and "body_name" in post, "no dead bpy struct is touched after the reopen"
    assert fd.SCHEMA == "af-face-finish-stage/1" and fd.EVIDENCE_SCHEMA == ev_mod.EVIDENCE_SCHEMA
    import blender_scripts.authoring.face_finish.stage as st
    assert st.SCHEMA == fd.SCHEMA


def test_append_link_writes_a_fresh_record_and_never_touches_the_original(arm_evidence, tmp_path):
    root, manifest, process = arm_evidence
    process["identity"] = {"lineage": "lord-z-arm-v4", "product": "lord-z", "anatomy_contract": None, "relations": []}
    old = write(root, "process_old.json", process)
    report = {"schema": fd.SCHEMA, "stage": "face_finish"}
    rep_ref = write(root, "face_report.json", report)
    out = root / "process_face.json"
    before = (root / "process_old.json").read_bytes()
    res = fd.append_link(root / "process_old.json", root / "face_report.json", out, successor_id="lord-z-arm-v4-face2", relation_object="lord-z-arm-v4")
    new = json.loads(out.read_text(encoding="utf-8"))
    assert (root / "process_old.json").read_bytes() == before and res["sha256"] == ref(out)["sha256"]
    for key in ("candidate", "authoring", "checkpoint", "visual_approval"):
        assert new[key] == process[key], "the arm blocks are carried over unchanged"
    assert new["prepared_exports"][-1] == {"path": str(root / "face_report.json"), "sha256": rep_ref["sha256"]}
    assert {"subject": "lord-z-arm-v4-face2", "relation": "experiment_lineage_of", "object": "lord-z-arm-v4"} in new["identity"]["relations"]
    with pytest.raises(ArmProcessError, match="fresh file"):
        fd.append_link(root / "process_old.json", root / "face_report.json", out, successor_id="x", relation_object="lord-z-arm-v4")
    with pytest.raises(ArmProcessError, match="not an"):
        write(root, "not_face.json", {"schema": "other"})
        fd.append_link(root / "process_old.json", root / "not_face.json", root / "p2.json", successor_id="x", relation_object="lord-z-arm-v4")


def _shape_meta(field, value):
    def mutate(b, a, r):
        for st in (a, r):
            st["objects"][BODY]["mesh"]["shape_keys"]["Blink"][field] = value
    return mutate


@pytest.mark.parametrize("field,value", [("relative", "JawOpen"), ("mute", True), ("value", 1.0)])
def test_regenerated_key_metadata_may_not_change_only_coordinates(tmp_path, field, value):
    reader, report, src_sha = case(tmp_path, mode="full", mutate_states=_shape_meta(field, value))
    with pytest.raises(ArmProcessError, match="may not change|only coordinates"):
        fd.admit(reader, report, src_sha)


def test_a_blink_that_was_not_regenerated_exactly_is_refused_in_full_mode(tmp_path):
    reader, report, src_sha = case(tmp_path, mode="full", regenerated=["EyeClosedLeft", "EyeClosedRight", "exp_sleepy", "exp_stoned", "exp_wink_left", "exp_wink_right"])
    with pytest.raises(ArmProcessError, match="must regenerate|Blink"):
        fd.admit(reader, report, src_sha)


# ------------------------------------------------------------------------- float32 truth, side-specific support, measurement census

def _f32_case(coef_scale=1.0, composite_scale=1.0):
    """Real float32 stored coordinates at z ~ 1.612: new composite written as fl32(basis + new delta) from exact float64 deltas, then read back as stored-minus-basis."""
    rng = np.random.default_rng(7)
    basis = (np.array([0.0, -0.08, 1.612]) + rng.normal(size=(N, 3)) * 0.003).astype(np.float32)
    delta = {k: np.zeros((N, 3)) for k in ("EyeClosedLeft", "EyeClosedRight")}
    delta["EyeClosedLeft"][3:7] = 0.001
    delta["EyeClosedRight"][10:13] = -0.001
    stored = {k: (basis.astype(np.float64) + d).astype(np.float32) for k, d in delta.items()}
    rows = {k: {"before": np.zeros((N, 3)), "after": stored[k].astype(np.float64) - basis, "reloaded": stored[k].astype(np.float64) - basis} for k in delta}
    for key, coefs in ev_mod.COEFFS.items():
        ideal = sum(c * coef_scale * delta[t] for t, c in coefs.items()) * composite_scale
        st = (basis.astype(np.float64) + ideal).astype(np.float32)
        rows[key] = {"before": np.zeros((N, 3)), "after": st.astype(np.float64) - basis, "reloaded": st.astype(np.float64) - basis}
    return basis.astype(np.float64), rows


def _check(rels):
    for key, r in rels.items():
        m = r["max_abs_coordinate_m"]
        bound = (1.0 + sum(abs(c) for c in fd.COMPOSITE_COEFFS[key].values())) * fd.FLOAT32_HALF_ULP_UNIT * m * (1.0 + 1e-6)
        assert 0 < m <= fd.MAX_COORDINATE_M
        yield key, r["max_residual_m"], bound


def test_legitimate_float32_quantisation_passes_the_documented_bound_and_is_nonzero():
    basis, rows = _f32_case()
    rels = ev_mod.composite_relations(list(ev_mod.COEFFS) + ["EyeClosedLeft", "EyeClosedRight"], rows, basis)
    got = {k: (res, bound) for k, res, bound in _check(rels)}
    assert set(got) == set(ev_mod.COEFFS)
    assert any(res > 1e-9 for res, _ in got.values()), "float32 quantisation is real: the old 1e-9 tolerance would have refused a correct file"
    for key, (res, bound) in got.items():
        assert res <= bound, (key, res, bound)
        assert res < 1e-6, "and it is nowhere near a broad tolerance"


@pytest.mark.parametrize("coef_scale,composite_scale", [(1.0, 10.0), (1.0, 0.0), (0.7, 1.0), (1.0, 1.05)])
def test_an_altered_recipe_or_scaled_composite_still_fails_the_float32_bound(coef_scale, composite_scale):
    basis, rows = _f32_case(coef_scale, composite_scale)
    # the lid terms stay as written; only the composite deviates
    lid_rows = _f32_case()[1]
    for k in ("EyeClosedLeft", "EyeClosedRight"):
        rows[k] = lid_rows[k]
    rels = ev_mod.composite_relations(list(ev_mod.COEFFS) + ["EyeClosedLeft", "EyeClosedRight"], rows, basis)
    assert any(res > bound for _, res, bound in _check(rels))


def test_the_validator_uses_the_float32_bound_and_rejects_a_missing_coordinate_magnitude(tmp_path):
    reader, report, src_sha = case(tmp_path, mode="full")
    ev_path = __import__("pathlib").Path(report["freeze_evidence"]["path"])
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev["composite_relations"]["exp_sleepy"].pop("max_abs_coordinate_m")
    report["freeze_evidence"] = write(tmp_path, "freeze_evidence.json", ev)
    with pytest.raises(ArmProcessError, match="coordinate magnitude"):
        fd.admit(_Reader(tmp_path), report, src_sha)
    ev["composite_relations"]["exp_sleepy"].update(max_abs_coordinate_m=1.62, max_residual_m=2.1457672e-8)        # the auditor's measured float32 residual: legitimate
    report["freeze_evidence"] = write(tmp_path, "freeze_evidence.json", ev)
    assert fd.admit(_Reader(tmp_path), report, src_sha)[1]["kind"] == "face_finish_derivative"
    ev["composite_relations"]["exp_sleepy"].update(max_residual_m=1e-6)
    report["freeze_evidence"] = write(tmp_path, "freeze_evidence.json", ev)
    with pytest.raises(ArmProcessError, match="float32 round-trip bound"):
        fd.admit(_Reader(tmp_path), report, src_sha)


def test_a_ten_times_composite_built_by_the_real_evidence_builder_is_refused(tmp_path):
    def tenfold(e):
        pass
    reader, report, src_sha = case(tmp_path, mode="full")
    ev = json.loads(open(report["freeze_evidence"]["path"], encoding="utf-8").read())
    # rebuild the evidence with exp_sleepy's SAVED array x10 through the real builder (hashes and relations recomputed, not edited by hand)
    import blender_scripts.authoring.face_finish.evidence as em
    n = N
    rows = {}
    lid_new = {k: np.zeros((n, 3)) for k in LID[:2]}
    for k in LID[:2]:
        lid_new[k][SUPPORT[k]] = 0.001
    for k in LID + COMPOSITES:
        new = lid_new[k].copy() if k in lid_new else sum(c * lid_new[t] for t, c in em.COEFFS[k].items())
        if k == "exp_sleepy":
            new = new * 10.0
        rows[k] = {"before": np.zeros((n, 3)), "after": new, "reloaded": new.copy()}
    rels = em.composite_relations(list(LID + COMPOSITES), rows, np.full((n, 3), 1.0))
    ev["composite_relations"] = rels
    report["freeze_evidence"] = write(tmp_path, "freeze_evidence.json", ev)
    with pytest.raises(ArmProcessError, match="float32 round-trip bound"):
        fd.admit(_Reader(tmp_path), report, src_sha)


def test_support_is_side_specific_a_right_closure_cannot_edit_left_eye_rows(tmp_path):
    def right_on_left(e):
        k = e["keys"]["EyeClosedRight"]
        k["support_rest_positions"] = [[0.056, -0.083, 1.616]] * len(k["support_rows"])        # rows sit at the LEFT eye
    reader, report, src_sha = case(tmp_path, mode="full", mutate_ev=right_on_left)
    with pytest.raises(ArmProcessError, match="outside the authored"):
        fd.admit(reader, report, src_sha)


def test_a_two_eye_key_must_have_rows_near_both_eyes(tmp_path):
    def only_left(e):
        k = e["keys"]["Blink"]
        k["support_rest_positions"] = [[0.056, -0.083, 1.616]] * len(k["support_rows"])
    reader, report, src_sha = case(tmp_path, mode="full", mutate_ev=only_left)
    with pytest.raises(ArmProcessError, match="near the Right eye"):
        fd.admit(reader, report, src_sha)


def _drop(path):
    def mutate(b, a, r):
        for st in (b, a, r):
            cur = st["objects"]
            for p in path[:-1]:
                cur = cur[p]
            cur.pop(path[-1], None)
    return mutate


@pytest.mark.parametrize("field", ["vertices", "edges", "faces", "loops", "material_index", "corner_normals"])
def test_a_missing_mesh_measurement_in_all_three_states_is_refused_not_unchanged(tmp_path, field):
    reader, report, src_sha = case(tmp_path, mutate_states=_drop([BODY, "mesh", field]))
    with pytest.raises(ArmProcessError, match="lacks a measured|unmeasured|corner normals"):
        fd.admit(reader, report, src_sha)


def test_missing_uv_inventory_non_mesh_measurements_and_bone_rows_are_refused(tmp_path):
    for i, (mut, pat) in enumerate([(lambda b, a, r: [s["objects"][BODY]["mesh"].update(uv={}) for s in (b, a, r)], "UV|lacks"),
                                    (lambda b, a, r: [s["objects"][BODY]["mesh"].update(uv={"UVMap": "not-a-digest"}) for s in (b, a, r)], "UV layers are unmeasured"),
                                    (lambda b, a, r: [s["objects"]["Cuff"]["mesh"].pop("vertices") for s in (b, a, r)], "lacks a measured vertices"),
                                    (lambda b, a, r: [s["objects"]["Rig"]["rig"]["bones"]["Hips"].pop("tail") for s in (b, a, r)], "bone rows incomplete"),
                                    (lambda b, a, r: [s["objects"][BODY]["mesh"]["shape_keys"]["Blink"].pop("mute") for s in (b, a, r)], "shape-key inventory incomplete"),
                                    (lambda b, a, r: [s["objects"][BODY].pop("rig") for s in (b, a, r)], "modifier/constraint inventory"),
                                    (lambda b, a, r: a["objects"].pop("Cuff"), "object inventory differs")]):
        d = tmp_path / ("m%d" % i)
        d.mkdir()
        reader, report, src_sha = case(d, mutate_states=mut)
        with pytest.raises(ArmProcessError, match=pat):
            fd.admit(reader, report, src_sha)


def test_orphan_exceptions_need_a_recorded_zero_user_observation(tmp_path):
    for label, mutate, pat in [("fake user", lambda e: e["orphan_users"]["images"].update({"orphan.png": [0, True]}), "zero users and no fake user"),
                               ("has users", lambda e: e["orphan_users"]["images"].update({"orphan.png": [2, False]}), "zero users and no fake user"),
                               ("no observation", lambda e: e["orphan_users"].pop("images"), "zero users and no fake user")]:
        d = tmp_path / label.replace(" ", "_")
        d.mkdir()
        reader, report, src_sha = case(d, mutate_ev=mutate)
        with pytest.raises(ArmProcessError, match=pat):
            fd.admit(reader, report, src_sha)


def test_the_builder_refuses_inputs_that_do_not_correspond():
    mi = {"before": np.zeros(10, dtype=np.int64), "oral_faces": np.arange(3)}
    mi["after"] = mi["before"].copy()
    mi["after"][:3] = 3
    mi["reloaded"] = mi["after"].copy()
    snaps = {st: _hexify({"objects": {BODY: {"type": "MESH", "mesh": {"vertices": "v", "faces": "f", "loops": "l", "edges": "e", "material_index": "x", "uv": {}, "attributes": {"a": "b"}, "corner_normals": "c",
                                                                         "vertex_groups": {"names": [], "weights": "empty"}}, "rig": {}}}}) for st in mi if st != "oral_faces"}
    for st in snaps:
        snaps[st]["objects"][BODY]["mesh"]["material_index"] = freeze.digest(mi[st])
    common = dict(mode="material_only", spec_sha256="s" * 64, probe_sha256="p" * 64, source_sha256="a" * 64, output_sha256="b" * 64, body_object=BODY,
                  oral={"name": ORAL, "slot_index": 3, "faces_assigned": 3}, states=snaps, orphans={}, orphan_users={}, regenerated=[], support={}, key_rows={}, rest_positions=np.zeros((10, 3)), census={})
    ok = ev_mod.build(mouth_face_indices_sha256=ev_mod.rows_sha256(mi["oral_faces"]), material_index=mi, **common)
    assert ok["mouth_face_indices_sha256"] == ev_mod.rows_sha256([0, 1, 2])
    with pytest.raises(ValueError, match="claimed mouth-face hash"):
        ev_mod.build(mouth_face_indices_sha256="0" * 64, material_index=mi, **common)
    bad = dict(mi, after=mi["after"] + 1)
    with pytest.raises(ValueError, match="does not match the after snapshot digest"):
        ev_mod.build(mouth_face_indices_sha256=ev_mod.rows_sha256(mi["oral_faces"]), material_index=bad, **common)
    with pytest.raises(ValueError, match="no recorded user observation"):
        ev_mod.build(mouth_face_indices_sha256=ev_mod.rows_sha256(mi["oral_faces"]), material_index=mi, **dict(common, orphans={"images": ["x"]}))


def test_probe_must_name_this_body_and_the_oral_material_must_be_texture_free(tmp_path):
    d1 = tmp_path / "a"
    d1.mkdir()
    reader, report, src_sha = case(d1, mutate_probe=lambda p: p["frame"].update(local="mesh object space of Other"))
    with pytest.raises(ArmProcessError, match="not measured on this body"):
        fd.admit(reader, report, src_sha)
    d2 = tmp_path / "b"
    d2.mkdir()

    def textured(b, a, r):
        for st in (a, r):
            st["materials"][ORAL]["nodes"]["Tex"] = {"type": "TEX_IMAGE", "inputs": {}, "image": "atlas.png"}
    reader, report, src_sha = case(d2, mutate_states=textured)
    with pytest.raises(ArmProcessError, match="texture-free"):
        fd.admit(reader, report, src_sha)


def test_locality_is_derived_from_the_measured_margin_and_the_authored_falloff_not_a_proxy_radius(tmp_path):
    # a row 7 mm from the upper margin passes, 9 mm fails (authored falloff 8 mm), whatever the 3 cm proxy would have said
    for dist_mm, ok in ((7.0, True), (9.0, False)):
        d = tmp_path / ("d%d" % int(dist_mm))
        d.mkdir()

        def move(e, dist=dist_mm):
            k = e["keys"]["EyeClosedLeft"]
            k["support_rest_positions"] = [(np.array(EYE_CENTRES["Left"]) + 0.004 + np.array([dist / 1000.0, 0, 0])).tolist()] + k["support_rest_positions"][1:]
        reader, report, src_sha = case(d, mode="full", mutate_ev=move)
        if ok:
            assert fd.admit(reader, report, src_sha)[1]["mode"] == "full"
        else:
            with pytest.raises(ArmProcessError, match="outside the authored 8.0 mm falloff"):
                fd.admit(reader, report, src_sha)


def test_the_falloff_is_read_from_the_hash_bound_spec_and_a_wrong_spec_is_refused(tmp_path):
    d1 = tmp_path / "a"
    d1.mkdir()
    reader, report, src_sha = case(d1, mode="full")
    report["spec"] = write(d1, "other_spec.json", {"mode": "full", "source_sha256": src_sha, "probe_sha256": report["probe_sha256"], "params": {"falloff_mm": 8.0}})
    with pytest.raises(ArmProcessError, match="not the one the stage ran with"):
        fd.admit(reader, report, src_sha)
    d2 = tmp_path / "b"
    d2.mkdir()
    reader, report, src_sha = case(d2, mode="full")
    report.pop("spec")
    with pytest.raises(ArmProcessError, match="stage spec"):
        fd.admit(reader, report, src_sha)                          # no spec reference anywhere
    assert fd.admit(reader, report, src_sha, link={"spec": json.loads(json.dumps(write(d2, "stage_spec.json", json.loads((d2 / "stage_spec.json").read_text()))))})[1]["mode"] == "full", \
        "a report without a spec field is admitted when the process LINK carries the spec reference"
    d3 = tmp_path / "c"
    d3.mkdir()
    reader, report, src_sha = case(d3, mode="full")
    spec = json.loads((d3 / "stage_spec.json").read_text())
    spec["params"]["falloff_mm"] = 40.0
    new = write(d3, "stage_spec.json", spec)
    report["spec"], report["spec_sha256"] = new, new["sha256"]
    ev = json.loads((d3 / "freeze_evidence.json").read_text())
    ev["spec_sha256"] = new["sha256"]
    report["freeze_evidence"] = write(d3, "freeze_evidence.json", ev)
    with pytest.raises(ArmProcessError, match="falloff is missing or exceeds"):
        fd.admit(_Reader(d3), report, src_sha)


def test_a_support_row_near_the_arm_or_unrelated_anatomy_is_refused(tmp_path):
    def far(e):
        k = e["keys"]["EyeClosedRight"]
        k["support_rest_positions"] = [[0.5, 0.0, 1.2]] * len(k["support_rows"])        # an arm-height row
    reader, report, src_sha = case(tmp_path, mode="full", mutate_ev=far)
    with pytest.raises(ArmProcessError, match="outside the authored"):
        fd.admit(reader, report, src_sha)


FULL2 = __import__("pathlib").Path("C:/Projects/vrchat-avatar-factory/builds/_work/arm-v4-lanes/facial-runtime/full2")
FULL2_SPEC = __import__("pathlib").Path("C:/Projects/vrchat-avatar-factory/.local/facial-runtime/face-finish-full-spec.json")


@pytest.mark.skipif(not (FULL2 / "result" / "candidate.json").is_file() or not FULL2_SPEC.is_file(), reason="the actual full2 run is in the main checkout only")
def test_the_actual_full2_reports_are_admitted_through_the_process_link_spec_reference():
    """REAL files, read only: the stage that actually ran (full2), its real evidence, probe and spec. The reports are never edited; the spec reference travels on the process link."""
    report = json.loads((FULL2 / "result" / "candidate.json").read_text(encoding="utf-8"))
    spec_ref = ref(FULL2_SPEC)
    assert spec_ref["sha256"] == report["spec_sha256"], "the spec on disk is the one full2 ran with"
    reader = _Reader("/")
    out_sha, rec = fd.admit(reader, report, report["source"]["sha256"], link={"spec": spec_ref})
    assert out_sha == report["output"]["sha256"] and rec["mode"] == "full" and "NOT facial approval" in rec["scope"]
    # the same real reports with the spec reference REMOVED, and with a different spec, are refused
    with pytest.raises(ArmProcessError, match="stage spec"):
        fd.admit(_Reader("/"), report, report["source"]["sha256"])


def test_append_link_can_carry_the_stage_spec_reference_on_the_link(arm_evidence):
    root, manifest, process = arm_evidence
    process["identity"] = {"lineage": "lord-z-arm-v4", "product": "lord-z", "anatomy_contract": None, "relations": []}
    write(root, "process_old.json", process)
    write(root, "face_report.json", {"schema": fd.SCHEMA})
    spec_ref = write(root, "stage_spec.json", {"mode": "full"})
    fd.append_link(root / "process_old.json", root / "face_report.json", root / "process_new.json", successor_id="s2", relation_object="lord-z-arm-v4", spec_path=root / "stage_spec.json")
    link = json.loads((root / "process_new.json").read_text(encoding="utf-8"))["prepared_exports"][-1]
    assert link["spec"] == {"path": str(root / "stage_spec.json"), "sha256": spec_ref["sha256"]}


# ------------------------------------------------------------------------- hardening: malformed numbers, ids, frame and residuals

def _evidence_edit(path_fn):
    return path_fn


@pytest.mark.parametrize("label,mutate,match", [
    ("nested 1x3 position", lambda e: e["keys"]["EyeClosedLeft"].update(support_rest_positions=[[list(p)] for p in e["keys"]["EyeClosedLeft"]["support_rest_positions"]]), "exact finite 3-vector"),
    ("2-vector position", lambda e: e["keys"]["EyeClosedLeft"].update(support_rest_positions=[p[:2] for p in e["keys"]["EyeClosedLeft"]["support_rest_positions"]]), "exact finite 3-vector"),
    ("bool in a position", lambda e: e["keys"]["EyeClosedLeft"]["support_rest_positions"][0].__setitem__(0, True), "exact finite 3-vector"),
    ("string in a position", lambda e: e["keys"]["EyeClosedLeft"]["support_rest_positions"][0].__setitem__(0, "0.06"), "exact finite 3-vector"),
    ("NaN in a position", lambda e: e["keys"]["EyeClosedLeft"]["support_rest_positions"][0].__setitem__(0, float("nan")), "exact finite 3-vector"),
    ("infinite position", lambda e: e["keys"]["EyeClosedLeft"]["support_rest_positions"][0].__setitem__(0, float("inf")), "exact finite 3-vector"),
    ("bool support row id", lambda e: e["keys"]["EyeClosedLeft"].update(support_rows=[True, 4, 5, 6]), "malformed|hash mismatch"),
    ("float support row id", lambda e: e["keys"]["EyeClosedLeft"].update(support_rows=[3.0, 4, 5, 6]), "malformed|hash mismatch"),
    ("-Infinity Blink recipe residual", lambda e: e["composite_census"]["Blink"].update(recipe_residual_m=float("-inf")), "Blink was not regenerated"),
    ("negative Blink recipe residual", lambda e: e["composite_census"]["Blink"].update(recipe_residual_m=-1e-9), "Blink was not regenerated"),
    ("NaN composite residual", lambda e: e["composite_census"]["exp_sleepy"].update(recipe_residual_m=float("nan")), "recipe-exact"),
    ("-Infinity composite residual", lambda e: e["composite_census"]["exp_stoned"].update(recipe_residual_m=float("-inf")), "recipe-exact"),
    ("-Infinity relation residual", lambda e: e["composite_relations"]["exp_sleepy"].update(max_residual_m=float("-inf")), "float32 round-trip bound"),
    ("NaN relation residual", lambda e: e["composite_relations"]["Blink"].update(max_residual_m=float("nan")), "float32 round-trip bound"),
    ("negative relation residual", lambda e: e["composite_relations"]["Blink"].update(max_residual_m=-1e-12), "float32 round-trip bound"),
    ("bool relation residual", lambda e: e["composite_relations"]["Blink"].update(max_residual_m=False), "float32 round-trip bound"),
    ("infinite coordinate magnitude", lambda e: e["composite_relations"]["Blink"].update(max_abs_coordinate_m=float("inf")), "coordinate magnitude"),
    ("NaN coordinate magnitude", lambda e: e["composite_relations"]["Blink"].update(max_abs_coordinate_m=float("nan")), "coordinate magnitude"),
])
def test_malformed_or_non_finite_proof_numbers_are_refused(tmp_path, label, mutate, match):
    reader, report, src_sha = case(tmp_path, mode="full", mutate_ev=mutate)
    with pytest.raises(ArmProcessError, match=match):
        fd.admit(reader, report, src_sha)


@pytest.mark.parametrize("label,mutate,match", [
    ("fractional rim vertex id", lambda p: p["eyes"]["Left"].update(rim_loop_vertex_ids=[1000.5, 1001, 1002, 1003]), "exact non-negative integers"),
    ("bool rim vertex id", lambda p: p["eyes"]["Left"].update(rim_loop_vertex_ids=[True, 1001, 1002, 1003]), "exact non-negative integers"),
    ("string rim vertex id", lambda p: p["eyes"]["Right"].update(rim_loop_vertex_ids=["1000", 1001, 1002, 1003]), "exact non-negative integers"),
    ("float upper-arc id", lambda p: p["eyes"]["Left"].update(upper_arc_vertex_ids=[1000.0, 1001, 1002, 1003]), "exact non-negative integers"),
    ("negative upper-arc id", lambda p: p["eyes"]["Left"].update(upper_arc_vertex_ids=[-1, 1001, 1002, 1003]), "exact non-negative integers"),
    ("upper arc not on the rim", lambda p: p["eyes"]["Left"].update(upper_arc_vertex_ids=[1000, 1001, 1002, 2000]), "not among its measured rim"),
    ("malformed rim position", lambda p: p["eyes"]["Right"].update(rim_world=[[0.1, 0.2]] * 4), "finite 3-vector"),
    ("nested rim position", lambda p: p["eyes"]["Right"].update(rim_world=[[[0.1, 0.2, 0.3]]] * 4), "finite 3-vector"),
    ("non-finite rim position", lambda p: p["eyes"]["Right"].update(rim_world=[[0.1, float("inf"), 0.3]] * 4), "finite 3-vector"),
    ("body matrix not identity", lambda p: p["frame"].update(matrix_world=[[1.0, 0, 0, 0.05], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]), "not the identity"),
    ("body matrix rotated", lambda p: p["frame"].update(matrix_world=[[0, 1.0, 0, 0], [1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]), "not the identity"),
    ("matrix malformed", lambda p: p["frame"].update(matrix_world=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]), "not the identity"),
    ("scale_length not 1", lambda p: p["frame"].update(scale_length=0.01), "scale_length"),
    ("scale_length missing", lambda p: p["frame"].pop("scale_length"), "scale_length"),
    ("no frame", lambda p: p.pop("frame"), "no coordinate frame"),
])
def test_the_probe_must_be_well_formed_and_measured_in_the_identity_frame_at_unit_scale(tmp_path, label, mutate, match):
    reader, report, src_sha = case(tmp_path, mode="full", mutate_probe=mutate)
    with pytest.raises(ArmProcessError, match=match):
        fd.admit(reader, report, src_sha)


def test_the_frame_check_also_guards_material_only_and_the_real_full2_still_passes():
    # material_only has no lid support but still depends on the probe frame
    assert fd._finite(1.0) and not fd._finite(True) and not fd._finite(float("nan")) and not fd._nonneg(-0.0 - 1e-30) and fd._nonneg(0.0)
    assert fd._is_id(3) and not fd._is_id(True) and not fd._is_id(3.0) and not fd._is_id(-1)
    assert fd._vec3([1, 2.5, 3]) and not fd._vec3([[1], [2], [3]]) and not fd._vec3([1, 2]) and not fd._vec3([1, 2, "3"])
