"""Face finish stage: P1 mouth-bag material, P3 functional eyelid closure. Writes a FRESH candidate .blend; never touches the source.

    blender --background --python blender_scripts/authoring/face_finish/stage.py --
        --source <28fc7569.blend> --spec <spec.json> --probe <probe.json> --out <new dir> --authorization <authorization.json>

MODES (spec.mode)
  material_only  P1 only: append ONE texture-free rough dark oral material as the body's slot after the existing ones and assign it to the mouth bag's exact flagged faces.
                 No UV, normal, vertex or key change.
  full           P1 plus P3: the upper lid margin of EyeClosedLeft/Right is moved onto the lower margin (see lid_math.py), skin follows with a geodesic falloff, and the baked
                 composites that contain those shapes are regenerated ONLY where the recipe (`lb_face.shapelib`) reproduces the old baked key to 1e-6 m; every other composite is left
                 and listed. Rest coordinates, gaze/look/wide/squint shapes, weights, UVs, textures, hand slots are frozen.

PROOF BEFORE SAVE. A digest snapshot of everything (freeze.py) is taken before and after; the stage refuses to save unless every changed path is on the mode's allow-list and the
specific P1/P3 invariants hold. After saving, the file is REOPENED and re-snapshotted: the saved bytes must equal what was checked. Source/probe/spec/authorization hashes are bound.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring.face_finish import evidence as evidence_mod, freeze, lid_math  # noqa: E402
from blender_scripts.authoring.stage_report import write_stage_report  # noqa: E402
from blender_scripts.qa import facial_interior_probe as probe  # noqa: E402

SCHEMA = "af-face-finish-stage/1"
MODES = ("material_only", "full")


class StageRefused(Exception):
    pass


def refuse(why):
    raise StageRefused(why)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def recipe_residuals(delta_of, composites, atomics_have, shapelib_tables, tol):
    """For every composite key that contains an EyeClosed term: can the OLD baked key be rebuilt from the recipe and the OLD atomics? Returns {key: (ok, max_residual, reason)}."""
    out = {}
    for key, terms in composites.items():
        if not any(t in ("EyeClosedLeft", "EyeClosedRight") for t in terms):
            continue
        missing = [t for t in terms if t not in atomics_have]
        if missing:
            out[key] = (False, None, "recipe terms not present as keys: %s" % ", ".join(missing))
            continue
        rebuilt = sum(c * delta_of(t) for t, c in terms.items())
        res = float(np.abs(delta_of(key) - rebuilt).max())
        out[key] = (res <= tol, res, "" if res <= tol else "old baked key differs from its recipe by %.3g m (> %.3g): not exactly reproducible" % (res, tol))
    return out


def main():
    import bpy

    from factory.supervisor.lease import assert_inherited_transaction
    assert_inherited_transaction("face_finish_stage")
    argv = sys.argv[sys.argv.index("--") + 1:]
    a = dict(zip(argv[::2], argv[1::2]))
    source, spec_path, probe_path, out_dir, auth_path = (Path(a[k]).resolve() for k in ("--source", "--spec", "--probe", "--out", "--authorization"))
    if out_dir.exists():
        raise FileExistsError(out_dir)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    sha_src = sha_file(source)
    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    if spec["mode"] not in MODES:
        refuse("mode must be one of %s" % (MODES,))
    if sha_src != spec["source_sha256"] or auth.get("source_sha256") != sha_src or auth.get("iteration_id") != spec["writer_iteration"]:
        refuse("source/spec/authorization are not bound to the same source and writer iteration")
    if auth.get("spec_sha256") != sha_file(spec_path):
        refuse("authorization is bound to a different spec")
    if sha_file(probe_path) != spec["probe_sha256"]:
        refuse("probe report is not the one the spec binds")
    pr = json.loads(probe_path.read_text(encoding="utf-8"))
    if pr.get("status") != "PROBE_OK" or pr["source"]["sha256"] != sha_src:
        refuse("probe report is not a PROBE_OK of this source")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    before, raw_before = freeze.snapshot(bpy)
    body = bpy.data.objects.get(spec["body_object"])
    if body is None or body.type != "MESH":
        refuse("body object %r missing" % spec["body_object"])
    if not np.allclose(np.array(body.matrix_world), np.eye(4)):
        refuse("body matrix_world is not identity: local == world was assumed by the probe ids")
    body_name = body.name                                   # strings only after the file is reopened: bpy structs from before the reopen are dead
    mesh = body.data
    nv, nf = len(mesh.vertices), len(mesh.polygons)
    co = np.empty(nv * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loop_v = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_v)
    starts = np.empty(nf, dtype=np.int64)
    totals = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    face_verts = [[int(x) for x in loop_v[s:s + t]] for s, t in zip(starts, totals)]
    flags = np.empty(nf, dtype=np.int64)
    attr = mesh.attributes.get("lb_interior")
    if attr is None or attr.domain != "FACE" or attr.data_type != "INT":
        refuse("the source has no FACE/INT lb_interior attribute")
    attr.data.foreach_get("value", flags)
    comps = probe.components(face_verts, [bool(f) for f in flags])
    wc, lx = [], []
    for comp in comps:
        vs = sorted({v for f in comp for v in face_verts[f]})
        wc.append(co[vs].mean(axis=0).tolist())
        lx.append(float(co[vs][:, 0].mean()))
    roles = probe.classify(wc, lx)
    if roles != pr["roles"]:
        refuse("component roles differ from the probe's: %s vs %s" % (roles, pr["roles"]))
    mouth_faces = comps[roles["mouth"]]
    got = hashlib.sha256(np.asarray(mouth_faces, dtype="<i8").tobytes()).hexdigest()
    want = next(c["face_indices_sha256"] for c in pr["components"] if c["role"] == "mouth")
    if got != want or got != spec["mouth_face_indices_sha256"] or len(mouth_faces) != 344:
        refuse("mouth bag faces are not the exact 344 the probe/spec name (%d faces, %s)" % (len(mouth_faces), got[:12]))

    changes = {"mode": spec["mode"]}
    allowed = ["objects/%s/material_slots" % body.name, "objects/%s/mesh/material_index" % body.name, "materials/%s" % spec["material"]["name"]]
    if freeze.critical_unmeasured(before):
        refuse("critical attributes cannot be measured (the proof would be hollow): %s" % freeze.critical_unmeasured(before))

    # ---------------- P1: the oral material
    m = spec["material"]
    if m["name"] in bpy.data.materials:
        refuse("material %r already exists" % m["name"])
    slots_before = [s.material.name if s.material else None for s in body.material_slots]
    mat = bpy.data.materials.new(m["name"])
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        refuse("no Principled BSDF in the new material")
    bsdf.inputs["Base Color"].default_value = tuple(m["color"]) + (1.0,)
    bsdf.inputs["Roughness"].default_value = float(m["roughness"])
    bsdf.inputs["Metallic"].default_value = 0.0
    mat.diffuse_color = tuple(m["color"]) + (1.0,)
    body.data.materials.append(mat)
    new_index = len(slots_before)
    mi = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("material_index", mi)
    mi[np.asarray(mouth_faces, dtype=np.int64)] = new_index
    mesh.polygons.foreach_set("material_index", mi)
    changes["material"] = {"name": mat.name, "slot_index": new_index, "faces_assigned": len(mouth_faces), "slots_before": slots_before}

    # ---------------- P3: lids
    closure = {}
    support = {}
    old, new, census, base = {}, {}, {}, None            # filled in full mode; empty in material_only (the evidence says so explicitly)
    if spec["mode"] == "full":
        from blender_scripts.authoring.lb_face import shapelib
        p = spec["params"]
        keys = mesh.shape_keys.key_blocks
        basis = keys[0]
        if [k.relative_key.name for k in keys[1:]] != [basis.name] * (len(keys) - 1):
            refuse("not every key is relative to the basis: delta algebra would need the relative chain")
        base = np.empty(nv * 3)
        basis.data.foreach_get("co", base)
        base = base.reshape(-1, 3)
        if not np.allclose(base, co, atol=1e-9):
            refuse("basis key differs from the mesh vertices")

        def key_delta(name):
            b = np.empty(nv * 3)
            keys[name].data.foreach_get("co", b)
            return b.reshape(-1, 3) - base

        names = [k.name for k in keys]
        old = {n: key_delta(n) for n in names[1:]}
        edge_adj = {}
        for e in mesh.edges:
            x, y = e.vertices
            edge_adj.setdefault(x, []).append(y)
            edge_adj.setdefault(y, []).append(x)
        interior_vertices = sorted({v for c in comps for f in c for v in face_verts[f]})
        new = {}
        for side in ("Left", "Right"):
            e = pr["eyes"][side]
            comp = comps[roles["eye_left_positive_x" if side == "Left" else "eye_right_negative_x"]]
            loop = probe.boundary_loop(face_verts, [bool(f) for f in flags], comp)
            if sorted(loop) != sorted(e["rim_loop_vertex_ids"]):
                refuse("%s eye rim loop differs from the probe's" % side)
            centre = np.array(e["eye_sphere_world"]["centre"])
            radius = float(e["eye_sphere_world"]["radius"])
            key = "EyeClosed" + side
            before_m = lid_math.seam_metrics(base + old[key], e["upper_arc_vertex_ids"], e["lower_arc_vertex_ids"], centre, radius)
            nd, rep = lid_math.close_lid(base, old[key], e["upper_arc_vertex_ids"], e["lower_arc_vertex_ids"], centre, radius, edge_adj, interior_vertices,
                                         gap=p["gap_mm"] / 1000.0, rho=p["falloff_mm"] / 1000.0, max_move=p["max_move_mm"] / 1000.0, min_clear=p["min_clear_mm"] / 1000.0)
            new[key] = nd
            support[key] = set(rep["changed_ids"])
            closure[side] = {"before": {k: v for k, v in before_m.items()}, "after": rep["metrics_after"], "params": {k: v for k, v in rep.items() if k != "metrics_after"}}
        composites = {k: dict(v) for k, v in {**shapelib.EYE_LOOK, **shapelib.EXPRESSIONS}.items() if k in old}
        residuals = recipe_residuals(lambda n: old[n], composites, set(old), shapelib, 1e-6)
        census = {}
        for key, (ok, res, why) in residuals.items():
            census[key] = {"regenerated": bool(ok), "recipe_residual_m": res, "reason": why, "terms": composites[key]}
            if ok:
                shift = np.zeros_like(base)
                rows = set()
                for term, coef in composites[key].items():
                    if term in new:
                        shift += coef * (new[term] - old[term])
                        if coef != 0:
                            rows |= support[term]
                new[key] = old[key] + shift
                support[key] = rows
        if "Blink" not in new:
            refuse("Blink could not be regenerated exactly from EyeClosedLeft+EyeClosedRight (%s): refusing a half-closed Blink" % census.get("Blink"))
        for key, delta in new.items():
            problems = freeze.exact_support(old[key], delta, support[key])
            if problems:
                refuse("%s: %s" % (key, "; ".join(problems)))                     # the key may differ from the old one ONLY on the locally solved rows
            keys[key].data.foreach_set("co", (base + delta).ravel())
            allowed.append("objects/%s/mesh/shape_keys/%s/co" % (body.name, key))        # coordinates ONLY: relative key, value, mute stay frozen
        changes["closure"] = closure
        changes["composite_census"] = census
        changes["regenerated_keys"] = sorted(new)

    # ---------------- freeze proof BEFORE saving
    after, raw_after = freeze.snapshot(bpy)
    if freeze.critical_unmeasured(after):
        refuse("critical attributes cannot be measured after the edit: %s" % freeze.critical_unmeasured(after))
    if spec["mode"] == "full":                                                      # read the written keys BACK: exact support, other rows bit-identical
        kb2 = mesh.shape_keys.key_blocks
        b2 = np.empty(nv * 3)
        kb2[0].data.foreach_get("co", b2)
        b2 = b2.reshape(-1, 3)
        for key in new:
            rb = np.empty(nv * 3)
            kb2[key].data.foreach_get("co", rb)
            problems = freeze.exact_support(base + old[key], rb.reshape(-1, 3), support[key])
            if problems:
                refuse("%s read back: %s" % (key, "; ".join(problems)))
    changed = freeze.diff(before, after)
    bad = freeze.uncovered(changed, allowed)
    if bad:
        refuse("paths changed that this mode must not change: %s" % bad[:12])
    if after["objects"][body.name]["material_slots"][:len(slots_before)] != slots_before:
        refuse("the existing material slots were altered")
    mib, mia = raw_before[body.name]["material_index"], raw_after[body.name]["material_index"]
    outside = np.ones(nf, dtype=bool)
    outside[np.asarray(mouth_faces, dtype=np.int64)] = False
    if not np.array_equal(mib[outside], mia[outside]) or not (mia[np.asarray(mouth_faces)] == new_index).all():
        refuse("material indices changed outside the mouth bag (hands/skin/garment faces must be frozen)")
    for name, ent in after["objects"].items():
        if name != body.name and ent != before["objects"][name]:
            refuse("object %s changed" % name)
    if after["images"] != before["images"]:
        refuse("images changed")
    if {k: v for k, v in after["materials"].items() if k != spec["material"]["name"]} != before["materials"]:
        refuse("an existing material changed (nodes, links, inputs or colours)")
    if set(after["materials"]) - set(before["materials"]) != {spec["material"]["name"]}:
        refuse("exactly one new material was expected")

    out_dir.mkdir(parents=True, exist_ok=False)
    cand = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(cand), compress=False)

    # ---------------- reopen: the SAVED file must be what was proven
    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    saved, raw_saved = freeze.snapshot(bpy)
    # Blender does not write datablocks with zero users and no fake user: those ORPHANS cannot survive a save and are the only thing allowed to be absent afterwards.
    # They are listed (with their context) in the report. Every surviving datablock must be identical, including image file/packed bytes.
    dropped = freeze.orphans(raw_after)
    expected = freeze.drop(after, dropped)
    leftover = freeze.difference_rows(expected, saved)
    if leftover:
        diag = {"schema": SCHEMA + "-failure", "reason": "the saved file differs from the checked state beyond dropped orphans", "orphans_dropped_by_save": dropped,
                "image_context_before_save": raw_after.get("image_context"), "differences": leftover, "all_differences_including_orphans": freeze.difference_rows(after, saved),
                "candidate": str(cand)}
        (out_dir / "failure_diagnostic.json").write_text(json.dumps(diag, indent=1, default=str) + chr(10), encoding="utf-8")
        refuse("the saved file differs from the checked state beyond dropped orphans (%d differences; see failure_diagnostic.json): %s" % (len(leftover), [r["path"] for r in leftover[:8]]))
    # ---------------- durable MEASURED preservation evidence (consumed by factory/limbs/facial_derivative.py); the validator recomputes every comparison from it
    body2 = bpy.data.objects[spec["body_object"]]
    reloaded_delta = {}
    if spec["mode"] == "full":
        kb2 = body2.data.shape_keys.key_blocks
        b2 = np.empty(nv * 3)
        kb2[0].data.foreach_get("co", b2)
        for key in new:
            rb = np.empty(nv * 3)
            kb2[key].data.foreach_get("co", rb)
            reloaded_delta[key] = rb.reshape(-1, 3) - b2.reshape(-1, 3)
    out_sha = sha_file(cand)
    ev = evidence_mod.build(
        mode=spec["mode"], spec_sha256=sha_file(spec_path), probe_sha256=spec["probe_sha256"], source_sha256=sha_src, output_sha256=out_sha, body_object=body_name,
        mouth_face_indices_sha256=evidence_mod.rows_sha256(mouth_faces), oral={"name": spec["material"]["name"], "slot_index": new_index, "faces_assigned": len(mouth_faces)},
        states={"before": before, "after": after, "reloaded": saved}, orphans=dropped,
        orphan_users={c: {n: raw_after["users"][c][n] for n in names} for c, names in dropped.items()},
        material_index={"before": raw_before[body_name]["material_index"], "after": raw_after[body_name]["material_index"], "reloaded": raw_saved[body_name]["material_index"],
                        "oral_faces": np.asarray(mouth_faces, dtype=np.int64)},
        regenerated=sorted(new), support=support, key_rows={k: {"before": old[k], "after": new[k], "reloaded": reloaded_delta[k]} for k in new},
        rest_positions=base if base is not None else co, census={k: {kk: vv for kk, vv in v.items() if kk != "terms"} for k, v in census.items()})
    ev_path = out_dir / "freeze_evidence.json"
    ev_path.write_text(json.dumps(ev, indent=1, default=str) + chr(10), encoding="utf-8")
    report = {"schema": SCHEMA, "status": "STAGE_OK", "mode": spec["mode"], "refusals": [], "probe": {"path": str(probe_path), "sha256": spec["probe_sha256"]},
              "freeze_evidence": {"path": str(ev_path), "sha256": sha_file(ev_path)}, "source": {"path": str(source), "sha256": sha_src}, "probe_sha256": spec["probe_sha256"],
              "spec_sha256": sha_file(spec_path), "changes": changes,
              "approval": "NOT_APPROVED: experimental diagnostic candidate; not for physical test, promotion or publishing",
              "freeze": {"orphans_dropped_by_save": dropped, "orphan_image_context": {n: raw_after.get("image_context", {}).get(n) for n in dropped.get("images", ())}, "changed_paths": changed, "allowed_prefixes": allowed, "unchanged_object_count": len(after["objects"]) - 1, "saved_equals_checked": True,
                          "unmeasured_noncritical": freeze.unmeasured(after),
                          "proves": ["vertex positions, edges, faces, loops, UV layers, every non-selection attribute that could be read (custom normals via evaluated corner normals too), vertex groups and weights, "
                                     "shape-key coordinates (exact changed rows for regenerated keys), material slots/indices, existing material node graphs, images (file or packed bytes), "
                                     "armature bones/parents/deform flags/matrices, modifiers and constraints identity"],
                          "does_not_prove": ["deformation quality", "selection state", "any attribute listed in unmeasured_noncritical", "appearance"]},
              "not_claimed": "functional closure/material only; appearance is not approved; the live Unity inspection is separate"}
    # The producer hashes what it just saved (and reopened/proved), beside it: candidate.json carries the `output` block the export path vouches with.
    write_stage_report(cand, "face_finish", extra=report)
    print(json.dumps({"status": "STAGE_OK", "mode": spec["mode"], "candidate": str(cand), "changed_paths": len(changed)}))


if __name__ == "__main__":
    try:
        main()
    except (StageRefused, lid_math.ClosureRefused, probe.ProbeRefused) as exc:
        sys.stderr.write("STAGE REFUSED: %s\n" % exc)
        raise SystemExit(17)
