"""Elbow-to-fingertip assembly census of ONE subject, through `factory.limbs.assembly`.

READ-ONLY. Opens a .blend or imports a .glb into an empty scene, reads the
depsgraph-evaluated meshes (posed as posed), labels every triangle by its
MATERIAL SLOT NAME, its DOMINANT VERTEX GROUP and its OBJECT, and hands the
whole triangle list to the Blender-free core, which walks the caller's
frame in fixed steps and writes ONE `af-arm-assembly-census/1` JSON plus,
if asked, one profile PNG. It saves nothing and approves nothing.

    blender -b --factory-startup --python blender_scripts/qa/arm_assembly_census.py -- \\
        --subject <file.blend|.glb> --frame <frame.json> --out <census.json> \\
        [--png <profile.png>] [--name <label>] \\
        [--objects A,B] [--armature <name>] [--evaluated 1|0] [--weld <m>] \\
        [--step-mm 2] [--start-mm 0] [--end-mm <n>] [--reach-m 0.12] \\
        [--garment-slots a,b] [--skin-slots c,d] \\
        [--anatomy <contract.json> | --seam-groups <proximal>,<distal>] \\
        [--connector <connector.json>] [--agree-mm <n>] [--ridge-slope 0.25] \\
        [--min-crossings 12] [--eps 1e-9]

WHAT EACH INPUT IS:
  --frame        `af-assembly-frame/1`: the REFERENCE rig's LowerArm head and
                 Hand head, the MCP heads (palm frame), optionally a fingertip,
                 the hand source's own wrist, a seam, and known bands -- as
                 world points ALREADY MAPPED into this subject's coordinates
                 (metres unless the doc says `"units": "mm"`). The same frame,
                 mapped through each subject's registration, is what makes two
                 censuses comparable; this script never derives one from the
                 subject's own rig, because then each subject would be measured
                 in a different frame and no delta would mean anything.
  --objects      the mesh objects to cut TOGETHER (a body and a separate cuff
                 object are one surface to the eye). Default: the meshes bound
                 to the armature when there is one, else every mesh.
  --evaluated    1 (default): depsgraph-evaluated, posed. 0: the rest mesh.
  --weld         remove-doubles distance on a THROWAWAY measurement copy only
                 (UV-split shells cut into open chains otherwise). Recorded.
  --garment-slots, --skin-slots
                 label NAMES the caller assigns the roles to: material slot
                 names, object names, or colour-class names. Nothing here
                 knows which slot is a cuff; a name not listed is "other".
  --colour-classes
                 1: also label every triangle with its COLOUR CLASS, sampled
                 from its own material's base-colour image at the polygon's
                 UV centroid (5x5 texel mean) and classified by
                 `lb_retopo.common.classify_colours` (cloth_dark, cloth_green,
                 gold, skin, other; `unclassified` where the slot has no
                 image) -- the channel for a single-material source whose
                 garment is fused into the skin surface. Colour corroborates;
                 a landmark still needs a measured geometric cue beside it.
  --anatomy / --seam-groups
                 the vertex groups either side of the attachment (forearm
                 bone, hand bone), from the contract for the frame's side or
                 named directly. Without either, no group-boundary cue.
  --connector    an `af-region-connector-1` JSON whose frame origin and seam
                 loop are carried into the frame as the recorded seam.
  --reach-m      radial reach used only to find the fingertip extent when the
                 frame gives no fingertip and no --end-mm. Recorded.
  --agree-mm     landmark agreement tolerance; default two steps.
  --ridge-slope  |d eq_radius / d station| floor for a ridge (a ratio).

UNITS. Blender metres in, census MILLIMETRES out, the conversion declared.
Nothing here is a threshold; validity comes from the core and acceptance
from nobody.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.limbs import anatomy as limb_anatomy   # noqa: E402
from factory.limbs import assembly                  # noqa: E402
from factory.limbs import sections                  # noqa: E402

#: Blender metres -> census millimetres. A unit conversion, declared.
M_TO_MM = 1000.0
NONE = "none"


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _refuse(msg):
    print(json.dumps({"ok": False, "refused": msg}))
    raise SystemExit(1)


def _list(spec):
    return [s for s in (spec or "").split(",") if s.strip()]


# --------------------------------------------------------------------------
# subject
# --------------------------------------------------------------------------

def _open(subject: Path):
    import bpy
    bpy.ops.wm.read_homefile(use_empty=True)
    if subject.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(subject))
        return "glTF import into an empty scene, in the file's own units"
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    return "open_mainfile"


def _pick_objects(args):
    import bpy
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if args.get("objects"):
        out = []
        for name in _list(args["objects"]):
            o = bpy.data.objects.get(name)
            if o is None or o.type != "MESH":
                _refuse("no mesh object named %r" % name)
            out.append(o)
        return out, "named by --objects"
    arm = None
    if args.get("armature"):
        arm = bpy.data.objects.get(args["armature"])
        if arm is None or arm.type != "ARMATURE":
            _refuse("no armature object named %r" % args["armature"])
    else:
        arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        arm = arms[0] if len(arms) == 1 else None
    if arm is not None:
        bound = [o for o in meshes if any(m.type == "ARMATURE" and m.object == arm
                                          for m in o.modifiers)]
        if bound:
            return bound, "meshes bound to armature %r" % arm.name
    if not meshes:
        _refuse("the subject has no mesh objects")
    return meshes, "every mesh object (no armature binding found)"


def _colour_of(obj, mesh):
    """Colour-class NAME per polygon of `mesh` (a copy of `obj`'s geometry
    that kept its UV layer and material indices), each polygon sampled
    against the base-colour image of ITS OWN material slot on `obj`."""
    for sub in ("blender_scripts/qa", "blender_scripts/authoring"):
        if str(REPO_ROOT / sub) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / sub))
    from matclass import _image_of                               # noqa: E402
    from lb_retopo.common import classify_colours, MAT_CLASSES   # noqa: E402
    npoly = len(mesh.polygons)
    out = np.full(npoly, "unclassified", dtype=object)
    lay = mesh.uv_layers.active
    if lay is None or not npoly:
        return out.astype(str)
    nl = len(mesh.loops)
    uv = np.empty(nl * 2)
    lay.data.foreach_get("uv", uv)
    uv = uv.reshape(nl, 2)
    ls = np.empty(npoly, dtype=np.int64)
    lt = np.empty(npoly, dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", ls)
    mesh.polygons.foreach_get("loop_total", lt)
    fuv = np.add.reduceat(uv, ls, axis=0) / lt[:, None]
    mi = np.empty(npoly, dtype=np.int64)
    mesh.polygons.foreach_get("material_index", mi)
    for slot, ms in enumerate(obj.material_slots):
        sel = np.flatnonzero(mi == slot)
        img = _image_of(ms.material) if len(sel) else None
        if img is None:
            continue
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        px = buf.reshape(h, w, 4)[:, :, :3].astype(np.float64)
        xs = np.clip((fuv[sel, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
        ys = np.clip((fuv[sel, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
        acc = np.zeros((len(sel), 3))
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                acc += px[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)]
        cid, _s, _v = classify_colours(acc / 25.0)
        out[sel] = np.array([MAT_CLASSES[int(c)] for c in cid], dtype=object)
    return out.astype(str)


def _triangles_of(obj, evaluated: bool, weld, colour_classes: bool = False):
    """World-space (V, F) in metres plus per-triangle labels for ONE object.

    The evaluated mesh is copied into a bmesh (optionally welded on that
    throwaway copy), written to a temporary Mesh so `calc_loop_triangles`
    gives each triangle its polygon, and every label is read per polygon
    or per vertex of THAT mesh: material slot name, dominant vertex group
    (largest summed weight over the triangle's three vertices), object.
    """
    import bpy
    import bmesh
    if evaluated:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
    else:
        ev = None
        me = obj.data
    tmp = bpy.data.meshes.new("__assembly_census_tmp__")
    weld_note = None
    try:
        bm = bmesh.new()
        bm.from_mesh(me)
        if weld is not None:
            before = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(weld))
            weld_note = {"distance_m": float(weld), "verts_before": before,
                         "verts_after": len(bm.verts),
                         "applied_to": "a throwaway measurement copy only"}
        bm.to_mesh(tmp)
        bm.free()
        tmp.calc_loop_triangles()
        n_tri = len(tmp.loop_triangles)
        co = np.empty(len(tmp.vertices) * 3)
        tmp.vertices.foreach_get("co", co)
        M = np.array(obj.matrix_world)
        V = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        tv = np.empty(n_tri * 3, dtype=np.int64)
        tmp.loop_triangles.foreach_get("vertices", tv)
        F = tv.reshape(-1, 3)
        pidx = np.empty(n_tri, dtype=np.int64)
        tmp.loop_triangles.foreach_get("polygon_index", pidx)
        # material slot name per polygon
        slot_names = [s.material.name if s.material else NONE for s in obj.material_slots]
        mat_idx = np.empty(len(tmp.polygons), dtype=np.int64)
        tmp.polygons.foreach_get("material_index", mat_idx)
        poly_mat = np.array([slot_names[i] if i < len(slot_names) else NONE
                             for i in mat_idx], dtype=object)
        material = poly_mat[pidx].astype(str)
        # dominant vertex group per triangle
        group_names = [g.name for g in obj.vertex_groups]
        groups = np.full(n_tri, NONE, dtype=object)
        group_source = "no vertex groups on the object"
        if group_names:
            n_v, n_g = len(tmp.vertices), len(group_names)
            W = np.zeros((n_v, n_g))
            src = tmp
            if not tmp.vertices or not any(len(v.groups) for v in tmp.vertices):
                # an evaluated copy that lost its deform layer: fall back to
                # the object's own mesh only when the vertex count matches
                if len(obj.data.vertices) == n_v:
                    src = obj.data
                    group_source = "object mesh (evaluated copy carried no deform layer)"
                else:
                    src = None
                    group_source = ("no deform layer on the evaluated copy and the vertex "
                                    "count differs from the object mesh: groups unknown")
            else:
                group_source = "evaluated mesh deform layer"
            if src is not None:
                for v in src.vertices:
                    for g in v.groups:
                        if g.group < n_g:
                            W[v.index, g.group] = g.weight
                tri_w = W[F[:, 0]] + W[F[:, 1]] + W[F[:, 2]]
                has = tri_w.max(axis=1) > 0.0
                arg = tri_w.argmax(axis=1)
                groups[has] = np.array(group_names, dtype=object)[arg[has]]
        groups = groups.astype(str)
        colour = _colour_of(obj, tmp)[pidx] if colour_classes else None
    finally:
        bpy.data.meshes.remove(tmp)
        if ev is not None:
            ev.to_mesh_clear()
    lab = {"material": material, "group": groups,
           "object": np.array([obj.name] * n_tri, dtype=str)}
    if colour is not None:
        lab["colour"] = colour
    return V, F, lab, \
        {"weld": weld_note, "group_source": group_source,
         "material_slots": slot_names, "vertex_groups": group_names}


def _gather(objects, evaluated, weld, colour_classes=False):
    Vs, Fs, labels, notes = [], [], {"material": [], "group": [], "object": []}, {}
    if colour_classes:
        labels["colour"] = []
    off = 0
    for o in objects:
        V, F, lab, note = _triangles_of(o, evaluated, weld, colour_classes)
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
        for k in labels:
            labels[k].append(lab[k])
        notes[o.name] = note
    V = np.vstack(Vs)
    F = np.vstack(Fs)
    return V, F, {k: np.concatenate(v) for k, v in labels.items()}, notes


# --------------------------------------------------------------------------
# connector -> seam
# --------------------------------------------------------------------------

def _seam_from_connector(path: Path, scale: float) -> dict:
    """The connector's frame origin as the seam, its loop as the record."""
    c = json.loads(path.read_text(encoding="utf-8"))
    fr = c["frame"]
    origin = np.asarray(fr["origin"], dtype=np.float64)
    n = np.asarray(fr["normal"], dtype=np.float64)
    u = np.asarray(fr["tangent_u"], dtype=np.float64)
    v = np.asarray(fr["tangent_v"], dtype=np.float64)
    loop = []
    for p in c.get("seam_loop", {}).get("local_coordinates", []) or []:
        loop.append(origin + u * p[0] + v * p[1] + n * p[2])
    return {"origin": origin.tolist(), "normal": n.tolist(),
            "provenance": "connector %s (%s, sha256 %s): frame origin; loop of %d vertices"
                          % (c.get("connector_id"), path.as_posix(), _sha(path), len(loop)),
            "_loop_world": loop, "_connector_sha256": _sha(path)}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    import bpy
    args = _args()
    for k in ("subject", "frame", "out"):
        if k not in args:
            _refuse("--%s is required" % k)
    subject = Path(args["subject"]).resolve()
    frame_path = Path(args["frame"]).resolve()
    doc = json.loads(frame_path.read_text(encoding="utf-8"))
    if doc.get("schema") != assembly.FRAME_SCHEMA:
        _refuse("--frame is not %s" % assembly.FRAME_SCHEMA)
    side = doc.get("side")
    scale = 1.0 if doc.get("units") == "mm" else M_TO_MM
    step = float(args.get("step_mm") or 2.0)
    start = float(args.get("start_mm") or 0.0)
    end = float(args["end_mm"]) if args.get("end_mm") else None
    reach_m = float(args.get("reach_m") or 0.12)
    agree = float(args["agree_mm"]) if args.get("agree_mm") else 2.0 * step
    ridge = float(args.get("ridge_slope") or 0.25)
    min_crossings = int(args.get("min_crossings") or sections.MIN_CROSSINGS)
    eps = float(args.get("eps") or 1e-9)
    weld = float(args["weld"]) if args.get("weld") else None
    evaluated = (args.get("evaluated") or "1") not in ("0", "false", "no")
    roles = {"garment": _list(args.get("garment_slots")),
             "skin": _list(args.get("skin_slots"))}

    seam_groups = None
    seam_groups_source = None
    if args.get("seam_groups"):
        sg = _list(args["seam_groups"])
        if len(sg) != 2:
            _refuse("--seam-groups needs exactly two names: <proximal>,<distal>")
        seam_groups = (sg[0], sg[1])
        seam_groups_source = "--seam-groups"
    elif args.get("anatomy"):
        contract = json.loads(Path(args["anatomy"]).read_text(encoding="utf-8"))
        try:
            anat = limb_anatomy.from_contract(contract, side)
        except limb_anatomy.AnatomyError as e:
            _refuse("anatomy contract: %s" % e)
        seam_groups = (anat.segments["forearm"].axis_bone, anat.segments["hand"].axis_bone)
        seam_groups_source = "anatomy contract %s (sha256 %s)" % (
            Path(args["anatomy"]).as_posix(), _sha(args["anatomy"]))

    connector_note = None
    if args.get("connector"):
        cpath = Path(args["connector"]).resolve()
        seam = _seam_from_connector(cpath, scale)
        loop_world = seam.pop("_loop_world")
        connector_note = {"path": cpath.as_posix(), "sha256": seam.pop("_connector_sha256"),
                          "loop_vertices": len(loop_world)}
        doc["seam"] = seam
        doc.setdefault("provenance", {})["seam"] = seam["provenance"]
    else:
        loop_world = []

    opened = _open(subject)
    objects, how = _pick_objects(args)
    colour_classes = (args.get("colour_classes") or "0") in ("1", "true", "yes")
    V_m, F, labels, obj_notes = _gather(objects, evaluated, weld, colour_classes)
    V = V_m * M_TO_MM

    try:
        af = assembly.frame_from_doc(doc, scale, end)
    except assembly.AssemblyError as e:
        _refuse("frame: %s" % e)
    if end is None and doc.get("fingertip") is None:
        ext = assembly.extent_along(af, V, reach_m * M_TO_MM)
        af = dataclasses.replace(af, end=ext, notes=dict(
            af.notes, end_source="mesh extent: furthest vertex within reach %.3f m of "
                                 "the walk axis" % reach_m))
    if loop_world:
        st = [af.station_of(np.asarray(p) * scale) for p in loop_world]
        connector_note["loop_station_mean"] = round(float(np.mean(st)), 3)
        connector_note["loop_station_spread"] = [round(float(min(st)), 3),
                                                 round(float(max(st)), 3)]

    rows = assembly.walk(V, F, af, step, labels, min_crossings, eps, start)
    census = assembly.census_doc(
        af, rows, roles, step, agree, ridge, "mm", seam_groups,
        subject={"name": args.get("name") or subject.stem, "path": subject.as_posix(),
                 "sha256": _sha(subject)},
        labels_note={"material": "material slot name per triangle (%r where none)" % NONE,
                     "group": "dominant vertex group per triangle: largest summed weight "
                              "over its three vertices (%r where none)" % NONE,
                     "object": "object name per triangle",
                     "colour": ("colour class per triangle from its own material's "
                                "base-colour image at the UV centroid "
                                "(lb_retopo.common.classify_colours)"
                                if colour_classes else "not recorded"),
                     "per_object": obj_notes})
    census.update({
        "produced_by": "blender_scripts/qa/arm_assembly_census.py",
        "read_only": "the subject was opened, evaluated and closed; nothing saved",
        "blender": bpy.app.version_string,
        "opened": opened, "objects": [o.name for o in objects], "objects_chosen_by": how,
        "evaluated": "depsgraph-evaluated (posed)" if evaluated else "rest mesh data",
        "unit_conversion": {"from": "m", "factor": M_TO_MM, "frame_scale": scale},
        "inputs": {"subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
                   "frame": {"path": frame_path.as_posix(), "sha256": _sha(frame_path)},
                   "connector": connector_note},
        "seam_groups_source": seam_groups_source,
        "walk": {"start": start, "end": af.end, "step": step, "stations": len(rows),
                 "reach_m": reach_m, "min_crossings": min_crossings, "eps": eps},
        "triangles": int(len(F)), "vertices": int(len(V)),
    })
    out = Path(args["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(census, indent=1) + "\n", encoding="utf-8", newline="\n")
    png = None
    if args.get("png"):
        png = assembly.profile_figure(census, Path(args["png"]).resolve())
    valid = sum(1 for r in rows if r["section"]["status"] == sections.VALID)
    print(json.dumps({
        "ok": True, "out": out.as_posix(), "png": png["png"] if png else None,
        "side": side, "stations": len(rows), "valid_sections": valid,
        "nested_stations": sum(1 for r in rows if r.get("nested")),
        "landmarks": {k: {"status": v["status"], "station": v["station"]}
                      for k, v in census["landmarks"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
