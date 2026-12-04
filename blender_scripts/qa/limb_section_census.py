"""Section census of every limb segment on a subject, through `factory.limbs`.

READ-ONLY. Opens the .blend, reads the DEPSGRAPH-EVALUATED mesh (so a
posed armature is measured as posed), frames each segment from the pose
bones in world space, cuts it at the station fractions with the pure
numpy core, and writes ONE JSON. It saves nothing, moves nothing, and
approves nothing.

    blender -b --factory-startup --python blender_scripts/qa/limb_section_census.py -- \\
        --blend <subject.blend> --anatomy <contract.json> --out <census.json> \\
        [--mesh <object>] [--armature <object>] [--sides Left,Right] \\
        [--stations 9 | 0.1,0.25,0.5] [--segments upper_arm,forearm,hand] \\
        [--points <landmarks.json>] [--reference <census.json>] [--rest <census.json>] \\
        [--weld <distance_m>] [--min-crossings 12]

WHAT EACH INPUT IS:
  --anatomy    an `af-anatomy-contract/1` dict; segments and joints come
               from `factory.limbs.anatomy.from_contract`, per side.
  --mesh       the mesh object to cut; default: the single mesh bound to
               the armature by an Armature modifier (refused if not one).
  --armature   the armature; default: the single armature in the file.
  --points     RIGLESS frames instead of the armature:
               {"<side>": {"<segment>": {"proximal": [x,y,z], "distal": [...],
                 "bend_point": [...], "bend_distal_end": [...],
                 "section_minor_axis": [...]}}} in the SAME units as the
               mesh (metres, Blender's). Recorded as the frame source.
  --reference  a census JSON written by this script (any subject) to
               ratio against, segment by segment, same station fractions.
  --rest       a census JSON of THIS candidate unposed, likewise.
  --weld       remove-doubles distance applied to a THROWAWAY measurement
               copy only (UV-split shells cut into open chains otherwise;
               `arm_section_proof.py` records why). Off by default; when
               used, the report says so and by how much.

UNITS. Blender works in metres; the census is written in MILLIMETRES
(`units: "mm"`), the conversion declared in the output. Nothing here is a
threshold; validity comes from the core and acceptance from nobody.

OUTPUT `af-limb-section-census/1`:
  inputs (paths + sha256), units, frame_source, per side per segment the
  core's `Census.to_json()`, and `ratios_vs_reference` / `ratios_vs_rest`
  where those files were given. A station the core marks INVALID is
  written INVALID with its reasons; its ratios are null.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.limbs import anatomy as limb_anatomy   # noqa: E402
from factory.limbs import frames as limb_frames     # noqa: E402
from factory.limbs import sections                  # noqa: E402

SCHEMA = "af-limb-section-census/1"
#: Blender metres -> census millimetres. A unit conversion, declared.
M_TO_MM = 1000.0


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


def _stations(spec: str | None):
    if not spec:
        return limb_frames.station_fractions(9)
    if "," in spec or "." in spec:
        return tuple(float(x) for x in spec.split(",") if x.strip())
    return limb_frames.station_fractions(int(spec))


def _subject(args):
    import bpy
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    arm = None
    if args.get("armature"):
        arm = bpy.data.objects.get(args["armature"])
        if arm is None or arm.type != "ARMATURE":
            _refuse("no armature object named %r" % args["armature"])
    elif not args.get("points"):
        if len(arms) != 1:
            _refuse("expected exactly one armature, found %d: %s; pass "
                    "--armature or --points" % (len(arms), [o.name for o in arms]))
        arm = arms[0]
    if args.get("mesh"):
        mesh = bpy.data.objects.get(args["mesh"])
        if mesh is None or mesh.type != "MESH":
            _refuse("no mesh object named %r" % args["mesh"])
    elif arm is None:
        # rigless source (--points): the single mesh in the scene
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        if len(meshes) != 1:
            _refuse("expected exactly one mesh in a rigless subject, found %d: "
                    "%s; pass --mesh" % (len(meshes), [o.name for o in meshes]))
        mesh = meshes[0]
    else:
        bound = [o for o in bpy.data.objects if o.type == "MESH"
                 and any(m.type == "ARMATURE" and m.object == arm
                         for m in o.modifiers)]
        if len(bound) != 1:
            _refuse("expected exactly one mesh bound to the armature, found %d: "
                    "%s; pass --mesh" % (len(bound), [o.name for o in bound]))
        mesh = bound[0]
    return arm, mesh


def _evaluated_triangles(mesh_obj, weld):
    """World-space (V, F) of the depsgraph-evaluated mesh, in metres."""
    import bpy
    import bmesh
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = mesh_obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        bm = bmesh.new()
        bm.from_mesh(me)
        weld_note = None
        if weld is not None:
            before = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(weld))
            weld_note = {"distance_m": float(weld), "verts_before": before,
                         "verts_after": len(bm.verts),
                         "applied_to": "a throwaway measurement copy only"}
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.verts.index_update()
        bm.verts.ensure_lookup_table()
        M = np.array(mesh_obj.matrix_world)
        V = np.array([tuple(v.co) for v in bm.verts], dtype=np.float64)
        V = V @ M[:3, :3].T + M[:3, 3]
        F = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
        bm.free()
    finally:
        ev.to_mesh_clear()
    return V, F, weld_note


def _pose_bones_world(arm):
    """bone name -> (head, tail) of the POSED bone in world space, metres."""
    M = np.array(arm.matrix_world)
    out = {}
    for pb in arm.pose.bones:
        h = M[:3, :3] @ np.array(pb.head) + M[:3, 3]
        t = M[:3, :3] @ np.array(pb.tail) + M[:3, 3]
        out[pb.name] = (h, t)
    return out


def _frame_from_rig(bones, seg, side, anat):
    if seg.hinge_bones is None:
        # the palm: no hinge pair; its frame is a registration of the
        # wrist and the MCP row read off the rig
        return limb_frames.hand_frame_from_rig(bones, side, seg.axis_bone,
                                               anat.digits, segment_name=seg.name)
    distal_joint = anat.joints.get(seg.distal_joint)
    distal_bone = distal_joint.bone if distal_joint else None
    return limb_frames.from_rig(bones, seg.name, side, seg.axis_bone,
                                seg.hinge_bones, distal_bone)


def _frame_from_points(points, seg, side):
    spec = (points.get(side) or {}).get(seg.name)
    if not spec:
        raise limb_frames.FrameError("--points has no %s/%s" % (side, seg.name))
    return limb_frames.from_landmarks(
        seg.name, side, spec["proximal"], spec["distal"],
        bend_point=spec.get("bend_point"),
        bend_distal_end=spec.get("bend_distal_end"),
        section_minor_axis=spec.get("section_minor_axis"))


def _scale_frame(fr, s):
    return limb_frames.SegmentFrame(fr.segment, fr.side, fr.origin * s, fr.axis,
                                    fr.flexion, fr.depth, fr.length * s,
                                    fr.flexion_source,
                                    dict(fr.notes, scaled_by=s))


def main() -> int:
    import bpy
    args = _args()
    for k in ("blend", "anatomy", "out"):
        if k not in args:
            _refuse("--%s is required" % k)
    blend = Path(args["blend"]).resolve()
    contract = json.loads(Path(args["anatomy"]).read_text(encoding="utf-8"))
    sides = [s for s in (args.get("sides") or "Left,Right").split(",") if s]
    stations = _stations(args.get("stations"))
    wanted = set((args.get("segments") or "").split(",")) - {""}
    min_crossings = int(args.get("min_crossings") or sections.MIN_CROSSINGS)
    weld = float(args["weld"]) if args.get("weld") else None
    points = (json.loads(Path(args["points"]).read_text(encoding="utf-8"))
              if args.get("points") else None)

    bpy.ops.wm.read_homefile(use_empty=True)
    if blend.suffix.lower() in (".glb", ".gltf"):
        # a generation source (Meshy GLB): imported into an empty scene, in
        # the file's own units; the caller's --points must be in those units
        # and the report says so
        bpy.ops.import_scene.gltf(filepath=str(blend))
    else:
        bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    arm, mesh = _subject(args)
    V_m, F, weld_note = _evaluated_triangles(mesh, weld)
    V = V_m * M_TO_MM
    bones = _pose_bones_world(arm) if arm is not None else {}

    report = {
        "schema": SCHEMA,
        "produced_by": "blender_scripts/qa/limb_section_census.py",
        "read_only": "the subject was opened, evaluated and closed; nothing saved",
        "inputs": {"blend": {"path": blend.as_posix(), "sha256": _sha(blend)},
                   "anatomy": {"path": Path(args["anatomy"]).as_posix(),
                               "sha256": _sha(args["anatomy"])}},
        "mesh_object": mesh.name,
        "armature_object": arm.name if arm is not None else None,
        "evaluated": "depsgraph-evaluated mesh (posed), world space",
        "units": "mm", "unit_conversion": {"from": "m", "factor": M_TO_MM},
        "weld": weld_note,
        "frame_source": "points" if points else "pose bones (world space)",
        "stations": list(stations), "min_crossings": min_crossings,
        "triangles": int(len(F)), "vertices": int(len(V)),
        "censuses": {}, "refused": {},
    }
    for key in ("reference", "rest"):
        if args.get(key):
            p = Path(args[key])
            report["inputs"][key] = {"path": p.as_posix(), "sha256": _sha(p)}

    for side in sides:
        anat = limb_anatomy.from_contract(contract, side)
        missing = limb_anatomy.check_rig(anat, bones) if arm is not None else []
        report["censuses"][side] = {}
        report["refused"][side] = {}
        for seg in anat.limb_segments():
            if wanted and seg.name not in wanted:
                continue
            try:
                if points:
                    fr = _scale_frame(_frame_from_points(points, seg, side), M_TO_MM)
                else:
                    need = {seg.axis_bone, *(seg.hinge_bones or ())}
                    if need & set(missing):
                        raise limb_frames.FrameError(
                            "rig lacks %s" % sorted(need & set(missing)))
                    fr = _scale_frame(_frame_from_rig(bones, seg, side, anat),
                                      M_TO_MM)
                c = sections.census(V, F, fr, stations, "mm", min_crossings)
                report["censuses"][side][seg.name] = c.to_json()
            except (limb_frames.FrameError, sections.SectionError,
                    limb_anatomy.AnatomyError) as e:
                report["refused"][side][seg.name] = str(e)

    for key in ("reference", "rest"):
        if not args.get(key):
            continue
        other = json.loads(Path(args[key]).read_text(encoding="utf-8"))
        block = {}
        for side, segs in report["censuses"].items():
            block[side] = {}
            for name, cj in segs.items():
                oj = (other.get("censuses", {}).get(side) or {}).get(name)
                if oj is None:
                    block[side][name] = {"comparable": False,
                                         "why": "%s has no %s/%s" % (key, side, name)}
                    continue
                try:
                    rows = sections.ratios(sections.Census.from_json(cj),
                                           sections.Census.from_json(oj))
                    block[side][name] = [r.to_json() for r in rows]
                except sections.SectionError as e:
                    block[side][name] = {"comparable": False, "why": str(e)}
        report["ratios_vs_" + key] = block

    out = Path(args["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8",
                   newline="\n")
    summary = {side: {name: "%d/%d valid" % (c["valid_stations"], c["total_stations"])
                      for name, c in segs.items()}
               for side, segs in report["censuses"].items()}
    print(json.dumps({"ok": True, "out": out.as_posix(), "valid": summary,
                      "refused": report["refused"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
