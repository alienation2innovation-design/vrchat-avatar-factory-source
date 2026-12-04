"""THE MESHY ARM BESIDE THE CANDIDATE ARM, at rest, from the same cameras.

Gary looked at the corrected candidate's arms and said they look nothing
like the Meshy arms. Every arm instrument so far measured the candidate
against the source in NUMBERS -- section radii, centrelines, a median
surface deviation under a millimetre -- and not one of them put the two
surfaces in front of him from one camera. This does only that.

It opens the Meshy master and the candidate in turn, places the SAME
camera on each (the deformation board's recorded cameras, carried into
the source's frame by the head-fitted registration offset), and renders
each in clay and in its own materials. Nothing is posed, moved or
approved. What differs between the two pictures is the finding.

    blender --background --python blender_scripts/qa/arm_rest_compare.py -- \\
        --cameras <arm-deformation.json of a board on the candidate> \\
        --centreline <source-arm-centreline.json>  (for the offset and the paths) \\
        --candidate <rigged.blend> --out <dir> [--res 900]
        [--views front,profile,elbow,shoulder] [--sides Left,Right]
        [--passes clay,textured,wire]

Nothing is saved back to either blend; the modifiers and materials it
adds for a pass are removed before the next.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "blender_scripts" / "qa"))
import arm_deformation_board as board  # noqa: E402

NEWLINE = chr(10)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            out[key] = True
        elif key is not None:
            out[key] = token
            key = None
    return out


#: A wireframe pass is only readable when the wire is sparser than the
#: pixels: on the million-vertex source it is a solid fill, so it is
#: skipped above this many faces and the skip is recorded.
WIRE_MAX_FACES = 250000


def dress(obj, originals, kind):
    """Swap every material slot in place: clay for clay and wire passes,
    the object's own materials for the textured pass. Face indices are
    untouched."""
    clay = board._clay_material()
    if not obj.data.materials:
        obj.data.materials.append(clay if kind != "textured" else None)
    for i in range(len(obj.data.materials)):
        obj.data.materials[i] = originals[i] if (kind == "textured" and i < len(originals)) else clay


def undress(obj, originals):
    """Back to the object's own slots, the bone slot (if added) removed."""
    while len(obj.data.materials) > max(len(originals), 1):
        obj.data.materials.pop(index=len(obj.data.materials) - 1)
    for i in range(len(obj.data.materials)):
        obj.data.materials[i] = originals[i] if i < len(originals) else None


def add_wire(obj):
    """A wireframe whose material sits one past the last slot; every face
    index plus that offset clamps to it."""
    bone = board._bone_material()
    obj.data.materials.append(bone)
    wire = obj.modifiers.new("af_cmp_wire", "WIREFRAME")
    wire.thickness = 0.0012
    wire.use_replace = False
    wire.material_offset = len(obj.data.materials) - 1
    return wire


def render_subject(blend, label, cameras, offset_m, views, sides, res, out_dir, passes):
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scale_mm = board._scale_to_mm()
    board._engine(res)
    # ONE lighting and one view transform for both subjects: the source
    # scene carries its own lights and a filmic transform, and rendered
    # as found it blows out to white beside the candidate. Everything a
    # scene brought with it is muted; the board's sun and world remain.
    for obj in bpy.data.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    bpy.context.scene.view_settings.view_transform = "Standard"
    bpy.context.scene.view_settings.exposure = 0.0
    bpy.context.scene.view_settings.gamma = 1.0
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    others = [o for o in meshes if o is not body]
    # the rebuilt arms carry their garments as their own objects; they are
    # part of the arm's rest form and render in every pass, clay included
    garments = [o for o in others if o.name.startswith("Beeruz_Arm")]
    clay = board._clay_material()
    originals = list(body.data.materials)
    garment_originals = {o.name: list(o.data.materials) for o in garments}
    cam_data = bpy.data.cameras.new("af_cmp_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("af_cmp_cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    sun_data = bpy.data.lights.new("af_cmp_sun", type="SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("af_cmp_sun", sun_data)
    bpy.context.scene.collection.objects.link(sun)
    written = []
    for side in sides:
        for view in views:
            rec = cameras["%s.%s" % (side, view)]
            centre = Vector([v / scale_mm for v in rec["centre_mm"]]) + offset_m
            direction = Vector(rec["direction"]).normalized()
            ortho = rec["ortho_scale_mm"] / scale_mm
            distance = 6.0 * ortho / 2.3
            location = centre + direction * distance
            board._look_at(cam, location, centre)
            cam.data.ortho_scale = ortho
            cam.data.clip_start = distance * 0.02
            cam.data.clip_end = distance * 3.0
            board._look_at(sun, location + Vector((0.0, 0.0, distance)), centre)
            for kind in passes:
                # SLOTS ARE KEPT, NEVER CLEARED. `materials.clear()` resets
                # every face's material index to 0, so on a body with a
                # hands slot and an arms slot the textured pass painted
                # the hands and the arms with the BODY atlas at their own
                # UVs -- mottled cloth on purple skin, on every board since
                # the hands got their own material. Each slot is swapped in
                # place instead, and the wire's bone material sits past
                # the last slot, where an offset of len(slots) clamps to.
                wire = None
                garment_wires = []
                dress(body, originals, kind)
                for o in garments:
                    dress(o, garment_originals[o.name], kind)
                    if kind == "wire":
                        garment_wires.append((o, add_wire(o)))
                if kind == "wire":
                    if len(body.data.polygons) > WIRE_MAX_FACES:
                        written.append({"subject": label, "side": side, "view": view,
                                        "pass": kind, "file": None,
                                        "skipped": "%d faces: a wire this dense is a fill"
                                                   % len(body.data.polygons)})
                        undress(body, originals)
                        for o in garments:
                            undress(o, garment_originals[o.name])
                        continue
                    for o in others:
                        o.hide_render = o not in garments
                    wire = add_wire(body)
                elif kind == "clay":
                    for o in others:
                        o.hide_render = o not in garments
                else:
                    for o in others:
                        o.hide_render = False
                name = "%s__%s__rest__%s__%s.png" % (label, side, view, kind)
                path = out_dir / name
                bpy.context.scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                if wire is not None:
                    body.modifiers.remove(wire)
                for o, gw in garment_wires:
                    o.modifiers.remove(gw)
                undress(body, originals)
                for o in garments:
                    undress(o, garment_originals[o.name])
                written.append({"subject": label, "side": side, "view": view,
                                "pass": kind, "file": name, "sha256": _sha256(path)})
    undress(body, originals)
    return written, {"vertices": len(body.data.vertices), "polygons": len(body.data.polygons),
                     "body": body.name, "other_meshes": [o.name for o in others]}


def main():
    args = _args()
    for k in ("cameras", "centreline", "candidate", "out"):
        if not args.get(k):
            raise SystemExit("REFUSED: --%s is required" % k)
    cameras_doc = json.loads(Path(args["cameras"]).read_text(encoding="utf-8"))
    centreline = json.loads(Path(args["centreline"]).read_text(encoding="utf-8"))
    source = Path(centreline["source"]["path"])
    if _sha256(source) != centreline["source"]["sha256"]:
        raise SystemExit("REFUSED: the source on disk is not the centreline's source")
    candidate = Path(args["candidate"]).resolve()
    offset_mm = centreline["registration"]["offset_mm"]
    res = int(args.get("res") or 900)
    views = [v for v in str(args.get("views") or "front,profile,elbow,shoulder").split(",") if v]
    sides = [s for s in str(args.get("sides") or "Left,Right").split(",") if s]
    passes = [p for p in str(args.get("passes") or "clay,textured,wire").split(",") if p]
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = 1000.0
    report = {"schema": "af-arm-rest-compare/1",
              "producer": "blender_scripts/qa/arm_rest_compare.py",
              "cameras_from": {"path": str(args["cameras"]), "sha256": _sha256(args["cameras"]),
                               "subject": cameras_doc.get("subject")},
              "registration": {"offset_mm": offset_mm,
                               "source_camera": "candidate camera centre + offset"},
              "subjects": {}, "renders": []}
    cams = cameras_doc["cameras"]
    for label, blend, off in (("meshy-master", source, Vector([v / scale for v in offset_mm])),
                              ("candidate", candidate, Vector((0.0, 0.0, 0.0)))):
        written, facts = render_subject(blend, label, cams, off, views, sides, res, out_dir, passes)
        report["subjects"][label] = dict(facts, path=str(blend), sha256=_sha256(blend))
        report["renders"].extend(written)
    (out_dir / "arm-rest-compare.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + NEWLINE, encoding="utf-8", newline="\n")
    print(json.dumps({"frames": len(report["renders"]), "subjects": report["subjects"]}, indent=1))


if __name__ == "__main__":
    main()
