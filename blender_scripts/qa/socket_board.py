"""Visual proof that the 0.2.1 wrist cuts removed the hands and NOTHING else.

WHY THE CAMERAS ARE COMPUTED ONCE AND REPLAYED.
wrist_attachment_board.py records per-view camera numbers so that "the same
cameras" is a checkable claim rather than an assertion. This goes one step
further: every camera is derived ONCE from the BEFORE subject, written to
disk as explicit numbers, and replayed verbatim into every other file. A
silently moved camera would otherwise look exactly like a silently changed
shape.

MATCHED TREATMENT. s9_board applies clay to the CANDIDATE ONLY while the
master renders textured, so its "clay comparison" compares two treatments.
Every pair here is rendered twice -- both subjects clay, both subjects
textured -- from byte-identical camera numbers.

THE AFTER BODY IS DERIVED FROM THE SOCKETS, NOT RE-CUT. The panel showing
both hands gone is made by removing exactly those 0.4.0 vertices that have
no counterpart in socket.blend. So the board argues about the artifacts
Gary named, not about a fresh cut that might differ from them.
"""
import bpy
import bmesh
import sys
import os
import json
import math
import numpy as np
from mathutils import Vector, kdtree

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
OUT = A["out"]
IMG = os.path.join(OUT, "img")
os.makedirs(IMG, exist_ok=True)
RES = int(A.get("res", "1100"))
MESH = "Beeruz_Body"
EPS_M = 1e-5          # 0.01 mm -- far above any snap, far below any anatomy

report = {"schema": "af-socket-board/1", "subjects": {}, "renders": [],
          "preservation": {}, "cameras": {}, "labels": {}}


def body():
    return bpy.data.objects[MESH]


def verts_world(ob):
    m = ob.matrix_world
    return np.array([list(m @ v.co) for v in ob.data.vertices], float)


def tri_count(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def scene_setup():
    sc = bpy.context.scene
    sc.render.resolution_x = RES
    sc.render.resolution_y = RES
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.film_transparent = True        # the silhouette comes from alpha
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.show_shadows = False
    sc.display.shading.show_cavity = False
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            o.hide_render = True
    cam_data = bpy.data.cameras.new("board_cam")
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("board_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    return sc, cam, cam_data


def shoot(sc, cam, cam_data, spec, name, mode):
    """Replay one recorded camera verbatim. mode in clay/textured/material."""
    cam_data.ortho_scale = spec["ortho_scale"]
    cam.location = Vector(spec["location"])
    cam.rotation_euler = Vector(spec["rotation_euler"])
    sc.display.shading.color_type = {"clay": "SINGLE",
                                     "textured": "TEXTURE",
                                     "material": "MATERIAL"}[mode]
    sc.display.shading.single_color = (0.72, 0.70, 0.68)
    path = os.path.join(IMG, name + ".png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    # A RECEIPT IS NOT A WITNESS: render() says nothing if it wrote elsewhere,
    # so the file is checked where the board claims it is.
    if not os.path.isfile(path):
        raise SystemExit("REFUSED: render %r did not land at %s" % (name, path))
    report["renders"].append({"name": name, "mode": mode,
                              "file": os.path.basename(path)})
    return path


# ------------------------------------------------------------------ sockets
socket_pts = {}
for side in ("left", "right"):
    bpy.ops.wm.open_mainfile(filepath=A["socket_" + side])
    if MESH not in bpy.data.objects:
        raise SystemExit("REFUSED: %s carries no %r" % (A["socket_" + side], MESH))
    ob = body()
    socket_pts[side] = verts_world(ob)
    report["subjects"]["socket_" + side] = {
        "file": A["socket_" + side],
        "vertices": len(socket_pts[side]),
        "triangles": tri_count(ob)}

# ------------------------------------------------------------------- before
bpy.ops.wm.open_mainfile(filepath=A["before"])
ob = body()
B = verts_world(ob)
report["subjects"]["before"] = {"file": A["before"], "vertices": len(B),
                                "triangles": tri_count(ob)}
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
w = arm.matrix_world

# WHICH VERTICES THE CUT TOOK, and how far every other vertex moved.
removed = {}
for side in ("left", "right"):
    P = socket_pts[side]
    kd = kdtree.KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(Vector(p), i)
    kd.balance()
    d = np.array([kd.find(Vector(b))[2] for b in B], float)
    gone = d > EPS_M
    removed[side] = gone
    kept = ~gone
    report["preservation"][side] = {
        "removed_vertices": int(gone.sum()),
        "kept_vertices": int(kept.sum()),
        "max_deviation_of_kept_mm": float(d[kept].max() * 1000.0),
        "mean_deviation_of_kept_mm": float(d[kept].mean() * 1000.0),
        "kept_vertices_at_exactly_zero": int((d[kept] == 0.0).sum()),
    }

both = removed["left"] | removed["right"]
report["preservation"]["both"] = {
    "removed_vertices": int(both.sum()),
    "kept_vertices": int((~both).sum()),
    "removed_pct_of_body": round(float(both.sum()) / len(B) * 100.0, 4)}

# WHERE the removed vertices sit relative to each cut plane. This is what
# turns "nothing above the wrist mask changed" into a measurement.
for side in ("left", "right"):
    conn = json.load(open(A["conn_" + side]))
    n = np.array(conn["frame"]["normal"], float)
    n = n / np.linalg.norm(n)
    o = np.array(conn["frame"]["origin"], float)
    s_removed = (B[removed[side]] - o) @ n * 1000.0
    s_kept = (B[~removed[side]] - o) @ n * 1000.0
    report["preservation"][side].update({
        "removed_station_min_mm": float(s_removed.min()),
        "removed_station_max_mm": float(s_removed.max()),
        "kept_station_max_mm": float(s_kept.max()),
        "every_removed_vertex_is_distal_of_the_cut":
            bool((s_removed > -1e-6).all())})
    report["labels"][side] = {
        "side": conn["side"],
        "region": conn["region"],
        "bones": conn["bones"],
        "seam_vertices": conn["seam_loop"]["vertex_count"],
        "circumference_mm": conn["dimensions"]["circumference_mm"],
        "area_mm2": conn["dimensions"]["area_mm2"],
        "station_m": conn["frame"]["bone_relative"]["station_m"],
        "source_body_path": conn["source_body"]["path"],
        "source_body_sha256": conn["source_body"]["sha256"],
        "mesh_name": conn["source_body"]["mesh_name"]}

# ---- the cameras, derived ONCE, from the BEFORE subject ----
lo, hi = Vector(B.min(0)), Vector(B.max(0))
centre = (lo + hi) * 0.5
height = (hi - lo).z
cams = {}


def make(name, target, direction, span):
    d = Vector(direction).normalized()
    loc = Vector(target) + d * 2.2
    cams[name] = {
        "ortho_scale": round(float(span), 9),
        "location": [round(float(c), 9) for c in loc],
        "rotation_euler": [round(float(c), 9)
                           for c in d.to_track_quat("Z", "Y").to_euler()],
        "target": [round(float(c), 9) for c in target],
        "direction": [round(float(c), 9) for c in d]}


make("body_front", centre, (0, -1, 0), height * 1.06)
make("body_back", centre, (0, 1, 0), height * 1.06)
make("body_3q", centre, (-0.8, -0.8, 0.10), height * 1.06)
for side, tag in (("left", "Left"), ("right", "Right")):
    hh = w @ arm.data.bones[tag + "Hand"].head_local
    lh = w @ arm.data.bones[tag + "LowerArm"].head_local
    axis = (hh - lh).normalized()
    view = axis.cross(Vector((0.0, 0.0, 1.0))).normalized()
    if view.dot(Vector((0.0, -1.0, 0.0))) < 0.0:
        view = -view
    make("wrist_%s" % side, hh + axis * 0.015, -view, 0.30)
    make("wrist_%s_wide" % side, hh - axis * 0.030, -view, 0.62)
    # OBLIQUE. The cut plane's normal IS the forearm axis, so a camera
    # perpendicular to the forearm sees the plane edge-on, as a line. These
    # two look down the arm at 40 degrees so the plane reads as a disc --
    # a cut plane you cannot see is not a drawn cut plane.
    obl = (-view * math.cos(math.radians(40.0))
           + axis * math.sin(math.radians(40.0))).normalized()
    make("cut_%s_obl" % side, hh - axis * 0.045, obl, 0.26)
    make("cut_%s_obl_wide" % side, hh - axis * 0.045, obl, 0.50)
report["cameras"] = cams
with open(os.path.join(OUT, "cameras.json"), "w", newline="\n") as fh:
    json.dump(cams, fh, indent=2)

VIEWS = ["body_front", "body_back", "body_3q",
         "wrist_left", "wrist_right", "wrist_left_wide", "wrist_right_wide"]

sc, cam, cam_data = scene_setup()
for v in VIEWS:
    for mode in ("clay", "textured"):
        shoot(sc, cam, cam_data, cams[v], "before__%s__%s" % (v, mode), mode)

# -------- AFTER: both hands gone, derived from the two socket clouds --------
ob = body()
bm = bmesh.new()
bm.from_mesh(ob.data)
bm.verts.ensure_lookup_table()
doomed = [bm.verts[i] for i in np.nonzero(both)[0]]
bmesh.ops.delete(bm, geom=doomed, context="VERTS")
bm.to_mesh(ob.data)
bm.free()
ob.data.update()
report["subjects"]["after_both"] = {
    "derived": "0.4.0 minus the union of the two sockets' removed sets, "
               "matched by position at %.4f mm" % (EPS_M * 1000.0),
    "vertices": len(ob.data.vertices), "triangles": tri_count(ob)}
for v in VIEWS:
    for mode in ("clay", "textured"):
        shoot(sc, cam, cam_data, cams[v], "after__%s__%s" % (v, mode), mode)

# ------------------------------------------------------- the cut, drawn
# Workbench MATERIAL shading takes each slot's viewport colour, so the
# removed hand, the seam ring and the cut plane separate by colour on the
# UNCUT body -- what was removed, shown in place, before it went.
bpy.ops.wm.open_mainfile(filepath=A["before"])
ob = body()
ob.data.materials.clear()


def mat(name, rgba):
    m = bpy.data.materials.new(name)
    m.diffuse_color = rgba
    return m


ob.data.materials.append(mat("BODY_KEPT", (0.62, 0.60, 0.58, 1.0)))
ob.data.materials.append(mat("HAND_REMOVED", (0.88, 0.13, 0.10, 1.0)))
ob.data.materials.append(mat("SEAM_RING", (0.04, 0.85, 0.95, 1.0)))

kdB = kdtree.KDTree(len(B))
for i, b in enumerate(B):
    kdB.insert(Vector(b), i)
kdB.balance()
seam_idx = set()
for side in ("left", "right"):
    conn = json.load(open(A["conn_" + side]))
    for p in conn["seam_loop"]["world_coordinates"]:
        for (_co, idx, dist) in kdB.find_n(Vector(p), 4):
            if dist < 0.005:
                seam_idx.add(idx)
report["preservation"]["seam_marked_body_vertices"] = len(seam_idx)

for poly in ob.data.polygons:
    vs = list(poly.vertices)
    if any(v in seam_idx for v in vs):
        poly.material_index = 2
    elif any(bool(both[v]) for v in vs):
        poly.material_index = 1
    else:
        poly.material_index = 0

# the cut plane itself, as an annulus: it marks the plane without hiding
# the wrist it passes through
for side in ("left", "right"):
    conn = json.load(open(A["conn_" + side]))
    nrm = Vector(conn["frame"]["normal"]).normalized()
    P = np.array(conn["seam_loop"]["world_coordinates"], float)
    c = Vector(P.mean(0))
    rmax = float(np.linalg.norm(P - P.mean(0), axis=1).max())
    u = nrm.orthogonal().normalized()
    v2 = nrm.cross(u).normalized()
    me = bpy.data.meshes.new("cutplane_" + side)
    bmp = bmesh.new()
    N = 96
    inner, outer = [], []
    for k in range(N):
        a = 2.0 * math.pi * k / N
        r = u * math.cos(a) + v2 * math.sin(a)
        inner.append(bmp.verts.new(c + r * (rmax * 1.03)))
        outer.append(bmp.verts.new(c + r * (rmax * 1.80)))
    bmp.verts.ensure_lookup_table()
    for k in range(N):
        j = (k + 1) % N
        bmp.faces.new((inner[k], outer[k], outer[j], inner[j]))
    bmp.to_mesh(me)
    bmp.free()
    me.materials.append(mat("CUT_PLANE_" + side, (0.98, 0.78, 0.04, 1.0)))
    bpy.context.collection.objects.link(
        bpy.data.objects.new("cutplane_" + side, me))

sc, cam, cam_data = scene_setup()
for v in ("wrist_left", "wrist_right", "wrist_left_wide",
          "wrist_right_wide", "body_front",
          "cut_left_obl", "cut_right_obl",
          "cut_left_obl_wide", "cut_right_obl_wide"):
    shoot(sc, cam, cam_data, cams[v], "overlay__%s__material" % v, "material")

# ------------------------------- the ACTUAL socket subjects Gary named
for side in ("left", "right"):
    bpy.ops.wm.open_mainfile(filepath=A["socket_" + side])
    sc, cam, cam_data = scene_setup()
    for v in ("wrist_%s" % side, "wrist_%s_wide" % side, "body_front"):
        for mode in ("clay", "textured"):
            shoot(sc, cam, cam_data, cams[v],
                  "socket_%s__%s__%s" % (side, v, mode), mode)

with open(os.path.join(OUT, "board.json"), "w", newline="\n") as fh:
    json.dump(report, fh, indent=2)
print(json.dumps(report["preservation"], indent=2))
print(json.dumps(report["subjects"], indent=2))
print("SOCKET_BOARD_OK")
