"""S2 / checkpoint R2 -- eyes, lids, mouth, cavity, teeth, tongue.

The approved master's face is PAINTED. Its eyes are flat almonds on a
closed skull; its mouth is a line. Everything this stage builds is new
geometry, placed where the paint is, so the approved look stays the
authority for WHERE while the topology is authored for WHAT MOVES.

Order matters and is deliberate:

  1. densify the eye and mouth neighbourhoods, so the cut has loops to
     land between and the lids have loops to move,
  2. cut the two apertures out of the shell,
  3. wrap the eye rims back around the eyeballs and CLOSE the sockets,
  4. extrude the lip rim into a closed mouth bag,
  5. add the eyeballs, teeth and tongue as separate objects.

Nothing here is a viseme. Shape keys are deliberately not created: the
brief validates topology first, and a shape key authored on topology
nobody has looked at yet is work thrown away.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from blender_scripts.authoring.lb_retopo import common, faceparts  # noqa: E402


def proxy_landmark_points(proxy, code):
    """World-space positions and normals of one landmark class."""
    marks = common.get_int_attribute(proxy, "lb_landmark")
    sel = np.nonzero(marks == code)[0]
    if not len(sel):
        return None, None
    points = common.verts_array(proxy)[sel]
    mesh = proxy.data
    normals = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertex_normals.foreach_get("vector", normals)
    normals = normals.reshape(-1, 3)[sel]
    matrix = np.array(proxy.matrix_world, dtype=np.float64)
    normals = normals @ np.linalg.inv(matrix[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    return points, normals


def head_half_width_at(points, region, z, band=0.012):
    """How wide the SKULL is at a height -- ears and earrings excluded.

    Measured without the exclusion this returns 0.156 m at eye level,
    which is not the head: it is the pair of gold earrings hanging clear
    of it. A cap derived from that number caps nothing.
    """
    skull = np.isin(region, [common.REGION_ID["head"],
                             common.REGION_ID["neck"]])
    near = skull & (np.abs(points[:, 2] - z) < band)
    if not near.any():
        return None
    return float(np.percentile(np.abs(points[near, 0]), 99.0))


def shell_bmesh(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    # The interior layer is created HERE, before any face is added.
    # Adding a custom-data layer mid-session reallocates the face
    # customdata block underneath the Python wrappers already held for
    # the new geometry, and the flags land on the wrong faces: the eye
    # sockets reported zero interior faces while 270 unrelated ones came
    # back flagged.
    if bm.faces.layers.int.get(faceparts.INTERIOR_LAYER) is None:
        bm.faces.layers.int.new(faceparts.INTERIOR_LAYER)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def write_back(bm, obj):
    bm.to_mesh(obj.data)
    obj.data.update()


def build_eye(bm, surface_bvh, frame, radius, report_key, report):
    """Cut one aperture, tidy its rim, and wrap it around one eyeball."""
    centre = frame["centre"]
    normal = frame["normal"]
    u, v = frame["axis_u"], frame["axis_v"]
    a, b = frame["aperture_a_m"], frame["aperture_b_m"]

    def inside(face):
        d = face.calc_center_median() - centre
        if d.length > 0.075:
            return False
        w = d.dot(normal)
        if w < -0.035 or w > 0.030:
            return False
        if face.normal.dot(normal) < 0.05:
            return False
        return (d.dot(u) / a) ** 2 + (d.dot(v) / b) ** 2 <= 1.0

    removed = faceparts.cut_faces(bm, inside)
    loops = faceparts.boundary_loops(bm)
    if not loops:
        raise SystemExit(f"{report_key}: the aperture cut removed nothing")
    rim = loops[0]
    tidy = faceparts.snap_rim_to_ellipse(surface_bvh, rim, centre, u, v,
                                         normal, a, b)
    relaxed = faceparts.relax_around_rim(surface_bvh, rim)
    eye_centre = centre - normal * radius
    socket = faceparts.build_socket(bm, rim, eye_centre, radius, normal)
    socket["interior_faces_total"] = faceparts.mark_interior(
        bm, socket.pop("_faces"))
    report[report_key] = {
        "faces_removed": removed,
        "rim_tidy": tidy,
        "rim_relax": relaxed,
        "rim_vertices": len(rim),
        "boundary_loops_after_cut": len(loops),
        "aperture_semi_axes_m": [a, b],
        "iris_semi_axes_m": [frame["iris_semi_major_m"],
                             frame["iris_semi_minor_m"]],
        "tilt_deg": frame["tilt_deg"],
        "eyeball_centre": [round(float(c), 5) for c in eye_centre],
        "eyeball_radius_m": round(radius, 5),
        "socket": socket,
        "rim_polar_angle_deg": round(math.degrees(math.asin(
            min(1.0, a / radius))), 2),
    }
    return eye_centre


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()
    s0 = json.loads((out_dir / "s0_proxy.json").read_text(encoding="utf-8"))

    common.open_stage(out_dir / "stages" / "r1_scaffold.blend")
    shell = bpy.data.objects[common.SHELL_OBJECT]
    proxy = bpy.data.objects[common.PROXY_OBJECT]
    report = {"stage": "s2_face"}

    proxy_points = common.verts_array(proxy)

    # --- eye frames, measured off the painted irises -----------------
    frames = {}
    for side, code in (("left", 1), ("right", 2)):
        pts, nrm = proxy_landmark_points(proxy, code)
        if pts is None:
            raise SystemExit(f"no iris vertices tagged for the {side} eye")
        frames[side] = faceparts.eye_frame(
            # 1.0: the aperture matches the painted iris outline. At 0.85
            # the opening measured 120 px against the master's 185 px of
            # visible eye, so a third of Gary's approved eye stayed
            # painted on closed skin and the face read as half-shut.
            pts, nrm, aperture_scale=float(job.get("aperture_scale", 1.0)))

    # The eyeball has to fit inside the skull. The painted iris is 41 mm
    # wide, which for a true sphere implies a radius of at least 20.5 mm,
    # and the head is only about 140 mm across at eye level -- so the
    # radius is capped by a MEASURED half-width rather than chosen.
    eye_z = float((frames["left"]["centre"].z + frames["right"]["centre"].z)
                  / 2.0)
    proxy_region = common.get_int_attribute(proxy, "lb_region")
    half_width = head_half_width_at(proxy_points, proxy_region, eye_z)
    desired = float(job.get("eye_radius", 0.023))
    radius = desired
    if half_width is not None:
        for side in ("left", "right"):
            frame = frames[side]
            lateral = abs(frame["centre"].x)
            outward = abs(frame["normal"].x)
            # centre_x = lateral - radius*outward; the sphere must stay
            # inside |x| <= half_width - 1 mm.
            allowed = (half_width - 0.001 - lateral) / max(1e-6,
                                                           1.0 - outward)
            radius = min(radius, max(0.012, allowed))
    report["eye_radius"] = {
        "requested_m": desired,
        "used_m": round(radius, 5),
        "head_half_width_at_eye_z_m": (round(half_width, 5)
                                       if half_width else None),
        "why": "capped so the eyeball cannot break the temple; the "
               "painted iris is wider than any sphere that fits, so the "
               "outer iris stays painted on the lid skin and only the "
               "inner aperture becomes a real eye",
    }

    bm = shell_bmesh(shell)

    # --- densify around both features --------------------------------
    eye_centres = [frames["left"]["centre"], frames["right"]["centre"]]
    mouth_fit = s0["landmarks"]["mouth_line"]["fit"]
    coefficients = list(mouth_fit["z_of_x"])
    # Symmetrised: the raw fit carries a 34 mm/m linear tilt, worth
    # 1.1 mm at the mouth corner, which is inside this character's own
    # left/right asymmetry (median 0.84 mm) and is not a feature.
    symmetric = [coefficients[0], 0.0, coefficients[2]]

    def z_of_x(x):
        return np.polyval(symmetric, x)

    mouth_half_width = float(job.get("mouth_half_width", 0.028))
    # 4.0 mm, not 6.2: the aperture only has to be tall enough to give
    # the rim a workable vertex count, and every millimetre it is cut
    # too tall is a millimetre the closure has to drag the surface back
    # through.
    mouth_half_height = float(job.get("mouth_half_height", 0.0040))

    eye_densify_radius = float(job.get("eye_densify_radius", 0.030))
    mouth_densify_band = float(job.get("mouth_densify_band", 0.018))

    def near_eyes(face):
        c = face.calc_center_median()
        return any((c - e).length < eye_densify_radius for e in eye_centres)

    def near_mouth(face):
        c = face.calc_center_median()
        if abs(c.x) > mouth_half_width + mouth_densify_band or c.y > -0.16:
            return False
        return abs(c.z - float(z_of_x(c.x))) < mouth_densify_band

    report["densify_eyes"] = faceparts.densify(bm, near_eyes, cuts=1)
    report["densify_mouth"] = faceparts.densify(bm, near_mouth, cuts=1)
    write_back(bm, shell)
    bm.free()

    # --- eyes ---------------------------------------------------------
    # Rim repairs snap back onto the PROXY -- the approved surface --
    # rather than onto the shell being edited, so a repaired rim lands
    # on Gary's geometry and not on whatever the previous repair left.
    surface_bvh = BVHTree.FromObject(proxy, bpy.context.evaluated_depsgraph_get())
    bm = shell_bmesh(shell)
    eyeballs = {}
    for side, name in (("left", common.EYE_L_OBJECT),
                       ("right", common.EYE_R_OBJECT)):
        eye_centre = build_eye(bm, surface_bvh, frames[side], radius,
                               f"eye_{side}", report)
        eyeballs[side] = (name, eye_centre, frames[side]["normal"])
    write_back(bm, shell)
    bm.free()

    for side, (name, centre, normal) in eyeballs.items():
        obj = faceparts.make_eyeball(name, centre, normal, radius,
                                     segments=24, rings=14)
        obj["lb_part"] = f"eye_{side}"

    # --- mouth --------------------------------------------------------
    bm = shell_bmesh(shell)
    bvh = BVHTree.FromBMesh(bm)
    xs = np.linspace(-mouth_half_width, mouth_half_width, 41)
    curve = faceparts.curve_on_surface(bvh, xs, z_of_x)
    if curve is None or len(curve) < 8:
        raise SystemExit("the mouth line does not hit the shell")
    report["mouth_curve"] = {
        "points": len(curve),
        "front_y_m": round(float(curve[:, 1].min()), 5),
        "z_at_centre_m": round(float(z_of_x(0.0)), 5),
        "half_width_m": mouth_half_width,
        "fit_used": symmetric,
    }

    centres = np.array([list(f.calc_center_median()) for f in bm.faces])
    normals = np.array([list(f.normal) for f in bm.faces])
    distance, _ = faceparts.distance_to_polyline(centres, curve)
    forward = normals[:, 1] < 0.25
    inside_mouth = (distance < mouth_half_height) & forward
    doomed_index = set(np.nonzero(inside_mouth)[0].tolist())

    removed = faceparts.cut_faces(
        bm, lambda f, s=doomed_index: f.index in s)
    loops = faceparts.boundary_loops(bm)
    if not loops:
        raise SystemExit("the mouth cut removed nothing")
    rim = loops[0]

    rim_normal = Vector((0.0, 0.0, 0.0))
    for vert in rim:
        for face in vert.link_faces:
            rim_normal += face.normal
    rim_normal.normalize()

    # The cavity axis has to keep a strong INWARD component. The mouth
    # line sits on the underside of the snout, so the rim's own normal
    # points forward-and-down at 49 degrees; its opposite -- backward and
    # up -- looked wrong on paper ("that is where the nose is") and a
    # flat backward axis was substituted. That axis is nearly TANGENT to
    # the mouth surface, so the bag slid along under the chin skin and
    # erupted through it. On a short feline snout the oral cavity really
    # does sit up behind the nose. The axis leans back off the inward
    # normal rather than away from it, and `cavity_containment` below
    # measures whether the result stayed inside the head instead of
    # arguing about it.
    cavity_axis = (-rim_normal + Vector((0.0, 0.5, 0.0))).normalized()

    lens = faceparts.snap_rim_to_lens(
        rim, curve, z_of_x, mouth_half_width, mouth_half_height)
    mouth_relax = faceparts.relax_around_rim(surface_bvh, rim)
    cavity = faceparts.build_cavity(bm, rim, cavity_axis)
    cavity_points = cavity.pop("_positions")
    cavity["interior_faces_total"] = faceparts.mark_interior(
        bm, cavity.pop("_faces"))
    report["cavity_containment"] = faceparts.containment(surface_bvh,
                                                         cavity_points)

    # CLOSE the lips after the bag is built. The aperture has to be cut
    # wide enough to give the rim a usable vertex count, but a resting
    # face should not stand 12 mm open with its teeth and tongue on
    # display -- the approved master's mouth is a closed line. Bringing
    # the rim back onto that line once the cavity exists leaves the lips
    # meeting at a 2 mm slit and curling inward into the bag, which is
    # the shape a jaw-open key opens FROM.
    # GRADED, over three edge rings. Moving the rim alone dragged it
    # past its own stationary neighbours and left a row of thin spikes
    # along the upper lip; the surrounding quads have to come part of
    # the way. Each ring out gets a fraction of the delta its neighbours
    # moved, so the closure lands as a lip roll instead of a crease.
    close = float(job.get("lip_close", 0.62))
    falloff = (1.0, 0.45, 0.18, 0.06)
    delta = {vert: (float(z_of_x(vert.co.x)) - vert.co.z) * close
             for vert in rim}
    level = {vert: 0 for vert in rim}
    frontier = list(rim)
    for step in range(1, len(falloff)):
        nxt = []
        for vert in frontier:
            for edge in vert.link_edges:
                other = edge.other_vert(vert)
                if other is None or other in level:
                    continue
                level[other] = step
                neighbours = [delta[e.other_vert(other)]
                              for e in other.link_edges
                              if e.other_vert(other) in delta]
                delta[other] = (sum(neighbours) / len(neighbours)
                                * falloff[step] / falloff[step - 1]
                                if neighbours else 0.0)
                nxt.append(other)
        frontier = nxt
    for vert, dz in delta.items():
        vert.co.z += dz

    # Then relax the moved skin -- but NOT the rim, and NOT back onto
    # the proxy: the lips are deliberately off the approved surface now.
    # Without this the per-ring falloff scallops the lip edge.
    movers = [v for v, lvl in level.items() if lvl > 0]
    for _ in range(2):
        updates = {}
        for vert in movers:
            neighbours = [e.other_vert(vert) for e in vert.link_edges]
            neighbours = [n for n in neighbours if n is not None]
            if not neighbours:
                continue
            average = Vector((0.0, 0.0, 0.0))
            for other in neighbours:
                average += other.co
            updates[vert] = vert.co.lerp(average / len(neighbours), 0.35)
        for vert, position in updates.items():
            vert.co = position

    report["lip_closure"] = {
        "factor": close,
        "falloff_by_edge_ring": list(falloff),
        "vertices_moved": len(delta),
        "aperture_before_mm": round(mouth_half_height * 2000, 3),
        "slit_after_mm": round(mouth_half_height * 2000 * (1 - close), 3),
        "max_rim_move_mm": round(
            max(abs(delta[v]) for v in rim) * 1000, 3),
    }
    report["mouth"] = {
        "faces_removed": removed,
        "rim_lens": lens,
        "rim_relax": mouth_relax,
        "rim_vertices": len(rim),
        "boundary_loops_after_cut": len(loops),
        "half_height_m": mouth_half_height,
        "outward_normal": [round(float(v), 4) for v in rim_normal],
        "cavity": cavity,
    }
    write_back(bm, shell)

    # --- teeth and tongue --------------------------------------------
    # Teeth sit BEHIND the lip line, not in the opening. The first pass
    # put two full rows 7.4 mm inside a 12.4 mm-tall aperture, which
    # filled the whole opening and read as a zipper. A closed mouth
    # should show a hint of tooth, so the rows move back to 14 mm and
    # tuck 3 mm above and below the lip line, where the lips cover them.
    u, v, n = faceparts.tangent_frame(rim_normal)
    vertical = Vector((0.0, 0.0, 1.0))
    lateral = Vector((1.0, 0.0, 0.0))
    mouth_centre = Vector(cavity["centre"])
    # Teeth hang entirely CLEAR of the lip line, on their own side of
    # it. The previous placement centred a 4.4 mm tooth 3 mm above the
    # line, so its lower half -- and all of a 7.2 mm canine -- crossed
    # the closed lips and showed through as a row of dark blocks.
    # Straight back along +Y, then apart along world Z. Offsetting along
    # the CAVITY axis put both rows on the same side of the lip line --
    # that axis rises at 54 degrees, so "8 mm into the mouth" was also
    # "5 mm above the mouth" and the lower row ended up 4 mm under the
    # upper one instead of opposite it. The rim's own opening was in
    # world Z, so the jaws are separated in world Z too. Containment is
    # then measured rather than argued.
    arc_x = np.linspace(-mouth_half_width * 0.74, mouth_half_width * 0.74, 11)
    backward = Vector((0.0, 1.0, 0.0))
    # 19 mm, not 14: at 14 the lower row cleared the chin's inner
    # surface by 0.3 mm, which is not clearance, it is luck.
    tooth_depth = 0.019
    upper_height, lower_height = 0.0050, 0.0042
    clearance = 0.0016
    upper, lower = [], []
    for x in arc_x:
        surface = curve[np.argmin(np.abs(curve[:, 0] - x))]
        base = Vector((float(x), float(surface[1]), float(surface[2])))
        root = base + backward * tooth_depth
        upper.append(root + vertical * (clearance + upper_height / 2.0))
        lower.append(root - vertical * (clearance + lower_height / 2.0))

    tooth_frame = (lateral, vertical, Vector((0.0, 1.0, 0.0)))
    teeth_upper = faceparts.make_teeth(
        common.TEETH_UP_OBJECT, upper, tooth_frame,
        height=upper_height, half_width=0.0021, thickness=0.0028)
    teeth_lower = faceparts.make_teeth(
        common.TEETH_LO_OBJECT, lower, tooth_frame,
        height=lower_height, half_width=0.0021, thickness=0.0028)

    tongue_centre = (mouth_centre + backward * 0.026 - vertical * 0.0040)
    tongue = faceparts.make_tongue(
        common.TONGUE_OBJECT, tongue_centre,
        (lateral, backward, vertical),
        length=0.032, width=0.022, thickness=0.0058)

    for obj, part in ((teeth_upper, "teeth_upper"),
                      (teeth_lower, "teeth_lower"), (tongue, "tongue")):
        obj["lb_part"] = part

    report["mouth_part_containment"] = {
        obj.name: faceparts.containment(
            surface_bvh, [obj.matrix_world @ v.co for v in obj.data.vertices])
        for obj in (teeth_upper, teeth_lower, tongue)}

    # --- summary ------------------------------------------------------
    bm2 = shell_bmesh(shell)
    interior_layer = bm2.faces.layers.int.get(faceparts.INTERIOR_LAYER)
    report["interior_faces"] = {
        "count": sum(1 for f in bm2.faces if f[interior_layer]),
        "attribute": faceparts.INTERIOR_LAYER,
        "what": "eye sockets and the mouth bag: new surface with no "
                "counterpart on the approved master",
    }
    report["shell"] = {
        "vertices": len(bm2.verts),
        "faces": len(bm2.faces),
        "quads": sum(1 for f in bm2.faces if len(f.verts) == 4),
        "tris": sum(1 for f in bm2.faces if len(f.verts) == 3),
        "ngons": sum(1 for f in bm2.faces if len(f.verts) > 4),
        "triangles": sum(max(0, len(f.verts) - 2) for f in bm2.faces),
        "boundary_edges": sum(1 for e in bm2.edges if e.is_boundary),
        "non_manifold_edges": sum(1 for e in bm2.edges if not e.is_manifold),
    }
    bm2.free()

    parts = [bpy.data.objects[name] for name in
             (common.EYE_L_OBJECT, common.EYE_R_OBJECT,
              common.TEETH_UP_OBJECT, common.TEETH_LO_OBJECT,
              common.TONGUE_OBJECT)]
    report["parts"] = {
        obj.name: {"triangles": common.triangle_count(obj),
                   "vertices": len(obj.data.vertices)}
        for obj in parts}
    report["triangles_total"] = (report["shell"]["triangles"]
                                 + sum(p["triangles"]
                                       for p in report["parts"].values()))

    proxy.hide_render = True
    blend = out_dir / "stages" / "r2_face.blend"
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "s2_face.json", report)
    common.announce({"stage": "s2_face", "ok": True,
                     "blend": blend.as_posix(),
                     "triangles_total": report["triangles_total"],
                     "shell_boundary_edges":
                         report["shell"]["boundary_edges"]})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
