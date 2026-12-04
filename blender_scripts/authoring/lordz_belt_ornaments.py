"""SINGLE BLENDER WRITER: model the belt's separately owned parts on the FINAL belt band (neutral rest form already passed visual inspection, UVs and weights already bound).

    blender -b <blend with Garment_Belt> --python blender_scripts/authoring/lordz_belt_ornaments.py -- <spec.json> <out.blend>

spec: {"belt": "Garment_Belt", "axis_xy": [x, y], "medallion": {"phi_deg": 0, "z": 1.004, ...}, "border": {...}, "textures": {"basecolor": path, "normal": path, "metallic": path, "smoothness": path}}

Parts (each its own object, its own mesh, its own material, owned by the belt assembly):
  Ornament_Belt_Mount     the attachment mount: a strap plate that lies ON the cloth under the medallion and its wings and carries them (a height field over the belt's own outer surface)
  Ornament_Belt_Medallion the medallion housing: disc, raised ring, dish, central dome and the two scrolled wings (a height field above the mount)
  Trim_Belt_Border        the gold borders: a round-section bead tube along the top edge and another along the bottom edge, laid on the outer surface
Every vertex is placed by a ray cast onto the belt's OUTER wall (so the parts conform to the cloth), offset along that wall's normal by the part's own height function.  A height-field part is a CLOSED solid (top sheet, underside embedded 0.4 mm in the cloth, side walls).
The parts get a flat top UV (the underside and walls map to a swatch corner) and the gold PBR material (dedicated maps, one material per part), and the belt's armature binding: the same Armature modifier and parent as the belt, vertex-group weights taken from the nearest belt vertex.  The belt, body, hands and armature are not modified."""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
belt = bpy.data.objects[SPEC["belt"]]
AX = Vector((SPEC["axis_xy"][0], SPEC["axis_xy"][1], 0.0))
EMBED = 0.0004

dg = bpy.context.evaluated_depsgraph_get()
bev = belt.evaluated_get(dg)
bme = bev.to_mesh()
bme.calc_loop_triangles()
bverts = [belt.matrix_world @ v.co for v in bme.vertices]
bpoly_tris = [tuple(t.vertices) for t in bme.loop_triangles]
bvh = BVHTree.FromPolygons(bverts, bpoly_tris)


def surface(phi_deg, z, r_out=0.4):
    """outer wall point and normal at azimuth `phi_deg` (0 = front, -y) and height z: the FIRST hit of a ray coming from outside."""
    ph = math.radians(phi_deg)
    d = Vector((math.sin(ph), -math.cos(ph), 0.0))
    o = AX + d * r_out
    o.z = z
    loc, nor, idx, dist = bvh.ray_cast(o, -d)
    if loc is None:
        return None, None
    return loc, d            # the offset direction is the radial direction: a smooth field (the cloth's facet normals would make every part noisy)


def smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


# ---- local frame at the medallion centre: x along the belt (tangent), y up, z out
M = SPEC["medallion"]
C, N = surface(M["phi_deg"], M["z"])
if C is None:
    raise SystemExit("REFUSED: the medallion centre does not hit the belt")
ph0 = math.radians(M["phi_deg"])
TX = Vector((math.cos(ph0), math.sin(ph0), 0.0))        # tangent (increasing phi direction in -y front frame)
TY = Vector((0.0, 0.0, 1.0))


def place(x, y, h, extra_along=0.0):
    """point on the belt's outer wall at local tangential offset x (m, arc) and height offset y, raised by h along the wall normal there."""
    phi = M["phi_deg"] + math.degrees(x / SPEC.get("radius_m", 0.13))
    loc, nor = surface(phi, C.z + y)
    if loc is None:
        return None
    return loc + nor * h, nor


def build_polar(name, shapes, step, base_off, uv_half):
    """one closed solid made of star-shaped POLAR patches (disc, leaf, bead ...): rings of exact boundary radius, so every outline is smooth (no stair-steps), the top at height h(s, theta) above the cloth, the underside embedded 0.4 mm in it, side walls on the boundary.
    shapes: [{"c": (cx, cy), "rho": f(theta) -> boundary radius, "h": f(s, theta) -> height}]; the flat top UV is the local (x, y) over [-uv_half, uv_half]; the underside and walls map to the swatch corner."""
    bm = bmesh.new()
    uvlay = bm.loops.layers.uv.new("UVMap")
    SW = (0.995, 0.995)

    def uv_of(x, y):
        return (0.03 + 0.94 * (x + uv_half) / (2 * uv_half), 0.03 + 0.94 * (y + uv_half) / (2 * uv_half))

    for sh in shapes:
        cx, cy = sh["c"]
        nth = sh.get("nth", 160)
        rmax = max(sh["rho"](2 * math.pi * k / nth) for k in range(nth))
        nr = max(4, int(math.ceil(rmax / step)))
        top, bot, xy = {}, {}, {}
        centre_ok = True
        for i in range(nr + 1):
            s_ = i / nr
            for k in range(nth if i else 1):
                th = 2 * math.pi * k / nth
                rho = sh["rho"](th) * s_
                x, y = cx + rho * math.cos(th), cy + rho * math.sin(th)
                h = sh["h"](s_, th) if i < nr else sh.get("h_edge", 0.0004)
                pa = place(x, y, h + base_off)
                qa = place(x, y, -EMBED) if i in (0, nr) else pa
                if pa is None or qa is None:
                    raise SystemExit(f"REFUSED: part {name} leaves the belt at ({x:.4f}, {y:.4f})")
                key = (i, k)
                top[key], xy[key] = bm.verts.new(pa[0]), (x, y)
                if i in (0, nr):                      # the underside is an invisible fan (centre + boundary ring); its chords lie inside the cloth
                    bot[key] = bm.verts.new(qa[0])

        def kk(i, k):
            return (i, k % nth) if i else (0, 0)

        def face(vs, keys_, uv=True):
            f = bm.faces.new(vs)
            for lp, key in zip(f.loops, keys_):
                lp[uvlay].uv = uv_of(*xy[key]) if uv else SW
            return f
        for i in range(nr):
            for k in range(nth):
                if i == 0:
                    ks = [kk(0, 0), kk(1, k), kk(1, k + 1)]
                else:
                    ks = [kk(i, k), kk(i + 1, k), kk(i + 1, k + 1), kk(i, k + 1)]
                face([top[q] for q in ks], ks)
        for k in range(nth):
            ks = [kk(0, 0), kk(nr, k + 1), kk(nr, k)]
            face([bot[q] for q in ks], ks, uv=False)
        for k in range(nth):
            a_, b_ = kk(nr, k), kk(nr, k + 1)
            face([top[a_], bot[a_], bot[b_], top[b_]], [a_, a_, b_, b_], uv=False)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p_ in me.polygons:
        p_.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def material(name, tex):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

    def img(key, cs):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(tex[key], check_existing=False)
        n.image.name = f"{name}_{key}"
        n.image.colorspace_settings.name = cs
        n.label = key
        return n
    bc = img("basecolor", "sRGB")
    nt.links.new(bc.outputs["Color"], bs.inputs["Base Color"])
    mt = img("metallic", "Non-Color")
    nt.links.new(mt.outputs["Color"], bs.inputs["Metallic"])
    sm = img("smoothness", "Non-Color")
    inv = nt.nodes.new("ShaderNodeInvert")
    nt.links.new(sm.outputs["Color"], inv.inputs["Color"])
    nt.links.new(inv.outputs["Color"], bs.inputs["Roughness"])
    nm = img("normal", "Non-Color")
    nmn = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nm.outputs["Color"], nmn.inputs["Color"])
    nt.links.new(nmn.outputs["Normal"], bs.inputs["Normal"])
    if "emission" in tex:
        em = img("emission", "sRGB")
        nt.links.new(em.outputs["Color"], bs.inputs["Emission Color"])
        bs.inputs["Emission Strength"].default_value = 1.0
    return mat


# ---- the parts
mount_h = M["mount_height"]
R_DISC, R_RING_IN, R_RING_OUT = M["disc_r"], M["ring_in"], M["ring_out"]
WG = M["wings"]


def circle(r):
    return lambda th: r


def mount_height(sv, th):
    return mount_h * smooth((1.0 - sv) / 0.07)


mount = build_polar("Ornament_Belt_Mount", [{"c": (0.0, 0.0), "rho": circle(M["mount_r"]), "h": mount_height, "nth": 96}], M["step"] * 2, 0.0, M["uv_half"])


def disc_height(sv, th):
    r = sv * R_DISC
    h = M["disc_h"] * smooth((1.0 - sv) / 0.06)
    if R_RING_IN <= r <= R_RING_OUT:
        t = (r - R_RING_IN) / (R_RING_OUT - R_RING_IN)
        h += M["ring_h"] * math.sin(math.pi * t) ** 0.8                          # the raised ring
    elif r < R_RING_IN:
        h -= M["dish_depth"] * smooth((R_RING_IN - r) / 0.003)                  # the dish inside the ring
        h += M["dome_h"] * math.sqrt(max(0.0, 1 - (r / M["dome_r"]) ** 2)) if r <= M["dome_r"] else 0.0       # a low cabochon carrying the emblem
    return max(h, 0.0004)


shapes = [{"c": (0.0, 0.0), "rho": circle(R_DISC), "h": disc_height, "nth": 128}]
for sgn in (-1, 1):
    a_, b_ = WG["a"], WG["b"]
    shapes.append({"c": (sgn * WG["cx"], 0.0), "rho": (lambda th, a_=a_, b_=b_: 1.0 / math.sqrt((math.cos(th) / a_) ** 2 + (math.sin(th) / b_) ** 2)), "h": (lambda sv, th: WG["h"] * smooth((1 - sv * sv) / 0.35)), "nth": 64})
    shapes.append({"c": (sgn * WG["bead_x"], WG["bead_y"]), "rho": circle(WG["bead_r"]), "h": (lambda sv, th: WG["bead_h"] * math.sqrt(max(0.0, 1 - sv * sv))), "nth": 32})
hous = build_polar("Ornament_Belt_Medallion", shapes, M["step"], mount_h, M["uv_half"])

# ---- borders: round-section bead tubes along the top and bottom edges
B = SPEC["border"]


def tube(name, z, r_tube, n_path=360, n_side=8):
    bm = bmesh.new()
    rings = []
    for k in range(n_path):
        phi = -180.0 + 360.0 * k / n_path
        loc, nor = surface(phi, z)
        if loc is None:
            raise SystemExit(f"REFUSED: the border path leaves the belt at azimuth {phi:.1f} z {z:.3f}")
        centre = loc + nor * (r_tube * 0.35)
        d = Vector((math.sin(math.radians(phi)), -math.cos(math.radians(phi)), 0.0))
        tang = Vector((math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0))
        up = Vector((0.0, 0.0, 1.0))
        ring = []
        for s in range(n_side):
            a = 2 * math.pi * s / n_side
            ring.append(bm.verts.new(centre + (nor * math.cos(a) + up * math.sin(a)) * r_tube))
        rings.append(ring)
    for k in range(n_path):
        r0, r1 = rings[k], rings[(k + 1) % n_path]
        for s in range(n_side):
            bm.faces.new([r0[s], r0[(s + 1) % n_side], r1[(s + 1) % n_side], r1[s]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p_ in me.polygons:
        p_.use_smooth = True
    return me


top_me = tube("Trim_Belt_Border_top", B["z_top"], B["r_top"])
bot_me = tube("Trim_Belt_Border_bottom", B["z_bottom"], B["r_bottom"])
bm = bmesh.new()
for src in (top_me, bot_me):
    off = len(bm.verts)
    vs = [bm.verts.new(v.co) for v in src.vertices]
    for p in src.polygons:
        bm.faces.new([vs[i] for i in p.vertices])
border_me = bpy.data.meshes.new("Trim_Belt_Border")
bm.to_mesh(border_me)
bm.free()
bpy.data.meshes.remove(top_me)
bpy.data.meshes.remove(bot_me)
border = bpy.data.objects.new("Trim_Belt_Border", border_me)
bpy.context.scene.collection.objects.link(border)
# border UV: u along the path, v around the tube section
border_me.uv_layers.new(name="UVMap")
uvl = border_me.uv_layers.active.data
n_side, n_path = 8, 360
for p in border_me.polygons:
    for li in p.loop_indices:
        vi = border_me.loops[li].vertex_index
        ring_i = (vi % (n_path * n_side)) // n_side
        side_i = vi % n_side
        # the bottom tube follows the top tube's vertex numbering offset by one tube
        uvl[li].uv = (0.02 + 0.96 * ring_i / n_path, 0.02 + 0.96 * side_i / n_side)

# ---- bind: material, armature, weights
parts = {"Ornament_Belt_Mount": "mount", "Ornament_Belt_Medallion": "housing", "Trim_Belt_Border": "border"}
kdb = KDTree(len(bme.vertices))
for i, v in enumerate(bverts):
    kdb.insert(v, i)
kdb.balance()
arm_mods = [m for m in belt.modifiers if m.type == "ARMATURE"]
for oname in parts:
    ob = bpy.data.objects[oname]
    ob.data.materials.clear()
    ob.data.materials.append(material("MAT_" + oname, SPEC["textures"].get(oname) or SPEC["textures"]["default"]))
    for g in belt.vertex_groups:
        ob.vertex_groups.new(name=g.name)
    for v in ob.data.vertices:
        co = ob.matrix_world @ v.co
        hits = kdb.find_n(co, 4)
        acc = {}
        wsum = 0.0
        for (pos, bi, dist) in hits:
            w = 1.0 / (dist + 1e-4)
            wsum += w
            for gg in belt.data.vertices[bi].groups:
                acc[gg.group] = acc.get(gg.group, 0.0) + gg.weight * w
        tot = sum(acc.values()) or 1.0
        for gi, w in acc.items():
            ob.vertex_groups[gi].add([v.index], w / tot, "REPLACE")
    for m in arm_mods:
        nm = ob.modifiers.new(m.name, "ARMATURE")
        nm.object = m.object
        nm.use_vertex_groups = m.use_vertex_groups
    ob.parent = belt.parent
    ob.matrix_parent_inverse = belt.matrix_parent_inverse.copy()
    ob["owned_by"] = belt.name
bev.to_mesh_clear()
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_belt_ornaments')
print("BELT ORNAMENTS WRITTEN", OUT, {n: (len(bpy.data.objects[n].data.vertices), len(bpy.data.objects[n].data.polygons)) for n in parts})
