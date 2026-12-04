"""REFERENCE IMAGE PROXY (not production geometry, not a candidate, not approval): renders four consistent views of ONE hypothetical cuff.

    blender -b --factory-startup --python lordz_cuff_reference_proxy.py -- <out dir>

Purpose: the picture a cuff-only Meshy generation would be asked to reproduce, so that Gary can approve or refuse it BEFORE any paid generation.  It shows the
current appearance authority's design (Astral Diamond candidate04: three emblem cells around the band, each a faceted diamond in a raised bezel, two side gems,
two gold crescents, a few gold dots) as MODELED relief, on a short fitted band with modeled gold edge rims and layered rings, open at both ends, no wrap, no
spacer, no leaf, no hand or arm.  Nothing here is used as production geometry: if the generation is authorised its OWN 3D result is inspected, and Blender
then does mechanics only.  Colours are candidate04's (black cloth, gold, emerald).  Dimensions are millimetres of the real band (about 76 mm long).

Writes ref-<view>.png (front, back, radial, ulnar; same camera distance, lens and elevation), proxy.blend and proxy-report.json.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

OUT = sys.argv[sys.argv.index("--") + 1]
MM = 0.001
H = 76.0                     # band length (candidate04 band 74.9-76.4 mm)
K = 144                      # segments around
T_WALL = 3.2
R0, TAPER = 38.5, 0.062      # outer radius at the distal (hand) end and taper per mm: nearly parallel, NO bell flare
CELLS = 3                    # candidate04 `around`
FRONT_THETA = -math.pi / 2   # cell 0 faces the front camera (-Y)
ZC = H / 2


def r_out(z):
    return R0 + TAPER * z


def surf(theta, ds, z, lift):
    """Point on the band's outer surface at angular centre `theta`, arc offset `ds` mm, height z, raised by `lift` mm."""
    r = r_out(z) + lift
    th = theta + ds / r_out(z)
    return (r * math.cos(th), r * math.sin(th), z)


def mat(name, color, metallic=0.0, rough=0.5, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = (*color, 1)
    return m


M_BAND = mat("cloth_black", (0.015, 0.015, 0.018), 0.0, 0.55)
M_GOLD = mat("gold", (0.80, 0.56, 0.12), 1.0, 0.28)
M_GEM = mat("emerald", (0.04, 0.55, 0.22), 0.0, 0.08, emit=0.45)


def new_obj(name, V, F, material, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(np.array(v) * MM) for v in V], [], F)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(material)
    for p in me.polygons:
        p.use_smooth = smooth
    return ob


def tube_band():
    """Closed-profile revolve: outer wall, rounded rims, inner wall; OPEN at both ends (the hand and the forearm pass through)."""
    prof = []
    zs = np.linspace(0, H, 40)
    for z in zs:
        prof.append((z, r_out(z)))
    for k in range(1, 7):                                     # proximal rim, half round, outer -> inner
        a = math.pi * k / 7
        prof.append((H + math.sin(a) * T_WALL / 2, r_out(H) - (1 - math.cos(a)) / 2 * T_WALL))
    for z in zs[::-1]:
        prof.append((z, r_out(z) - T_WALL))
    for k in range(1, 7):                                     # distal rim, inner -> outer
        a = math.pi * k / 7
        prof.append((-math.sin(a) * T_WALL / 2, r_out(0) - T_WALL + (1 - math.cos(a)) / 2 * T_WALL))
    P = len(prof)
    V, F = [], []
    for j in range(K):
        th = 2 * math.pi * j / K
        for z, r in prof:
            V.append((r * math.cos(th), r * math.sin(th), z))
    for j in range(K):
        j2 = (j + 1) % K
        for i in range(P):
            i2 = (i + 1) % P
            F.append((j * P + i, j2 * P + i, j2 * P + i2, j * P + i2))
    return new_obj("band", V, F, M_BAND)


def torus(name, z, minor, major_off=0.0, squash=1.0, material=M_GOLD, seg=K, tube=14):
    V, F = [], []
    for j in range(seg):
        th = 2 * math.pi * j / seg
        for i in range(tube):
            ph = 2 * math.pi * i / tube
            rr = r_out(z) + major_off + minor * math.cos(ph)
            V.append((rr * math.cos(th), rr * math.sin(th), z + minor * squash * math.sin(ph)))
    for j in range(seg):
        j2 = (j + 1) % seg
        for i in range(tube):
            i2 = (i + 1) % tube
            F.append((j * tube + i, j2 * tube + i, j2 * tube + i2, j * tube + i2))
    return new_obj(name, V, F, material)


def extruded(name, outline, lift0, lift1, theta, material, holes=None):
    """Raised prism on the surface: `outline` is a closed polygon of (arc mm, z) points; base at lift0, top at lift1 (flat cap triangulated as a fan)."""
    n = len(outline)
    V = [surf(theta, s, z, lift0) for s, z in outline] + [surf(theta, s, z, lift1) for s, z in outline]
    cs = np.mean(np.array(outline), axis=0)
    V.append(surf(theta, cs[0], cs[1], lift1))
    F = []
    for i in range(n):
        i2 = (i + 1) % n
        F.append((i, i2, n + i2, n + i))
        F.append((n + i, n + i2, 2 * n))
    return new_obj(name, V, F, material, smooth=False)


def frame(name, outer, inner, lift0, lift1, theta):
    n = len(outer)
    V = [surf(theta, s, z, lift0) for s, z in outer] + [surf(theta, s, z, lift1) for s, z in outer] + \
        [surf(theta, s, z, lift1) for s, z in inner] + [surf(theta, s, z, lift0) for s, z in inner]
    F = []
    for i in range(n):
        i2 = (i + 1) % n
        F.append((i, i2, n + i2, n + i))                      # outer wall
        F.append((n + i, n + i2, 2 * n + i2, 2 * n + i))      # top
        F.append((2 * n + i, 2 * n + i2, 3 * n + i2, 3 * n + i))  # inner wall
    return new_obj(name, V, F, material=M_GOLD, smooth=False)


def rhombus(hw, hh, cz):
    return [(0, cz + hh), (hw, cz), (0, cz - hh), (-hw, cz)]


def diamond(name, theta, cz):
    """Faceted gem: 4 corners at lift 1.9, 4 edge midpoints at 2.7, 4 table corners at 4.6; 12 facets + a table."""
    C = rhombus(5.6, 13.0, cz)
    T = rhombus(2.5, 6.2, cz)
    Mid = [((C[i][0] + C[(i + 1) % 4][0]) / 2, (C[i][1] + C[(i + 1) % 4][1]) / 2) for i in range(4)]
    V = [surf(theta, s, z, 1.9) for s, z in C] + [surf(theta, s, z, 2.7) for s, z in Mid] + [surf(theta, s, z, 4.6) for s, z in T]
    F = []
    for i in range(4):
        i2 = (i + 1) % 4
        F += [(i, 4 + i, 8 + i), (4 + i, i2, 8 + i2), (4 + i, 8 + i2, 8 + i)]
    F.append((8, 9, 10, 11))
    return new_obj(name, V, F, M_GEM, smooth=False)


def sphere(name, theta, ds, z, lift, r, material, seg=16, rings=10):
    cx, cy, cz_ = surf(theta, ds, z, lift)
    V, F = [], []
    for i in range(rings + 1):
        ph = math.pi * i / rings
        for j in range(seg):
            th = 2 * math.pi * j / seg
            V.append((cx + r * math.sin(ph) * math.cos(th), cy + r * math.sin(ph) * math.sin(th), cz_ + r * math.cos(ph)))
    for i in range(rings):
        for j in range(seg):
            j2 = (j + 1) % seg
            F.append((i * seg + j, i * seg + j2, (i + 1) * seg + j2, (i + 1) * seg + j))
    return new_obj(name, V, F, material)


def crescent(name, theta, side, cz):
    """A gold crescent flanking the diamond: an arc (circle about the diamond, +-60 deg about the horizontal) 2.1 mm wide, raised 1.4 mm; '(' on the left, ')' on the right."""
    R_out, R_in = 21.5, 19.4
    angs = np.radians(np.linspace(-60, 60, 17))
    outer = [(side * R_out * math.cos(a), cz + R_out * math.sin(a)) for a in angs]
    inner = [(side * R_in * math.cos(a), cz + R_in * math.sin(a)) for a in angs]
    return extruded(name, outer + inner[::-1], 0.0, 1.4, theta, M_GOLD)


objs = []
objs.append(tube_band())
objs.append(torus("rim_distal", 2.0, 1.9, major_off=0.3))
objs.append(torus("rim_proximal", H - 2.0, 1.9, major_off=0.3))
objs.append(torus("ring_distal", 12.5, 1.3, squash=0.8))
objs.append(torus("ring_proximal", H - 12.5, 1.3, squash=0.8))
objs.append(torus("bead_distal", 7.2, 0.75))
objs.append(torus("bead_proximal", H - 7.2, 0.75))
for c in range(CELLS):
    th = FRONT_THETA + 2 * math.pi * c / CELLS
    objs.append(frame(f"bezel_{c}", rhombus(8.6, 16.8, ZC), rhombus(6.3, 14.0, ZC), 0.0, 1.9, th))
    objs.append(diamond(f"diamond_{c}", th, ZC))
    for sd, nm in ((-1, "l"), (1, "r")):
        objs.append(sphere(f"side_gem_{nm}_{c}", th, sd * 15.0, ZC, 1.4, 2.5, M_GEM))
        objs.append(sphere(f"gem_collar_{nm}_{c}", th, sd * 15.0, ZC, 0.6, 3.3, M_GOLD, seg=14, rings=6))
        objs.append(crescent(f"crescent_{nm}_{c}", th, sd, ZC))
    for dz, nm in ((-24.5, "a"), (-27.5, "b"), (24.5, "c"), (27.5, "d")):
        objs.append(sphere(f"dot_{nm}_{c}", th, 0.0, ZC + dz, 0.6, 1.0, M_GOLD, seg=10, rings=6))

# ---- camera and light: identical for the four views ----------------------------------------------------------------------------------------
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 96
sc.cycles.use_denoising = True
sc.render.resolution_x = sc.render.resolution_y = 1024
sc.render.film_transparent = False
w = bpy.data.worlds.new("w")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.20, 0.20, 0.22, 1)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.world = w
cen = Vector((0, 0, ZC * MM))
RIG = (("key", (0.35, -0.45, 0.45), 14), ("fill", (-0.5, -0.3, 0.2), 5), ("top", (0.0, 0.0, 0.7), 6))
LIGHTS = {}
for nm, loc, e in RIG:
    ld = bpy.data.lights.new(nm, "AREA")
    ld.energy = e
    ld.size = 0.45
    lo = bpy.data.objects.new(nm, ld)
    lo.visible_camera = False                      # the rig is never seen by the camera
    sc.collection.objects.link(lo)
    LIGHTS[nm] = (lo, loc)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 85
sc.collection.objects.link(cam)
sc.camera = cam
files = {}
for name, az in (("front", -90.0), ("back", 90.0), ("radial", 0.0), ("ulnar", 180.0)):     # azimuth of the camera about the axis (front = looking at cell 0)
    d = Vector((math.cos(math.radians(az)), math.sin(math.radians(az)), 0))
    elev = math.radians(14)
    pos = cen + Vector((d.x * math.cos(elev), d.y * math.cos(elev), math.sin(elev))) * 0.48
    cam.location = pos
    rot = math.radians(az + 90.0)                  # the light rig turns with the camera: every view is lit identically relative to the cuff
    for nm, (lo, loc) in LIGHTS.items():
        lo.location = Vector((loc[0] * math.cos(rot) - loc[1] * math.sin(rot), loc[0] * math.sin(rot) + loc[1] * math.cos(rot), loc[2]))
        lo.rotation_euler = (cen - lo.location).to_track_quat("-Z", "Y").to_euler()
    cam.rotation_euler = (cen - pos).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = f"{OUT}/ref-{name}.png"
    bpy.ops.render.render(write_still=True)
    files[name] = sc.render.filepath
bpy.ops.wm.save_as_mainfile(filepath=f"{OUT}/proxy.blend")
_sr_stage_report.write_stage_report(_SRPath(f"{OUT}/proxy.blend"), stage='lordz_cuff_reference_proxy')
json.dump({"kind": "REFERENCE_PROXY_RENDER", "not": ["production geometry", "a candidate", "approval"], "band_length_mm": H, "taper_mm_per_100mm": TAPER * 100,
           "cells_around": CELLS, "objects": [o.name for o in bpy.data.objects if o.type == "MESH"], "views": files,
           "camera": {"lens_mm": 85, "distance_m": 0.48, "elevation_deg": 14}}, open(f"{OUT}/proxy-report.json", "w"), indent=1)
print("PROXY_DONE")
