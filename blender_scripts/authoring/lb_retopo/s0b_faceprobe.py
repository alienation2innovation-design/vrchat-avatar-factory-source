"""S0b -- LOOK at what S0 tagged, instead of trusting its numbers.

Three unlit passes over the proxy:

  albedo   the approved base colour, no lights, no exposure. A painted
           mouth line is a painted feature and it shows up in the paint;
           two rounds of colour thresholding had already produced two
           different answers for where it was.
  landmark the detected irises, nose and mouth-line vertices burned onto
           that albedo in flat primaries.
  region   the fourteen anatomy regions in flat colour over the whole
           figure, which is the only way to catch a leg that has quietly
           eaten a hand.

Renders are unlit on purpose: the audit's three-point rig blows the
muzzle out to white, which is exactly where the detail being judged is.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import common  # noqa: E402

LANDMARK_COLOUR = {
    1: (1.0, 0.15, 0.15),   # iris left
    2: (0.15, 0.45, 1.0),   # iris right
    3: (1.0, 0.95, 0.10),   # nose
    4: (0.10, 1.0, 0.25),   # mouth line
}

REGION_COLOUR = {
    0: (0.5, 0.5, 0.5), 1: (0.95, 0.75, 0.55), 2: (1.0, 0.30, 0.30),
    3: (0.30, 0.55, 1.0), 4: (0.55, 0.55, 0.60), 5: (1.0, 0.60, 0.15),
    6: (0.15, 0.85, 0.85), 7: (1.0, 0.15, 0.85), 8: (0.20, 1.0, 0.25),
    9: (0.75, 0.35, 1.0), 10: (0.95, 0.95, 0.25), 11: (1.0, 0.45, 0.45),
    12: (0.45, 0.75, 1.0), 13: (0.10, 0.90, 0.55), 14: (0.85, 0.85, 0.85),
}


def flat_texture_material(obj, image_name="Image_0"):
    mat = bpy.data.materials.new("lb_flat_albedo")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images[image_name]
    emit = tree.nodes.new("ShaderNodeEmission")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(tex.outputs["Color"], emit.inputs["Color"])
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def flat_attribute_material(obj, attr_name="lb_debug"):
    mat = bpy.data.materials.new(f"lb_flat_{attr_name}")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = attr_name
    emit = tree.nodes.new("ShaderNodeEmission")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(attr.outputs["Color"], emit.inputs["Color"])
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def shoot(bounds, shots, out_dir, px=1300):
    written = []
    for name, direction, fz, span, ox in shots:
        cam, _ = common.make_camera(bounds, direction, focus_z=fz, span=span,
                                    offset_x=ox, name=f"cam_{name}")
        written.append(common.render_to(out_dir / f"{name}.png", cam, px=px))
        bpy.data.objects.remove(cam, do_unlink=True)
    return written


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    probe = out_dir / "probe"

    common.open_stage(out_dir / "proxy" / "proxy.blend")
    proxy = bpy.data.objects[common.PROXY_OBJECT]
    bounds = common.world_bounds([proxy])
    common.setup_world(colour=(0.0, 0.0, 0.0, 1.0))

    height = bounds["height_z_m"]
    eye_z = float(job.get("eye_z", 0.66277))
    focus = (eye_z - bounds["min"][2]) / height

    face_shots = [
        ("face_front", (0.0, -1.0, 0.0), focus - 0.012, 0.145, 0.0),
        ("face_quarter", (-0.6, -0.8, 0.0), focus - 0.012, 0.145, 0.0),
        ("muzzle", (0.0, -1.0, 0.0), focus - 0.030, 0.070, 0.0),
        ("muzzle_quarter", (-0.55, -0.84, 0.0), focus - 0.030, 0.070, 0.0),
    ]
    body_shots = [
        ("body_front", (0.0, -1.0, 0.0), None, None, 0.0),
        ("body_profile", (-1.0, 0.0, 0.0), None, None, 0.0),
        ("body_back", (0.0, 1.0, 0.0), None, None, 0.0),
        ("hand", (0.0, -1.0, 0.0), 0.455, 0.14, -0.62),
    ]

    result = {"stage": "s0b_faceprobe"}

    flat_texture_material(proxy)
    result["albedo"] = shoot(bounds, face_shots + body_shots,
                             probe / "albedo")

    # landmark overlay: albedo, with tagged vertices burned in
    rgb = common.get_colour_attribute(proxy, "lb_basecolour")
    landmark = common.get_int_attribute(proxy, "lb_landmark")
    debug = rgb.copy() * 0.45
    for code, colour in LANDMARK_COLOUR.items():
        sel = landmark == code
        if sel.any():
            debug[sel] = colour
    common.set_colour_attribute(proxy, "lb_debug", debug)
    flat_attribute_material(proxy, "lb_debug")
    result["landmark"] = shoot(bounds, face_shots, probe / "landmark")

    # region overlay
    region = common.get_int_attribute(proxy, "lb_region")
    debug = np.zeros((len(region), 3), dtype=np.float64)
    for code, colour in REGION_COLOUR.items():
        sel = region == code
        if sel.any():
            debug[sel] = colour
    common.set_colour_attribute(proxy, "lb_debug", debug)
    result["region"] = shoot(bounds, body_shots + [
        ("region_face", (0.0, -1.0, 0.0), focus - 0.012, 0.26, 0.0),
        ("region_feet", (0.0, -1.0, 0.0), 0.06, 0.20, 0.0),
    ], probe / "region")

    result["sheets"] = {
        "albedo": common.contact_sheet(probe / "sheet_albedo.png",
                                       result["albedo"], columns=4),
        "landmark": common.contact_sheet(probe / "sheet_landmark.png",
                                         result["landmark"], columns=4),
        "region": common.contact_sheet(probe / "sheet_region.png",
                                       result["region"], columns=3),
    }
    common.write_json(out_dir / "s0b_faceprobe.json", result)
    common.announce({"stage": "s0b_faceprobe", "ok": True,
                     "sheets": result["sheets"]})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
