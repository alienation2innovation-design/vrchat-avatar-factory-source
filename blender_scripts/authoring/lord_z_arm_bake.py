"""BAKE THE MESHY ARMS' APPEARANCE ONTO THE REBUILT ARMS, with hit evidence.

The hand's bake (`lord_z_hand_bake.py`), applied to the six rebuilt arm
objects at once: base colour, roughness and metallic transferred from
the exact Meshy master by emission bakes, and a tangent-space normal
bake that puts the master's 123k-triangle relief back onto the ~3k
triangles each arm kept. Everything selected-to-active, everything
through the master's OWN shader (the channels are discovered at the
Principled BSDF's sockets, never by node name).

ONE ATLAS FOR THE ARMS. The six objects (`ArmRetopo_*`, `BandRetopo_*`,
`CuffRetopo_*`) inherited the master's UV islands through the
extraction and the decimation, so every island is still in exact
correspondence with the painted texture; those islands are PACKED
together into one unit square (shapes kept, scaled) and baked into one
material, `LB_Beeruz_Arms`, with its own images. The body's atlas is
not touched and the hands' is not touched.

The material's channels are wired as separate image nodes straight
into the Principled BSDF (base colour, roughness, metallic, normal
map) -- the hand's packed metallic/roughness through a Separate Color
node is what Blender's FBX exporter could not follow (0.8.1 still_open),
so this stage does not repeat it.

    python -m tools.lb_qa lord_z_arm_bake -- \
        --retopo <1.3.x-arm-retopo-dNNNN/arm-retopo.blend> \
        --master <lord-beeruz-0.1.0-meshy-master.blend> \
        --centreline <source-arm-centreline.json> --out <dir> \
        [--basecolor-size 2048] [--normal-size 2048] [--roughness-size 1024] \
        [--metallic-size 1024] [--extrusion-mm 2] [--ray-mm 6] [--margin 8] \
        [--uv-margin 0.004]

Prints ARM_BAKE_OK. It approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_arm_bake")

from blender_scripts.authoring import lord_z_hand_bake as HB          # noqa: E402
from blender_scripts.authoring.lb_retopo import s4_uvbake as S4       # noqa: E402

SCHEMA = "af-arm-bake/1"
STAGE = "lord_z_arm_bake"
NEWLINE = chr(10)
MATERIAL = "LB_Beeruz_Arms"
OBJECTS = ("ArmRetopo_Left", "ArmRetopo_Right", "BandRetopo_Left", "BandRetopo_Right",
           "CuffRetopo_Left", "CuffRetopo_Right")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def arms_material(images):
    """A Principled tree whose image nodes are the bake targets, each
    channel wired straight into its socket."""
    mat = bpy.data.materials.new(MATERIAL)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nodes = {}
    for index, (key, socket) in enumerate((("basecolor", "Base Color"), ("metallic", "Metallic"),
                                           ("roughness", "Roughness"))):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = images[key]
        node.location = (-700, 400 - 300 * index)
        tree.links.new(node.outputs["Color"], bsdf.inputs[socket])
        nodes[key] = node
    normal_tex = tree.nodes.new("ShaderNodeTexImage")
    normal_tex.image = images["normal"]
    normal_tex.location = (-900, -500)
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.location = (-500, -500)
    tree.links.new(normal_tex.outputs["Color"], normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    nodes["normal"] = normal_tex
    hit = tree.nodes.new("ShaderNodeTexImage")
    hit.image = images[HB.HIT_KEY]
    hit.location = (-900, -900)
    nodes[HB.HIT_KEY] = hit
    return mat, bsdf, nodes


def uv_stats(objects):
    """Coverage and overlap of the packed islands, sampled on a grid."""
    size = 1024
    count = np.zeros((size, size), dtype=np.int32)
    outside = 0
    for ob in objects:
        me = ob.data
        uv = me.uv_layers.active.data
        for poly in me.polygons:
            pts = np.array([tuple(uv[li].uv) for li in poly.loop_indices])
            if (pts < -1e-6).any() or (pts > 1.0 + 1e-6).any():
                outside += 1
            # rasterise the triangle coarsely: its bounding box, tested by barycentric sign
            lo = np.clip(np.floor(pts.min(axis=0) * size).astype(int), 0, size - 1)
            hi = np.clip(np.ceil(pts.max(axis=0) * size).astype(int), 0, size - 1)
            if (hi - lo).max() > 400:
                continue
            xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
            px = (xs + 0.5) / size
            py = (ys + 0.5) / size
            a, b, c = pts[0], pts[1], pts[2]
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-12:
                continue
            l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / d
            l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / d
            l3 = 1.0 - l1 - l2
            inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            count[ys[inside], xs[inside]] += 1
    return {"grid": size, "coverage_percent": round(100.0 * float((count > 0).mean()), 3),
            "texels_doubly_covered": int((count > 1).sum()), "faces_outside_unit_square": outside}


def main():
    t0 = time.time()
    a = _args()
    for k in ("retopo", "master", "centreline", "out"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    retopo = Path(a["retopo"]).resolve()
    master_path = Path(a["master"]).resolve()
    out_dir = Path(a["out"]).resolve()
    out_blend = out_dir / "arm-retopo-baked.blend"
    if out_blend.exists():
        _refuse("%s already exists; a stage directory is written once" % out_blend)
    sizes = {"basecolor": int(a.get("basecolor_size", 2048)), "normal": int(a.get("normal_size", 2048)),
             "roughness": int(a.get("roughness_size", 1024)), "metallic": int(a.get("metallic_size", 1024))}
    sizes[HB.HIT_KEY] = sizes["basecolor"]
    extrusion = float(a.get("extrusion_mm", 2.0)) / 1000.0
    ray = float(a.get("ray_mm", 6.0)) / 1000.0
    margin = int(a.get("margin", 8))
    uv_margin = float(a.get("uv_margin", 0.004))
    centreline = json.loads(Path(a["centreline"]).read_text(encoding="utf-8"))
    offset_m = np.array(centreline["registration"]["offset_mm"], dtype=np.float64) / 1000.0
    retopo_report = json.loads((retopo.parent / "arm_retopo.json").read_text(encoding="utf-8"))
    if retopo_report["output"]["sha256"] != sha256_of(retopo):
        _refuse("the retopo report does not describe %s" % retopo)
    report = {"schema": SCHEMA, "stage": STAGE, "material": MATERIAL,
              "retopo": {"path": str(retopo), "sha256": retopo_report["output"]["sha256"]},
              "master": {"path": str(master_path), "sha256": sha256_of(master_path)},
              "registration_offset_mm": centreline["registration"]["offset_mm"],
              "parameters": {"sizes": dict(sizes), "extrusion_mm": extrusion * 1000, "ray_mm": ray * 1000,
                             "margin_px": margin, "uv_margin": uv_margin},
              "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(retopo), load_ui=False)
    report["gpu"] = S4.enable_gpu()
    lows = []
    for name in OBJECTS:
        ob = bpy.data.objects.get(name)
        if ob is None:
            _refuse("the retopo file lacks %s" % name)
        ob.hide_viewport = False
        ob.hide_render = False
        ob.hide_set(False)
        lows.append(ob)
    # the Meshy source patches are not needed here; the master is the bake source
    for ob in list(bpy.data.objects):
        if ob.type == "MESH" and ob not in lows:
            bpy.data.objects.remove(ob, do_unlink=True)
    with bpy.data.libraries.load(str(master_path), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n == a.get("master_mesh", "Mesh_0")]
    master = next((o for o in dst.objects if o is not None), None)
    if master is None:
        _refuse("the master lacks its mesh object")
    bpy.context.scene.collection.objects.link(master)
    master.location = Vector((-offset_m).tolist())        # into the candidate's frame
    master.hide_render = False
    report["master"]["triangles"] = len(master.data.polygons)
    report["master"]["materials"] = [m.name for m in master.data.materials if m is not None]

    # ---- pack the inherited islands of all six objects into one square ----
    before = uv_stats(lows)
    for ob in lows:
        if not ob.data.uv_layers:
            _refuse("%s has no UV layer" % ob.name)
        ob.data.uv_layers[0].name = "UVMap"
        ob.data.uv_layers.active_index = 0
    for ob in bpy.context.view_layer.objects:
        ob.select_set(False)
    for ob in lows:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = lows[0]
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=uv_margin)
    bpy.ops.object.mode_set(mode="OBJECT")
    after = uv_stats(lows)
    report["uv_pack"] = {"before": before, "after": after,
                         "islands": "inherited from the master through extraction and decimation, "
                                    "packed together with shapes kept"}
    if after["faces_outside_unit_square"]:
        report["refusals"].append("%d faces lie outside the unit square after packing"
                                  % after["faces_outside_unit_square"])

    # ---- images, material, bakes ------------------------------------------
    images = {}
    for key, _src, colourspace, _default, fill in HB.CHANNELS:
        images[key] = S4.make_image(MATERIAL + "_" + key, sizes[key], colourspace, fill)
    images[HB.HIT_KEY] = S4.make_image(MATERIAL + "_hit", sizes[HB.HIT_KEY], "Non-Color", (0.0, 0.0, 0.0, 1.0))
    mat, _bsdf, nodes = arms_material(images)
    for ob in lows:
        ob.data.materials.clear()
        ob.data.materials.append(mat)
    bsdf_by_material, found = {}, None
    for material in master.data.materials:
        bsdf, discovered = HB.discover_channels(material)
        bsdf_by_material[material.name] = bsdf
        if found is None:
            found = discovered
    report["master_channels_discovered"] = HB.describe_discovery(found)
    node_for = {}
    timings = {}
    for key, source, _cs, _default, _fill in HB.CHANNELS:
        if key == "normal":
            continue
        for ob in lows:
            node_for[ob.name] = nodes[key]
        HB.rewire(master, found, source)
        mark = time.time()
        S4.bake_into(master, lows, node_for, "EMIT", extrusion=extrusion, ray=ray, margin=margin)
        timings[key] = round(time.time() - mark, 1)
    for ob in lows:
        node_for[ob.name] = nodes[HB.HIT_KEY]
    HB.rewire(master, found, HB.HIT_KEY)
    mark = time.time()
    S4.bake_into(master, lows, node_for, "EMIT", extrusion=extrusion, ray=ray, margin=margin)
    timings[HB.HIT_KEY] = round(time.time() - mark, 1)
    HB.restore(master, bsdf_by_material)
    for ob in lows:
        node_for[ob.name] = nodes["normal"]
    mark = time.time()
    S4.bake_into(master, lows, node_for, "NORMAL", extrusion=extrusion, ray=ray, margin=margin)
    timings["normal"] = round(time.time() - mark, 1)
    report["bake_seconds"] = timings

    hit_array = S4.image_to_array(images[HB.HIT_KEY])
    hit_mask = hit_array[..., 0] > 0.5
    covered = int(hit_mask.sum())
    report["hit_mask"] = {"size": sizes[HB.HIT_KEY], "texels_total": int(hit_mask.size), "texels_hit": covered,
                          "coverage_percent": round(100.0 * covered / hit_mask.size, 4),
                          "uv_coverage_percent_for_comparison": after["coverage_percent"]}
    if covered == 0:
        report["refusals"].append("the hit mask is empty: not one ray reached the master")
    texture_dir = out_dir / "textures"
    texture_dir.mkdir(parents=True, exist_ok=True)
    channel_stats = {}
    for key, _src, _cs, _default, fill in HB.CHANNELS:
        array = S4.image_to_array(images[key])
        mask = hit_mask
        if array.shape[:2] != hit_mask.shape:
            step_y = hit_mask.shape[0] // array.shape[0]
            step_x = hit_mask.shape[1] // array.shape[1]
            mask = hit_mask[::step_y, ::step_x][:array.shape[0], :array.shape[1]]
        if key == "normal":
            fallback = np.array(fill, dtype=np.float32)[:array.shape[2]]
        else:
            fallback = (np.median(array[mask], axis=0) if mask.any()
                        else np.array(fill, dtype=np.float32)).astype(np.float32)
        grown, reached = S4.fill_unbaked(array, mask, fallback)
        S4.array_to_image(images[key], grown)
        channel_stats[key] = {"size": sizes[key], "texels_hit": int(mask.sum()),
                              "texels_after_dilation": int(reached.sum()),
                              "fallback": [round(float(c), 6) for c in np.atleast_1d(fallback)],
                              # named for the arms: the FBX sidecar is one flat folder, and a
                              # "basecolor.png" here would overwrite the hand's (found 2.7.4)
                              "png": S4.save_image(images[key], str(texture_dir / ("arms_" + key + ".png")))}
    report["channels"] = channel_stats
    report["hit_mask"]["png"] = S4.save_image(images[HB.HIT_KEY], str(texture_dir / "arms_hit_mask.png"))
    report["texture_memory_estimate_mb"] = round(HB.texture_memory_mb([
        (sizes["basecolor"], 0.5), (sizes["normal"], 1.0), (sizes["roughness"], 0.5), (sizes["metallic"], 0.5)]), 3)
    # the hit image is evidence, not a channel: drop its node so nothing exports it
    mat.node_tree.nodes.remove(nodes[HB.HIT_KEY])
    bpy.data.objects.remove(master, do_unlink=True)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for im in list(bpy.data.images):
        if im.users == 0 and not im.name.startswith(MATERIAL):
            bpy.data.images.remove(im)
    report["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "arm_bake.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    report["output"] = stage_report.output_record(out_blend)
    report["stage_report"] = str(stage_report.write_stage_report(
        out_blend, stage=STAGE,
        extra={"schema": SCHEMA, "retopo": report["retopo"], "master": report["master"],
               "material": MATERIAL, "hit_mask": report["hit_mask"], "channels": report["channels"],
               "uv_pack": report["uv_pack"]}))
    (out_dir / "arm_bake.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({"hit_mask": report["hit_mask"], "uv_pack": report["uv_pack"],
                      "bake_seconds": timings}, indent=1, sort_keys=True, default=float))
    print("<<<ARM_BAKE_OK>>>")


if __name__ == "__main__":
    main()
