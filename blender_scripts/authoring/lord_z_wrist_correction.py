"""Match the replacement hand's skin to Lord Z's forearm, and fill the wrist.

Gary reviewed the 0.4.2 left-hand board and returned two corrections and
one approval. The approval is load-bearing: the hand's geometry, its five
digits, its palm, its proportions and its scale are ACCEPTED, and so is
the preserved 0.4.0 body. Nothing here may touch either.

    1. COLOUR. The hand reads as a brighter, more saturated purple than
       the forearm beside it. It does, measurably: on the assembled
       0.4.1 candidate the hand's skin averages [0.4498, 0.2345, 0.4709]
       where the body's wrist skin averages [0.3560, 0.2538, 0.3691] --
       +26% red, +28% blue, -8% green. That is a material defect, not a
       sculpting one, and it is corrected in the HAND's texture alone.

    2. THE WRIST. The transition is slightly pinched. The candidate's
       arm narrows from 52.5 mm at the cut to 38.9 mm at the weld and
       then flares back past 52 mm within twelve millimetres. The narrow
       section is widened a little, tapering to EXACTLY ZERO at the cut,
       so the preserved forearm cannot move.

WHY A GAIN AND NOT A DISTRIBUTION MATCH. The body's wrist skin varies
more than twice as much as the hand's (std 0.083/0.079/0.051 against
0.037/0.027/0.033). Matching the standard deviation as well would
multiply the hand's own creases and nail edges by more than two -- which
is not "match the colour", it is "invent contrast". The mean is matched,
in LINEAR light, because that is what a renderer integrates; the contrast
is left exactly as baked and the residual is reported rather than hidden.

WHY LINEAR. `image.pixels` hands back the stored sRGB-ENCODED values for
an 8-bit PNG -- 0.345098 is literally 88/255 -- so a gain applied to the
buffer as it stands would be a gain on the encoding, not on the light.
Every statistic and every gain below is computed after decoding, and the
result is re-encoded before it is written.

WHY THE FLARE IS A BUMP AND NOT A SCALE. Gary asked for "a little wider,
not much ... not a thick cuff, bulge, hard ring or visible step". A bump
that is zero at the cut, peaks at the MEASURED narrowest station and
returns to zero before the palm adds width where the profile is thin and
nowhere else. It is refused if it ever makes the wrist wider than the cut
it hangs from, because that is the bulge by definition.

    blender -b --factory-startup --python \
        blender_scripts/authoring/lord_z/wrist_correction.py -- \
        --subject <attached.blend> --connector <connector.json> \
        --out <dir> [--flare 0.08] [--peak_mm 46] [--end_mm 72]

Prints WRIST_CORRECTION_OK. Blender exits 0 on an uncaught exception, so
grep for the sentinel and never for the exit code.
"""
import json
import os
import sys
import time
from collections import deque

import numpy as np

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from factory.connector.mesh import Mesh            # noqa: E402
from blender_scripts.authoring import stage_report  # noqa: E402

TAG = "af_part_origin"
RADIUS_MAX = 0.140           # m, generous: the hand is wider than the wrist
BODY_BAND_MM = (-6.0, 44.0)  # the forearm's own paint, continued past the cut
GAIN_BOUNDS = (0.5, 2.0)     # outside this it is a repaint, not a match
MEAN_TOLERANCE = 0.002       # linear; the self-check on the applied gain
CLIP_FRACTION = 0.001        # of covered texels allowed to clamp


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92,
                    1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _smoothstep(edge0, edge1, x):
    if edge0 == edge1:
        return 0.0
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _image_behind(socket, seen=None):
    """The image a BSDF socket reads, which channel of it, and its node.

    The body wires Roughness straight to its own greyscale map; the hand
    wires it through a Separate Color, because a glTF metallic-roughness
    texture packs both in one image. Walking backwards from the socket
    answers both layouts without either being assumed.

    The NODE comes back too, because a corrected map is installed as a
    NEW datablock rather than written over the existing one. The hand's
    maps arrived packed with an empty filepath, and on those `save()`
    reports `Image "" not available. Keeping packed image` and leaves the
    edit in the buffer only -- which is how a colour correction can
    measure itself as applied and render as though nothing happened.
    """
    seen = seen if seen is not None else set()
    for link in socket.links:
        node = link.from_node
        if node.name in seen:
            continue
        seen.add(node.name)
        if node.bl_idname == "ShaderNodeTexImage" and node.image:
            return node.image, None, node
        channel = None
        if node.bl_idname == "ShaderNodeSeparateColor":
            channel = {"Red": 0, "Green": 1,
                       "Blue": 2}.get(link.from_socket.name)
        for candidate in node.inputs:
            found = _image_behind(candidate, seen)
            if found[0] is not None:
                return (found[0],
                        (channel if found[1] is None else found[1]),
                        found[2])
    return None, None, None


def _install(node, image, pixels, path, colourspace):
    """Put `pixels` on disk at `path` and wire a fresh datablock to `node`.

    Writing a new image rather than editing the old one is deliberate:
    it is the only version of this that can be checked afterwards, since
    the check re-reads whatever the node now points at.
    """
    h, w = pixels.shape[0], pixels.shape[1]
    fresh = bpy.data.images.new(image.name + "_corrected", width=w, height=h,
                                alpha=True, float_buffer=False)
    fresh.colorspace_settings.name = colourspace
    fresh.pixels.foreach_set(pixels.reshape(-1))
    fresh.update()
    fresh.filepath_raw = path
    fresh.file_format = "PNG"
    fresh.save()
    fresh.filepath = path
    fresh.pack()
    node.image = fresh
    return fresh


def _pixels(image):
    w, h = image.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    return buf.reshape(h, w, 4), w, h


def _limb(points, adj, origin, axis):
    """The arm hanging off one cut, reached THROUGH THE SURFACE.

    A station on an infinite plane also names the hip; connectivity is
    what makes the population an arm. Returned as (station, radius,
    limb) so the same derivation answers for the side being corrected
    and for the side it is being compared against.
    """
    station = np.array([float((p - origin) @ axis) for p in points])
    radius = np.array([
        float(((p - origin) - float((p - origin) @ axis) * axis).length)
        for p in points])
    seeds = [i for i in range(len(points))
             if abs(station[i]) < 0.004 and radius[i] < RADIUS_MAX]
    if not seeds:
        raise SystemExit("no vertex sits on the cut plane within 4 mm of it")
    limb, queue = set(seeds), deque(seeds)
    while queue:
        i = queue.popleft()
        for j in adj.get(i, ()):
            if j in limb or radius[j] >= RADIUS_MAX:
                continue
            if not (-0.090 <= station[j] < 0.150):
                continue
            limb.add(j)
            queue.append(j)
    return station, radius, limb


def main() -> int:
    started = time.time()
    args = _args()
    subject = args["subject"]
    out_dir = os.path.abspath(args["out"])
    flare = float(args.get("flare", 0.08))
    peak_mm = float(args.get("peak_mm", 46.0))
    end_mm = float(args.get("end_mm", 72.0))
    colour_mode = args.get("colour", "match")
    if colour_mode not in ("match", "inherit"):
        raise SystemExit("--colour is 'match' (measure this arm and repaint "
                         "the hand) or 'inherit' (keep the paint the hand "
                         "already carries and prove it still reads as skin "
                         "here), not %r" % colour_mode)
    peer = args.get("peer_connector")
    if colour_mode == "inherit" and not peer:
        raise SystemExit("--colour inherit needs --peer_connector: the claim "
                         "is that the inherited paint sits no further from "
                         "this arm than the body's own two arms sit from each "
                         "other, and that is a measurement, not an opinion")
    os.makedirs(os.path.join(out_dir, "textures"), exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=subject, load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    if body is None:
        raise SystemExit("the subject carries no Beeruz_Body mesh")
    mesh = body.data
    uv = (next((layer for layer in mesh.uv_layers if layer.active_render),
               mesh.uv_layers[0])).data

    with open(args["connector"]) as fh:
        connector = json.load(fh)
    origin = Vector(connector["frame"]["origin"])
    axis = Vector(connector["frame"]["normal"]).normalized()

    tag = mesh.attributes.get(TAG)
    if tag is None:
        raise SystemExit(
            "the subject carries no %r attribute, so which vertices are the "
            "replacement and which are the preserved body is not known. "
            "Membership is carried, never inferred" % TAG)
    tags = np.empty(len(mesh.vertices), dtype=np.float32)
    tag.data.foreach_get("value", tags)

    report = {"schema": "af-wrist-correction/1",
              "subject": subject.replace("\\", "/"),
              "connector": args["connector"].replace("\\", "/"),
              "blender": bpy.app.version_string,
              "parameters": {"flare": flare, "peak_mm": peak_mm,
                             "end_mm": end_mm, "colour": colour_mode},
              "refusals": []}

    # ------------------------------------------------------------------
    # 1. THE TWO SKINS, measured on the surface the render reads.
    # ------------------------------------------------------------------
    maps = {}
    for index, slot in enumerate(body.material_slots):
        material = slot.material
        if material is None or material.node_tree is None:
            continue
        bsdf = next((n for n in material.node_tree.nodes
                     if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is None:
            continue
        entry = {"material": material.name}
        for role in ("Base Color", "Roughness"):
            image, channel, node = _image_behind(bsdf.inputs[role])
            if image is None:
                continue
            entry[role] = {"image": image, "channel": channel, "node": node,
                           "colourspace": image.colorspace_settings.name}
        maps[index] = entry

    if 0 not in maps or 1 not in maps:
        raise SystemExit("the body does not carry two textured materials")

    cache = {}

    def sample(slot, role, u, v):
        spec = maps[slot].get(role)
        if spec is None:
            return None
        key = spec["image"].name
        if key not in cache:
            cache[key] = _pixels(spec["image"])
        px, w, h = cache[key]
        x = int(min(max((u % 1.0) * w, 0.0), w - 1))
        y = int(min(max((v % 1.0) * h, 0.0), h - 1))
        value = px[y, x, :3]
        return value if spec["channel"] is None else value[spec["channel"]]

    points = [body.matrix_world @ v.co for v in mesh.vertices]
    adj = {}
    for edge in mesh.edges:
        a, b = edge.vertices
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    station, radius, limb = _limb(points, adj, origin, axis)

    skins = {"body_wrist": {"Base Color": [], "Roughness": []},
             "hand": {"Base Color": [], "Roughness": []}}
    for poly in mesh.polygons:
        if not all(i in limb for i in poly.vertices):
            continue
        centre = sum((points[i] for i in poly.vertices),
                     Vector((0.0, 0.0, 0.0))) / len(poly.vertices)
        s = float((centre - origin) @ axis) * 1000.0
        slot = poly.material_index
        if slot == 0 and BODY_BAND_MM[0] <= s <= BODY_BAND_MM[1]:
            key = "body_wrist"
        elif slot == 1:
            key = "hand"
        else:
            continue
        for loop_index in poly.loop_indices:
            u, v = uv[loop_index].uv
            for role in ("Base Color", "Roughness"):
                value = sample(slot, role, u, v)
                if value is not None:
                    skins[key][role].append(value)

    measured = {}
    for key, roles in skins.items():
        measured[key] = {}
        for role, values in roles.items():
            if not values:
                continue
            arr = np.asarray(values, dtype=np.float64)
            entry = {"n": int(arr.shape[0])}
            if role == "Base Color":
                lin = _to_linear(arr)
                entry["encoded_mean"] = [round(float(x), 6)
                                         for x in arr.mean(axis=0)]
                entry["encoded_std"] = [round(float(x), 6)
                                        for x in arr.std(axis=0)]
                entry["linear_mean"] = [round(float(x), 8)
                                        for x in lin.mean(axis=0)]
                entry["linear_std"] = [round(float(x), 8)
                                       for x in lin.std(axis=0)]
            else:
                entry["mean"] = round(float(arr.mean()), 6)
                entry["std"] = round(float(arr.std()), 6)
            measured[key][role] = entry
    report["measured_before"] = measured

    for key in ("body_wrist", "hand"):
        if not measured[key].get("Base Color", {}).get("n"):
            raise SystemExit(
                "the %s skin population is empty, so the colours were never "
                "compared. An empty comparison set is not a match, it is a "
                "comparison that never happened" % key)

    target = np.asarray(measured["body_wrist"]["Base Color"]["linear_mean"])
    source = np.asarray(measured["hand"]["Base Color"]["linear_mean"])
    gain = target / source
    report["colour_gain"] = {
        "linear_per_channel": [round(float(g), 8) for g in gain],
        "target_linear_mean": [round(float(x), 8) for x in target],
        "source_linear_mean": [round(float(x), 8) for x in source],
        "derived_from": ("the body's own skin between %g and %g mm of the "
                         "cut -- the forearm's paint continued across it"
                         % BODY_BAND_MM),
        "contrast_left_alone": {
            "body_linear_std":
                measured["body_wrist"]["Base Color"]["linear_std"],
            "hand_linear_std": measured["hand"]["Base Color"]["linear_std"]},
    }
    if any(not (GAIN_BOUNDS[0] <= g <= GAIN_BOUNDS[1]) for g in gain):
        report["refusals"].append(
            "a channel gain of %s is outside %s: that is not matching a skin "
            "to its neighbour, it is repainting the hand"
            % ([round(float(g), 4) for g in gain], list(GAIN_BOUNDS)))

    tolerance = np.full(3, MEAN_TOLERANCE)
    if colour_mode == "match":
        # ------------------------------------------------------------------
        # 2. APPLY IT TO THE HAND'S BASE COLOUR, decoded and re-encoded.
        # ------------------------------------------------------------------
        spec = maps[1]["Base Color"]
        px, w, h = _pixels(spec["image"])
        rgb = _to_linear(px[..., :3].astype(np.float64))
        corrected = rgb * gain.reshape(1, 1, 3)
        clipped = int((corrected > 1.0).sum())
        px[..., :3] = _to_srgb(np.clip(corrected, 0.0, 1.0)).astype(np.float32)
        basecolor_path = os.path.join(out_dir, "textures", "basecolor.png")
        spec["image"] = _install(spec["node"], spec["image"], px, basecolor_path,
                                 spec["colourspace"])
        report["basecolor"] = {
            "image": spec["image"].name,
            "size": [w, h],
            "path": basecolor_path.replace("\\", "/"),
            "texels": w * h,
            "texels_clipped_to_one": clipped,
        }
        if clipped > CLIP_FRACTION * w * h:
            report["refusals"].append(
                "%d of %d texels clipped at white applying the gain: a match that "
                "saturates the highlights has thrown away the detail it was told "
                "to preserve" % (clipped, w * h))

        # ROUGHNESS, as an OFFSET. A gain on a quantity that already sits near
        # one compresses or blows past the top of its range; a shift moves the
        # mean and leaves the variation intact, which is the same choice made
        # for colour and for the same reason.
        rough_before = measured["hand"].get("Roughness", {}).get("mean")
        rough_target = measured["body_wrist"].get("Roughness", {}).get("mean")
        report["roughness"] = {"hand_mean_before": rough_before,
                               "body_mean": rough_target}
        if rough_before is not None and rough_target is not None:
            rspec = maps[1]["Roughness"]
            shift = rough_target - rough_before
            rpx, rw, rh = _pixels(rspec["image"])
            channel = rspec["channel"]
            if channel is None:
                rpx[..., :3] = np.clip(rpx[..., :3] + shift, 0.0, 1.0)
            else:
                rpx[..., channel] = np.clip(rpx[..., channel] + shift, 0.0, 1.0)
            rough_path = os.path.join(out_dir, "textures",
                                      "metallic_roughness.png")
            rspec["image"] = _install(rspec["node"], rspec["image"], rpx,
                                      rough_path, rspec["colourspace"])
            report["roughness"].update({
                "shift": round(float(shift), 6),
                "image": rspec["image"].name,
                "channel": channel,
                "size": [rw, rh],
                "path": rough_path.replace("\\", "/")})
    else:
        # INHERIT. The hand already wears the corrected bake Gary
        # approved on the other side, and both hands unwrap into one
        # atlas, so repainting for this arm would repaint the approved
        # hand too -- one texture cannot hold two values. What can be
        # proved instead is that the paint it carries is no further from
        # THIS arm than the body's own two arms are from each other.
        with open(peer) as fh:
            peer_connector = json.load(fh)
        peer_origin = Vector(peer_connector["frame"]["origin"])
        peer_axis = Vector(peer_connector["frame"]["normal"]).normalized()
        peer_station, _, peer_limb = _limb(points, adj, peer_origin, peer_axis)
        peer_values = []
        for poly in mesh.polygons:
            if poly.material_index != 0:
                continue
            if not all(i in peer_limb for i in poly.vertices):
                continue
            centre = sum((points[i] for i in poly.vertices),
                         Vector((0.0, 0.0, 0.0))) / len(poly.vertices)
            s_mm = float((centre - peer_origin) @ peer_axis) * 1000.0
            if not BODY_BAND_MM[0] <= s_mm <= BODY_BAND_MM[1]:
                continue
            for loop_index in poly.loop_indices:
                u, v = uv[loop_index].uv
                value = sample(0, "Base Color", u, v)
                if value is not None:
                    peer_values.append(value)
        if not peer_values:
            raise SystemExit(
                "the peer arm's skin population is empty, so the bound this "
                "mode rests on was never measured")
        peer_arr = np.asarray(peer_values, dtype=np.float64)
        peer_mean = _to_linear(peer_arr).mean(axis=0)
        inter_arm = np.abs(peer_mean - target)
        # The bound is the body's own arm-to-arm difference PLUS the
        # allowance a matched hand gets anyway. Not the delta alone: the
        # inherited mean is itself a sample, taken over this hand's face
        # population rather than the approved hand's, and the two
        # populations do not weight the atlas identically. Pinning the
        # bound to the bare delta would refuse that sampling difference
        # as though it were a repaint. It still refuses a repaint -- the
        # source bake sits ~0.058 out, an order past this.
        tolerance = np.maximum(tolerance, inter_arm + MEAN_TOLERANCE)
        report["inherited"] = {
            "peer_connector": peer.replace("\\", "/"),
            "peer_arm_linear_mean": [round(float(x), 8) for x in peer_mean],
            "this_arm_linear_mean": [round(float(x), 8) for x in target],
            "body_inter_arm_delta": [round(float(x), 8) for x in inter_arm],
            "peer_corners": int(peer_arr.shape[0]),
            "tolerance_used": [round(float(x), 8) for x in tolerance],
            "tolerance_is": ("the body's own inter-arm delta plus the %g a "
                             "matched hand is allowed" % MEAN_TOLERANCE),
            "gain_not_applied": report["colour_gain"]["linear_per_channel"],
            "why": ("both hands read one atlas, so this hand wears the bake "
                    "approved on the other side. The body's own two arms "
                    "differ by the delta above; a shared texture cannot sit "
                    "on both, and the tolerance is that measured difference "
                    "rather than a chosen number"),
        }
        report["basecolor"] = {"written": False,
                               "image": maps[1]["Base Color"]["image"].name}
        report["roughness"] = {
            "written": False,
            "hand_mean_before":
                measured["hand"].get("Roughness", {}).get("mean"),
            "body_mean":
                measured["body_wrist"].get("Roughness", {}).get("mean")}

    # ------------------------------------------------------------------
    # 3. THE FLARE. Zero at the cut, peaked at the measured minimum.
    # ------------------------------------------------------------------
    before_co = [Vector(v.co) for v in mesh.vertices]
    band = [i for i in limb
            if 0.0 < station[i] < end_mm / 1000.0 and tags[i] > 0.5]
    if not band:
        raise SystemExit("no replacement vertex lies between the cut and %g mm"
                         % end_mm)

    # The centreline, fitted linearly across the band, so the widening is
    # radial about the limb and not about a plane normal it drifts off.
    stations_b = np.array([station[i] for i in band])
    offsets = np.array([[float(c) for c in
                         ((points[i] - origin) - float(station[i]) * axis)]
                        for i in band])
    fit = np.polyfit(stations_b, offsets, 1)     # (2, 3)
    report["centreline"] = {
        "slope": [round(float(x), 8) for x in fit[0]],
        "intercept_mm": [round(float(x) * 1000.0, 4) for x in fit[1]],
        "offaxis_at_peak_mm": round(float(np.linalg.norm(
            fit[0] * (peak_mm / 1000.0) + fit[1])) * 1000.0, 4),
    }

    seam_radius = float(np.percentile(
        [radius[i] for i in limb if abs(station[i]) < 0.004], 95))
    inverse = body.matrix_world.inverted()
    mesh_co_before = {i: mesh.vertices[i].co.copy() for i in band}
    moved = {}
    for i in band:
        s = float(station[i]) * 1000.0
        w_s = (_smoothstep(0.0, peak_mm, s) if s <= peak_mm
               else _smoothstep(end_mm, peak_mm, s))
        g = 1.0 + flare * w_s
        if g <= 1.0 + 1e-12:
            continue
        centre = origin + float(station[i]) * axis + Vector(
            [float(x) for x in fit[0] * float(station[i]) + fit[1]])
        moved[i] = inverse @ (centre + (points[i] - centre) * g)
    for i, local in moved.items():
        mesh.vertices[i].co = local
    # THE SHAPE KEYS MOVE WITH THE COORDINATES. Blender evaluates and
    # exports the Basis key, not `vertices.co`; a coordinate-only write
    # left the Right hand with two shapes 3.1 mm apart from 0.4.7 to
    # 0.9.7, and every export in between carried the UNCORRECTED wrist
    # while the digests compared the corrected one (found 2026-09-15,
    # FINDINGS section 17.9). Every key block gets the same delta.
    if mesh.shape_keys:
        for block in mesh.shape_keys.key_blocks:
            for i, local in moved.items():
                block.data[i].co = block.data[i].co + (local - mesh_co_before[i])
    mesh.update()

    after_points = [body.matrix_world @ v.co for v in mesh.vertices]
    after_radius = np.array([
        float(((p - origin) - float((p - origin) @ axis) * axis).length)
        for p in after_points])

    # THE PROFILE, station by station, is what "not a bulge" is a claim
    # about. The first version of this test compared the widest vertex
    # anywhere in the band against the cut and refused -- but the far end
    # of the band is the PALM, which is wider than the wrist and was
    # wider before the flare touched anything. A shape check has to be
    # made where the shape is, not over a bag of vertices.
    profile = []
    for low in range(-20, 121, 4):
        member = [i for i in limb
                  if low / 1000.0 <= station[i] < (low + 4) / 1000.0]
        if len(member) < 8:
            continue
        b95 = float(np.percentile([radius[i] for i in member], 95))
        a95 = float(np.percentile([after_radius[i] for i in member], 95))
        profile.append({"station_mm": low,
                        "n": len(member),
                        "p95_before_mm": round(b95 * 1000.0, 4),
                        "p95_after_mm": round(a95 * 1000.0, 4),
                        "gain": round(a95 / b95, 6) if b95 else None})
    report["flare"] = {
        "vertices_moved": len(moved),
        "vertices_in_band": len(band),
        "seam_radius_p95_mm": round(seam_radius * 1000.0, 4),
        "max_displacement_mm": round(max(
            (float((after_points[i] - points[i]).length) * 1000.0
             for i in moved), default=0.0), 4),
        "narrowest_before_mm": round(min(
            (r["p95_before_mm"] for r in profile
             if 0 <= r["station_mm"] <= end_mm), default=0.0), 4),
        "narrowest_after_mm": round(min(
            (r["p95_after_mm"] for r in profile
             if 0 <= r["station_mm"] <= end_mm), default=0.0), 4),
        "profile": profile,
    }
    pushed_past = [r for r in profile
                   if r["p95_before_mm"] <= seam_radius * 1000.0
                   and r["p95_after_mm"] > seam_radius * 1000.0]
    if pushed_past:
        report["refusals"].append(
            "the flare pushed station(s) %s past the cut they hang from "
            "(%.3f mm): a section that was narrower than the wrist and is now "
            "wider than it is the bulge Gary ruled out"
            % ([r["station_mm"] for r in pushed_past], seam_radius * 1000.0))
    steps = [r for r in profile if r["gain"] is not None and r["gain"] > 1.0
             + flare * 1.02]
    if steps:
        report["refusals"].append(
            "station(s) %s widened by more than the %g asked for: the flare "
            "is not the profile it was specified as"
            % ([r["station_mm"] for r in steps], flare))

    # ------------------------------------------------------------------
    # 4. WHAT MUST NOT HAVE MOVED.
    # ------------------------------------------------------------------
    kept = [i for i in range(len(mesh.vertices)) if tags[i] <= 0.5]
    worst, worst_at = 0.0, None
    for i in kept:
        d = (Vector(mesh.vertices[i].co) - before_co[i]).length
        if d > worst:
            worst, worst_at = d, i
    report["preservation"] = {
        "kept_vertices": len(kept),
        "worst_movement_mm": round(worst * 1000.0, 9),
        "worst_at_vertex": worst_at,
    }
    if not kept:
        report["refusals"].append(
            "not one vertex is tagged as preserved body, so the preservation "
            "probe compared nothing. A drift measured against nothing reports "
            "zero")
    elif worst > 0.0:
        report["refusals"].append(
            "a preserved body vertex moved %.9f mm. Everything outside the "
            "wrist mask is frozen" % (worst * 1000.0))

    ring = [i for i in limb if abs(station[i]) < 1e-6]
    seam_moved = max((float((Vector(mesh.vertices[i].co) - before_co[i]).length)
                      for i in ring), default=0.0)
    report["seam_ring"] = {"vertices": len(ring),
                           "worst_movement_mm": round(seam_moved * 1000.0, 9)}

    proof = Mesh([tuple(v.co) for v in mesh.vertices],
                 [tuple(p.vertices) for p in mesh.polygons]).measure()
    report["topology_after"] = proof
    if proof["shells"] != 1 or proof["boundary_edges"]:
        report["refusals"].append(
            "after the flare the body is %d shells with %d boundary edges: "
            "the widening tore the weld open"
            % (proof["shells"], proof["boundary_edges"]))

    # ------------------------------------------------------------------
    # 5. DID THE CORRECTION DO WHAT IT SAYS? Re-measure, do not assume.
    # ------------------------------------------------------------------
    cache.clear()
    after = []
    for poly in mesh.polygons:
        if poly.material_index != 1 or not all(i in limb
                                               for i in poly.vertices):
            continue
        for loop_index in poly.loop_indices:
            u, v = uv[loop_index].uv
            value = sample(1, "Base Color", u, v)
            if value is not None:
                after.append(value)
    arr = np.asarray(after, dtype=np.float64)
    if not arr.size:
        report["refusals"].append(
            "the corrected hand was re-sampled at zero corners, so the "
            "correction was never verified")
        residual = None
    else:
        lin = _to_linear(arr)
        residual = np.abs(lin.mean(axis=0) - target)
        report["measured_after"] = {
            "hand": {"n": int(arr.shape[0]),
                     "encoded_mean": [round(float(x), 6)
                                      for x in arr.mean(axis=0)],
                     "linear_mean": [round(float(x), 8)
                                     for x in lin.mean(axis=0)],
                     "linear_std": [round(float(x), 8)
                                    for x in lin.std(axis=0)]},
            "residual_vs_body_linear": [round(float(x), 8) for x in residual],
        }
        report["measured_after"]["tolerance"] = [round(float(x), 8)
                                                for x in tolerance]
        if bool((residual > tolerance).any()):
            report["refusals"].append(
                "the hand's mean sits %s from this arm's against a tolerance "
                "of %s: %s"
                % ([round(float(x), 5) for x in residual],
                   [round(float(x), 5) for x in tolerance],
                   "the transform did not land" if colour_mode == "match"
                   else "the inherited paint does not read as this arm's skin"))

    out_blend = os.path.join(out_dir, "corrected.blend")
    report["output"] = {"blend": out_blend.replace("\\", "/")}
    report["duration_seconds"] = round(time.time() - started, 3)
    with open(os.path.join(out_dir, "correction.json"), "w",
              newline="\n") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)

    if report["refusals"]:
        raise SystemExit("the correction is refused: "
                         + "; ".join(report["refusals"]))

    bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=False)
    report["stage_report"] = str(stage_report.write_stage_report(
        out_blend, stage="lord_z_wrist_correction"))
    report["output"].update(stage_report.output_record(out_blend))
    with open(os.path.join(out_dir, "correction.json"), "w",
              newline="\n") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print(json.dumps({
        "colour_gain": report["colour_gain"]["linear_per_channel"],
        "residual": report["measured_after"]["residual_vs_body_linear"],
        "roughness_shift": report["roughness"].get("shift"),
        "colour": colour_mode,
        "flare": report["flare"],
        "preservation_mm": report["preservation"]["worst_movement_mm"],
        "topology": proof,
    }, indent=2, sort_keys=True))
    print("WRIST_CORRECTION_OK")
    return 0


if __name__ == "__main__":
    main()
