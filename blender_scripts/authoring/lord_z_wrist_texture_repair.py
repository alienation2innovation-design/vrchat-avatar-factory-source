"""RE-BAKE THE WRIST SKIN THAT WEARS THE WRONG TEXTURE: the hand stub's 0.4.0 atlas and the uncovered cuff copy.

Gary (2026-09-15, after 4.7): "Fix the remaining exposed forearm UV /
black-sliver defect rather than merely covering it with the cuff."

WHAT THE DEFECT IS (measured, FINDINGS section 22). Two bands of the
forearm skin beside each wrist wear texture that is not the skin's:

  A. THE HAND STUB. From the wrist seam to about +42 mm the mesh is the
     0.4.0 body's forearm end, kept when hand4-a was integrated: 32 +
     ~300 faces per side on `LB_Beeruz_Body`, the 4096 body atlas, whose
     UV patch there is the blocky island the master pointer has carried
     as `forearm_uv_island_texture_beside_the_new_hand` since 0.8.1. The
     hand's own material (`LB_Beeruz_Hands`) begins at +42.
  B. THE UNCOVERED CUFF COPY. Under each cuff the body is the 2.5.3
     reconstruction of the cuff's own surface, BAKED WITH THE CUFF'S
     TEXTURE -- gold hems, black cloth, runes. `lord_z_cuff_placement`
     moves the cuff distally and lofts the skin it uncovers; that skin
     is still gold and black. The placement report names the faces.

WHAT THIS STAGE DOES, per side, on the body only, no vertex moved:
  1. keeps band B's own UV island (it is contiguous with the forearm's)
     and re-bakes its texels IN PLACE; gives band A -- which owns nothing
     in this atlas, and the atlas is 92 % occupied -- a cylindrical UV
     island (angle about the cuff's forearm axis by station, the cut at
     the back of the arm) in NEW ROWS: every arm image grows by
     --extra-rows, its content kept pixel for pixel at the bottom and
     every existing arm and garment UV scaled to keep landing on it;
  2. bakes the four channels selected-to-active from the exact Meshy
     master, as the 2.5.5 arm bake did (emission for colour /
     roughness / metallic, tangent-space normal, and a white hit mask):
     band A from the master as it is -- the master's own wrist and hand
     skin lies there; band B from the master's forearm skin FOLDED over
     the uncovered zone: the strip of --source-reach-mm just proximal of
     the plane at the band's own proximal end less --mirror-margin-mm,
     reflected through that plane for the band's first reach, then laid
     down again by translation for the next, and so on, alternating, so
     the texture is continuous at every fold and no station of the band
     samples farther up the master than one reach. That is a clone, and
     it is recorded as one: no skin exists on the master under its own
     cuff. The reach is bounded because an unbounded reflection reached
     the elbow: the first 4.9 bake mirrored the whole master and the
     band's distal half read the Meshy Left olecranon's shadow (56 to 114
     mm past the plane), 25 dark faces on the back of the forearm;
  3. composites the baked rectangles (hit texels grown into the rest of
     the rectangle) into copies of the current `arms_*` images, saves
     them beside this stage and points `LB_Beeruz_Arms` at them;
  4. assigns `LB_Beeruz_Arms` to the band faces and writes their UVs.

THE CAGE STARTS OUTSIDE THE SOURCE. Selected-to-active casts each ray
from the cage inward, and the 2.5.5 bake's 2 mm cage found nothing here:
the hand stub is 16 mm narrower than the Meshy wrist it must sample and
the mirrored forearm stands up to 14 mm outside the lofted skin. So the
cage extrudes 20 mm and the ray reaches 40 (measured 4.8.1: 32 % of the
stub's texels hit at 2 mm, none of the uncovered band's).

The bake target is a DUPLICATE of the body whose other faces are
parked outside the image, so no ray writes anywhere but the bands and
no real texture is ever the bake target. Coordinates, weights, bones,
hands, garments: untouched and proven so; only the body's UV layer,
material indices and the four arm images change.

    python -m tools.lb_qa lord_z_wrist_texture_repair -- --subject <rigged.blend> --out <dir>
        --placement <cuff_placement.json> --connectors <arm-connectors.json>
        --master <lord-beeruz-0.1.0-meshy-master.blend> --centreline <source-arm-centreline.json>
        [--texels-per-mm 2.2] [--extrusion-mm 20] [--ray-mm 40] [--mirror-margin-mm 6]
        [--source-reach-mm 56] [--source-radius-mm 90] [--extra-rows 256]

It approves nothing; the matched wrist sheets are the measurement.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Matrix, Vector                     # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_wrist_texture_repair")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint  # noqa: E402
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder  # noqa: E402
from blender_scripts.authoring import lord_z_hand_bake as HB          # noqa: E402
from blender_scripts.authoring import lord_z_arm_bake as AB           # noqa: E402
from blender_scripts.authoring.lb_retopo import s4_uvbake as S4       # noqa: E402

SCHEMA = "af-wrist-texture-repair/1"
STAGE = "lord_z_wrist_texture_repair"
NEWLINE = chr(10)
ARM_MATERIAL = "LB_Beeruz_Arms"
BODY_MATERIAL = "LB_Beeruz_Body"
HAND_MATERIAL = "LB_Beeruz_Hands"
CHANNEL_SIZE = {"basecolor": 2048, "normal": 2048, "roughness": 1024, "metallic": 1024}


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


def occupancy(body, uv, mats, grid=2048):
    """Which texels the arm material's faces already claim (with a margin)."""
    occ = np.zeros((grid, grid), dtype=bool)
    for p in body.data.polygons:
        if mats[p.material_index] != ARM_MATERIAL:
            continue
        pts = np.array([uv[l].uv for l in p.loop_indices]) * grid
        x0, y0 = np.floor(pts.min(axis=0)).astype(int) - 2
        x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 2
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, grid), min(y1, grid)
        if x1 <= x0 or y1 <= y0:
            continue
        # conservative: the face's bounding box (the islands are dense; the
        # empty space this needs is far from any island)
        occ[y0:y1, x0:x1] = True
    return occ


def free_rectangle(occ, w, h, taken):
    """The lowest-left empty w x h rectangle not overlapping `taken`."""
    grid = occ.shape[0]
    blocked = occ.copy()
    for (x0, y0, x1, y1) in taken:
        blocked[y0:y1, x0:x1] = True
    integral = np.zeros((grid + 1, grid + 1), dtype=np.int64)
    integral[1:, 1:] = np.cumsum(np.cumsum(blocked, axis=0), axis=1)
    step = 4
    for y in range(0, grid - h, step):
        for x in range(0, grid - w, step):
            s = integral[y + h, x + w] - integral[y, x + w] - integral[y + h, x] + integral[y, x]
            if s == 0:
                return (x, y, x + w, y + h)
    return None


def main():
    t0 = time.time()
    a = _args()
    for k in ("subject", "out", "placement", "connectors", "master", "centreline"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    subject = Path(a["subject"]).resolve()
    out_dir = Path(a["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    placement = json.loads(Path(a["placement"]).read_text(encoding="utf-8"))
    connectors = json.loads(Path(a["connectors"]).read_text(encoding="utf-8"))
    centreline = json.loads(Path(a["centreline"]).read_text(encoding="utf-8"))
    master_path = Path(a["master"]).resolve()
    P = {"texels_per_mm": float(a.get("texels_per_mm", 2.2)), "extrusion_mm": float(a.get("extrusion_mm", 20.0)),
         "ray_mm": float(a.get("ray_mm", 40.0)), "mirror_margin_mm": float(a.get("mirror_margin_mm", 6.0)),
         "stub_reach_mm": float(a.get("stub_reach_mm", 70.0)), "margin_px": int(a.get("margin_px", 8)),
         "source_reach_mm": float(a.get("source_reach_mm", 56.0)), "source_radius_mm": float(a.get("source_radius_mm", 90.0)),
         "grow_iterations": int(a.get("grow_iterations", 48))}
    subject_sha = sha256_of(subject)
    offset_m = np.array(centreline["registration"]["offset_mm"], dtype=np.float64) / 1000.0
    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "parameters": P, "placement": {"path": a["placement"], "sha256": sha256_of(Path(a["placement"]))},
              "master": {"path": str(master_path), "sha256": sha256_of(master_path)},
              "registration_offset_mm": centreline["registration"]["offset_mm"], "bands": {}, "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get("Beeruz_Body")
    arm = bpy.data.objects.get("Beeruz_Armature")
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    report["gpu"] = S4.enable_gpu()
    me = body.data
    mats = [m.name if m else None for m in me.materials]
    if ARM_MATERIAL not in mats:
        _refuse("the body has no %s slot" % ARM_MATERIAL)
    arm_slot = mats.index(ARM_MATERIAL)
    uv = me.uv_layers.active.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    mw = np.array(body.matrix_world)
    world = co.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    polys = [tuple(p.vertices) for p in me.polygons]
    centroids = np.array([world[list(pg)].mean(axis=0) for pg in polys])

    # ---- the bands, their frames and where their texels go ------------------
    # THE ARMS ATLAS IS 92 % OCCUPIED (the four garments share it), so there is
    # no free rectangle for anything. The uncovered cuff copy keeps the UV
    # island it already owns -- it is contiguous with the forearm's, so the
    # re-bake is continuous with its neighbours by construction -- and its
    # texels are re-baked IN PLACE. The hand stub, which owns nothing in this
    # atlas, gets a strip of NEW rows: every arm image grows from H to
    # H + --extra-rows (content kept pixel for pixel at the bottom, every
    # existing arm and garment UV scaled by H / (H + extra) so it still lands
    # on the same texels), and the stub bands are laid out in the new rows.
    grid = CHANNEL_SIZE["basecolor"]
    W0, H0 = grid, grid
    extra = int(a.get("extra_rows", 256))
    H1 = H0 + extra
    v_scale = H0 / float(H1)
    bands = []
    strip_x = P["margin_px"]
    for side in ("Left", "Right"):
        frame = connectors["sides"][side]["wrist"]["frame"]
        seam = np.array(frame["origin_m"], dtype=float)
        axis = np.array(placement["sides"][side]["axis"], dtype=float)
        axis /= np.linalg.norm(axis)
        ref = np.cross(axis, [0.0, 0.0, 1.0])
        ref /= np.linalg.norm(ref)
        v_axis = np.cross(axis, ref)
        back = np.array([0.0, 1.0, 0.0])
        back = back - (back @ axis) * axis
        back /= np.linalg.norm(back)
        theta_cut = float(np.arctan2(back @ v_axis, back @ ref))
        near = np.linalg.norm(centroids - seam, axis=1) * scale_mm
        stub = [k for k, pg in enumerate(polys) if mats[me.polygons[k].material_index] == BODY_MATERIAL
                and near[k] < P["stub_reach_mm"]]
        uncovered = [k for k in placement["texture_repair"][side]["uncovered_cuff_copy_faces"]
                     if mats[me.polygons[k].material_index] == ARM_MATERIAL]
        # the mirror plane sits at the band's own proximal end: everything the
        # band samples then lies proximal of the Meshy cuff and its apron (the
        # first run mirrored about the Meshy cloth edge less 6 mm and stamped
        # the master's gold hem back onto the band's first 10 mm)
        zone_lo = float(placement["texture_repair"][side]["zone_station_mm"][0])
        mirror_station = None
        for label, faces, mirror in (("stub", stub, None), ("uncovered", uncovered, mirror_station)):
            if not faces:
                report["refusals"].append("%s %s band has no faces" % (side, label))
                continue
            verts = sorted({v for k in faces for v in polys[k]})
            rel = world[verts] - seam
            s = rel @ axis * scale_mm
            perp = rel - (rel @ axis)[:, None] * axis
            radius = np.linalg.norm(perp, axis=1) * scale_mm
            if label == "uncovered":
                mirror = float(s.min()) - P["mirror_margin_mm"]
            band = {"side": side, "label": label, "faces": faces, "verts": verts, "seam": seam, "axis": axis,
                    "ref": ref, "v_axis": v_axis, "theta_cut": theta_cut, "s_lo": float(s.min()), "s_hi": float(s.max()),
                    "mirror_station": mirror, "rect": None,
                    "record": {"faces": len(faces), "vertices": len(verts),
                               "station_mm": [round(float(s.min()), 1), round(float(s.max()), 1)],
                               "median_radius_mm": round(float(np.median(radius)), 1), "mirror_station_mm": mirror}}
            if label == "stub":
                circumference = 2.0 * np.pi * float(np.median(radius))
                length = float(s.max() - s.min())
                w_px = int(np.ceil(circumference * P["texels_per_mm"] * 1.06)) + 2 * P["margin_px"]
                h_px = int(np.ceil(length * P["texels_per_mm"])) + 2 * P["margin_px"]
                if h_px > extra or strip_x + w_px > W0:
                    report["refusals"].append("%s stub needs %dx%d px and the new strip has %dx%d left"
                                              % (side, w_px, h_px, W0 - strip_x, extra))
                    continue
                band["rect"] = (strip_x, H0, strip_x + w_px, H0 + h_px)
                band["record"]["rect_px"] = list(band["rect"])
                band["record"]["texels_per_mm"] = P["texels_per_mm"]
                strip_x += w_px + P["margin_px"]
            else:
                band["record"]["uv"] = "kept: re-baked in place on its own island"
            bands.append(band)
    if report["refusals"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "wrist_texture_repair.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
        _refuse("; ".join(report["refusals"]))

    # every existing arm-atlas UV (body arm faces and the four garments) rides down with the content
    arm_objects = [body] + [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Beeruz_Arm")]
    scaled_loops = 0
    for ob in arm_objects:
        layer = ob.data.uv_layers.active.data
        ob_mats = [m.name if m else None for m in ob.data.materials]
        for p in ob.data.polygons:
            if ob_mats[p.material_index] != ARM_MATERIAL:
                continue
            for l in p.loop_indices:
                u, v = layer[l].uv
                layer[l].uv = (u, v * v_scale)
                scaled_loops += 1
    report["atlas"] = {"before": [W0, H0], "after": [W0, H1], "v_scale": round(v_scale, 6),
                       "arm_loops_rescaled": scaled_loops}

    def band_uv(band, point):
        rel = point - band["seam"]
        s = float(rel @ band["axis"] * scale_mm)
        perp = rel - (rel @ band["axis"]) * band["axis"]
        theta = float(np.arctan2(perp @ band["v_axis"], perp @ band["ref"]))
        u = ((theta - band["theta_cut"]) % (2.0 * np.pi)) / (2.0 * np.pi)
        v = (s - band["s_lo"]) / max(band["s_hi"] - band["s_lo"], 1e-9)
        return u, v

    def rect_uv(band, u, v):
        x0, y0, x1, y1 = band["rect"]
        m = P["margin_px"]
        return ((x0 + m + u * (x1 - x0 - 2 * m) / 1.06) / W0, (y0 + m + v * (y1 - y0 - 2 * m)) / H1)

    # per-loop UVs for every band face: the stubs on their cylinders, the
    # uncovered bands as they are (already rescaled above)
    new_uv = {}
    for band in bands:
        for k in band["faces"]:
            p = me.polygons[k]
            if band["label"] == "uncovered":
                for l in p.loop_indices:
                    new_uv[l] = tuple(uv[l].uv)
                continue
            us, vs = [], []
            for l in p.loop_indices:
                u, v = band_uv(band, world[me.loops[l].vertex_index])
                us.append(u)
                vs.append(v)
            us = np.array(us)
            if us.max() - us.min() > 0.5:
                us = np.where(us < 0.5, us + 1.0, us)
            for l, u, v in zip(p.loop_indices, us, vs):
                new_uv[l] = rect_uv(band, u, v)
    # the texel coverage of every band face, for the in-place composite
    for band in bands:
        cover = np.zeros((H1, W0), dtype=bool)
        for k in band["faces"]:
            p = me.polygons[k]
            pts = np.array([new_uv[l] for l in p.loop_indices]) * np.array([W0, H1])
            x0, y0 = np.floor(pts.min(axis=0)).astype(int) - 3
            x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 3
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W0), min(y1, H1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            px = np.stack([xx + 0.5, yy + 0.5], axis=-1)
            inside = np.ones(px.shape[:2], dtype=bool)
            area = 0.0
            for q in range(len(pts)):
                a_, b_ = pts[q], pts[(q + 1) % len(pts)]
                area += a_[0] * b_[1] - b_[0] * a_[1]
            sign = 1.0 if area >= 0 else -1.0
            for q in range(len(pts)):
                a_, b_ = pts[q], pts[(q + 1) % len(pts)]
                cross = (b_[0] - a_[0]) * (px[..., 1] - a_[1]) - (b_[1] - a_[1]) * (px[..., 0] - a_[0])
                # 3 px of slack outside every edge: the bake's own margin
                inside &= sign * cross >= -3.0 * np.hypot(b_[0] - a_[0], b_[1] - a_[1])
            cover[y0:y1, x0:x1] |= inside
        band["cover"] = cover

    # ---- the bake target: a duplicate of the body, other faces parked ---------
    target = body.copy()
    target.data = body.data.copy()
    target.name = "af_wrist_bake_target"
    bpy.context.scene.collection.objects.link(target)
    tuv = target.data.uv_layers.active.data
    band_loops = set(new_uv)
    for l in range(len(target.data.loops)):
        tuv[l].uv = new_uv[l] if l in band_loops else (-5.0, -5.0)

    def new_image(name, width, height, colourspace, fill):
        image = bpy.data.images.new(name, width=width, height=height, alpha=False, float_buffer=False)
        image.colorspace_settings.name = colourspace
        image.generated_color = fill
        return image

    images = {}
    for key, _src, colourspace, _default, fill in HB.CHANNELS:
        f = CHANNEL_SIZE[key] // grid if CHANNEL_SIZE[key] >= grid else 1
        div = grid // CHANNEL_SIZE[key]
        images[key] = new_image("af_wrist_" + key, W0 // div, H1 // div, colourspace, fill)
    images[HB.HIT_KEY] = new_image("af_wrist_hit", W0, H1, "Non-Color", (0.0, 0.0, 0.0, 1.0))
    bake_mat, _bsdf, nodes = AB.arms_material(images)
    bake_mat.name = "af_wrist_bake_material"
    for i in range(len(target.data.materials)):
        target.data.materials[i] = bake_mat
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            ob.hide_render = ob is not target
            ob.hide_viewport = False
            ob.hide_set(False)

    # ---- the master, and a mirrored master per uncovered band ----------------
    with bpy.data.libraries.load(str(master_path), link=False) as (src, dst):
        dst.objects = [nm for nm in src.objects if nm == a.get("master_mesh", "Mesh_0")]
    master = next((o for o in dst.objects if o is not None), None)
    if master is None:
        _refuse("the master lacks its mesh object")
    bpy.context.scene.collection.objects.link(master)
    master.location = Vector((-offset_m).tolist())
    master.hide_render = False
    # matrix_world lags a location assignment until the depsgraph runs; the
    # mirrored clone below composes with it, and a stale identity put the
    # clone 320 mm from the arm (measured: 0 hits, 4.8.1 first run)
    bpy.context.view_layer.update()
    report["master"]["triangles"] = len(master.data.polygons)
    bsdf_by_material, found = {}, None
    for material in master.data.materials:
        bsdf, discovered = HB.discover_channels(material)
        bsdf_by_material[material.name] = bsdf
        if found is None:
            found = discovered
    report["master_channels_discovered"] = HB.describe_discovery(found)

    master_local = np.empty(len(master.data.vertices) * 3, dtype=np.float64)
    master.data.vertices.foreach_get("co", master_local)
    master_matrix = np.array(master.matrix_world, dtype=np.float64)
    master_world = master_local.reshape(-1, 3) @ master_matrix[:3, :3].T + master_matrix[:3, 3]

    def folded_masters(band):
        """The master's forearm strip folded over the band, one clone per reach.

        Source strip: stations [m - reach, m] of the master, m the band's
        mirror station. Segment k of the band covers [m + k*reach,
        m + (k+1)*reach]; even segments are the strip REFLECTED through
        the plane at m + k*reach/2, odd segments the strip TRANSLATED by
        -(k+1)*reach, so consecutive segments meet at the same source
        station and the skin is continuous at every fold. One clone
        carries the strip (the master's other 1.9 M faces are deleted
        from it, so no ray can reach the elbow, the hand or the body);
        the segments are object copies sharing that mesh.

        THE FACES ARE NOT REVERSED on the reflected copies. A reflection
        has determinant -1 and Blender already renders a negatively-scaled
        object with its normals flipped back; reversing the faces as well
        inverted every normal the bake read (4.8.0: the band's normal map
        averaged Z = 6 of 255 and shaded dark). Measured, so it is not done.
        """
        seam, axis, m = band["seam"], band["axis"], float(band["mirror_station"])
        reach = P["source_reach_mm"]
        strip = master.copy()
        strip.data = master.data.copy()
        strip.name = "af_master_mirror_%s" % band["side"]
        bpy.context.scene.collection.objects.link(strip)
        rel = master_world - seam
        station = rel @ axis * scale_mm
        radial = np.linalg.norm(rel - station[:, None] * axis / scale_mm, axis=1) * scale_mm
        # the station slab is a plane cut through the WHOLE master (the hip
        # beside the hanging forearm, the far arm, the legs); only the
        # forearm itself, within --source-radius-mm of the axis, is kept
        inside = (station >= m - reach - 2.0) & (station <= m + 2.0) & (radial <= P["source_radius_mm"])
        loop_total = np.empty(len(strip.data.polygons), dtype=np.int32)
        strip.data.polygons.foreach_get("loop_total", loop_total)
        loop_vertex = np.empty(len(strip.data.loops), dtype=np.int32)
        strip.data.loops.foreach_get("vertex_index", loop_vertex)
        face_of_loop = np.repeat(np.arange(len(loop_total)), loop_total)
        keep = np.zeros(len(loop_total), dtype=bool)
        np.logical_or.at(keep, face_of_loop, inside[loop_vertex])
        # edit-mode selection is flushed from the VERTEX flags on entry, so
        # a face flag alone selected all 1.96 M faces (measured); a vertex
        # is flagged only when every face around it is dropped
        drop = ~keep
        v_drop = np.zeros(len(strip.data.vertices), dtype=bool)
        v_keep = np.zeros(len(strip.data.vertices), dtype=bool)
        np.logical_or.at(v_drop, loop_vertex, drop[face_of_loop])
        np.logical_or.at(v_keep, loop_vertex, keep[face_of_loop])
        v_drop &= ~v_keep
        edge_vertex = np.empty(len(strip.data.edges) * 2, dtype=np.int32)
        strip.data.edges.foreach_get("vertices", edge_vertex)
        edge_vertex = edge_vertex.reshape(-1, 2)
        strip.data.vertices.foreach_set("select", v_drop.tolist())
        strip.data.edges.foreach_set("select", (v_drop[edge_vertex[:, 0]] & v_drop[edge_vertex[:, 1]]).tolist())
        strip.data.polygons.foreach_set("select", drop.tolist())
        for ob in bpy.context.view_layer.objects:
            ob.select_set(False)
        strip.select_set(True)
        bpy.context.view_layer.objects.active = strip
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.delete(type="FACE")
        bpy.ops.object.mode_set(mode="OBJECT")
        strip.select_set(False)
        if len(strip.data.polygons) != int(keep.sum()):
            _refuse("the %s source strip kept %d faces of the %d selected" % (band["side"], len(strip.data.polygons), int(keep.sum())))
        segments = int(np.ceil((band["s_hi"] - m) / reach)) if band["s_hi"] > m else 1
        nrm = Vector(axis.tolist())
        clones, record = [], []
        for k in range(segments):
            clone = strip if k == 0 else strip.copy()
            if k:
                clone.name = "af_master_mirror_%s_%d" % (band["side"], k)
                bpy.context.scene.collection.objects.link(clone)
            if k % 2 == 0:
                plane = m + k * reach / 2.0
                pp = Vector((seam + axis * (plane / scale_mm)).tolist())
                reflect = Matrix.Identity(4)
                for i in range(3):
                    for j in range(3):
                        reflect[i][j] = (1.0 if i == j else 0.0) - 2.0 * nrm[i] * nrm[j]
                clone.matrix_world = Matrix.Translation(pp) @ reflect @ Matrix.Translation(-pp) @ master.matrix_world
                kind = "reflected through the plane at %.1f mm" % plane
            else:
                # the strip sits (k+1) reaches PROXIMAL of this segment, so it
                # moves distally (station increases) by that much
                shift = Vector((axis * ((k + 1) * reach / scale_mm)).tolist())
                clone.matrix_world = Matrix.Translation(shift) @ master.matrix_world
                kind = "translated distally by %.1f mm" % ((k + 1) * reach)
            clones.append(clone)
            record.append({"segment": k, "band_station_mm": [round(m + k * reach, 1), round(m + (k + 1) * reach, 1)],
                           "source": kind})
        band["record"]["source_strip_station_mm"] = [round(m - reach, 1), round(m, 1)]
        band["record"]["source_strip_faces"] = int(keep.sum())
        band["record"]["segments"] = record
        return clones

    extrusion = P["extrusion_mm"] / 1000.0
    ray = P["ray_mm"] / 1000.0
    timings = {}
    passes = [("stub", [master], [b for b in bands if b["label"] == "stub"])]
    for band in [b for b in bands if b["label"] == "uncovered"]:
        passes.append(("uncovered-%s" % band["side"], folded_masters(band), [band]))
    hit_accum = np.zeros((H1, W0), dtype=bool)
    channel_accum = {}
    for pass_name, sources, pass_bands in passes:
        if not pass_bands:
            continue
        # the clones share the master's materials, so rewiring the master
        # rewires every one of them; bake_into selects them all
        source, extra = sources[0], sources[1:]
        keep = {l for b in pass_bands for k in b["faces"] for l in me.polygons[k].loop_indices}
        for l in band_loops:
            tuv[l].uv = new_uv[l] if l in keep else (-5.0, -5.0)
        for ob in bpy.data.objects:
            if ob.type == "MESH":
                ob.hide_render = ob is not target and ob not in sources
        for key, image in images.items():
            fill = np.array([0.5, 0.5, 1.0, 1.0] if key == "normal" else [0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            S4.array_to_image(image, np.zeros((image.size[1], image.size[0], 4), dtype=np.float32) + fill)
        node_for = {}
        for key, source_channel, _cs, _default, _fill in HB.CHANNELS:
            if key == "normal":
                continue
            node_for[target.name] = nodes[key]
            HB.rewire(source, found, source_channel)
            mark = time.time()
            S4.bake_into(source, [target], node_for, "EMIT", extrusion=extrusion, ray=ray, margin=P["margin_px"], extra_sources=extra)
            timings["%s:%s" % (pass_name, key)] = round(time.time() - mark, 1)
        node_for[target.name] = nodes[HB.HIT_KEY]
        HB.rewire(source, found, HB.HIT_KEY)
        S4.bake_into(source, [target], node_for, "EMIT", extrusion=extrusion, ray=ray, margin=P["margin_px"], extra_sources=extra)
        HB.restore(source, bsdf_by_material)
        node_for[target.name] = nodes["normal"]
        mark = time.time()
        S4.bake_into(source, [target], node_for, "NORMAL", extrusion=extrusion, ray=ray, margin=P["margin_px"], extra_sources=extra)
        timings["%s:normal" % pass_name] = round(time.time() - mark, 1)
        hit = S4.image_to_array(images[HB.HIT_KEY])[..., 0] > 0.5
        for band in pass_bands:
            band_hit = hit & band["cover"]
            band["record"]["texels_hit"] = int(band_hit.sum())
            band["record"]["texels_covered"] = int(band["cover"].sum())
            hit_accum |= band_hit
            for key, *_ in HB.CHANNELS:
                arr = S4.image_to_array(images[key])
                if key not in channel_accum:
                    channel_accum[key] = np.zeros_like(arr)
                div = H1 // arr.shape[0]
                cov = band["cover"][::div, ::div][:arr.shape[0], :arr.shape[1]] if div > 1 else band["cover"]
                channel_accum[key][cov] = arr[cov]
    report["bake_seconds"] = timings

    # ---- composite into the current arm images, grown by the new rows ----------
    arm_mat = bpy.data.materials[ARM_MATERIAL]
    texture_dir = out_dir / "textures"
    texture_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for key, _src, colourspace, _default, fill in HB.CHANNELS:
        node = next((nd for nd in arm_mat.node_tree.nodes if nd.type == "TEX_IMAGE" and nd.image
                     and nd.image.name.endswith("_" + key)), None)
        if node is None:
            _refuse("the %s material has no image node for %s" % (ARM_MATERIAL, key))
        current = S4.image_to_array(node.image)
        h0, w0 = current.shape[:2]
        div = H1 // channel_accum[key].shape[0]
        h1 = H1 // div
        if w0 != W0 // div or h0 != H0 // div:
            _refuse("%s image is %dx%d, not %dx%d" % (key, w0, h0, W0 // div, H0 // div))
        fill_row = np.array(fill, dtype=np.float32)[:current.shape[2]]
        composed = np.zeros((h1, w0, current.shape[2]), dtype=np.float32) + fill_row
        composed[:h0] = current                       # the old content, pixel for pixel, at the bottom
        baked = channel_accum[key]
        mask = hit_accum[::div, ::div][:h1, :w0] if div > 1 else hit_accum
        for band in bands:
            cov = band["cover"][::div, ::div][:h1, :w0] if div > 1 else band["cover"]
            ys, xs = np.where(cov)
            if len(ys) == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            sub = baked[y0:y1, x0:x1].copy()
            sub_hit = mask[y0:y1, x0:x1] & cov[y0:y1, x0:x1]
            sub_cov = cov[y0:y1, x0:x1]
            fallback = (np.median(sub[sub_hit], axis=0) if sub_hit.any() else fill_row).astype(np.float32)
            if key == "normal":
                fallback = fill_row
            grown, reached = S4.fill_unbaked(sub, sub_hit, fallback, iterations=P["grow_iterations"])
            region = composed[y0:y1, x0:x1]
            region[sub_cov] = grown[sub_cov]
            composed[y0:y1, x0:x1] = region
            band["record"].setdefault("channels", {})[key] = {"texels_hit": int(sub_hit.sum()),
                                                              "texels_covered": int(sub_cov.sum())}
        grown_image = new_image("af_grown_" + key, w0, h1, colourspace, fill)
        S4.array_to_image(grown_image, composed)
        path = texture_dir / ("arms_" + key + ".png")
        grown_image.filepath_raw = str(path)
        grown_image.file_format = "PNG"
        grown_image.save()
        bpy.data.images.remove(grown_image)
        node.image.filepath = str(path)
        node.image.reload()
        written[key] = {"png": str(path), "sha256": sha256_of(path), "size": [w0, h1]}
    report["textures"] = written

    # ---- the body's own faces: material and UVs ------------------------------------
    for band in bands:
        for k in band["faces"]:
            me.polygons[k].material_index = arm_slot
        for l in {l for k in band["faces"] for l in me.polygons[k].loop_indices}:
            uv[l].uv = new_uv[l]
    me.update()
    for band in bands:
        band.pop("cover", None)
        report["bands"]["%s:%s" % (band["side"], band["label"])] = band["record"]

    # ---- clean up the bake scene -------------------------------------------------
    for ob in list(bpy.data.objects):
        if ob.name.startswith("af_master_mirror") or ob is master or ob is target:
            bpy.data.objects.remove(ob, do_unlink=True)
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            ob.hide_render = False
    bpy.data.materials.remove(bake_mat)
    for im in list(images.values()):
        bpy.data.images.remove(im)
    for me_ in list(bpy.data.meshes):
        if me_.users == 0:
            bpy.data.meshes.remove(me_)
    for mt in list(bpy.data.materials):
        if mt.users == 0 and mt.name not in (ARM_MATERIAL, BODY_MATERIAL, HAND_MATERIAL):
            bpy.data.materials.remove(mt)
    for im in list(bpy.data.images):
        if im.users == 0 and not im.name.startswith(ARM_MATERIAL):
            bpy.data.images.remove(im)

    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(), "bones": joint.bone_snapshot(arm),
             "rows": joint.weight_rows(body)}
    unchanged = {"meshes": {}, "bones_changed": [], "body_rows_changed": 0,
                 "body_faces_retextured": sum(len(b["faces"]) for b in bands)}
    for mname, dgs in before["meshes"].items():
        diff = [k for k, val in dgs.items() if after["meshes"].get(mname, {}).get(k) != val]
        if mname == body.name:
            unchanged["meshes"][mname] = "wrist bands re-textured" if set(diff) <= {"uv"} else diff
            if not set(diff) <= {"uv"}:
                report["refusals"].append("body changed in %s (only uv may change)" % diff)
        elif mname.startswith("Beeruz_Arm"):
            unchanged["meshes"][mname] = "atlas UVs rescaled" if set(diff) <= {"uv"} else diff
            if not set(diff) <= {"uv"}:
                report["refusals"].append("garment %s changed in %s (only uv may change)" % (mname, diff))
        else:
            unchanged["meshes"][mname] = "identical" if not diff else diff
            if diff:
                report["refusals"].append("mesh %s changed in %s" % (mname, diff))
    for bname, dgs in before["bones"].items():
        if float(np.abs(after["bones"][bname]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(bname)
    for i, r in before["rows"].items():
        if after["rows"][i] != r:
            unchanged["body_rows_changed"] += 1
    if unchanged["bones_changed"] or unchanged["body_rows_changed"]:
        report["refusals"].append("bones or weights changed: %s" % unchanged)
    report["unchanged"] = unchanged
    report["materials_changed"] = before["materials"] != after["materials"]
    provenance, unmeasured = shoulder.parent_provenance(subject)
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    citation = shoulder.parent_citation(subject)
    if citation:
        report["joint_provenance_citation"] = citation
    report["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "wrist_texture_repair.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "bands": report["bands"], "textures": written, "unchanged": unchanged, "parameters": P,
               "joint_provenance": provenance}))
    (out_dir / "wrist_texture_repair.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    print(json.dumps({"bands": report["bands"], "textures": written, "unchanged": unchanged, "bake_seconds": timings},
                     indent=1, default=float))
    print("<<<WRIST_TEXTURE_REPAIR_OK>>>")


if __name__ == "__main__":
    main()
