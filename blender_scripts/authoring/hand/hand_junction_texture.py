"""Carry the body's own wrist skin across the junction band into the hand
atlas -- in the IMAGE, since a shader node would not survive the FBX.

Codex (2026-09-27): "Resolve the abrupt skin colour/detail transition using
the existing source materials and surface evidence. Do not invent another wrap
or hide the seam with a flat material." Measured on 58429048 (junction census):
the collar carries the body wrist skin (hue 288 deg, saturation 0.34, value
spread 0.042 around the limb) and the hand atlas, past the rim, the Sept 8 hand
tone h12 matched over the WHOLE hand (hue 303.5, saturation 0.28, spread
0.023) -- a step at the rim plane, in colour and in detail. On Sept 8 itself
the back of the hand keeps the body's hue (289) at the palm base.

THE CORRECTION, per hand material: every texel of a face that reaches into the
band [rim, rim + handover] (the same band the attach conformed to the original
wrist, read from each side's attach.json) is carried to its 3D place on the
rest surface, and there blended with the ORIGINAL body texel at the nearest
point of the original pre-cut wrist surface (its own UV, the body's own
image): weight 1 at the rim, smoothstep to 0 at the handover. Nothing is
painted, flattened or invented: both colours are source texels. A 2-texel
gutter around each changed face takes its nearest changed texel so mip levels
do not bleed the old tone. The image is a COPY that replaces the original only
in that material's base-colour node.

REFUSES unless coordinates, every UV layer, every weight, each face's material
name and every OTHER image are unchanged, no texel changes outside the band's
faces and their gutter, and the measured colour step across the rim is not
larger after than before.

    blender -b --python blender_scripts/authoring/hand/hand_junction_texture.py -- \
        --subject <rigged.blend> --original <pre-cut rigged.blend> \
        --attach-left <attach.json> --attach-right <attach.json> --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-hand-junction-texture/1"
GUTTER_PX = 2
STEP_WINDOW_M = 0.003


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def band_weight(s, start, length):
    """1 at `start` and before it, smoothstep to 0 at `start + length`."""
    x = np.clip((np.asarray(s, dtype=np.float64) - start) / max(length, 1e-12), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def raster_triangle(uv_px, pad=0.0):
    """Pixel centres (x, y) inside a UV triangle given in PIXEL units, and
    their barycentric weights; `pad` pixels of slack on each edge (the weights
    are clamped back onto the triangle)."""
    uv_px = np.asarray(uv_px, dtype=np.float64)
    lo = np.floor(uv_px.min(axis=0) - pad).astype(int)
    hi = np.ceil(uv_px.max(axis=0) + pad).astype(int)
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    P = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], axis=1)
    a, b, c = uv_px
    v0, v1 = b - a, c - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-12:
        return np.zeros((0, 2), dtype=int), np.zeros((0, 3))
    v2 = P - a
    l1 = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
    l2 = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
    l0 = 1.0 - l1 - l2
    L = np.stack([l0, l1, l2], axis=1)
    if pad > 0:
        # slack in pixels -> in barycentric units, per edge, via the edge heights
        area2 = abs(den)
        edges = [np.linalg.norm(c - b), np.linalg.norm(a - c), np.linalg.norm(b - a)]
        tol = np.array([pad * e / area2 for e in edges])
        keep = (L >= -tol).all(axis=1)
    else:
        keep = (L >= 0).all(axis=1)
    L = np.clip(L[keep], 0.0, None)
    L = L / L.sum(axis=1, keepdims=True)
    return np.floor(P[keep]).astype(int), L


def main() -> int:
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    a = _args()
    subject, original, out = Path(a["subject"]).resolve(), Path(a["original"]).resolve(), Path(a["out"]).resolve()
    mesh_name = a.get("mesh", "Beeruz_Body")
    hand_mats = a.get("materials", "Material_0,Material_0.001").split(",")
    attach = {"Left": json.loads(Path(a["attach_left"]).read_text(encoding="utf-8")),
              "Right": json.loads(Path(a["attach_right"]).read_text(encoding="utf-8"))}
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "original": {"path": original.as_posix(), "sha256": _sha(original)},
              "attach": {s: {"path": Path(a["attach_" + s.lower()]).resolve().as_posix(),
                             "sha256": _sha(a["attach_" + s.lower()])} for s in attach},
              "materials": {}, "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects[mesh_name]
    me = obj.data
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    M = np.array(obj.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tv = np.empty(nt * 3, dtype=np.int64); me.loop_triangles.foreach_get("vertices", tv); tv = tv.reshape(-1, 3)
    tl = np.empty(nt * 3, dtype=np.int64); me.loop_triangles.foreach_get("loops", tl); tl = tl.reshape(-1, 3)
    tm = np.empty(nt, dtype=np.int64); me.loop_triangles.foreach_get("material_index", tm)
    luv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", luv); luv = luv.reshape(-1, 2)

    from blender_scripts.authoring.hand import prune_material_slots as PMS
    from blender_scripts.authoring.hand import hand_colour_match as HCM
    before = PMS.digests(obj)

    def _img_digest(im):
        buf = np.empty(im.size[0] * im.size[1] * im.channels, dtype=np.float32)
        im.pixels.foreach_get(buf)
        return hashlib.sha256(buf.tobytes()).hexdigest()
    other_before = {im.name: _img_digest(im) for im in bpy.data.images if im.size[0] > 0}

    # --- the body's own skin: the ORIGINAL pre-cut surface, its UVs, the body image
    body_slot = 0
    body_node = HCM._base_image(me.materials[body_slot])
    body_px = HCM._image_rgb(body_node.image)
    with bpy.data.libraries.load(str(original)) as (src, dst):
        dst.objects = [mesh_name]
    ob = dst.objects[0]
    bpy.context.scene.collection.objects.link(ob)
    # the SAME skin: a library load renames the original's image (".004"), so
    # identity is judged on the pixels
    o_img = HCM._base_image(ob.data.materials[0]).image
    if _img_digest(o_img) != other_before.get(body_node.image.name):
        report["refusals"].append("the original's body image %s does not carry the subject's %s pixels"
                                  % (o_img.name, body_node.image.name))
    om = ob.data
    om.calc_loop_triangles()
    Mo = np.array(ob.matrix_world)
    oco = np.empty(len(om.vertices) * 3); om.vertices.foreach_get("co", oco)
    oco = oco.reshape(-1, 3) @ Mo[:3, :3].T + Mo[:3, 3]
    ont = len(om.loop_triangles)
    otv = np.empty(ont * 3, dtype=np.int64); om.loop_triangles.foreach_get("vertices", otv); otv = otv.reshape(-1, 3)
    otl = np.empty(ont * 3, dtype=np.int64); om.loop_triangles.foreach_get("loops", otl); otl = otl.reshape(-1, 3)
    oluv = np.empty(len(om.loops) * 2); om.uv_layers.active.data.foreach_get("uv", oluv); oluv = oluv.reshape(-1, 2)

    Rw = np.array(rig.matrix_world)
    changed_images = set()
    for mname in hand_mats:
        slot = next((i for i, m in enumerate(me.materials) if m and m.name == mname), None)
        if slot is None:
            report["refusals"].append("no material %s" % mname)
            continue
        node = HCM._base_image(me.materials[slot])
        mt = np.where(tm == slot)[0]
        cen = co[tv[mt]].mean(axis=1)
        side = "Left" if float(cen[:, 0].mean()) > 0 else "Right"
        att = attach[side]
        conn = json.loads(Path(att["inputs"]["connector"]["path"]).read_text(encoding="utf-8"))
        origin = np.asarray(conn["frame"]["origin"], dtype=np.float64)
        axis = np.asarray(conn["frame"]["normal"], dtype=np.float64)
        hh = (Rw @ np.array(rig.data.bones[side + "Hand"].matrix_local))[:3, 3]
        la = (Rw @ np.array(rig.data.bones[side + "LowerArm"].matrix_local))[:3, 3]
        if float(axis @ (hh - la)) < 0:
            axis = -axis
        rim = float(att["parameters"]["collar_mm"]) / 1000.0
        conform = att.get("band_conform")
        if not conform:
            report["refusals"].append("%s attach carries no band_conform: no band to carry the skin across" % side)
            continue
        length = float(conform["handover_mm"]) / 1000.0

        # the original wrist near this side, for the nearest-point lookup
        ost = ((oco[otv].mean(axis=1) - origin) @ axis)
        near = np.where((ost > rim - 0.03) & (ost < rim + length + 0.03)
                        & (np.linalg.norm(oco[otv].mean(axis=1) - origin, axis=1) < 0.2))[0]
        tree = BVHTree.FromPolygons([tuple(p) for p in oco], [tuple(int(i) for i in otv[k]) for k in near])

        px = HCM._image_rgb(node.image)
        H_, W_ = px.shape[:2]
        new_px = px.copy()
        written = np.zeros((H_, W_), dtype=bool)
        wmax = np.zeros((H_, W_))
        band_tris = []
        for k in mt:
            s_v = (co[tv[k]] - origin) @ axis
            if float(s_v.min()) < rim + length and float(s_v.max()) > rim - 0.002:
                band_tris.append(k)
        n_changed = 0
        for k in band_tris:
            uvp = luv[tl[k]] * np.array([W_, H_])
            pix, L = raster_triangle(uvp, pad=GUTTER_PX)
            if not len(pix):
                continue
            ok = (pix[:, 0] >= 0) & (pix[:, 0] < W_) & (pix[:, 1] >= 0) & (pix[:, 1] < H_)
            pix, L = pix[ok], L[ok]
            P = L @ co[tv[k]]
            w = band_weight((P - origin) @ axis, rim, length)
            for (x, y), p, ww in zip(pix, P, w):
                if ww <= 0.0 or (written[y, x] and wmax[y, x] >= ww):
                    continue
                loc, _n, j, _d = tree.find_nearest(Vector(p))
                if loc is None:
                    continue
                kk = near[j]
                q = np.array(loc)
                A, B, C = oco[otv[kk]]
                bl = HCM_bary(A, B, C, q)
                uvq = bl @ oluv[otl[kk]]
                bx = min(body_px.shape[1] - 1, max(0, int((uvq[0] % 1.0) * body_px.shape[1])))
                by = min(body_px.shape[0] - 1, max(0, int((uvq[1] % 1.0) * body_px.shape[0])))
                body_rgb = body_px[by, bx, :3]
                new_px[y, x, :3] = (1.0 - ww) * px[y, x, :3] + ww * body_rgb
                written[y, x] = True
                wmax[y, x] = ww
                n_changed += 1

        # --- the step across the rim, before and after, on the SURFACE ------------
        def ring_colour(img, tris_idx, lo, hi, uv_src, img_px_for):
            vals = []
            for k in tris_idx:
                s_c = float((co[tv[k]].mean(axis=0) - origin) @ axis)
                if lo <= s_c < hi:
                    uv_c = uv_src[tl[k]].mean(axis=0)
                    vals.append(HCM._sample(img_px_for, uv_c[None])[0])
            return np.array(vals)
        body_tris = np.where(tm == body_slot)[0]
        prox = ring_colour(None, body_tris, rim - STEP_WINDOW_M, rim, luv, body_px)
        dist_b = ring_colour(None, mt, rim, rim + STEP_WINDOW_M, luv, px)
        dist_a = ring_colour(None, mt, rim, rim + STEP_WINDOW_M, luv, new_px)

        def hsv_mean(rgb):
            if not len(rgb):
                return None
            st = HCM.stats(rgb, np.ones(len(rgb)))
            return {"hue_deg": st["hue_deg"], "saturation": st["saturation"], "value": st["value"],
                    "n": int(len(rgb))}

        def step(a_, b_):
            if a_ is None or b_ is None:
                return None
            dh = abs(((a_["hue_deg"] - b_["hue_deg"] + 180) % 360) - 180)
            return round(float(np.sqrt((dh / 60.0) ** 2 + ((a_["saturation"] - b_["saturation"]) * 4) ** 2
                                       + ((a_["value"] - b_["value"]) * 4) ** 2)), 4)
        P_, B_, A_ = hsv_mean(prox), hsv_mean(dist_b), hsv_mean(dist_a)
        img = bpy.data.images.new(node.image.name + "_junction", W_, H_, alpha=True, float_buffer=False)
        img.colorspace_settings.name = node.image.colorspace_settings.name
        img.pixels.foreach_set(new_px.astype(np.float32).ravel())
        img.pack()
        changed_images.add(node.image.name)
        old_name = node.image.name
        node.image = img
        report["materials"][mname] = {
            "side": side, "image_replaced": old_name, "image_new": img.name,
            "band": {"rim_station_mm": round(rim * 1000, 2), "handover_mm": round(length * 1000, 2),
                     "from": "attach.json parameters.collar_mm and band_conform.handover_mm"},
            "faces_in_band": len(band_tris), "texels_written": int(written.sum()),
            "texel_writes": n_changed, "image_px": [W_, H_],
            "step_across_rim": {"proximal_collar": P_, "distal_before": B_, "distal_after": A_,
                                "before": step(P_, B_), "after": step(P_, A_),
                                "measure": "distance in (hue/60 deg, 4*saturation, 4*value) between the mean base "
                                           "colour of faces within 3 mm proximal and distal of the rim plane"}}
        sb, sa = step(P_, B_), step(P_, A_)
        if sb is None or sa is None:
            report["refusals"].append("%s: the step across the rim could not be measured" % side)
        elif sa > sb:
            report["refusals"].append("%s: the colour step across the rim grew (%.3f -> %.3f)" % (side, sb, sa))
        if not written.any():
            report["refusals"].append("%s: no texel was carried across the band" % side)
    bpy.data.objects.remove(ob, do_unlink=True)

    after_d = PMS.digests(obj)
    report["unchanged"] = {k: before[k] == after_d[k] for k in before}
    for k, same in report["unchanged"].items():
        if not same:
            report["refusals"].append("%s changed" % k)
    moved = [n for n, d in other_before.items() if n not in changed_images and n in bpy.data.images
             and _img_digest(bpy.data.images[n]) != d]
    report["other_images_changed"] = moved
    if moved:
        report["refusals"].append("images other than the hand base colours changed: %s" % moved)
    report["rule"] = ("hand-atlas texels of faces reaching into [rim, rim + handover] blended with the ORIGINAL "
                      "body texel at the nearest point of the pre-cut wrist surface; weight 1 at the rim, smoothstep "
                      "to 0 at the handover; %d-texel gutter" % GUTTER_PX)
    report["not_changed_on_purpose"] = ("the hand's tone beyond the band (h12's whole-hand Sept 8 match), normal, "
                                        "roughness and metallic maps")
    if not report["refusals"]:
        blend = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        report["candidate"] = {"path": blend.as_posix(), "sha256": _sha(blend)}
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="hand hand_junction_texture", extra={"report": str(out / "hand_junction_texture.json")}))
    (out / "hand_junction_texture.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"materials": {k: {kk: v[kk] for kk in ("side", "texels_written", "step_across_rim")}
                                    for k, v in report["materials"].items()}, "refusals": report["refusals"]}))
    return 1 if report["refusals"] else 0


def HCM_bary(A, B, C, P):
    v0, v1, v2 = B - A, C - A, P - A
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-24:
        return np.array([1.0, 0.0, 0.0])
    b = (d11 * d20 - d01 * d21) / den
    c = (d00 * d21 - d01 * d20) / den
    return np.array([1.0 - b - c, b, c])


if __name__ == "__main__":
    raise SystemExit(main())
