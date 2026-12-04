"""Bring the P-8k hand's base colour to the Sept 8 hand's own colour -- in the
IMAGE, since a shader node would not survive the FBX into Unity.

Replay R1 (2026-09-26). Measured (diagnosis-16e0b1eb, defect 2): the P-8k hand
atlas reads HSV (295 deg, 0.50, 0.47) while the Sept 8 hand read (310 deg,
0.26, 0.39) -- and its LINEAR LUMINANCE already matches (0.0825 vs 0.082). So
the hands look pinker and more saturated, not brighter. The mission preserves
the Sept 8 appearance, so the target is the Sept 8 hand, measured live here on
the reference body's hand faces (every vertex dominated by that side's Hand or
finger bones), never a remembered number.

The correction, per hand material: a hue shift and a saturation scale that put
the face-area-weighted mean onto the target's, then a value scale solved so the
mean linear luminance stays on the target's. It is applied to every pixel of a
COPY of the base-colour image, which replaces the original only in that
material's base-colour node. Metallic, roughness and normal maps are untouched
and their differences are reported, not "fixed".

REFUSES unless coordinates, every UV layer, every weight, each face's material
name and every OTHER image (the body's included) are byte-identical, and the
after-measurement lands within tolerance of the target.

    blender -b --python blender_scripts/authoring/hand/hand_colour_match.py -- \
        --subject <rigged.blend> --reference <sept8.blend> --out <dir>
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

SCHEMA = "af-hand-colour-match/1"
TOL = {"hue_deg": 2.0, "saturation": 0.02, "lum_linear": 0.003}
HAND_BONE_WORDS = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def luminance(rgb_srgb):
    lin = srgb_to_linear(rgb_srgb)
    return lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722


def rgb_to_hsv(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-12
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6.0
    h[gm] = (b - r)[gm] / d[gm] + 2.0
    h[bm] = (r - g)[bm] / d[bm] + 4.0
    h = h * 60.0
    s = np.where(mx > 1e-12, d / np.maximum(mx, 1e-12), 0.0)
    return np.stack([h, s, mx], -1)


def hsv_to_rgb(hsv):
    hsv = np.asarray(hsv, dtype=np.float64)
    h, s, v = (hsv[..., 0] % 360.0) / 60.0, hsv[..., 1], hsv[..., 2]
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    out = np.zeros(hsv.shape)
    for k, (a, b, c) in enumerate(((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))):
        m = i == k
        out[..., 0][m], out[..., 1][m], out[..., 2][m] = a[m], b[m], c[m]
    return out


def circular_mean_deg(h, w):
    a = np.deg2rad(h)
    return float(np.rad2deg(np.arctan2((np.sin(a) * w).sum(), (np.cos(a) * w).sum())) % 360.0)


def stats(rgb, w):
    """Face-area-weighted colour statistics of sampled sRGB colours."""
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    mean = (rgb * w[:, None]).sum(0)
    hsv = rgb_to_hsv(mean)
    return {"srgb_8bit": [round(float(x) * 255, 1) for x in mean],
            "hue_deg": round(float(hsv[0]), 2), "saturation": round(float(hsv[1]), 4),
            "value": round(float(hsv[2]), 4),
            "lum_linear": round(float((luminance(rgb) * w).sum()), 5)}


def transform(rgb, dh, s_scale, v_scale):
    hsv = rgb_to_hsv(rgb)
    hsv[..., 0] = (hsv[..., 0] + dh) % 360.0
    hsv[..., 1] = np.clip(hsv[..., 1] * s_scale, 0.0, 1.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * v_scale, 0.0, 1.0)
    return hsv_to_rgb(hsv)


def solve(samples, w, target):
    """(dh, s_scale, v_scale) putting the weighted mean hue and saturation and
    the mean linear luminance of `samples` on `target`."""
    before = stats(samples, w)
    dh = ((target["hue_deg"] - before["hue_deg"] + 180.0) % 360.0) - 180.0
    s_scale = target["saturation"] / max(before["saturation"], 1e-6)
    lo, hi = 0.2, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if stats(transform(samples, dh, s_scale, mid), w)["lum_linear"] < target["lum_linear"]:
            lo = mid
        else:
            hi = mid
    return dh, s_scale, 0.5 * (lo + hi)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _image_rgb(img):
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def _sample(img_px, uv):
    h, w = img_px.shape[:2]
    x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
    return img_px[y, x, :3].astype(np.float64)


def _base_image(mat):
    for link in mat.node_tree.links:
        if link.to_socket.name == "Base Color" and link.from_node.type == "TEX_IMAGE":
            return link.from_node
    return None


def _face_uv_centroids(me, faces):
    uvl = me.uv_layers.active.data
    uv = np.array([np.mean([uvl[li].uv[:] for li in me.polygons[f].loop_indices], axis=0) for f in faces])
    area = np.array([me.polygons[f].area for f in faces])
    return uv, area


def _hand_faces(obj, side):
    """Faces whose every vertex is dominated by `side`'s Hand or a finger bone."""
    me = obj.data
    names = {g.index: g.name for g in obj.vertex_groups}
    dom = np.full(len(me.vertices), -1)
    for v in me.vertices:
        if v.groups:
            dom[v.index] = max(v.groups, key=lambda g: g.weight).group
    ok = {i for i, n in names.items() if n.startswith(side) and any(w in n for w in HAND_BONE_WORDS)
          and "LowerArm" not in n and "UpperArm" not in n}
    return [p.index for p in me.polygons if all(dom[v] in ok for v in p.vertices)]


def main() -> int:
    import bpy
    a = _args()
    subject, reference, out = (Path(a["subject"]).resolve(), Path(a["reference"]).resolve(),
                               Path(a["out"]).resolve())
    mesh_name = a.get("mesh", "Beeruz_Body")
    hand_mats = a.get("materials", "Material_0,Material_0.001").split(",")
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "reference": {"path": reference.as_posix(), "sha256": _sha(reference)},
              "tolerance": TOL, "materials": {}, "refusals": []}

    # --- the target: the reference body's own hands ---------------------------
    bpy.ops.wm.open_mainfile(filepath=str(reference), load_ui=False)
    ref = bpy.data.objects[mesh_name]
    ref_img = _base_image(ref.data.materials[0])
    ref_px = _image_rgb(ref_img.image)
    targets = {}
    for side in ("Left", "Right"):
        faces = _hand_faces(ref, side)
        uv, area = _face_uv_centroids(ref.data, faces)
        targets[side] = dict(stats(_sample(ref_px, uv), area), faces=len(faces))
    report["target"] = targets
    report["target_is"] = ("the reference body's hand faces (every vertex dominated by that side's Hand or finger "
                           "bones), base colour at face UV centroids, face-area weighted")

    # --- the subject -----------------------------------------------------------
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects[mesh_name]
    me = obj.data
    from blender_scripts.authoring.hand import prune_material_slots as PMS
    before = PMS.digests(obj)
    def _img_digest(im):
        buf = np.empty(im.size[0] * im.size[1] * im.channels, dtype=np.float32)
        im.pixels.foreach_get(buf)
        return hashlib.sha256(buf.tobytes()).hexdigest()
    other_images_before = {im.name: _img_digest(im) for im in bpy.data.images if im.size[0] > 0}
    changed_images = set()
    for mname in hand_mats:
        slot = next((i for i, m in enumerate(me.materials) if m and m.name == mname), None)
        if slot is None:
            report["refusals"].append("no material %s on %s" % (mname, mesh_name))
            continue
        mat = me.materials[slot]
        node = _base_image(mat)
        if node is None or node.image is None:
            report["refusals"].append("%s has no base-colour image" % mname)
            continue
        faces = [p.index for p in me.polygons if p.material_index == slot]
        uv, area = _face_uv_centroids(me, faces)
        # which side: the hand's own dominant bone
        cen = np.array([np.mean([me.vertices[v].co[:] for v in me.polygons[f].vertices], axis=0) for f in faces[:50]])
        side = "Left" if float(np.mean((np.array(obj.matrix_world)[:3, :3] @ cen.T)[0])) > 0 else "Right"
        px = _image_rgb(node.image)
        samples = _sample(px, uv)
        dh, s_scale, v_scale = solve(samples, area, targets[side])
        new_rgb = transform(px[..., :3].reshape(-1, 3), dh, s_scale, v_scale).reshape(px.shape[0], px.shape[1], 3)
        new_px = np.concatenate([new_rgb, px[..., 3:4]], axis=-1).astype(np.float32)
        h, w = px.shape[:2]
        img = bpy.data.images.new(node.image.name + "_sept8tone", w, h, alpha=True, float_buffer=False)
        img.colorspace_settings.name = node.image.colorspace_settings.name
        img.pixels.foreach_set(new_px.ravel())
        img.pack()
        changed_images.add(node.image.name)
        node.image = img
        after_samples = _sample(new_px, uv)
        after = stats(after_samples, area)
        report["materials"][mname] = {
            "side": side, "faces": len(faces), "image_replaced": node.image.name,
            "before": stats(samples, area), "after": after, "target": targets[side],
            "transform": {"hue_shift_deg": round(dh, 3), "saturation_scale": round(s_scale, 5),
                          "value_scale": round(v_scale, 5)}}
        hue_err = abs(((after["hue_deg"] - targets[side]["hue_deg"] + 180) % 360) - 180)
        if (hue_err > TOL["hue_deg"] or abs(after["saturation"] - targets[side]["saturation"]) > TOL["saturation"]
                or abs(after["lum_linear"] - targets[side]["lum_linear"]) > TOL["lum_linear"]):
            report["refusals"].append("%s after %s is not within tolerance of the target %s" % (mname, after, targets[side]))
    after_d = PMS.digests(obj)
    report["unchanged"] = {k: before[k] == after_d[k] for k in before}
    for k, same in report["unchanged"].items():
        if not same:
            report["refusals"].append("%s changed" % k)
    moved = [n for n, d in other_images_before.items() if n not in changed_images and n in bpy.data.images
             and _img_digest(bpy.data.images[n]) != d]
    report["other_images_changed"] = moved
    if moved:
        report["refusals"].append("images other than the hand base colours changed: %s" % moved)
    report["not_changed_on_purpose"] = ("metallic, roughness and normal maps: the diagnosis measured hand metallic "
                                        "~0.0015 vs Sept 8 hand ~0.09 and normal detail 1.1 vs ~6 deg; those are "
                                        "reported, not corrected here")
    if not report["refusals"]:
        blend = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="hand hand_colour_match", extra={"report": str(out / "hand_colour_match.json")}))
    (out / "hand_colour_match.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"materials": {k: {kk: v[kk] for kk in ("side", "before", "after", "transform")}
                                    for k, v in report["materials"].items()}, "refusals": report["refusals"]}))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
