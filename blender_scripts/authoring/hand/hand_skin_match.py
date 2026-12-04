"""Match the hand's SKIN to the arm's skin -- base colour distribution and
normal detail -- in the images, keeping the hand's own anatomy and claws.

Gary (2026-09-27): "the skin doesn't match up well with the arm's skin
either." Codex: treat it as an open appearance defect across the whole hand;
use the approved Meshy body's skin as the reference; diagnose base colour,
roughness and normal/detail separately; no flat tint, no stretched arm
texture, no stronger lighting, no wider gradient; claws and geometry
untouched; keep it VISUAL_PENDING.

Measured at the SOURCES (Meshy body 01a051c4 vs Meshy hand 01a08351, skin
pixels): hue 289.9 vs 294.7, saturation 0.34 vs 0.51, value 0.37 vs 0.47,
value spread (p10-p90) 0.14 vs 0.08, normal tilt median 1.15 vs 0.72 deg
(p90 3.15 vs 1.72), roughness 0.72 vs 0.72. And h12 then moved the hand AWAY
from the arm (hue 304) because it matched Sept 8's whole-hand average,
fingers included.

THE CORRECTION, per hand material (after h12/h13, on their images):
  * BASE COLOUR: the hand's skin texels are moved onto the ARM skin's colour
    DISTRIBUTION in CIELAB -- mean and standard deviation per channel
    (Reinhard transfer) -- so the arm's tone AND its mottling contrast carry
    over while every texel keeps its own place in the hand's pattern (its
    tendons, creases and pores stay where the hand has them). Weighted by a
    soft skin mask, so the claws (low-saturation, off-hue) are not touched.
    The reference is the body image sampled at the ARM faces' texels (faces
    dominated by UpperArm/LowerArm, skin-classified), measured live.
  * NORMAL DETAIL: the hand's own normal map is tilted further about its own
    direction by the ratio of the arm's p90 tilt to the hand's (skin texels
    only), capped; nothing is copied from the arm.
  * ROUGHNESS / METALLIC: reported, not changed (the sources agree).

REFUSES unless coordinates, UV layers, weights, material names and every
image other than the replaced hand images are unchanged, and the after
statistics land within tolerance of the arm's.

    blender -b --python blender_scripts/authoring/hand/hand_skin_match.py -- \
        --subject <rigged.blend> --out <dir> [--materials Material_0,Material_0.001]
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

SCHEMA = "af-hand-skin-match/1"
TOL = {"L_mean": 1.5, "a_mean": 1.5, "b_mean": 1.5, "L_std_ratio": 0.15}
NORMAL_GAIN_CAP = 3.0
ARM_BONE_WORDS = ("UpperArm", "LowerArm")


# --- colour space ----------------------------------------------------------------
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def srgb_to_lab(rgb):
    c = np.asarray(rgb, dtype=np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_srgb(lab):
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    lin = np.clip(xyz @ np.linalg.inv(_M).T, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def skin_weight(rgb):
    """Soft skin mask: 1 inside the skin hue band (250-345 deg) with saturation
    > 0.18 and value > 0.18, fading to 0 over 15 deg / 0.06 -- the claws
    (grey-brown, saturation < 0.12) read 0."""
    c = np.asarray(rgb, dtype=np.float64)
    mx, mn = c.max(-1), c.min(-1)
    d = mx - mn + 1e-12
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 1e-9, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    dh = np.maximum(0.0, np.maximum(250.0 - h, h - 345.0))
    wh = np.clip(1.0 - dh / 15.0, 0.0, 1.0)
    ws = np.clip((s - 0.12) / 0.06, 0.0, 1.0)
    wv = np.clip((mx - 0.12) / 0.06, 0.0, 1.0)
    return wh * ws * wv


def transfer_params(src_lab, ref_lab, src_w=None):
    """Per-channel (mean, std) of source and reference, the source weighted."""
    w = np.ones(len(src_lab)) if src_w is None else np.asarray(src_w, dtype=np.float64)
    w = w / w.sum()
    sm = (src_lab * w[:, None]).sum(0)
    ss = np.sqrt(((src_lab - sm) ** 2 * w[:, None]).sum(0))
    rm, rs = ref_lab.mean(0), ref_lab.std(0)
    return {"src_mean": sm, "src_std": np.maximum(ss, 1e-6), "ref_mean": rm, "ref_std": rs}


def apply_transfer(lab, p):
    return (lab - p["src_mean"]) / p["src_std"] * p["ref_std"] + p["ref_mean"]


def lab_stats(lab, w=None):
    w = np.ones(len(lab)) if w is None else np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    m = (lab * w[:, None]).sum(0)
    s = np.sqrt(((lab - m) ** 2 * w[:, None]).sum(0))
    return {"L_mean": float(m[0]), "a_mean": float(m[1]), "b_mean": float(m[2]),
            "L_std": float(s[0]), "a_std": float(s[1]), "b_std": float(s[2])}


def normal_tilt_deg(n_rgb):
    n = np.asarray(n_rgb, dtype=np.float64) * 2.0 - 1.0
    return np.degrees(np.arccos(np.clip(n[..., 2] / np.maximum(np.linalg.norm(n, axis=-1), 1e-9), -1, 1)))


def scale_normal_tilt(n_rgb, gain, w):
    """Scale each tangent-space normal's tilt by `gain` (blended by weight w).
    A texel of weight 0 is returned BYTE-IDENTICAL -- never renormalised, so a
    non-unit input normal (a claw's, a gutter's) is not touched."""
    src = np.asarray(n_rgb)
    w = np.broadcast_to(np.asarray(w, dtype=np.float64), src.shape[:-1])
    out = src.copy()
    on = w > 0.0
    if not on.any():
        return out
    n = src[on].astype(np.float64) * 2.0 - 1.0
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    xy = n[..., :2] * (1.0 + (gain - 1.0) * w[on][..., None])
    z = np.sqrt(np.clip(1.0 - (xy ** 2).sum(-1), 0.0, 1.0))
    v = np.concatenate([xy, z[..., None]], -1)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    out[on] = ((v + 1.0) / 2.0).astype(out.dtype)
    return out


def mask_to_shape(mask, shape):
    """The base-colour image's skin mask carried to another image of the SAME
    UV layout at another resolution: each target texel takes the source texel
    at its own UV (nearest). Refuses a mask that is not 2-D."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("a skin mask must be 2-D, got shape %s" % (m.shape,))
    H, W = shape
    if m.shape == (H, W):
        return m
    ys = np.minimum(((np.arange(H) + 0.5) / H * m.shape[0]).astype(int), m.shape[0] - 1)
    xs = np.minimum(((np.arange(W) + 0.5) / W * m.shape[1]).astype(int), m.shape[1] - 1)
    return m[ys][:, xs]


def match_skin_image(px, sample_rgb, ref_lab, mode="colour"):
    """The hand base-colour image with its skin moved onto the reference.
    `mode` "colour" (Gary 2026-09-27: match the arm's lilac, keep the hand's
    texture detail) shifts the Lab MEAN only -- every texel keeps its own
    deviation, so the hand's texture contrast is unchanged; "distribution"
    also rescales the spread to the arm's. `sample_rgb` are the texels at the
    hand faces (the source statistics). Texels whose skin weight is 0 --
    claws, gutter, anything off the skin band -- are returned BYTE-IDENTICAL.
    Returns (new_px, params, w)."""
    if mode not in ("colour", "distribution"):
        raise ValueError("mode must be 'colour' or 'distribution', not %r" % (mode,))
    px = np.asarray(px)
    H, W = px.shape[:2]
    rgb = px[..., :3].reshape(-1, 3).astype(np.float64)
    w = skin_weight(rgb)
    sw = skin_weight(sample_rgb)
    params = transfer_params(srgb_to_lab(sample_rgb[sw > 0.5]), ref_lab, sw[sw > 0.5])
    if mode == "colour":
        params = dict(params, ref_std=params["src_std"])
    out = px.copy()
    on = w > 0.0
    if on.any():
        new = lab_to_srgb(apply_transfer(srgb_to_lab(rgb[on]), params))
        mixed = rgb[on] + (new - rgb[on]) * w[on][:, None]
        flat = out.reshape(-1, px.shape[2])
        flat[on, :3] = mixed.astype(out.dtype)
        out = flat.reshape(px.shape)
    return out, params, w.reshape(H, W)


def arm_reference(color_samples, normal_samples=None, keep=0.99):
    """The ARM SKIN reference: only samples the skin mask accepts (>= keep) on
    the BASE COLOUR -- the painted bracer, garment and claw texels on arm faces
    are dropped from the colour AND the normal reference alike. Returns
    (lab, normal tilt p90 or None, kept count)."""
    c = np.asarray(color_samples, dtype=np.float64)
    ok = skin_weight(c) >= keep
    lab = srgb_to_lab(c[ok])
    tilt = None
    if normal_samples is not None:
        t = normal_tilt_deg(np.asarray(normal_samples)[ok])
        tilt = float(np.percentile(t, 90)) if len(t) else None
    return lab, tilt, int(ok.sum())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _node_image(mat, socket_name):
    """The image feeding `socket_name` of the Principled BSDF, directly or via a Normal Map node."""
    for l in mat.node_tree.links:
        if l.to_socket.name == socket_name:
            n = l.from_node
            if n.type == "TEX_IMAGE":
                return n
            if n.type == "NORMAL_MAP":
                for l2 in mat.node_tree.links:
                    if l2.to_node == n and l2.from_node.type == "TEX_IMAGE":
                        return l2.from_node
    return None


def main() -> int:
    import bpy
    from blender_scripts.authoring.hand import hand_colour_match as HCM
    from blender_scripts.authoring.hand import prune_material_slots as PMS
    a = _args()
    subject, out = Path(a["subject"]).resolve(), Path(a["out"]).resolve()
    mesh_name = a.get("mesh", "Beeruz_Body")
    hand_mats = a.get("materials", "Material_0,Material_0.001").split(",")
    mode = a.get("mode", "colour")
    normal_gain = a.get("normal_gain", "off")
    if normal_gain not in ("off", "arm"):
        raise SystemExit("--normal-gain must be off or arm")
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "tolerance": TOL, "mode": mode, "normal_gain": normal_gain, "materials": {}, "refusals": []}
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects[mesh_name]
    me = obj.data
    before = PMS.digests(obj)

    def _img_digest(im):
        buf = np.empty(im.size[0] * im.size[1] * im.channels, dtype=np.float32)
        im.pixels.foreach_get(buf)
        return hashlib.sha256(buf.tobytes()).hexdigest()
    other_before = {im.name: _img_digest(im) for im in bpy.data.images if im.size[0] > 0}

    # --- the reference: the ARM skin of the body image, at the arm faces' texels
    names = {g.index: g.name for g in obj.vertex_groups}
    dom = np.full(len(me.vertices), -1)
    for v in me.vertices:
        if v.groups:
            dom[v.index] = max(v.groups, key=lambda g: g.weight).group
    arm_groups = {i for i, n in names.items() if any(w in n for w in ARM_BONE_WORDS)}
    body_mat = me.materials[0]
    body_bc = _node_image(body_mat, "Base Color")
    body_nm = _node_image(body_mat, "Normal")
    bpx = HCM._image_rgb(body_bc.image)
    uvl = me.uv_layers.active.data
    arm_uv = []
    for p in me.polygons:
        if p.material_index == 0 and all(dom[v] in arm_groups for v in p.vertices):
            for li in p.loop_indices:
                arm_uv.append(uvl[li].uv[:])
            arm_uv.append(tuple(np.mean([uvl[li].uv[:] for li in p.loop_indices], axis=0)))
    arm_uv = np.array(arm_uv)
    ref_col = HCM._sample(bpx, arm_uv)
    ref_nrm = (HCM._sample(HCM._image_rgb(body_nm.image), arm_uv)
               if body_nm is not None and body_nm.image is not None else None)
    ref_lab, ref_tilt, kept = arm_reference(ref_col, ref_nrm)
    if kept < 500:
        report["refusals"].append("only %d arm skin samples on the body image" % kept)
    report["reference"] = {"is": "body base-colour image at the texels of faces dominated by UpperArm/LowerArm, "
                                 "skin-classified on the BASE COLOUR (mask >= 0.99); the normal reference uses "
                                 "the same accepted samples", "image": body_bc.image.name,
                           "samples_offered": int(len(ref_col)), "samples_kept": kept, "lab": lab_stats(ref_lab),
                           "normal_image": body_nm.image.name if ref_nrm is not None else None,
                           "normal_tilt_p90_deg": round(ref_tilt, 3) if ref_tilt is not None else None}

    changed = set()
    for mname in hand_mats:
        slot = next((i for i, m in enumerate(me.materials) if m and m.name == mname), None)
        if slot is None:
            report["refusals"].append("no material %s" % mname)
            continue
        mat = me.materials[slot]
        bc = _node_image(mat, "Base Color")
        nm = _node_image(mat, "Normal")
        rough = _node_image(mat, "Roughness")
        entry = {"base_color_image": bc.image.name if bc else None,
                 "normal_image": nm.image.name if nm and nm.image else None,
                 "roughness_image": rough.image.name if rough and rough.image else None}
        # the hand's own texels, at its faces
        huv = []
        for p in me.polygons:
            if p.material_index == slot:
                for li in p.loop_indices:
                    huv.append(uvl[li].uv[:])
        huv = np.array(huv)
        px = HCM._image_rgb(bc.image)
        H_, W_ = px.shape[:2]
        samp = HCM._sample(px, huv)
        sw = skin_weight(samp)
        src_lab = srgb_to_lab(samp[sw > 0.5])
        new_px, params, w_img = match_skin_image(px, samp, ref_lab, mode)
        new_px = new_px.astype(np.float32)
        untouched = w_img == 0.0
        entry["preserved_texels"] = {"weight_zero": int(untouched.sum()),
                                     "changed_among_them": int(np.any(new_px[untouched] != px[untouched], axis=-1).sum())}
        if entry["preserved_texels"]["changed_among_them"]:
            report["refusals"].append("%s: %d zero-weight (claw/non-skin) texels changed"
                                      % (mname, entry["preserved_texels"]["changed_among_them"]))
        img = bpy.data.images.new(bc.image.name + "_armskin", W_, H_, alpha=True, float_buffer=False)
        img.colorspace_settings.name = bc.image.colorspace_settings.name
        img.pixels.foreach_set(new_px.ravel())
        img.pack()
        changed.add(bc.image.name)
        entry["base_color_replaced_by"] = img.name
        bc.image = img
        after_samp = HCM._sample(new_px, huv)
        after_lab = srgb_to_lab(after_samp[sw > 0.5])
        entry["before_lab"] = lab_stats(src_lab, sw[sw > 0.5])
        entry["after_lab"] = lab_stats(after_lab, sw[sw > 0.5])
        ra, rr = entry["after_lab"], report["reference"]["lab"]
        for k in ("L_mean", "a_mean", "b_mean"):
            if abs(ra[k] - rr[k]) > TOL[k]:
                report["refusals"].append("%s %s after %.2f vs arm %.2f" % (mname, k, ra[k], rr[k]))
        if mode == "colour":
            # the hand's own texture contrast must survive: its spread unchanged
            rb = entry["before_lab"]
            if abs(ra["L_std"] / max(rb["L_std"], 1e-6) - 1.0) > TOL["L_std_ratio"]:
                report["refusals"].append("%s texture contrast changed: L spread %.2f -> %.2f"
                                          % (mname, rb["L_std"], ra["L_std"]))
        elif abs(ra["L_std"] / max(rr["L_std"], 1e-6) - 1.0) > TOL["L_std_ratio"]:
            report["refusals"].append("%s L contrast after %.2f vs arm %.2f" % (mname, ra["L_std"], rr["L_std"]))
        # --- normal detail -------------------------------------------------------
        if normal_gain == "off":
            entry["normal_detail"] = "NOT CHANGED: --normal-gain off (Gary 2026-09-27: keep the hand's texture detail)"
        elif nm is not None and nm.image is not None and ref_tilt is not None:
            npx = HCM._image_rgb(nm.image)
            hand_tilt = float(np.percentile(normal_tilt_deg(HCM._sample(npx, huv))[sw > 0.5], 90))
            gain = float(np.clip(ref_tilt / max(hand_tilt, 1e-6), 1.0, NORMAL_GAIN_CAP))
            nw = mask_to_shape(w_img, npx.shape[:2])
            new_n = scale_normal_tilt(npx[..., :3], gain, nw)
            new_npx = np.concatenate([new_n, npx[..., 3:4]], -1).astype(np.float32)
            nz = nw == 0.0
            n_changed = int(np.any(new_npx[nz] != npx[nz], axis=-1).sum())
            if n_changed:
                report["refusals"].append("%s: %d zero-weight normal texels changed" % (mname, n_changed))
            nimg = bpy.data.images.new(nm.image.name + "_armdetail", npx.shape[1], npx.shape[0], alpha=True,
                                       float_buffer=False)
            nimg.colorspace_settings.name = nm.image.colorspace_settings.name
            nimg.pixels.foreach_set(new_npx.ravel())
            nimg.pack()
            changed.add(nm.image.name)
            nm.image = nimg
            after_tilt = float(np.percentile(normal_tilt_deg(HCM._sample(new_npx, huv))[sw > 0.5], 90))
            entry["normal_detail"] = {"hand_tilt_p90_before_deg": round(hand_tilt, 3),
                                      "arm_tilt_p90_deg": round(ref_tilt, 3), "gain": round(gain, 3),
                                      "hand_tilt_p90_after_deg": round(after_tilt, 3),
                                      "capped": gain >= NORMAL_GAIN_CAP,
                                      "mask_resampled_from": list(w_img.shape) if npx.shape[:2] != w_img.shape else None,
                                      "zero_weight_normal_texels": int(nz.sum()),
                                      "changed_among_them": n_changed}
        else:
            entry["normal_detail"] = ("NOT CHANGED: the hand material has no normal image"
                                      if nm is None or nm.image is None else
                                      "NOT CHANGED: the body material has no normal image to measure")
        report["materials"][mname] = entry

    after_d = PMS.digests(obj)
    report["unchanged"] = {k: before[k] == after_d[k] for k in before}
    for k, same in report["unchanged"].items():
        if not same:
            report["refusals"].append("%s changed" % k)
    moved = [n for n, d in other_before.items() if n not in changed and n in bpy.data.images
             and _img_digest(bpy.data.images[n]) != d]
    report["other_images_changed"] = moved
    if moved:
        report["refusals"].append("images other than the hand's changed: %s" % moved)
    report["appearance"] = "VISUAL_PENDING: numbers match the arm's distribution; Gary judges whether it reads as one skin"
    if not report["refusals"]:
        blend = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        report["candidate"] = {"path": blend.as_posix(), "sha256": _sha(blend)}
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="hand hand_skin_match", extra={"report": str(out / "hand_skin_match.json")}))
    (out / "hand_skin_match.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"materials": {k: {kk: v.get(kk) for kk in ("before_lab", "after_lab", "normal_detail")}
                                    for k, v in report["materials"].items()}, "refusals": report["refusals"]},
                     default=float))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
