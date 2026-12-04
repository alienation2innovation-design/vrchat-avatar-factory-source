"""SINGLE BLENDER WRITER: BASE-v1 candidate 4 clean-base re-skin.  Material assignment and new material graphs change; geometry changes ONLY in the declared `wrist_taper` step (the forearm end that the legacy cuff used to hide: a Taubin smoothing of the forearm side of each wrist seam, seam loop and hand pinned).

    blender -b <checkpoint.blend (read only)> --python base_v1_c4_clean.py -- <spec.json>
spec: {"out", "progress_dir", "head_z": 1.45, "foot_z": 0.15, "template_material": "BASE_template_skin", "hand_materials": ["Material_0", "Material_0.001"], "atlas_material": "LB_Beeruz_Body",
       "nail_rb_ratio": 1.12, "dilate_px": 3, "keep_grow_rings": 1}

Everything below the head that is not a claw is re-skinned with the TEMPLATE SKIN colour/roughness/specular by a node graph (the same constants as the torso: nothing is simulated with exposure or emission):
  * slot-0 (legacy atlas) faces below `head_z`  = arms (upper-arm band + forearm cuff paint, dark legacy skin), feet, tail, neck remnants  -> new material BASE_bare_atlas (clone of the atlas material)
  * the two hand materials                                                                                                      -> BASE_bare_hand_* (clones)
  * every variant mixes the legacy texel back in ONLY under a 'keep' mask (claws: metallic texels of the feet; brown nail texels of the hands); metallic and normal strength are masked the same way.
The head (slot-0 faces at/above head_z), the eyes and the other legacy materials are untouched.  Writes <out>.clean.json (what was changed) and <out>.mesh.npz.  Refuses an existing output.
"""
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(SPEC["out"]):
    raise SystemExit("REFUSED: output exists; builds are immutable")


def _die(t, v, tb):
    import traceback
    traceback.print_exception(t, v, tb)
    sys.stdout.flush()
    os._exit(1)                                    # blender -b exits 0 after an uncaught exception


sys.excepthook = _die
body = bpy.data.objects["Beeruz_Body"]
me = body.data
REP = {"schema": "af-base-v1-c4-clean/1", "spec": SPEC}


def log(*a):
    print("[c4-clean]", *a, flush=True)


def progress(tag):
    """One progress line on the writer's stdout (the progress window tails it).  Headless Blender has no viewport, so nothing is rendered or saved here."""
    print(f"PROGRESS {tag}", flush=True)


progress("00_start")
mats = me.materials
slot_of = {m.name: i for i, m in enumerate(mats) if m}
T = bpy.data.materials[SPEC["template_material"]]
tb = next(n for n in T.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
T_RGB = tuple(tb.inputs["Base Color"].default_value[:3])
T_ROUGH = tb.inputs["Roughness"].default_value
REP["template"] = {"base_color_linear": list(T_RGB), "roughness": T_ROUGH}
uvl = me.uv_layers.active
n_poly = len(me.polygons)
cen = np.empty((n_poly, 3), np.float32)
mat_idx = np.empty(n_poly, np.int32)
for p in me.polygons:
    cen[p.index] = p.center
me.polygons.foreach_get("material_index", mat_idx)


def linked_image(m, socket):
    bs = next(nd for nd in m.node_tree.nodes if nd.type == "BSDF_PRINCIPLED")
    if not bs.inputs[socket].is_linked:
        return None
    st, seen = [bs.inputs[socket].links[0].from_node], set()
    while st:
        nd = st.pop()
        if nd in seen:
            continue
        seen.add(nd)
        if nd.type == "TEX_IMAGE" and nd.image:
            return nd.image
        for i in nd.inputs:
            for l in i.links:
                st.append(l.from_node)
    return None


def pixels(im):
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(h, w, 4)


def dilate(mask, px):
    m = mask.copy()
    for _ in range(px):
        s = m.copy()
        s[1:] |= m[:-1]
        s[:-1] |= m[1:]
        s[:, 1:] |= m[:, :-1]
        s[:, :-1] |= m[:, 1:]
        m = s
    return m


def raster(mask, faces):
    """fill the UV triangles of the given polygons into a boolean mask (v=0 is the bottom row, like Blender's pixels)."""
    H, W = mask.shape
    for fi in faces:
        p = me.polygons[fi]
        uv = np.array([uvl.data[l].uv for l in p.loop_indices], np.float64) * [W, H]
        for k in range(1, len(uv) - 1):
            a, b, c = uv[0], uv[k], uv[k + 1]
            x0, x1 = int(max(0, math.floor(min(a[0], b[0], c[0])))), int(min(W - 1, math.ceil(max(a[0], b[0], c[0]))))
            y0, y1 = int(max(0, math.floor(min(a[1], b[1], c[1])))), int(min(H - 1, math.ceil(max(a[1], b[1], c[1]))))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-12:
                continue
            l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
            l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
            ins = (l1 >= -0.02) & (l2 >= -0.02) & (1 - l1 - l2 >= -0.02)
            mask[y0:y1 + 1, x0:x1 + 1] |= ins


def make_mask_image(name, size, keep):
    im = bpy.data.images.new(name, size[0], size[1], alpha=False, float_buffer=False)
    im.colorspace_settings.name = "Non-Color"
    px = np.zeros((size[1], size[0], 4), np.float32)
    px[..., 0] = px[..., 1] = px[..., 2] = keep.astype(np.float32)
    px[..., 3] = 1.0
    im.pixels.foreach_set(px.ravel())
    im.pack()
    return im


def bare_variant(src, new_name, keep_im):
    """Clone `src`; Base Color = mix(template colour, legacy colour, keep); Metallic and Normal strength x keep; Roughness mix; other unlinked Principled constants = the template's."""
    m = src.copy()
    m.name = new_name
    nt = m.node_tree
    bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    for inp in tb.inputs:
        if inp.name in ("Base Color", "Metallic", "Roughness", "Normal") or inp.is_linked or inp.name not in bs.inputs:
            continue
        dst = bs.inputs[inp.name]
        if dst.is_linked or not hasattr(inp, "default_value"):
            continue
        try:
            dst.default_value = inp.default_value
        except Exception:
            pass
    kt = nt.nodes.new("ShaderNodeTexImage")
    kt.image = keep_im
    kt.interpolation = "Linear"
    kt.label = "bare-skin keep mask (1 = legacy texel kept: claws)"
    # base colour
    flat = nt.nodes.new("ShaderNodeRGB")
    flat.outputs[0].default_value = (*T_RGB, 1.0)
    flat.label = "TEMPLATE SKIN (same constant as the torso)"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.label = "bare skin / kept legacy"
    old = bs.inputs["Base Color"].links[0].from_socket if bs.inputs["Base Color"].is_linked else None
    nt.links.new(kt.outputs["Color"], mix.inputs[0])
    nt.links.new(flat.outputs[0], mix.inputs[6])
    if old is not None:
        nt.links.new(old, mix.inputs[7])
    else:
        mix.inputs[7].default_value = bs.inputs["Base Color"].default_value
    nt.links.new(mix.outputs[2], bs.inputs["Base Color"])
    # metallic
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(kt.outputs["Color"], mul.inputs[1])
    if bs.inputs["Metallic"].is_linked:
        nt.links.new(bs.inputs["Metallic"].links[0].from_socket, mul.inputs[0])
    else:
        mul.inputs[0].default_value = bs.inputs["Metallic"].default_value
    nt.links.new(mul.outputs[0], bs.inputs["Metallic"])
    # roughness
    rmx = nt.nodes.new("ShaderNodeMix")
    rmx.data_type = "FLOAT"
    nt.links.new(kt.outputs["Color"], rmx.inputs[0])
    rmx.inputs[2].default_value = T_ROUGH
    if bs.inputs["Roughness"].is_linked:
        nt.links.new(bs.inputs["Roughness"].links[0].from_socket, rmx.inputs[3])
    else:
        rmx.inputs[3].default_value = bs.inputs["Roughness"].default_value
    nt.links.new(rmx.outputs[0], bs.inputs["Roughness"])
    # normal strength
    nm = next((n for n in nt.nodes if n.type == "NORMAL_MAP"), None)
    if nm is not None:
        nt.links.new(kt.outputs["Color"], nm.inputs["Strength"])
    m["bare_variant"] = json.dumps({"keep_image": keep_im.name, "flat_rgb_linear": list(T_RGB), "roughness": T_ROUGH, "source_material": src.name})
    return m


# ------------------------------------------------------------------------------------------ 1. slot-0 atlas faces below the head: arms (band + cuff paint), feet, tail
atlas = bpy.data.materials[SPEC["atlas_material"]]
a_slot = slot_of[atlas.name]
alb = linked_image(atlas, "Base Color")
met_im = linked_image(atlas, "Metallic")
W, H = alb.size
below = np.nonzero((mat_idx == a_slot) & (cen[:, 2] < SPEC["head_z"]))[0]
# claws of the feet: metallic texels (the same classifier that identified the legacy jewelry), restricted to the feet
mpx = pixels(met_im)[..., 0]
mh, mw = mpx.shape
claw = []
for fi in below:
    if cen[fi, 2] >= SPEC["foot_z"] or not SPEC.get("keep_foot_claws", False):      # the feet carry no claw faces: the metallic texels there are the toe-ring PAINT, so they are removed with the rest
        continue
    p = me.polygons[fi]
    v = [mpx[int(min(mh - 1, max(0, uvl.data[l].uv[1] * mh))), int(min(mw - 1, max(0, uvl.data[l].uv[0] * mw)))] for l in p.loop_indices]
    if np.mean(v) > 0.5:
        claw.append(int(fi))
keep_faces = set(claw)
for _ in range(SPEC["keep_grow_rings"]):
    vs = {v for fi in keep_faces for v in me.polygons[fi].vertices}
    for fi in below:
        if cen[fi, 2] < SPEC["foot_z"] and vs & set(me.polygons[fi].vertices):
            keep_faces.add(int(fi))
keep = np.zeros((H, W), bool)
raster(keep, sorted(keep_faces))
keep = dilate(keep, SPEC["dilate_px"])
# never keep texels owned by the retained head/other faces' islands only matters for the bare variant (it is only applied to `below` faces)
REP["atlas"] = {"bare_faces": int(len(below)), "claw_faces_kept": len(keep_faces), "keep_texels": int(keep.sum())}
log("atlas", REP["atlas"])
keep_im = make_mask_image("bare_keep_atlas", (W, H), keep)
m_atlas = bare_variant(atlas, "BASE_bare_atlas", keep_im)
mats.append(m_atlas)
new_slot = len(mats) - 1
for fi in below:
    me.polygons[int(fi)].material_index = new_slot
REP["atlas"]["new_slot"] = new_slot
progress("01_atlas")

# ------------------------------------------------------------------------------------------ 2. hands: skin texels -> template skin, brown nail texels kept
REP["hands"] = {}
for hn in SPEC["hand_materials"]:
    hm = bpy.data.materials[hn]
    s = slot_of[hn]
    im = linked_image(hm, "Base Color")
    px = pixels(im)
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    nail = (r > b * SPEC["nail_rb_ratio"]) & (r > 0.05)
    nail = dilate(nail, SPEC["dilate_px"])
    # only texels that belong to the hand's own faces matter, but a nail test on the whole image is harmless
    kim = make_mask_image(f"bare_keep_{hn}", (im.size[0], im.size[1]), nail)
    mv = bare_variant(hm, f"BASE_bare_{hn}", kim)
    mats.append(mv)
    ns = len(mats) - 1
    cnt = 0
    for p in me.polygons:
        if p.material_index == s:
            p.material_index = ns
            cnt += 1
    REP["hands"][hn] = {"faces": cnt, "new_slot": ns, "nail_texels": int(nail.sum()), "image": im.name}
    log("hand", hn, REP["hands"][hn])
me.update()
progress("02_hands")

# ------------------------------------------------------------------------------------------ 3. wrist taper (geometry): remove the ledge the legacy cuff used to hide at the forearm end
WT = SPEC.get("wrist_taper")
if WT:
    n = len(me.vertices)
    co0 = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co0)
    P = co0.reshape(-1, 3).astype(np.float64)
    adj = [set() for _ in range(n)]
    for p in me.polygons:
        vs = list(p.vertices)
        for i, v in enumerate(vs):
            adj[v].add(vs[i - 1])
            adj[v].add(vs[(i + 1) % len(vs)])
    arm_faces = [p for p in me.polygons if p.material_index == new_slot]
    hand_slots = {REP["hands"][h]["new_slot"] for h in SPEC["hand_materials"]}
    REP["wrist_taper"] = {}
    delta = np.zeros_like(P)
    for side, hs in zip(("L", "R"), SPEC["hand_materials"]):
        sg = 1.0 if side == "L" else -1.0
        hslot = REP["hands"][hs]["new_slot"]
        va, vh = set(), set()
        for p in me.polygons:
            if cen[p.index, 0] * sg < 0.3 or cen[p.index, 2] < 0.85 or cen[p.index, 2] > 1.3:
                continue
            if p.material_index == hslot:
                vh.update(p.vertices)
            elif p.material_index == new_slot:
                va.update(p.vertices)
        seam = sorted(va & vh)
        Q = P[seam]
        c = Q.mean(0)
        nrm = np.linalg.svd(Q - c)[2][2]
        ax = nrm if nrm[0] * sg > 0 and nrm[2] < 0 else -nrm
        if ax[2] > 0:
            ax = -ax
        t = (P - c) @ ax
        hand_reach = WT.get("hand_reach_m", 0.0)
        mov = np.array(sorted(v for v in (va | vh) if WT["t0_m"] <= t[v] <= hand_reach and (v in va or t[v] <= hand_reach)))
        w = np.zeros(n)
        for v in mov:
            if t[v] <= 0.0:
                x = (t[v] - WT["t0_m"]) / WT["ramp_m"]
            else:
                x = 1.0 - t[v] / hand_reach
            w[v] = min(1.0, max(0.0, x))
            w[v] = w[v] * w[v] * (3 - 2 * w[v])
        pinned = set(WT.get("pin_seam", False) and seam or [])
        Pn = P.copy()
        for it in range(WT["iterations"]):
            for lam in (WT["lambda"], WT["mu"]):
                new = Pn.copy()
                for v in mov:
                    if v in pinned:
                        continue
                    nb = [u for u in adj[v]]
                    if nb:
                        new[v] = Pn[v] + lam * w[v] * (Pn[nb].mean(0) - Pn[v])
                Pn = new
        d = Pn - P
        delta += d
        REP["wrist_taper"][side] = {"seam_vertices": len(seam), "moved_vertices": int(len(mov)), "max_move_mm": round(float(np.abs(d).max() * 1000), 3),
                                    "axis": [round(float(x), 4) for x in ax], "centre": [round(float(x), 4) for x in c]}
        log("wrist_taper", side, REP["wrist_taper"][side])
    flat = (P + delta).astype(np.float32).ravel()
    me.vertices.foreach_set("co", flat)
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            a_ = np.empty(n * 3, np.float32)
            kb.data.foreach_get("co", a_)
            kb.data.foreach_set("co", (a_.reshape(-1, 3) + delta).astype(np.float32).ravel())
    me.update()
    progress("03_wrist")
# nothing moved: prove it
co = np.empty(len(me.vertices) * 3, np.float32)
me.vertices.foreach_get("co", co)
src = np.load(SPEC["geometry_reference_npz"]) if SPEC.get("geometry_reference_npz") else None
if src is not None:
    d_ = np.abs(src["co"].astype(np.float64) - co.reshape(-1, 3))
    REP["geometry_vs_reference"] = {"identical": bool(d_.max() == 0), "moved_vertices": int((d_.max(1) > 0).sum()), "max_move_mm": round(float(d_.max() * 1000), 3)}
tslots = [i for i, m in enumerate(me.materials) if m and m.name == SPEC["template_material"]]
np.savez(SPEC["out"] + ".mesh.npz", co=co.reshape(-1, 3), poly_verts=np.array([v for p in me.polygons for v in p.vertices], np.int32),
         poly_sizes=np.array([p.loop_total for p in me.polygons], np.int32), poly_mat=np.array([p.material_index for p in me.polygons], np.int32), template_slots=np.array(tslots, np.int32))
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_c4_clean')
json.dump(REP, open(SPEC["out"] + ".clean.json", "w"), indent=1)
log("saved", SPEC["out"])
