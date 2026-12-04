"""Body-part identification and surface scan of a generated source model, at `source_comparison_intake` (contracts/workflow/avatar-route.json).

WHY (Gary, 2026-11-14).  A Meshy result arrives as one unnamed mesh.  Until now the factory learned what a forearm in it looked like only after a candidate had been built from it, and a
defect that was already in the source (Lord Z's diagonal forearm ridges) was carried forward as "faithful to the source".  This module reads the ORIGINAL file, with no application:

  identify   bind the result to avatar, task, source sha256, body part and side.  The part is located from the avatar's DECLARED anatomy (contracts/anatomy/<avatar>.json: axes, side
             sign, rest pose, arm chains) and from landmarks when the avatar supplies them; without landmarks the limb is localized from the surface alone and the record says how far
             that goes.  It records which faces were selected, how, and what separates them from the opposite side, from clothing and from the adjacent parts.  Ambiguity is a state
             with its reason, never a guess.
  scan       cross-sections, taper, wrist-to-hand proportion, a ridge measurement of the bare geometry, per-band colour (what is skin and what covers it), and matched geometry-only
             and textured views around the surface plus a wider view of elbow, wrist and hand.  Missing views, obscured bands and uncertain numbers are listed.
  gate       `evaluate` joins the bound scan against the live source, mapping, contract and the avatar's standing rejections; factory.qa.approval_readiness reads it, so a subject
             whose scan shows a defect Gary rejected is REWORK and an uncertain identification stays in internal review.  Matching the source never clears a rejected defect.
  reuse      a scan is keyed by source bytes + region mapping + anatomy + contract + tool version; a repeat intake returns it, a change of any input makes a new one, and a change of
             the applicable review makes the binding stale.

Nothing here approves anything, and a measurement is not a visual verdict: the views exist so that reviewers look."""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np

SCHEMA = "af-source-part-scan/1"
BINDING_SCHEMA = "af-source-part-scan-binding/1"
TOOL_VERSION = "1"
CONTRACT = "contracts/workflow/source-part-scan.json"
IDENTIFIED, AMBIGUOUS, WRONG_SIDE, UNSUPPORTED = "IDENTIFIED", "AMBIGUOUS", "WRONG_SIDE", "UNSUPPORTED_PART_TYPE"
PRESENT, ABSENT, UNCERTAIN = "PRESENT", "ABSENT", "UNCERTAIN"


class ScanRefused(Exception):
    """The scan did not happen; nothing was written."""


# --------------------------------------------------------------------------- small helpers
def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _sha_text(p):
    """sha256 of a tracked TEXT file with line endings normalised, so the same commit hashes the same on every checkout"""
    return hashlib.sha256(Path(p).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()


def _canon(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ScanRefused("a zero-length direction cannot orient a part")
    return v / n


def load_contract(repo):
    doc = _jload(Path(repo) / CONTRACT)
    if not isinstance(doc, dict) or doc.get("schema") != "af-source-part-scan-contract/1":
        raise ScanRefused("%s cannot be read" % CONTRACT)
    return doc


def region_parts(region):
    """('forearm', 'Left') from 'forearm-left'; (region, None) when the name carries no side."""
    seg, _, side = str(region).rpartition("-")
    return (seg, side.capitalize()) if side in ("left", "right") and seg else (str(region), None)


# --------------------------------------------------------------------------- reading the file
def read_mesh(path):
    """{P, F, UV, FM, images, materials, space} of a model file, read without any application.  `.glb`: every primitive with node transforms baked; FM is each face's own material;
    `images` maps a material to its decoded base colour image (None when it has none, cannot be decoded, or uses another UV set than TEXCOORD_0); `materials` records per material
    which maps it carries.  `.npz` (fixtures and exported snapshots): P, F and optionally UV, image: one material, space 'anatomy' unless it says otherwise."""
    path = Path(path)
    none = {"normal": False, "metallic-roughness": False, "occlusion": False, "emissive": False}
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as d:
            F = np.asarray(d["F"], np.int64)
            img = np.asarray(d["image"], np.uint8) if "image" in d.files and "UV" in d.files else None
            return {"P": np.asarray(d["P"], float), "F": F, "UV": np.asarray(d["UV"], float) if "UV" in d.files else None, "FM": np.zeros(len(F), np.int64), "images": {0: img}, "uvmaps": {0: dict(_PLAIN_UV)},
                    "materials": {0: {"base colour": img is not None, **none, "uv_mapping": _PLAIN_UV["describe"] if img is not None else None, "why_no_base_colour": None if img is not None else "the file carries no image and UV"}},
                    "space": str(d["space"]) if "space" in d.files else "anatomy", "primitives": 1, "named": False}
    from factory.carrier.glb_model import Model
    m = Model.load(path)
    FM = np.asarray(m.FM, np.int64).copy()
    at = 0
    for count, assigned in _primitive_assignments(path, len(FM)):          # the shared reader files a primitive with NO material under index 0; here it stays unassigned (-1)
        if assigned is None:
            FM[at:at + count] = -1
        at += count
    images, materials, uvmaps = {}, {}, {}
    for mi in sorted(set(FM.tolist())):
        if mi < 0:
            images[mi], uvmaps[mi] = None, dict(_PLAIN_UV)
            materials[mi] = {"base colour": False, **none, "uv_mapping": None,
                             "why_no_base_colour": "these faces have no material assigned (the glTF default material carries no texture); another material's texture is never borrowed"}
            continue
        mat = m.materials[mi] if 0 <= mi < len(m.materials) else {}
        pbr = mat.get("pbrMetallicRoughness") or {}
        img, why, uvmap = None, None, dict(_PLAIN_UV)
        ref = pbr.get("baseColorTexture")
        if not isinstance(ref, dict):
            why = "the material has no base colour texture"
        else:
            uvmap, why = _uv_mapping(ref, m.textures, m.samplers, pbr.get("baseColorFactor"))
            if why is None:
                why = _visibility(mat, uvmap)
            if why is None:
                try:
                    from PIL import Image
                    rgba = np.asarray(Image.open(io.BytesIO(m.images[m.base_image_index(mi)])).convert("RGBA"))
                    img = np.ascontiguousarray(rgba[:, :, :3])
                    if uvmap["alpha_mode"] != "OPAQUE":                    # OPAQUE ignores alpha altogether; MASK and BLEND decide what is visible from it
                        uvmap["alpha"] = np.ascontiguousarray(rgba[:, :, 3])
                except Exception as exc:  # noqa: BLE001  -- a texture that cannot be decoded is unknown coverage, not a failed scan
                    img, why = None, "its base colour image cannot be decoded (%s)" % type(exc).__name__
        images[mi], uvmaps[mi] = img, uvmap
        materials[mi] = {"base colour": img is not None, "normal": "normalTexture" in mat, "metallic-roughness": "metallicRoughnessTexture" in pbr, "occlusion": "occlusionTexture" in mat,
                         "emissive": "emissiveTexture" in mat, "uv_mapping": uvmap["describe"] if img is not None else None, "why_no_base_colour": why,
                         "visibility": _VISIBILITY[uvmap["alpha_mode"]] % uvmap if img is not None else None}
    return {"P": np.asarray(m.P, float), "F": np.asarray(m.F, np.int64), "UV": np.asarray(m.U, float), "FM": FM, "images": images, "materials": materials, "uvmaps": uvmaps, "space": "gltf",
            "primitives": int(len(set(FM.tolist()))), "named": m.node_name != "Meshy_Source"}


_PLAIN_UV = {"matrix": None, "wrap": [10497, 10497], "factor": [1.0, 1.0, 1.0, 1.0], "alpha_mode": "OPAQUE", "alpha_cutoff": 0.5, "alpha": None, "describe": "TEXCOORD_0 as stored, repeating"}
_WRAPS = {10497: "repeating", 33071: "clamped", 33648: "mirrored"}
_VISIBILITY = {"OPAQUE": "OPAQUE: every texel is shown, alpha is ignored",
               "MASK": "MASK: a texel whose alpha (image alpha times the factor's alpha) is below %(alpha_cutoff)g is not shown at all",
               "BLEND": "BLEND: a fully opaque texel is shown, a texel with zero alpha is not shown, and a partly transparent one is not established"}
# material extensions that leave the base colour and its visibility as the core material states them; any other may replace or hide the base colour, so it is unreadable coverage
_MATERIAL_EXT_NO_EFFECT = ("KHR_materials_unlit", "KHR_materials_emissive_strength", "KHR_materials_ior", "KHR_materials_specular")
SHOWN, NOT_SHOWN, NOT_ESTABLISHED = 0, 1, 2


def _visibility(mat, uvmap):
    """Record the material's alpha mode and cutoff in `uvmap`; returns why the material's visible colour cannot be read (None when it can)."""
    other = sorted(k for k in (mat.get("extensions") or {}) if k not in _MATERIAL_EXT_NO_EFFECT)
    if other:
        return "the material uses extension(s) %s, which this scanner does not implement" % ", ".join(other)
    mode = mat.get("alphaMode", "OPAQUE")
    if mode not in _VISIBILITY:
        return "the material's alpha mode %r is not one this scanner implements" % (mode,)
    cut = mat.get("alphaCutoff", 0.5)
    if isinstance(cut, bool) or not isinstance(cut, (int, float)) or not math.isfinite(cut) or cut < 0:
        return "the material's alpha cutoff cannot be read"
    uvmap["alpha_mode"], uvmap["alpha_cutoff"] = mode, float(cut)
    return None


def _to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(l):
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(np.maximum(l, 0.0), 1 / 2.4) - 0.055)


def _shown_colour(image, um, x, y):
    """(rgb 0..255 float, state) of the texels (x, y) of a material's base colour image AS THE MATERIAL SHOWS THEM: the image is sRGB-encoded and the base colour factor multiplies
    it in LINEAR light (glTF 2.0), so the same visible colour reads the same whether it is baked into the image or supplied by the factor; the alpha mode decides whether the texel
    is shown at all.  Measurements and views both read colour through this one function."""
    rgb = image[y, x].astype(float)
    f = um["factor"]
    if f[:3] != [1.0, 1.0, 1.0]:
        rgb = 255.0 * _to_srgb(_to_linear(rgb / 255.0) * np.asarray(f[:3]))
    state = np.full(len(rgb), SHOWN, np.int8)
    mode = um["alpha_mode"]
    if mode != "OPAQUE":
        a = (um["alpha"][y, x].astype(float) / 255.0 if um.get("alpha") is not None else 1.0) * f[3] * np.ones(len(rgb))
        if mode == "MASK":
            state[a < um["alpha_cutoff"]] = NOT_SHOWN
        else:
            state[a < 0.999] = NOT_ESTABLISHED
            state[a <= 0.001] = NOT_SHOWN
    return rgb, state


def _primitive_assignments(path, faces):
    """[(face count, material index or None)] for every primitive in the order the shared reader (factory.carrier.glb_model.Model.load) concatenates them.  None = the primitive
    assigns no material.  Raises when the walk does not account for exactly the faces the reader returned."""
    from factory.qa import face_fidelity as FF
    js, _ = FF._glb_parts(path)
    nodes = js.get("nodes", [])
    scene = (js.get("scenes") or [{}])[js.get("scene", 0)] if js.get("scenes") else {}
    roots = scene.get("nodes")
    if roots is None:
        child = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in child]
    out = []

    def visit(i):
        n = nodes[i]
        if "mesh" in n:
            for prim in js["meshes"][n["mesh"]].get("primitives", []):
                acc = prim["indices"] if "indices" in prim else prim["attributes"]["POSITION"]
                mat = prim.get("material")
                out.append((int(js["accessors"][acc]["count"]) // 3, mat if isinstance(mat, int) and not isinstance(mat, bool) else None))
        for c in n.get("children", []):
            visit(c)
    for r in roots:
        visit(r)
    if sum(c for c, _ in out) != faces:
        raise ScanRefused("the primitives of %s do not account for the faces read from it: which material each face uses cannot be established" % Path(path).name)
    return out


def _uv_mapping(ref, textures, samplers, factor):
    """(mapping, why_unreadable) for a base colour texture reference: the stored TEXCOORD_0 through the KHR_texture_transform it declares (offset, rotation, scale), the sampler's
    wrap modes and the material's colour factor.  Anything else that changes which texel a face shows (another UV set, an extension this scanner does not implement, an unknown
    wrap mode, a malformed transform) is unreadable coverage, never the plain mapping."""
    uvmap = dict(_PLAIN_UV)
    ext = ref.get("extensions") or {}
    other = sorted(k for k in ext if k != "KHR_texture_transform")
    if other:
        return uvmap, "its base colour texture uses extension(s) %s, which this scanner does not implement" % ", ".join(other)
    tt = ext.get("KHR_texture_transform")
    if tt is not None and not isinstance(tt, dict):
        return uvmap, "its KHR_texture_transform cannot be read"
    # the UV set that takes effect: the transform's own texCoord OVERRIDES the texture reference's; only the effective one decides whether this scanner can read it
    tc = tt["texCoord"] if (tt is not None and "texCoord" in tt) else ref.get("texCoord", 0)
    if isinstance(tc, bool) or not isinstance(tc, int) or tc < 0:
        return uvmap, "the UV set its base colour selects cannot be read"
    if tc != 0:
        return uvmap, "its base colour uses another UV set than TEXCOORD_0 (TEXCOORD_%d), which this scanner does not read" % tc
    said = []
    if tt is not None:
        try:
            ox, oy = (float(v) for v in tt.get("offset", [0.0, 0.0]))
            sx, sy = (float(v) for v in tt.get("scale", [1.0, 1.0]))
            rot = float(tt.get("rotation", 0.0))
        except (TypeError, ValueError, AttributeError):
            return uvmap, "its KHR_texture_transform cannot be read"
        c, sn = math.cos(rot), math.sin(rot)
        M = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1.0]]) @ np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1.0]]) @ np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1.0]])
        if not np.isfinite(M).all():
            return uvmap, "its KHR_texture_transform cannot be read"
        if not np.allclose(M, np.eye(3)):
            uvmap["matrix"] = [[round(float(v), 9) for v in r] for r in M]
            said.append("KHR_texture_transform offset [%g, %g] rotation %g scale [%g, %g]" % (ox, oy, rot, sx, sy))
    ti = ref.get("index")
    tex = textures[ti] if isinstance(ti, int) and 0 <= ti < len(textures) else {}
    si = tex.get("sampler")
    smp = samplers[si] if isinstance(si, int) and 0 <= si < len(samplers) else {}
    wrap = [smp.get("wrapS", 10497), smp.get("wrapT", 10497)]
    if any(w not in _WRAPS for w in wrap):
        return uvmap, "its sampler uses a wrap mode this scanner does not implement (%s)" % wrap
    uvmap["wrap"] = wrap
    if factor is not None:
        try:
            f = [float(v) for v in factor]
            if len(f) != 4 or not np.isfinite(f).all() or min(f) < 0.0 or max(f) > 1.0:    # glTF: exactly four numbers (RGBA, linear), each 0 to 1
                raise ValueError
        except (TypeError, ValueError):
            return uvmap, "its base colour factor cannot be read"
        uvmap["factor"] = f
        if f != [1.0, 1.0, 1.0, 1.0]:
            said.append("base colour factor %s applied in linear light" % [round(v, 4) for v in f])
    if said or wrap != [10497, 10497]:
        uvmap["describe"] = "TEXCOORD_0, %s" % "; ".join(said + ["%s / %s" % (_WRAPS[wrap[0]], _WRAPS[wrap[1]])])
    return uvmap, None


def _texel_uv(u, v, uvmap):
    """The (u, v) in [0, 1] that the texture is actually sampled at for stored coordinates (u, v): the declared transform, then the wrap mode of each axis."""
    M = uvmap.get("matrix")
    if M is not None:
        u, v = M[0][0] * u + M[0][1] * v + M[0][2], M[1][0] * u + M[1][1] * v + M[1][2]
    out = []
    for x, w in ((u, uvmap["wrap"][0]), (v, uvmap["wrap"][1])):
        x = np.asarray(x, float)
        if w == 33071:
            x = np.clip(x, 0.0, 1.0)
        elif w == 33648:
            x = np.mod(x, 2.0)
            x = np.where(x > 1.0, 2.0 - x, x)
        else:
            x = np.mod(x, 1.0)
        out.append(x)
    return out[0], out[1]


def to_anatomy_space(P, space, anatomy):
    """The source positions in the avatar's declared axes.  Only the declared system `up Z, forward -Y` is supported; a glTF file (y up, front +z) maps (x, y, z) -> (x, -z, y), the
    map the intake already documents."""
    cs = (anatomy or {}).get("coordinate_system") or {}
    if cs.get("up") != "Z" or cs.get("forward") != "-Y":
        raise ScanRefused("the anatomy contract declares axes this scan does not support (up %r, forward %r)" % (cs.get("up"), cs.get("forward")))
    if space == "gltf":
        return np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1), "glTF (x, y, z) -> declared (x, -z, y)"
    if space == "anatomy":
        return np.asarray(P, float), "already in the declared axes"
    raise ScanRefused("unknown source space %r" % space)


def weld(P, F):
    """(positions, faces, map) with exactly coincident positions joined, in memory only, so that a plane cut closes across UV seams."""
    q = np.round(P, 7)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    Fw = inv[F]
    keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    return uniq, Fw, keep


# --------------------------------------------------------------------------- orientation and limb localization (no landmarks)
def orientation_evidence(B, anatomy):
    """What in the surface itself says which way the figure faces, so that 'left' is a finding and not an assumption: the feet.  Under each ankle, the sole reaches further
    FORWARD than behind (each foot is read on its own, so a tail or hem on the midline is not mistaken for one).  Returns {facing, forward_reach_m, back_reach_m, why}; facing is CONSISTENT, CONTRADICTS or UNESTABLISHED."""
    z0, H = float(B[:, 2].min()), float(B[:, 2].max() - B[:, 2].min())
    low = B[B[:, 2] < z0 + 0.03 * H]
    ank = B[(B[:, 2] > z0 + 0.07 * H) & (B[:, 2] < z0 + 0.12 * H)]
    reach = []
    for sg in (1.0, -1.0):                                                 # each foot on its own: a tail or a hem on the midline is not a foot
        a = ank[ank[:, 0] * sg > 0.03 * H]
        if len(a) < 20:
            continue
        xc, yc = float(np.median(a[:, 0])), float(np.median(a[:, 1]))
        sole = low[np.abs(low[:, 0] - xc) < 0.05 * H]
        if len(sole) >= 20:
            reach.append((yc - float(np.percentile(sole[:, 1], 2)), float(np.percentile(sole[:, 1], 98)) - yc))
    if len(reach) < 2:
        return {"facing": "UNESTABLISHED_NO_FEET", "why": "two feet with ankles above them could not be read at the bottom of the figure"}
    fwd, back = float(np.mean([r[0] for r in reach])), float(np.mean([r[1] for r in reach]))
    out = {"forward_reach_m": round(fwd, 4), "back_reach_m": round(back, 4), "height_m": round(H, 4)}
    if abs(fwd - back) < 0.015 * H:
        out.update(facing="UNESTABLISHED", why="the soles reach %.0f mm forward and %.0f mm back of the ankles: no toe direction under either ankle, so front and back (and with them left and right) are interchangeable"
                   % (fwd * 1000, back * 1000))
    elif fwd > back:
        out.update(facing="CONSISTENT", why="the soles reach %.0f mm forward of the ankles and %.0f mm back: the toes point along the declared forward axis" % (fwd * 1000, back * 1000))
    else:
        out.update(facing="CONTRADICTS", why="the soles reach %.0f mm BACK of the ankles and %.0f mm forward: the figure faces against the declared forward axis, so the declared side sign would name the wrong arm"
                   % (back * 1000, fwd * 1000))
    return out


def _temp_frame(origin, axis, length=1.0):
    from factory.limbs.frames import SegmentFrame
    axis = _unit(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    flex = _unit(ref - axis * float(ref @ axis))
    return SegmentFrame("probe", "-", np.asarray(origin, float), axis, flex, np.cross(axis, flex), float(length), "probe", {})


def _crop(V, Fw, origin, axis, t0, t1, rmax):
    t = (V - origin) @ axis
    r = np.linalg.norm((V - origin) - np.outer(t, axis), axis=1)
    ok = (t > t0) & (t < t1) & (r < rmax)
    return np.where(ok[Fw].all(1))[0]


def locate_arm(V, Fw, side_sign, anatomy):
    """Localize one arm of a whole figure from the surface alone.  Assumes only what the anatomy contract declares: a rest pose with the arms away from the trunk (a_pose / t_pose),
    so the lateral extreme of the declared side is the hand.  Returns the limb line (tip, distal axis), a girth profile along it, and the SURFACE landmarks it can support: the
    wrist as the first girth minimum proximal of the hand, the elbow as the next girth minimum proximal of the forearm's fullest section.  These are surface landmarks, not joints."""
    from factory.limbs import sections as S
    pose = ((anatomy or {}).get("rest_pose") or {}).get("space")
    if pose not in ("a_pose", "t_pose"):
        return {"ok": False, "why": "the anatomy contract declares rest pose %r; automatic arm localization supports a_pose and t_pose only" % pose}
    H = float(V[:, 2].max() - V[:, 2].min())
    tip = V[int(np.argmax(side_sign * V[:, 0]))]
    near = V[np.linalg.norm(V - tip, axis=1) < 0.25 * H]
    c = near.mean(0)
    ax = np.linalg.svd(near - c, full_matrices=False)[2][0]
    ax = ax if float(ax @ (tip - c)) > 0 else -ax
    origin = c
    for _ in range(3):                                                    # refit the line through slab centroids of the forearm stretch
        t = (V - origin) @ ax
        r = np.linalg.norm((V - origin) - np.outer(t, ax), axis=1)
        tt = float(((tip - origin) @ ax))
        cents = []
        for a in np.arange(tt - 0.30 * H, tt - 0.10 * H, 0.01 * H):
            sel = (t > a) & (t <= a + 0.01 * H) & (r < 0.08 * H)
            if sel.sum() >= 8:
                cents.append(V[sel].mean(0))
        if len(cents) < 6:
            break
        cents = np.asarray(cents)
        origin = cents.mean(0)
        d = np.linalg.svd(cents - origin, full_matrices=False)[2][0]
        ax = d if float(d @ ax) > 0 else -d
    tip_t = float((tip - origin) @ ax)
    tip_on = origin + ax * tip_t                                           # the tip projected onto the limb line
    faces = _crop(V, Fw, tip_on, ax, -0.40 * H, 0.03 * H, 0.09 * H)
    Fc = Fw[faces]
    step = 0.004 * H
    stations = []
    for k in range(1, int(0.36 * H / step)):
        d = k * step
        fr = _temp_frame(tip_on - ax * d, -ax)
        sec = S.section_from_cut(V, Fc, fr, 0.0)
        stations.append({"d": d, "valid": bool(sec.validity.ok), "eq_radius": float(sec.measure.eq_radius) if sec.measure is not None and sec.validity.ok else None, "rings": int(sec.rings_found)})
    ds = np.array([s["d"] for s in stations])
    rad = np.array([s["eq_radius"] if s["eq_radius"] else np.nan for s in stations])
    out = {"ok": True, "tip": tip_on.tolist(), "axis_distal": ax.tolist(), "height_m": H, "droop_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, -ax[2])))), 2),
           "profile": [{"d_mm": round(float(a) * 1000, 1), "eq_radius_mm": (round(float(b) * 1000, 2) if b == b else None)} for a, b in zip(ds, rad)], "landmarks": {}, "limits": []}
    good = np.where(~np.isnan(rad))[0]
    if len(good) < 12:
        out["limits"].append("fewer than 12 closed sections along the limb: no girth profile")
        return out
    sm = np.full(len(rad), np.nan)
    for i in good:
        w = rad[max(0, i - 2):i + 3]
        sm[i] = np.nanmean(w)

    def minimum(start, prominence):
        """first local minimum at or after index `start` (going proximal) that the profile rises out of by `prominence` on the proximal side and that follows a fall of the same size"""
        peak, i = -np.inf, start
        while i < len(sm):
            if sm[i] == sm[i]:
                peak = max(peak, sm[i])
                if sm[i] < peak * (1 - prominence):
                    j = i
                    lo = i
                    while j < len(sm) and (sm[j] != sm[j] or sm[j] < sm[lo] * (1 + prominence)):
                        if sm[j] == sm[j] and sm[j] < sm[lo]:
                            lo = j
                        j += 1
                    if j < len(sm):
                        return lo
                    return None
            i += 1
        return None

    def spread(i, tol=0.03):
        a = b = i
        while a - 1 >= 0 and sm[a - 1] == sm[a - 1] and sm[a - 1] < sm[i] * (1 + tol):
            a -= 1
        while b + 1 < len(sm) and sm[b + 1] == sm[b + 1] and sm[b + 1] < sm[i] * (1 + tol):
            b += 1
        return float(ds[b] - ds[a]) / 2.0

    wi = minimum(int(good[0]), 0.12)
    if wi is None:
        out["limits"].append("no girth minimum proximal of the hand: the wrist cannot be placed from the surface")
        return out
    out["landmarks"]["wrist"] = {"kind": "surface_girth_minimum", "d_mm": round(float(ds[wi]) * 1000, 1), "point": (tip_on - ax * ds[wi]).tolist(), "eq_radius_mm": round(float(sm[wi]) * 1000, 2),
                                 "uncertainty_mm": round(max(spread(wi), step) * 1000, 1)}
    ei = minimum(wi + 1, 0.04)
    if ei is None:
        out["limits"].append("no girth minimum proximal of the forearm's fullest section: the elbow cannot be placed from the surface (a straight arm shows no bend to read)")
        return out
    out["landmarks"]["elbow"] = {"kind": "surface_girth_minimum", "d_mm": round(float(ds[ei]) * 1000, 1), "point": (tip_on - ax * ds[ei]).tolist(), "eq_radius_mm": round(float(sm[ei]) * 1000, 2),
                                 "uncertainty_mm": round(max(spread(ei), step) * 1000, 1)}
    return out


# --------------------------------------------------------------------------- identification
def _frame(segment, side, elbow, wrist, flexion, source):
    from factory.limbs.frames import SegmentFrame
    elbow, wrist = np.asarray(elbow, float), np.asarray(wrist, float)
    axis = _unit(wrist - elbow)
    f = np.asarray(flexion, float)
    f = _unit(f - axis * float(f @ axis))
    return SegmentFrame(segment, side, elbow, axis, f, np.cross(axis, f), float(np.linalg.norm(wrist - elbow)), source, {})


def identify(mesh, anatomy, region, region_type, contract, landmarks=None, landmarks_declared=False):
    """Identify `region` in the source.  Returns the identification record and a private working set (arrays) for the scan.
    status IDENTIFIED | AMBIGUOUS | WRONG_SIDE | UNSUPPORTED_PART_TYPE, with `reasons` naming exactly what is not established."""
    segment, side = region_parts(region)
    spec = ((contract.get("part_types") or {}).get(region_type) or {}).get("segments", {}).get(segment)
    rec = {"region": region, "region_type": region_type, "segment": segment, "side": side, "status": AMBIGUOUS, "reasons": [], "evidence": {}, "method": None}
    if spec is None:
        rec.update(status=UNSUPPORTED, reasons=["no identification is implemented for region type %r segment %r (%s part_types)" % (region_type, segment, CONTRACT)])
        return rec, None
    if anatomy is None:
        rec["reasons"].append("the avatar has no anatomy contract: axes, side sign and rest pose are undeclared, so no part can be named")
        return rec, None
    chains = {c.get("side") for c in anatomy.get(spec["chain"]) or [] if isinstance(c, dict)}
    if side not in chains:
        rec["reasons"].append("the anatomy contract declares no %s entry for side %r" % (spec["chain"], side))
        return rec, None
    B, axis_map = to_anatomy_space(mesh["P"], mesh["space"], anatomy)
    V, Fw, keep = weld(B, mesh["F"])
    lip = (anatomy["coordinate_system"].get("side_sign") or {}).get("left_is_positive")
    if not isinstance(lip, bool):
        rec["reasons"].append("the anatomy contract does not declare coordinate_system.side_sign.left_is_positive: which x direction is the avatar's left is undeclared")
        return rec, None
    sign = (1.0 if lip else -1.0) * (1.0 if side == "Left" else -1.0)
    Hz = float(np.ptp(B[:, 2]))
    trunk = B[np.abs(B[:, 2] - (B[:, 2].min() + 0.55 * Hz)) < 0.05 * Hz]
    mid = float((np.percentile(trunk[:, 0], 5) + np.percentile(trunk[:, 0], 95)) / 2) if len(trunk) > 20 else 0.0      # the figure's own midline: a figure need not stand on the origin
    shift = np.array([mid, 0.0, 0.0])
    whole = float(np.ptp(B[:, 0])) > 0.35 * Hz and orientation_evidence(V - shift, anatomy).get("facing") != "UNESTABLISHED_NO_FEET"   # a figure has two feet under it; a part does not
    if whole:
        B, V = B - shift, V - shift
    else:
        mid = 0.0
    rec["evidence"]["source_form"] = {"vertices": int(len(B)), "faces": int(len(mesh["F"])), "primitives": mesh.get("primitives"), "named_parts": bool(mesh.get("named")),
                                      "form": "whole figure in one mesh" if whole else "standalone part", "axis_map": axis_map, "welded_vertices": int(len(V)), "midline_x_m": round(mid, 5),
                                      "note": "coordinates in this record are relative to the figure's midline"}
    facing = orientation_evidence(V, anatomy) if whole else {"facing": "NOT_APPLICABLE", "why": "a standalone part carries no figure to face"}
    rec["evidence"]["facing"] = facing
    auto = locate_arm(V, Fw, sign, anatomy) if whole else {"ok": False, "why": "automatic localization is implemented for a whole figure; a standalone part needs landmarks"}
    rec["evidence"]["automatic_localization"] = {k: v for k, v in auto.items() if k != "profile"}
    work = {"B": B, "V": V, "Fw": Fw, "keep": keep, "auto": auto, "sign": sign, "whole": whole}
    lm = landmarks
    if lm:
        P0, P1 = np.asarray(lm[spec["proximal"]], float), np.asarray(lm[spec["distal"]], float)
        al = lm.get("alignment")
        if al:                                                             # landmarks recorded in another space (a candidate's): p_source = (p - offset) / scale
            P0, P1 = (P0 - np.asarray(al["offset"], float)) / float(al["scale"]), (P1 - np.asarray(al["offset"], float)) / float(al["scale"])
        P0, P1 = P0 - np.array([mid, 0.0, 0.0]), P1 - np.array([mid, 0.0, 0.0])
        flex = lm.get("flexion")
        rec["method"] = "landmarks"
        rec["evidence"]["landmarks"] = {"proximal": spec["proximal"], "distal": spec["distal"], "points_source_space": [P0.tolist(), P1.tolist()], "records": lm.get("records"),
                                        "alignment": al, "kind": lm.get("kind", "supplied")}
        mid_x = float(((P0 + P1) / 2)[0])
        if whole and mid_x * sign <= 0:
            rec.update(status=WRONG_SIDE, reasons=["the supplied landmarks lie at x = %+.3f m, on the %s side of the declared axes, but the region is declared %s"
                                                  % (mid_x, "Right" if side == "Left" else "Left", side)])
            return rec, work
        if whole and auto.get("ok"):
            ax = np.asarray(auto["axis_distal"])
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(_unit(P1 - P0) @ ax)))))
            off = float(np.linalg.norm((((P0 + P1) / 2) - np.asarray(auto["tip"])) - ax * float((((P0 + P1) / 2) - np.asarray(auto["tip"])) @ ax)))
            rec["evidence"]["landmarks_vs_surface"] = {"axis_angle_deg": round(ang, 2), "midpoint_off_limb_line_mm": round(off * 1000, 1)}
            for name, P in ((spec["proximal"], P0), (spec["distal"], P1)):
                a = (auto.get("landmarks") or {}).get(name)
                if a:
                    rec["evidence"]["landmarks_vs_surface"][name + "_supplied_minus_surface_mm"] = round((float((np.asarray(auto["tip"]) - P) @ ax) - a["d_mm"] / 1000.0) * 1000, 1)
            tol = contract["identification"]
            if ang > tol["max_axis_angle_deg"] or off > tol["max_off_limb_fraction_of_height"] * auto["height_m"]:
                rec["reasons"].append("the supplied landmarks do not lie on the %s arm the surface shows (axis %.1f deg from the limb line, midpoint %.0f mm off it)" % (side, ang, off * 1000))
                return rec, work
            gaps = {k[:-len("_supplied_minus_surface_mm")]: v for k, v in rec["evidence"]["landmarks_vs_surface"].items() if k.endswith("_supplied_minus_surface_mm")}
            lim = tol["max_landmark_surface_gap_fraction_of_height"] * auto["height_m"] * 1000
            if not gaps:
                rec["reasons"].append("the surface shows no %s or %s to check the supplied landmarks against: WHERE along the limb they lie is not established" % (spec["proximal"], spec["distal"]))
            unchecked = [n for n in (spec["proximal"], spec["distal"]) if n not in gaps and n in ("elbow", "wrist")]
            rec["evidence"]["landmarks_vs_surface"]["not_checkable_from_surface"] = unchecked
            rec["evidence"]["landmarks_vs_surface"]["authority"] = "the avatar's tracked landmark record" if landmarks_declared else "supplied by the caller"
            if unchecked and not landmarks_declared:                       # nothing in the surface says where that landmark is; only the avatar's own hash-bound record may assert it
                rec["reasons"].append("the surface cannot check the supplied %s (it shows none), and the landmarks do not come from the avatar's tracked landmark record: where the segment begins is an unverified claim"
                                      % " or ".join(unchecked))
            for name, gap in gaps.items():
                if abs(gap) > lim:                                         # on the limb line is not enough: the landmarks must be at this part of it
                    rec["reasons"].append("the supplied %s lies %.0f mm along the limb from the %s the surface shows (limit %.0f mm): the landmarks are on this arm but not at this part"
                                          % (name, abs(gap), name, lim))
            if rec["reasons"]:
                return rec, work
        elif whole:
            rec["reasons"].append("the limb could not be localized from the surface (%s), so the supplied landmarks cannot be checked against it" % (auto.get("why") or "no limb line"))
            return rec, work
        if not whole:
            rec["reasons"].append("a standalone part: the file holds no figure, so its side is what the intake declares (%s), not something this file establishes" % side)
    elif auto.get("ok") and {spec["proximal"], spec["distal"]} <= set(auto.get("landmarks") or {}):
        a0, a1 = auto["landmarks"][spec["proximal"]], auto["landmarks"][spec["distal"]]
        P0, P1, flex = np.asarray(a0["point"]), np.asarray(a1["point"]), None
        rec["method"] = "automatic_surface_localization"
        length = float(np.linalg.norm(P1 - P0))
        worst = max(a0["uncertainty_mm"], a1["uncertainty_mm"]) / 1000.0
        rec["evidence"]["boundary_uncertainty"] = {"proximal_mm": a0["uncertainty_mm"], "distal_mm": a1["uncertainty_mm"], "length_mm": round(length * 1000, 1),
                                                   "worst_fraction_of_length": round(worst / length, 3) if length > 0 else None,
                                                   "kind": "surface girth minima; these are not joints, and station fractions measured from them are not comparable with joint-framed ones"}
        if length <= 0 or worst / length > contract["identification"]["max_boundary_uncertainty_fraction"]:
            rec["reasons"].append("no landmarks were supplied and the surface places the %s and %s only to within %.0f mm on a %.0f mm segment (limit %.0f%% of its length)"
                                  % (spec["proximal"], spec["distal"], worst * 1000, length * 1000, contract["identification"]["max_boundary_uncertainty_fraction"] * 100))
    else:
        rec["method"] = "automatic_surface_localization"
        rec["reasons"].append("no landmarks were supplied and automatic localization could not place the segment: %s" % (auto.get("why") or "; ".join(auto.get("limits") or []) or "no surface landmark"))
        return rec, work
    if whole and facing["facing"] != "CONSISTENT":
        rec["reasons"].append("side not established from the source: %s" % facing["why"])
    if flex is None:                                                       # no flexion direction supplied: use the vertical plane through the limb, and say so
        flex, flex_src = np.array([0.0, 0.0, 1.0]), "vertical plane through the segment axis (no flexion direction supplied; section width and depth are not anatomical)"
    else:
        flex_src = lm.get("flexion_source", "supplied flexion direction")
    frame = _frame(segment, side, P0, P1, flex, flex_src)
    sel = contract["selection"]
    t = (V - frame.origin) @ frame.axis
    r = np.linalg.norm((V - frame.origin) - np.outer(t, frame.axis), axis=1)
    m = sel["margin_fraction"] * frame.length
    okv = (t >= -m) & (t <= frame.length + m) & (r < sel["max_radius_m"])
    crop = np.where(okv[Fw].all(1) & keep)[0]
    core = (t >= 0) & (t <= frame.length) & (r < sel["max_radius_m"])
    faces = np.where(core[Fw].all(1) & keep)[0]
    if len(faces) < 50:
        rec["reasons"].append("only %d faces lie between the landmarks: there is no surface there to scan" % len(faces))
        return rec, work
    cx = V[np.unique(Fw[faces])][:, 0]
    rec["evidence"]["selection"] = {"faces": int(len(faces)), "face_indices_sha256": hashlib.sha256(np.sort(faces).astype(np.int64).tobytes()).hexdigest(),
                                    "rule": "source triangles wholly between the two landmark planes and within %.0f mm of the segment axis; coincident positions joined in memory only" % (sel["max_radius_m"] * 1000),
                                    "context_faces": int(len(crop)), "context_rule": "the same, extended %.0f%% of the length past each landmark" % (sel["margin_fraction"] * 100)}
    rec["evidence"]["opposite_side"] = {"x_range_m": [round(float(cx.min()), 4), round(float(cx.max()), 4)], "declared_side_sign": "+x" if sign > 0 else "-x",
                                        "entirely_on_declared_side": bool((cx * sign > 0).all()) if whole else None,
                                        "distance_from_midline_mm": round(float(np.abs(cx).min()) * 1000, 1) if whole else None}
    if whole and not (cx * sign > 0).all():
        rec["reasons"].append("the selection crosses the midline: it is not one side's limb")
    rec["frame"] = frame.to_json()
    if whole and auto.get("ok"):
        tip, axd = np.asarray(auto["tip"]), np.asarray(auto["axis_distal"])
        rec["evidence"]["segment_on_limb_mm"] = {"proximal_from_tip": round(float((tip - P0) @ axd) * 1000, 1), "distal_from_tip": round(float((tip - P1) @ axd) * 1000, 1), "figure_height_mm": round(auto["height_m"] * 1000, 1)}
    rec["status"] = IDENTIFIED if not rec["reasons"] else AMBIGUOUS
    work.update(frame=frame, faces=faces, crop=crop, t=t, r=r)
    return rec, work


# --------------------------------------------------------------------------- measurements
def _face_colours(mesh, faces):
    """(colours, known, shown): each face's base colour AS ITS OWN MATERIAL SHOWS IT at its own UV (_shown_colour); `known` is False where that material has no readable base colour
    or the face is partly transparent; `shown` is False where the material makes the face invisible (nothing is seen there, whatever its colour)"""
    col, known, shown = np.zeros((len(faces), 3)), np.zeros(len(faces), bool), np.ones(len(faces), bool)
    if mesh.get("UV") is None:
        return col, known, shown
    uv, fm = mesh["UV"][mesh["F"][faces]].mean(1), mesh["FM"][faces]
    for mi in sorted(set(fm.tolist())):
        img = mesh["images"].get(mi)
        if img is None:
            continue
        sel = fm == mi
        h, w = img.shape[:2]
        um = mesh["uvmaps"][mi]
        tu, tv = _texel_uv(uv[sel, 0], uv[sel, 1], um)                    # the coordinates the texture is really sampled at, not the stored ones
        x = np.clip(tu * (w - 1), 0, w - 1).astype(int)
        y = np.clip(tv * (h - 1), 0, h - 1).astype(int)
        col[sel], state = _shown_colour(img, um, x, y)
        known[sel], shown[sel] = state != NOT_ESTABLISHED, state != NOT_SHOWN
    return col, known, shown


def _materials_of(mesh, faces):
    """[{material, faces, base colour, other maps..., why_no_base_colour}] for the materials the given faces actually use"""
    fm = mesh["FM"][faces]
    return [{"material": int(mi), "faces": int((fm == mi).sum()), **mesh["materials"].get(mi, {})} for mi in sorted(set(fm.tolist()))]


def colour_bands(mesh, work, contract):
    """What covers the surface, band by band along the segment and a little past each end.  Each face is read from its own material.  The skin reference is the median colour of the
    selection's own middle (fractions 0.3 to 0.7): it ASSUMES the middle of the segment is bare, and says so.  A band where few faces match is a candidate garment or accessory
    band (obscured).  A band where faces use a material this scanner cannot read is UNKNOWN coverage: neither skin nor cover is established there."""
    frame, Fw, V = work["frame"], work["Fw"], work["V"]
    crop = work["crop"]
    col, known, shown = _face_colours(mesh, crop)
    used = _materials_of(mesh, crop)
    if not known.any():
        return {"status": "UNMEASURED", "why": "none of the selected faces' materials carries a readable base colour image and UV (%s)"
                % "; ".join(sorted({str(u.get("why_no_base_colour")) for u in used})), "materials": used}
    frac = ((V[Fw[crop]].mean(1) - frame.origin) @ frame.axis) / frame.length
    mid = (frac > 0.3) & (frac < 0.7) & known & shown
    if mid.sum() < 20:
        return {"status": "UNMEASURED", "why": "too few readable, visible faces in the middle of the segment to take a skin reference", "materials": used}
    ref = np.median(col[mid], axis=0)
    tol, lim, unk = contract["colour"]["match_distance_rgb"], contract["colour"]["min_skin_fraction"], contract["colour"]["max_unknown_fraction"]
    nsec, cell_min = int(contract["colour"]["sectors"]), int(contract["colour"]["min_cell_faces"])
    cen = V[Fw[crop]].mean(1) - frame.origin
    sector = np.floor((np.degrees(np.arctan2(cen @ frame.depth, cen @ frame.flexion)) % 360.0) / (360.0 / nsec)).astype(int) % nsec
    match = (np.linalg.norm(col - ref, axis=1) < tol) & shown             # a face the material does not show is never skin, whatever colour its texel has
    bands, patches, edges = [], [], np.round(np.arange(-0.3, 1.31, 0.1), 2)
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (frac >= a) & (frac < b)
        row = {"from": float(a), "to": float(b), "faces": int(sel.sum()), "skin_fraction": None, "unknown_fraction": round(float((~known[sel]).mean()), 3) if sel.any() else None,
               "inside_segment": bool(b > 0 and a < 1)}
        k = sel & known
        row["not_visible_fraction"] = round(float((~shown[sel]).mean()), 3) if sel.any() else None
        if k.sum() >= 5:
            row["skin_fraction"] = round(float(match[k].mean()), 3)
            row["median_rgb"] = [int(v) for v in np.median(col[k & shown], axis=0)] if (k & shown).any() else None
        cells = []                                                         # the same band, sector by sector around the limb: a covered patch must not vanish into a band average
        for si in range(nsec):
            c = sel & (sector == si)
            ck = c & known
            if c.sum() < cell_min or ck.sum() < cell_min or (~known[c]).mean() > unk:
                cells.append(None)                                         # not established in this cell (too few faces, or faces this scanner cannot read)
                continue
            f = round(float(match[ck].mean()), 3)
            cells.append(f)
            if f < lim:
                patches.append({"from": float(a), "to": float(b), "sector": si, "around_deg": [round(si * 360.0 / nsec, 1), round((si + 1) * 360.0 / nsec, 1)], "skin_fraction": f,
                                "median_rgb": [int(v) for v in np.median(col[ck & shown], axis=0)] if (ck & shown).any() else None,
                                "not_visible_fraction": round(float((~shown[ck]).mean()), 3), "inside_segment": row["inside_segment"]})
        row["sector_skin_fraction"] = cells
        bands.append(row)
    obscured = [b for b in bands if b["skin_fraction"] is not None and b["skin_fraction"] < lim]
    unknown = [b for b in bands if b["faces"] >= 5 and (b["skin_fraction"] is None or (b["unknown_fraction"] or 0) > unk)]
    return {"status": "MEASURED", "skin_reference_rgb": [int(v) for v in ref], "assumption": "the middle of the segment (fractions 0.3 to 0.7) is bare skin", "materials": used, "bands": bands,
            "sectors": {"count": nsec, "zero_direction": "the measurement frame's flexion direction, turning toward its depth direction", "min_faces": cell_min},
            "obscured_patches": patches,
            "not_visible_bands": [{k: b.get(k) for k in ("from", "to", "not_visible_fraction", "inside_segment")} for b in bands if (b.get("not_visible_fraction") or 0) > 0],
            "colour_read_as": "the material's visible colour: the sRGB image times the base colour factor in linear light; a face the alpha mode makes invisible is counted as not skin",
            "reading": "a band or patch that does not match the skin reference is something this scan could not read as bare skin (a cover, an accessory, or a marking of another colour); the colour alone does not say which",
            "obscured_bands": [{k: b.get(k) for k in ("from", "to", "skin_fraction", "median_rgb", "not_visible_fraction", "inside_segment")} for b in obscured],
            "unknown_bands": [{k: b.get(k) for k in ("from", "to", "unknown_fraction", "inside_segment")} for b in unknown]}


def measure_sections(work, contract):
    from factory.limbs import sections as S
    V, Fc = work["V"], work["Fw"][work["crop"]]
    cen = S.census(V, Fc, work["frame"], contract["sections"]["fractions"], "m")
    rows = [s.to_json() for s in cen.stations]
    fine = []
    for f in np.round(np.arange(0.0, 1.0001, 0.05), 2):
        s = S.section_from_cut(V, Fc, work["frame"], float(f))
        fine.append({"fraction": float(f), "eq_radius": float(s.measure.eq_radius) if s.measure is not None and s.validity.ok else None,
                     "width": float(s.measure.width) if s.measure is not None and s.validity.ok else None, "depth": float(s.measure.depth) if s.measure is not None and s.validity.ok else None,
                     "status": s.validity.status, "reasons": list(s.validity.reasons)})
    ok = [x for x in fine if x["eq_radius"]]
    taper = {"status": "UNMEASURED", "why": "fewer than five closed sections"}
    if len(ok) >= 5:
        rad = np.array([x["eq_radius"] for x in ok])
        fr = np.array([x["fraction"] for x in ok])
        i = int(np.argmax(rad))
        taper = {"status": "MEASURED", "fullest_at_fraction": float(fr[i]), "fullest_eq_radius_mm": round(float(rad[i]) * 1000, 2), "proximal_eq_radius_mm": round(float(rad[0]) * 1000, 2),
                 "distal_eq_radius_mm": round(float(rad[-1]) * 1000, 2), "distal_over_fullest": round(float(rad[-1] / rad[i]), 3),
                 "rethickens_distally": bool(np.any(np.diff(rad[i:]) > 0.01 * rad[i])), "invalid_stations": [x["fraction"] for x in fine if not x["eq_radius"]],
                 "reading": "the fullness is greatest at %.2f of the span and falls to %.0f%% of that at the distal end" % (fr[i], 100 * rad[-1] / rad[i])}
    return {"stations": rows, "fine_profile": fine, "taper": taper}


def wrist_to_hand(work, contract):
    """Narrowest transverse width around the wrist against the widest of the hand, both along the hand's own wide direction, from vertex extents (so separate fingers do not break it)."""
    frame, V = work["frame"], work["V"]
    L = frame.length
    t = (V - frame.origin) @ frame.axis
    q = (V - frame.origin) - np.outer(t, frame.axis)
    r = np.linalg.norm(q, axis=1)
    reach = contract["wrist_to_hand"]["hand_reach_m"]
    hand = (t > L) & (t < L + reach) & (r < contract["wrist_to_hand"]["max_radius_m"])
    if hand.sum() < 50:
        return {"status": "UNMEASURED", "why": "no hand surface lies distal of the wrist landmark in this source (a standalone part, or the hand is absent)"}
    hq = q[hand] - q[hand].mean(0)
    wdir = np.linalg.svd(hq, full_matrices=False)[2][0]
    wdir = _unit(wdir - frame.axis * float(wdir @ frame.axis))
    rows = []
    step = 0.005
    for a in np.arange(0.7 * L, L + reach, step):
        s = (t >= a) & (t < a + step) & (r < contract["wrist_to_hand"]["max_radius_m"])
        if s.sum() >= 6:
            e = q[s] @ wdir
            rows.append((float(a + step / 2), float(e.max() - e.min())))
    if len(rows) < 8:
        return {"status": "UNMEASURED", "why": "too few slabs around the wrist"}
    a, w = np.array([x[0] for x in rows]), np.array([x[1] for x in rows])
    hi = int(np.argmax(np.where(a > L, w, -1)))
    near = (a > 0.8 * L) & (a < a[hi])
    if not near.any():
        return {"status": "UNMEASURED", "why": "the hand's widest slab is at the wrist landmark itself"}
    ni = int(np.argmin(np.where(near, w, np.inf)))
    return {"status": "MEASURED", "narrowest_mm": round(float(w[ni]) * 1000, 1), "narrowest_at_span": round(float(a[ni] / L), 3), "narrowest_is": "in the hand base, past the wrist landmark" if a[ni] > L else "in the forearm, before the wrist landmark",
            "hand_widest_mm": round(float(w[hi]) * 1000, 1), "hand_widest_at_span": round(float(a[hi] / L), 3), "width_at_wrist_landmark_mm": round(float(w[int(np.argmin(np.abs(a - L)))]) * 1000, 1),
            "ratio": round(float(w[ni] / w[hi]), 3), "direction": "the hand's widest transverse direction",
            "uncertainty": "vertex extents in 5 mm slabs; fingers spread or curled change the hand's widest value; this is a measurement, not a verdict"}


def ridge_scan(work, contract):
    """Is there oblique relief in the BARE GEOMETRY of the segment?  The surface is unwrapped from closed sections into radius(angle, station); each ring's own broad shape
    (angular orders up to the contract's `shape_orders`) is removed, and what is left is NARROW relief; broad masses are not ridges.  A structure tensor of the relief gives its dominant direction and how coherent it is.  Oblique,
    coherent relief above the amplitude threshold is the signature of ridges that wrap the limb diagonally.  Painted shading and the texture maps are NOT measured here (and the normal map is not rendered in the views)."""
    from factory.limbs import sections as S
    cfg = contract["ridges"]
    V, Fc, frame = work["V"], work["Fw"][work["crop"]], work["frame"]
    fr = np.linspace(cfg["from_fraction"], cfg["to_fraction"], cfg["stations"])
    n_ang = cfg["angles"]
    th = (np.arange(n_ang) + 0.5) * 2 * math.pi / n_ang
    R, Rband, used, radii, ell = [], [], [], [], []
    for f in fr:
        s = S.section_from_cut(V, Fc, frame, float(f))
        if s.measure is None or not s.validity.ok or s.ring_xy is None:
            continue
        xy = np.asarray(s.ring_xy, float)
        xy = xy - xy.mean(0)
        a = np.arctan2(xy[:, 1], xy[:, 0]) % (2 * math.pi)
        rr = np.linalg.norm(xy, axis=1)
        o = np.argsort(a)
        a, rr = a[o], rr[o]
        row = np.interp(th, np.concatenate([a - 2 * math.pi, a, a + 2 * math.pi]), np.concatenate([rr, rr, rr]))
        spec = np.fft.rfft(row)
        spec[cfg["shape_orders"] + 1:] = 0
        R.append(row - np.fft.irfft(spec, n_ang))
        low = np.fft.rfft(row)
        ell.append((float(np.angle(low[2])) / 2.0, float(2 * abs(low[2]) / n_ang)))   # the section's own long axis (direction, amplitude)
        low[3:] = 0                                                        # size, offset and ellipse: a limb's own section, whatever way it turns
        Rband.append(np.fft.irfft(spec, n_ang) - np.fft.irfft(low, n_ang))
        radii.append(float(row.mean()))
        used.append(float(f))
    if len(R) < cfg["min_stations"]:
        return {"status": UNCERTAIN, "why": "only %d of %d stations closed: the surface cannot be unwrapped" % (len(R), len(fr)), "stations_used": used}
    R, Rb = np.asarray(R), np.asarray(Rband)
    ds = float(frame.length * (used[-1] - used[0]) / (len(used) - 1))
    da = float(np.mean(radii)) * 2 * math.pi / n_ang
    nar, brd = _tensor(R, da, ds), _tensor(Rb, da, ds)
    need = cfg["min_energy_above_10_deg"]
    out = {"relief_rms_mm": nar["rms_mm"], "relief_p95_mm": nar["p95_mm"], "relief_peak_mm": nar["peak_mm"], "direction_energy_by_angle_deg": nar["split"], "energy_above_10_deg": nar["above10"],
           "direction_note": "the single angle is the DOMINANT direction over the whole segment; the split shows how much of the relief runs at each angle, and the views show where",
           "coherence": nar["coherence"], "ridge_angle_from_axis_deg": nar["angle"], "handedness": nar["handedness"], "stations_used": len(used), "angles": n_ang,
           "broad_band": {"what": "relief in angular orders 3 to %d (strands wider than the narrow ridges), which the narrow measure removes" % cfg["shape_orders"], "relief_rms_mm": brd["rms_mm"],
                          "ridge_angle_from_axis_deg": brd["angle"], "coherence": brd["coherence"], "energy_above_10_deg": brd["above10"], "direction_energy_by_angle_deg": brd["split"]},
           "thresholds": {k2: cfg[k2] for k2 in ("shape_orders", "present_rms_mm", "absent_rms_mm", "absent_peak_mm", "min_coherence", "min_energy_above_10_deg", "broad_twist_rms_mm", "broad_off_axis_share",
                                                  "ellipse_turn_max_deg")},
           "not_measured": "painted shading and every texture map (the views show base colour only; the normal map is not rendered)"}
    rms, p95, p99, coh, ang = nar["rms_mm"], nar["p95_mm"], nar["peak_mm"], nar["coherence"], nar["angle"]
    off_axis = 1.0 - float(brd["split"]["0-4"])                              # share of the broad relief that is NOT running along the limb
    turn = _ellipse_turn(ell)
    out["broad_band"]["energy_off_axis"] = round(off_axis, 3)
    out["section_ellipse"] = {"turn_deg_over_scanned_span": turn["turn_deg"], "mean_amplitude_mm": turn["amplitude_mm"],
                              "note": "how far each section's own long axis turns along the span (a forearm's natural turn is well under %d degrees)" % cfg["ellipse_turn_max_deg"]}
    broad_twist = (brd["rms_mm"] >= cfg["broad_twist_rms_mm"] and off_axis >= cfg["broad_off_axis_share"]) or (turn["amplitude_mm"] >= cfg["broad_twist_rms_mm"] and turn["turn_deg"] > cfg["ellipse_turn_max_deg"])
    if rms >= cfg["present_rms_mm"] and coh >= cfg["min_coherence"] and nar["above10"] >= need:
        out.update(status=PRESENT, reading="narrow relief of %.2f mm rms (95th percentile %.2f mm), %.0f%% of it running more than 10 degrees from the limb axis (dominant direction %.0f degrees, coherence %.2f): "
                   "oblique ridges are in the bare geometry" % (rms, p95, 100 * nar["above10"], ang, coh))
    elif rms < cfg["absent_rms_mm"] and p99 < cfg["absent_peak_mm"] and not broad_twist:
        out.update(status=ABSENT, reading="narrow relief of %.2f mm rms (peak %.2f mm) is below %.2f mm rms and %.2f mm peak, and no broad strands turn around the limb (%.2f mm rms): no ridges in the bare geometry (a bend of the limb's own centreline is not measured here)"
                   % (rms, p99, cfg["absent_rms_mm"], cfg["absent_peak_mm"], brd["rms_mm"]))
    elif broad_twist and rms < cfg["present_rms_mm"]:
        out.update(status=UNCERTAIN, reading="broad strands of %.2f mm rms turn around the limb (%.0f%% of that relief does not run along the axis; the sections' long axis turns %.0f degrees); narrow relief is "
                   "%.2f mm rms: twisted masses or natural forms, the views decide" % (brd["rms_mm"], 100 * off_axis, turn["turn_deg"], rms))
    else:
        out.update(status=UNCERTAIN, reading="narrow relief of %.2f mm rms, dominant direction %.0f degrees from the axis, %.0f%% of it more than 10 degrees oblique, coherence %.2f: neither clearly absent nor "
                   "clearly oblique ridges; the views decide" % (rms, ang, 100 * nar["above10"], coh))
    order2 = []
    for f in used:
        s = S.section_from_cut(V, Fc, frame, float(f))
        order2.append(float(s.measure.pca_semi_major / s.measure.pca_semi_minor))
    out["broad_form"] = {"section_aspect_min": round(min(order2), 3), "section_aspect_max": round(max(order2), 3),
                         "note": "how far the sections depart from round along the span; broad masses change this slowly, ridges do not. Whether masses READ through skin is a visual judgement"}
    work["relief"] = R
    return out


def _ellipse_turn(ell):
    """{turn_deg, amplitude_mm}: how far the sections' long axis turns from the first scanned station to the last (unwrapped), and its mean amplitude"""
    if len(ell) < 2:
        return {"turn_deg": 0.0, "amplitude_mm": 0.0}
    ph = np.unwrap(np.array([e[0] for e in ell]) * 2.0) / 2.0
    return {"turn_deg": round(abs(float(np.degrees(ph[-1] - ph[0]))), 1), "amplitude_mm": round(float(np.mean([e[1] for e in ell])) * 1000, 3)}


def _tensor(R, da, ds):
    """{rms_mm, p95_mm, peak_mm, coherence, angle, above10, split, handedness} of a relief map radius(station, angle): the structure tensor of its gradient.  A ridge runs ACROSS the
    gradient, so the gradient's angle from the around-the-limb direction is the ridge's angle from the limb axis."""
    k = np.array([1.0, 2.0, 1.0]) / 4.0
    Rs = np.apply_along_axis(lambda v: np.convolve(np.concatenate([v[-1:], v, v[:1]]), k, mode="valid"), 1, R)
    gx = (np.roll(Rs, -1, 1) - np.roll(Rs, 1, 1)) / (2 * da)
    gy = np.gradient(Rs, ds, axis=0)
    jxx, jyy, jxy = float((gx * gx).mean()), float((gy * gy).mean()), float((gx * gy).mean())
    tr, det = jxx + jyy, jxx * jyy - jxy * jxy
    l1, l2 = tr / 2 + math.sqrt(max(tr * tr / 4 - det, 0.0)), tr / 2 - math.sqrt(max(tr * tr / 4 - det, 0.0))
    ang = abs(math.degrees(0.5 * math.atan2(2 * jxy, jxx - jyy)))
    ang = ang if ang <= 90 else 180 - ang
    e = gx * gx + gy * gy
    loc = np.degrees(np.arctan2(np.abs(gy), np.abs(gx)))
    tot = float(e.sum())
    split = {"%d-%d" % (a, b): (round(float(e[(loc >= a) & ((loc < b) | (b == 90))].sum() / tot), 3) if tot > 0 else 0.0) for a, b in ((0, 4), (4, 10), (10, 20), (20, 35), (35, 90))}
    return {"rms_mm": round(float(np.sqrt((R * R).mean())) * 1000, 3), "p95_mm": round(float(np.percentile(np.abs(R), 95)) * 1000, 3), "peak_mm": round(float(np.percentile(np.abs(R), 99.5)) * 1000, 3),
            "coherence": round(float((l1 - l2) / (l1 + l2)) if l1 + l2 > 0 else 0.0, 3), "angle": round(ang, 1), "above10": round(float(e[loc >= 10].sum() / tot) if tot > 0 else 0.0, 3), "split": split,
            "handedness": "relief rises toward +angle going distal" if jxy < 0 else "relief rises toward -angle going distal"}


# --------------------------------------------------------------------------- views (software, orthographic)
def _render(P, F, UV, face_images, normals, centre, right, up, toward, w_m, h_m, px_per_m, textured):
    W, Hh = int(round(w_m * px_per_m)), int(round(h_m * px_per_m))
    x = ((P - centre) @ right) * px_per_m + W / 2.0
    y = Hh / 2.0 - ((P - centre) @ up) * px_per_m
    z = (P - centre) @ toward                                              # larger = nearer the camera
    zb = np.full((Hh, W), -np.inf)
    img = np.full((Hh, W, 3), 24, np.uint8)
    light = _unit(toward * 0.75 + up * 0.45 - right * 0.35)
    shade = np.clip(normals @ light, 0.0, 1.0) * 0.75 + 0.25
    for fi, (a, b, c) in enumerate(F):
        image, um = face_images[fi] if (textured and face_images is not None) else (None, None)
        tw = (image.shape[1] - 1, image.shape[0] - 1) if image is not None else None
        xs, ys = x[[a, b, c]], y[[a, b, c]]
        x0, x1, y0, y1 = max(int(xs.min()), 0), min(int(xs.max()) + 1, W - 1), max(int(ys.min()), 0), min(int(ys.max()) + 1, Hh - 1)
        if x0 > x1 or y0 > y1:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        zz = l0 * z[a] + l1 * z[b] + l2 * z[c]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        win = inside & (zz > sub)
        if not win.any():
            continue
        s = (l0 * shade[a] + l1 * shade[b] + l2 * shade[c])[win]
        if tw:
            tu, tv = _texel_uv((l0 * UV[a, 0] + l1 * UV[b, 0] + l2 * UV[c, 0])[win], (l0 * UV[a, 1] + l1 * UV[b, 1] + l2 * UV[c, 1])[win], um)
            u, v = np.clip(tu * tw[0], 0, tw[0]).astype(int), np.clip(tv * tw[1], 0, tw[1]).astype(int)
            rgb, state = _shown_colour(image, um, u, v)                    # the same reading the measurements use
            colr = rgb * (0.55 + 0.45 * s)[:, None]
            part = state == NOT_ESTABLISHED
            colr[part] = np.array([255.0, 0.0, 255.0])[None, :] * (0.4 + 0.6 * s[part])[:, None]    # partly transparent: marked, never guessed
            keep = state != NOT_SHOWN
            if not keep.all():                                             # a texel the material does not show is not drawn and hides nothing behind it
                if not keep.any():
                    continue
                idx = np.argwhere(win)[~keep]
                win[idx[:, 0], idx[:, 1]] = False
                colr = colr[keep]
        elif textured:
            colr = np.array([255.0, 0.0, 255.0])[None, :] * (0.4 + 0.6 * s)[:, None]    # a face whose material has no readable base colour: marked, never guessed
        else:
            colr = np.array([168.0, 160.0, 176.0])[None, :] * s[:, None]
        sub[win] = zz[win]
        img[y0:y1 + 1, x0:x1 + 1][win] = np.clip(colr, 0, 255).astype(np.uint8)
    return img


def render_views(mesh, work, out_dir, contract):
    """Matched geometry-only and textured views: four directions around the segment (elbow up), and a wider pair that shows elbow, wrist and hand together.  Each view is the
    selected surface with its context margin, so nothing of the trunk hides the body side.  Returns the view records; a view that cannot be made is listed with its reason."""
    from PIL import Image, ImageDraw
    frame, B, F = work["frame"], work["B"], mesh["F"]
    cfg = contract["views"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def subset(t0, t1, rmax):
        t = (B - frame.origin) @ frame.axis
        r = np.linalg.norm((B - frame.origin) - np.outer(t, frame.axis), axis=1)
        ok = (t > t0) & (t < t1) & (r < rmax)
        idx = np.where(ok[F].all(1))[0]
        return F[idx], idx

    def normals_of(Fs):
        n = np.zeros_like(B)
        fn = np.cross(B[Fs[:, 1]] - B[Fs[:, 0]], B[Fs[:, 2]] - B[Fs[:, 0]])
        Vw, inv = np.unique(np.round(B, 7), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        acc = np.zeros_like(Vw)
        for k in range(3):
            np.add.at(acc, inv[Fs[:, k]], fn)
        n = acc[inv]
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.where(ln > 1e-12, ln, 1.0)

    L = frame.length
    close, close_i = subset(-cfg["close_margin_fraction"] * L, (1 + cfg["close_margin_fraction"]) * L, cfg["max_radius_m"])
    wide, wide_i = subset(-cfg["wide_proximal_m"], L + cfg["wide_distal_m"], cfg["wide_radius_m"])
    imgs = {"close": [(mesh["images"].get(int(mi)), mesh["uvmaps"].get(int(mi))) for mi in mesh["FM"][close_i]],
            "wide": [(mesh["images"].get(int(mi)), mesh["uvmaps"].get(int(mi))) for mi in mesh["FM"][wide_i]]}
    shown_mats = _materials_of(mesh, np.unique(np.concatenate([close_i, wide_i])))
    nc, nw = normals_of(close), normals_of(wide)
    up = -frame.axis                                                       # elbow at the top
    views, missing = [], []
    has_tex = mesh.get("UV") is not None and any(u.get("base colour") for u in shown_mats)
    if not has_tex:
        missing.append({"views": "every textured view", "why": "none of the shown faces' materials carries a readable base colour image and UV"})
    dirs = [("orbit_%03d" % deg, math.cos(math.radians(deg)) * frame.flexion + math.sin(math.radians(deg)) * frame.depth) for deg in (0, 90, 180, 270)]
    for name, toward in dirs + [("wide_000", frame.flexion), ("wide_090", frame.depth)]:
        toward = _unit(toward)
        right = np.cross(up, toward)
        is_wide = name.startswith("wide")
        Fs, nn = (wide, nw) if is_wide else (close, nc)
        centre = frame.origin + frame.axis * ((L + cfg["wide_distal_m"] - cfg["wide_proximal_m"]) / 2 if is_wide else L / 2)
        h = (L + cfg["wide_distal_m"] + cfg["wide_proximal_m"]) * 1.05 if is_wide else L * (1 + 2 * cfg["close_margin_fraction"]) * 1.08
        w = cfg["wide_radius_m"] * 2.1 if is_wide else cfg["max_radius_m"] * 2.1
        ppm = cfg["wide_px_per_m"] if is_wide else cfg["px_per_m"]
        for treatment in ("geometry", "textured"):
            if treatment == "textured" and not has_tex:
                continue
            img = _render(B, Fs, mesh.get("UV"), imgs["wide" if is_wide else "close"], nn, centre, right, up, toward, w, h, ppm, treatment == "textured")
            pil = Image.fromarray(img)
            d = ImageDraw.Draw(pil)
            for lab, at in (("elbow / proximal landmark", 0.0), ("wrist / distal landmark", 1.0)):
                yy = int(pil.height / 2 - (((frame.origin + frame.axis * (at * L)) - centre) @ up) * ppm)
                d.line([(0, yy), (14, yy)], fill=(240, 200, 40), width=1)
                d.text((16, yy - 5), lab, fill=(240, 200, 40))
            d.text((4, 3), "%s  %s  %s %s" % (name, treatment, work["frame"].segment, work["frame"].side), fill=(255, 255, 255))
            p = out_dir / ("%s_%s.png" % (name, treatment))
            pil.save(p)
            views.append({"name": name, "treatment": treatment, "path": p.name, "sha256": _sha(p), "camera": {"projection": "orthographic", "toward_camera": [round(float(v), 6) for v in toward],
                          "up": [round(float(v), 6) for v in up], "px_per_m": ppm, "centre": [round(float(v), 5) for v in centre]},
                          "shows": "elbow, wrist and hand together" if is_wide else "the segment surface with a %.0f%% margin past each landmark" % (cfg["close_margin_fraction"] * 100)})
    note = ("orbit_000 looks along the frame's flexion direction and each next view turns 90 degrees about the limb axis; these are directions of the measurement frame (%s), not a claim of "
            "anatomical front, back, inner or outer" % frame.flexion_source)
    not_shown = sorted({k for u in shown_mats for k in ("normal", "metallic-roughness", "occlusion", "emissive") if u.get(k)})
    unreadable = [u for u in shown_mats if not u.get("base colour")]
    return {"views": views, "missing": missing, "naming": note,
            "maps_shown": {"geometry": [], "textured": ["base colour"] if has_tex else []}, "maps_in_source_not_shown": not_shown, "materials_of_shown_faces": shown_mats,
            "faces_without_readable_base_colour": {"materials": [u["material"] for u in unreadable], "faces": int(sum(u["faces"] for u in unreadable)),
                                                   "shown_as": "flat magenta in the textured views" if unreadable else None},
            "transparency": "textured views draw each material's visible colour as the measurements read it (image times base colour factor in linear light); a texel its alpha mode makes "
                            "invisible is not drawn, so the background or the surface behind shows there; a partly transparent texel is drawn flat magenta; geometry views ignore materials",
            "lighting": "one fixed key light. Geometry views: smooth normals recomputed from the shown triangles, no material, no texture map of any kind. Textured views: the base colour image ONLY, "
                        "under the same light, each face from its own material; %s" % ("the shown faces' materials also carry %s map(s), which the renderer does NOT show" % ", ".join(not_shown) if not_shown
                                                                                         else "the shown faces' materials carry no other map")}


# --------------------------------------------------------------------------- the scan of one subject
def tool_sha256():
    """This module's own bytes: a changed instrument is a changed scan, without anyone remembering to bump a version."""
    return _sha_text(Path(__file__))


def scan_key(source_sha256, region, region_type, landmarks, anatomy_sha256, contract_sha256, mapping_authority=None):
    """The content key of one scan: source bytes + region mapping + anatomy + contract + tool.  Any change makes a different scan; none of them changing means the same scan."""
    return _canon({"schema": SCHEMA, "tool": TOOL_VERSION, "tool_sha256": tool_sha256(), "mapping_authority": mapping_authority, "source": source_sha256, "region": region, "region_type": region_type, "mapping": landmarks or "automatic",
                   "anatomy": anatomy_sha256, "contract": contract_sha256})


def scan_file(path, *, repo, product, region, region_type, landmarks=None, out_dir, subject=None, landmarks_declared=False):
    """Identify and scan `region` in the model at `path`; write scan.json and the views into `out_dir`.  Returns the scan record."""
    repo = Path(repo)
    contract = load_contract(repo)
    anatomy = _jload(repo / "contracts" / "anatomy" / ("%s.json" % product))
    mesh = read_mesh(path)
    ident, work = identify(mesh, anatomy, region, region_type, contract, landmarks, landmarks_declared=landmarks_declared)
    sha = _sha(path)
    rec = {"schema": SCHEMA, "tool_version": TOOL_VERSION, "product": product, "region": region, "region_type": region_type, "subject": subject or {"kind": "source", "sha256": sha},
           "file": {"path": Path(path).as_posix(), "sha256": sha}, "identification": ident, "measurements": None, "views": None, "explicit_gaps": [],
           "not": "an approval, a visual verdict or a statement about any candidate built from this file"}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = ((contract.get("part_types") or {}).get(region_type) or {}).get("segments", {}).get(ident["segment"]) or {}
    if work is not None and "frame" in work:
        np.save(out_dir / "selected_faces.npy", np.sort(work["faces"]).astype(np.int64))
        meas = {}
        wanted = spec.get("measurements") or []
        if "sections" in wanted:
            meas.update(measure_sections(work, contract))
        if "colour_bands" in wanted:
            meas["colour_bands"] = colour_bands(mesh, work, contract)
        if "wrist_to_hand" in wanted:
            meas["wrist_to_hand"] = wrist_to_hand(work, contract)
        if "ridges" in wanted:
            meas["ridges"] = ridge_scan(work, contract)
        rec["measurements"] = meas
        rec["views"] = render_views(mesh, work, out_dir, contract)
        gaps = rec["explicit_gaps"]
        gaps += ["view: %s (%s)" % (m["views"], m["why"]) for m in rec["views"]["missing"]]
        for st in meas.get("stations") or []:
            if st["status"] != "VALID":
                gaps.append("section at %.2f is not a clean closed ring (%s): its numbers are not quoted" % (st["fraction"], ", ".join(st["reasons"])))
        cb = meas.get("colour_bands") or {}
        if cb.get("status") == "UNMEASURED":
            gaps.append("colour: %s" % cb["why"])
        for b in cb.get("unknown_bands") or []:
            gaps.append("coverage unknown: fractions %.1f to %.1f%s use a material with no readable base colour (%.0f%% of the band's faces); neither skin nor cover is established there"
                        % (b["from"], b["to"], " (INSIDE the segment)" if b["inside_segment"] else "", 100 * (b.get("unknown_fraction") or 1)))
        fw = (rec["views"] or {}).get("faces_without_readable_base_colour") or {}
        if fw.get("faces"):
            gaps.append("%d shown face(s) use material(s) %s with no readable base colour; they are drawn flat magenta in the textured views" % (fw["faces"], fw["materials"]))
        for b in cb.get("not_visible_bands") or []:
            gaps.append("surface not visible: %.0f%% of the faces between fractions %.1f and %.1f%s are made invisible by their material's alpha; no skin is seen there"
                        % (100 * b["not_visible_fraction"], b["from"], b["to"], " (INSIDE the segment)" if b["inside_segment"] else ""))
        for b in cb.get("obscured_bands") or []:
            gaps.append("obscured surface: fractions %.1f to %.1f are %.0f%% skin-coloured (median colour %s)%s" % (b["from"], b["to"], 100 * b["skin_fraction"], b["median_rgb"],
                        "; INSIDE the segment, so the skin there is not seen" if b["inside_segment"] else "; outside the segment (an adjacent band)"))
        for name in ("wrist_to_hand", "ridges"):
            m = meas.get(name) or {}
            if m.get("status") in ("UNMEASURED", UNCERTAIN):
                gaps.append("%s: %s" % (name, m.get("why") or m.get("reading")))
        if "not anatomical" in (ident.get("frame") or {}).get("flexion_source", ""):
            gaps.append("no flexion direction: section width and depth, and the view names, are relative to a vertical plane, not to the anatomy")
        gaps.append("anatomical inner / outer / front / back views are not asserted: the four views are 90 degrees apart about the limb axis")
        shown = rec["views"]
        gaps.append("textured views show the base colour image only%s; shading painted into the base colour is visible there, and nothing in any map is measured"
                    % ("; the source's %s map(s) are NOT shown" % ", ".join(shown["maps_in_source_not_shown"]) if shown["maps_in_source_not_shown"] else ""))
        if (meas.get("colour_bands") or {}).get("status") == "MEASURED":
            gaps.append("colour bands compare each band with the segment's own middle: a matching colour does not establish bare skin (clothing of the same colour would match), and the middle is assumed bare")
    for r in ident["reasons"]:
        rec["explicit_gaps"].append("identification: " + r)
    for m in spec.get("not_implemented") or []:
        rec["explicit_gaps"].append("not implemented for this part type: " + m)
    (out_dir / "scan.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rec


# --------------------------------------------------------------------------- intake: resolve, reuse, bind
def product_source(repo, product):
    """{task_id, glb, sha256, binding} of the generated source this product is bound to NOW, or None when it has none.  The product's source-authority registry decides where it exists
    (factory.source_authority); otherwise the one vaulted, verified Meshy task its PROJECT.json names among its sources.  The file is re-hashed; a binding that exists and does not
    resolve, or bytes that no longer match, refuse rather than read as "no source"."""
    from factory import source_authority as SA
    repo = Path(repo)
    if SA.registry_path(repo, product).exists():
        try:
            res = SA.resolve(product, repo_root=repo)
        except Exception as exc:  # noqa: BLE001
            raise ScanRefused("the source authority of %s does not resolve: %s" % (product, str(exc)[:200])) from exc
        glb = Path(res["glb_path"])
        if not glb.is_file():
            raise ScanRefused("the bound source file is missing: %s" % glb)
        sha = _sha(glb)
        if sha != res["glb_sha256"]:
            raise ScanRefused("stale source hash: the file at %s hashes to %s, the source authority binds %s" % (glb, sha[:16], str(res["glb_sha256"])[:16]))
        return {"task_id": res.get("meshy_task_id"), "glb": glb.as_posix(), "sha256": sha, "binding": res.get("binding_record_id")}
    pj = repo / "avatar-projects" / product / "PROJECT.json"
    if not pj.exists():
        return None
    doc = _jload(pj)
    if not isinstance(doc, dict):
        raise ScanRefused("PROJECT.json of %s cannot be read: whether it has a generated source is unknown" % product)
    from factory.generation import intake as IN
    found, derived = {}, []
    for row in doc.get("sources") or []:
        if not isinstance(row, dict):
            continue
        task = next((row[k] for k in ("task_id", "remote_task_id") if isinstance(row.get(k), str) and row[k]), None)
        generated = row.get("kind") == "3d" and "meshy" in str(row.get("provider", "")).lower()       # the route resolver's own rule for "a generated 3D source" (factory.avatar.route)
        if task is None and not generated:
            continue
        name, want, rel = row.get("id") or row.get("path") or "an unnamed row", row.get("sha256"), row.get("path")
        if task is None and isinstance(want, str) and want:
            task = _vault_task_of(repo, want)                             # the same model, found in the vault by its hash: the row names it without its task id
        if task is not None:
            asset = IN.vault_asset(repo, task)
            if not Path(asset["vault_dir"]).is_dir():                     # the avatar NAMES this generated source and this checkout cannot read it: unknown, never "no source"
                raise ScanRefused("%s names generated source task %s (PROJECT.json sources) and its vault is not available here (%s): the source cannot be read, so what the scan owes is unknown, not nothing"
                                  % (product, task, asset["vault_dir"]))
            if asset["problems"] or not asset.get("sha256"):
                raise ScanRefused("the vaulted source of task %s does not verify: %s" % (task, "; ".join(asset["problems"]) or "no model"))
            if want and want != asset["sha256"]:
                raise ScanRefused("stale source hash: the vaulted model of task %s hashes to %s, PROJECT.json binds %s" % (task, asset["sha256"][:16], str(want)[:16]))
            found[asset["sha256"]] = {"task_id": task, "glb": asset["glb"], "sha256": asset["sha256"], "binding": "PROJECT.json sources"}
            continue
        if isinstance(rel, str) and rel and Path(rel).suffix.lower() != ".glb":
            derived.append(str(name))                                     # a derived working file in another format: not the generated model itself
            continue
        if not (isinstance(rel, str) and rel):
            raise ScanRefused("%s declares a generated Meshy 3D source (%s) by hash only, and no vaulted model here has that hash: the source is declared and cannot be identified, so what the scan "
                              "owes is unknown, not nothing" % (product, name))
        glb = next((c for c in (repo / rel, Path(builds_root(repo)).parent / rel) if c.is_file()), None)
        if glb is None:
            raise ScanRefused("%s declares a generated Meshy 3D source at %s and that file is not available here: the source cannot be read, so what the scan owes is unknown, not nothing" % (product, rel))
        sha = _sha(glb)
        if want and want != sha:
            raise ScanRefused("stale source hash: %s hashes to %s, PROJECT.json binds %s" % (rel, sha[:16], str(want)[:16]))
        found[sha] = {"task_id": None, "glb": glb.as_posix(), "sha256": sha, "binding": "PROJECT.json sources (path and hash, no task id)"}
    if len(found) > 1:
        raise ScanRefused("%s names %d generated sources and no source authority says which one is current" % (product, len(found)))
    if not found and derived:
        raise ScanRefused("%s declares generated Meshy 3D sources only as derived files (%s): the generated model itself is not identified, so what the scan owes is unknown, not nothing"
                          % (product, ", ".join(derived[:4])))
    return next(iter(found.values())) if found else None


def _vault_task_of(repo, sha256):
    """The task id of the vaulted Meshy model whose manifest records this sha256, or None.  Read from each vault's own checksum manifest; the caller re-verifies the vault it uses."""
    from factory.generation import intake as IN
    from factory.generation import vault as V
    root = V.VaultLayout(V.default_vault_root(repo), IN.PROVIDER, "probe").vault_dir.parent
    if not root.is_dir():
        return None
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        lay = V.VaultLayout(V.default_vault_root(repo), IN.PROVIDER, d.name)
        listed = ((_jload(lay.checksums_path) or {}).get("files") or {}).get("model.glb") or {}
        if listed.get("sha256") == sha256:
            return d.name
    return None


def resolve_source(repo, product, task_id):
    """The product's current source, which must be the one for `task_id`: a model of another task is never scanned under this product's name.  A source the avatar names by path and
    hash without a task id is this task's when the task's vaulted model has exactly those bytes."""
    src = product_source(repo, product)
    if src is None:
        raise ScanRefused("%s has no generated source bound (no source authority, no generated source in PROJECT.json)" % product)
    if src["task_id"] is None:
        from factory.generation import intake as IN
        if IN.vault_asset(repo, task_id).get("sha256") != src["sha256"]:
            raise ScanRefused("task %s is not the generated source %s declares (its PROJECT.json binds model %s by path and hash): a model of another task is never scanned under this "
                              "product's name" % (task_id, product, src["sha256"][:12]))
        return {**src, "task_id": task_id}
    if src["task_id"] != task_id:
        raise ScanRefused("task %s is not the source authority of %s (that is %s): a model of another task is never scanned under this product's name" % (task_id, product, src["task_id"]))
    return src


def declared_regions(repo, product):
    """{region: {region_type, supported, why}}: every surface scope the avatar declares, and whether this scanner implements its part type and segment.  A declaration that cannot be
    read raises.  An avatar that declares none returns {} without needing any contract.  An avatar that DOES declare parts needs the scan contract: without it, which parts are
    scanned is unknown, and that raises too."""
    from factory.avatar import reference_package as RP
    scopes, problems = RP.declared_surface_scopes(repo, product)
    if problems:
        raise ScanRefused("the declared regions of %s cannot be read: %s" % (product, problems[0]))
    if not scopes:
        return {}
    if not (Path(repo) / CONTRACT).is_file():
        raise ScanRefused("%s declares surface scopes and the scan contract (%s) is not available: which of them the intake scans is unknown, not none" % (product, CONTRACT))
    contract = load_contract(repo)
    out = {}
    for r, d in scopes.items():
        seg = region_parts(r)[0]
        ok = seg in ((contract.get("part_types") or {}).get(d["region_type"]) or {}).get("segments", {})
        out[r] = {"region_type": d["region_type"], "supported": ok,
                  "why": None if ok else "no identification or measurement is implemented for region type %r segment %r (%s part_types)" % (d["region_type"], seg, CONTRACT)}
    return out


def required_regions(repo, product):
    """[region]: the declared regions whose scan the intake can make (declared_regions, supported)."""
    return sorted(r for r, d in declared_regions(repo, product).items() if d["supported"])


def scan_requirement(repo, product, scope):
    """{required, unsupported, why, source}: whether evidence from the intake scan of `scope` is owed before a request about it.  Owed when the avatar declares the scope AND has a
    generated source bound; `unsupported` when the declared part is one this scanner does not implement (its surface was never examined: the request is held, nothing is claimed).
    Independent of any binding file.  A declaration, contract or source that exists and cannot be read RAISES: unknown is never "not required".  Only a scope the avatar does not
    declare, or an avatar with no generated source at all, owes nothing."""
    from factory.avatar import reference_package as RP
    scopes, problems = RP.declared_surface_scopes(repo, product)
    if problems:
        raise ScanRefused("the declared regions of %s cannot be read: %s" % (product, problems[0]))
    if scope not in scopes:                                                # decided from the avatar's own declaration alone: an unrelated scope does not need the scan contract
        return {"required": False, "unsupported": False, "why": "%s does not declare %s as a surface scope" % (product, scope), "source": None}
    decl = declared_regions(repo, product)[scope]                          # a DECLARED scope needs the contract: without it this raises, and the request is held
    src = product_source(repo, product)
    if src is None:
        return {"required": False, "unsupported": False, "why": "%s has no generated source bound" % product, "source": None}
    if not decl["supported"]:
        return {"required": False, "unsupported": True, "source": src,
                "why": "%s declares %s (%s) and is bound to generated source %s, but %s" % (product, scope, decl["region_type"], src["sha256"][:12], decl["why"])}
    return {"required": True, "unsupported": False, "why": "%s declares %s and is bound to generated source %s (task %s)" % (product, scope, src["sha256"][:12], src["task_id"]), "source": src}


def intake_scans(repo, product, task_id):
    """Run or reuse the scan of every region the avatar declares for this task (the step normal intake calls, on first import and on every resume).  {region: {state, ...}} with state
    SCANNED | REUSED | FAILED | UNSUPPORTED.  UNSUPPORTED is reported for a declared part this scanner does not implement: nothing was measured and its request stays with the
    Lead.  A failure is recorded with its reason and leaves the region's request with the Lead; it does not undo the import."""
    out = {}
    for region, decl in sorted(declared_regions(repo, product).items()):
        if not decl["supported"]:
            out[region] = {"state": "UNSUPPORTED", "region_type": decl["region_type"], "why": decl["why"], "measured": "nothing: this part's surface was not examined at intake"}
            continue
        try:
            r = intake_scan(repo, product, task_id, region)
            out[region] = {"state": "REUSED" if r["reused"] else "SCANNED", "key": r["key"], "identification": r["row"]["identification"]["status"], "binding": r["binding"],
                           "findings": [{k: f.get(k) for k in ("finding", "state", "disposition")} for f in r["row"]["findings"]]}
        except Exception as exc:  # noqa: BLE001  -- recorded, never swallowed: the gate holds the region while its scan is missing
            out[region] = {"state": "FAILED", "why": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
    return out


def builds_root(repo):
    from factory.supervisor.lease import canonical_root
    return Path(canonical_root(repo)) / "builds"


def binding_path(repo, product, region):
    return Path(repo) / "avatar-projects" / product / "source-scan" / ("%s.json" % region)


def landmarks_path(repo, product, region):
    return Path(repo) / "avatar-projects" / product / "source-scan" / ("landmarks-%s.json" % region)


def declared_type(repo, product, region):
    from factory.avatar import reference_package as RP
    scopes, problems = RP.declared_surface_scopes(repo, product)
    if problems:
        raise ScanRefused("the declared regions of %s cannot be read: %s" % (product, problems[0]))
    if region not in scopes:
        raise ScanRefused("%s declares no region %r (PROJECT.json surface_scopes): a part is scanned only when the avatar declares it" % (product, region))
    return scopes[region]["region_type"]


def review_basis(repo, product, region, contract=None):
    """The standing review that applies to this region NOW: the avatar's rejected method classes for it (its reference package) and the rulings files of the product, by content."""
    repo = Path(repo)
    pp = repo / "avatar-projects" / product / "reference-package" / ("%s.json" % region)
    pkg = {}
    if pp.exists() or pp.is_symlink():
        pkg = _jload(pp)
        if not isinstance(pkg, dict) or not isinstance(pkg.get("rejected_methods", []), list):
            raise ScanRefused("the reference package of %s is present and cannot be read: its standing rejections are unknown, not none" % region)
    rejected = sorted({str(m.get("method_class")) for m in pkg.get("rejected_methods") or [] if isinstance(m, dict) and str(m.get("by") or "").strip().lower().startswith("gary")})
    rulings = sorted((p.relative_to(repo).as_posix(), _sha(p)) for p in (repo / "avatar-projects" / product / "diagnostics").glob("*/rulings.json")) if (repo / "avatar-projects" / product / "diagnostics").is_dir() else []
    checks = {str(c.get("name")): c.get("verdict") for c in pkg.get("proportion_checks") or [] if isinstance(c, dict)}
    doc = {"rejected_method_classes": rejected, "rulings": rulings, "proportion_checks": checks}
    return {**doc, "sha256": _canon(doc)}


def dispositions(scan, basis, contract):
    """What each finding of the scan means under the standing review: a finding that matches a rejected method class is a KNOWN_REJECTED_DEFECT whatever the source looks like."""
    out = []
    meas = scan.get("measurements") or {}
    for name, spec in (contract.get("findings") or {}).items():
        m = meas.get(spec["measurement"]) or {}
        classes = [c for c in spec.get("rejected_method_classes") or [] if c in basis["rejected_method_classes"]]
        state = m.get("status")
        if state is None:
            continue
        row = {"finding": name, "state": state, "reading": m.get("reading") or m.get("why"), "rejected_method_classes": classes}
        if state == PRESENT and classes:
            row["disposition"] = "KNOWN_REJECTED_DEFECT"
            row["why"] = "Gary rejected %s for this region; the scan finds it in this subject. Being faithful to the source does not make it acceptable" % ", ".join(classes)
        elif state == UNCERTAIN and classes:
            row["disposition"] = "UNRESOLVED"
            row["why"] = "the scan cannot say whether the rejected %s is present; the views must be reviewed" % ", ".join(classes)
        else:
            row["disposition"] = "NO_STANDING_REJECTION" if not classes else "NOT_FOUND"
        out.append(row)
    w = meas.get("wrist_to_hand") or {}
    verdict = basis["proportion_checks"].get("wrist_to_hand")
    if w.get("status") == "MEASURED" or verdict:
        out.append({"finding": "wrist_to_hand", "state": w.get("status", "UNMEASURED"), "reading": ("narrowest %.1f mm / hand %.1f mm = %.2f" % (w["narrowest_mm"], w["hand_widest_mm"], w["ratio"])) if w.get("status") == "MEASURED" else w.get("why"),
                    "standing_verdict": verdict, "disposition": "STANDING_FAIL" if verdict == "FAIL" else "MEASURED_ONLY",
                    "why": "the avatar's reference package records this proportion check as %s; a measurement does not change a verdict" % verdict if verdict else "no standing verdict; a number is not a verdict"})
    return out


def _scan_intact(d, key):
    rec = _jload(Path(d) / "scan.json")
    man = _jload(Path(d) / "MANIFEST.json") or {}
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA or man.get("key") != key or man.get("scan_sha256") != _sha(Path(d) / "scan.json"):
        return None                                                        # an edited or unsealed scan record is never reused
    for v in (rec.get("views") or {}).get("views") or []:
        p = Path(d) / v["path"]
        if not p.is_file() or _sha(p) != v["sha256"]:
            return None
    return rec


def _publish(repo, product, region, scan, scan_dir, key, source, landmarks, landmarks_ref, contract):
    """Write the tracked binding of the region's scans (one row per subject): identity, key, findings and their dispositions under the current review, and copies of the views."""
    repo = Path(repo)
    bp = binding_path(repo, product, region)
    doc = _jload(bp) or {"schema": BINDING_SCHEMA, "product": product, "region": region, "scans": []}
    basis = review_basis(repo, product, region)
    ev = bp.parent / "evidence" / region / scan["subject"]["sha256"][:12]
    ev.mkdir(parents=True, exist_ok=True)
    views = []
    for v in (scan.get("views") or {}).get("views") or []:
        dst = ev / v["path"]
        if not dst.is_file() or _sha(dst) != v["sha256"]:
            dst.write_bytes((Path(scan_dir) / v["path"]).read_bytes())
        views.append({"name": v["name"], "treatment": v["treatment"], "path": dst.relative_to(repo).as_posix(), "sha256": v["sha256"]})
    summary = ev / "scan.json"
    summary.write_bytes((Path(scan_dir) / "scan.json").read_bytes())
    ident = scan["identification"]
    row = {"subject": scan["subject"], "source": source, "region_type": scan["region_type"], "side": ident.get("side"), "key": key, "tool_version": TOOL_VERSION, "tool_sha256": tool_sha256(),
           "contract_sha256": _sha_text(repo / CONTRACT), "anatomy_sha256": _sha_text(repo / "contracts" / "anatomy" / ("%s.json" % product)) if (repo / "contracts" / "anatomy" / ("%s.json" % product)).is_file() else None,
           "mapping": {"method": ident.get("method"), "landmarks": landmarks_ref, "landmarks_sha256": _canon(landmarks) if landmarks else None},
           "scan": {"path": summary.relative_to(repo).as_posix(), "sha256": _sha(summary), "runtime_dir": Path(scan_dir).as_posix()},
           "identification": {"status": ident["status"], "reasons": ident["reasons"], "method": ident.get("method"), "selection": (ident.get("evidence") or {}).get("selection")},
           "review_basis": basis, "findings": dispositions(scan, basis, contract), "explicit_gaps": scan.get("explicit_gaps"), "views": views,
           "scanned_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    kind = scan["subject"]["kind"]                                         # one row per subject, and ONE source row: the product has one source authority, so a replaced source's row goes with it
    doc["scans"] = [r for r in doc.get("scans") or [] if not ((r.get("subject") or {}).get("kind") == kind and (kind == "source" or (r.get("subject") or {}).get("sha256") == scan["subject"]["sha256"]))] + [row]
    bp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return row


def _run(repo, product, region, path, sha, subject, source, landmarks, landmarks_ref, root):
    repo = Path(repo)
    contract = load_contract(repo)
    region_type = declared_type(repo, product, region)
    ap = repo / "contracts" / "anatomy" / ("%s.json" % product)
    key = scan_key(sha, region, region_type, landmarks, _sha_text(ap) if ap.is_file() else None, _sha_text(repo / CONTRACT), landmarks_ref)
    d = Path(root) / region / key[:16]
    scan = _scan_intact(d, key) if d.is_dir() else None
    reused = scan is not None
    if scan is None:
        work = d.with_name(d.name + ".work-%d" % int(time.time() * 1000))
        scan = scan_file(path, repo=repo, product=product, region=region, region_type=region_type, landmarks=landmarks, out_dir=work, subject=subject,
                         landmarks_declared=bool(landmarks_ref) and landmarks_ref != "supplied by the caller")
        (work / "MANIFEST.json").write_text(json.dumps({"schema": SCHEMA, "key": key, "scan_sha256": _sha(work / "scan.json")}, indent=1), encoding="utf-8")
        if d.exists():
            raise ScanRefused("a scan directory exists for this key but is not intact (%s); it is not overwritten" % d.as_posix())
        for attempt in range(8):                                           # publish by one rename; Windows may briefly hold a just-written folder (indexer, scanner), so wait and try again
            try:
                work.rename(d)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.25 * (attempt + 1))
    row = _publish(repo, product, region, scan, d, key, source, landmarks, landmarks_ref, contract)
    return {"schema": SCHEMA, "reused": reused, "key": key, "scan_dir": d.as_posix(), "binding": binding_path(repo, product, region).as_posix(), "row": row, "scan": scan}


def _landmarks(repo, product, region, landmarks):
    """(landmarks, ref): the supplied landmarks, or the avatar's tracked landmark record for the region when `landmarks` is 'declared', or none ('automatic')."""
    if isinstance(landmarks, dict):
        return landmarks, "supplied by the caller"
    if landmarks == "declared":
        p = landmarks_path(repo, product, region)
        doc = _jload(p)
        if not isinstance(doc, dict):
            raise ScanRefused("%s has no landmark record for %s (%s)" % (product, region, p.as_posix()))
        for r in doc.get("records") or []:
            if not Path(r["path"]).is_file() or _sha(r["path"]) != r["sha256"]:
                raise ScanRefused("a record the landmarks cite no longer matches its hash: %s" % r["path"])
        return doc, p.relative_to(repo).as_posix()
    return None, None


def intake_scan(repo, product, task_id, region, *, landmarks="declared_or_automatic"):
    """The live intake step: scan `region` of the product's bound source for `task_id`.  A repeat with nothing changed returns the earlier scan (reused: True).
    landmarks: 'declared' (the avatar's landmark record; refuses when absent), 'automatic' (the surface alone), 'declared_or_automatic' (default), or a landmark dict."""
    repo = Path(repo)
    src = resolve_source(repo, product, task_id)
    if landmarks == "declared_or_automatic":
        landmarks = "declared" if landmarks_path(repo, product, region).is_file() else "automatic"
    if isinstance(landmarks, dict) and landmarks_path(repo, product, region).is_file():
        raise ScanRefused("%s has a tracked landmark record for %s: the intake uses that record, and a caller's own landmarks cannot replace the source's mapping" % (product, region))
    lm, ref = _landmarks(repo, product, region, landmarks)
    root = builds_root(repo) / "_intake" / product / task_id / src["sha256"][:12] / "part-scan"
    return _run(repo, product, region, src["glb"], src["sha256"], {"kind": "source", "sha256": src["sha256"]}, src, lm, ref, root)


def subject_scan(repo, product, region, path, *, landmarks=None, source=None):
    """Scan a SUBJECT (a candidate's or target's own geometry, as .glb or .npz) with the same instrument, so that its own state can answer for it at approval readiness."""
    repo = Path(repo)
    sha = _sha(path)
    for r in (_jload(binding_path(repo, product, region)) or {}).get("scans") or []:
        if isinstance(r, dict) and (r.get("subject") or {}).get("kind") == "source" and (r.get("subject") or {}).get("sha256") == sha:
            raise ScanRefused("these bytes ARE the bound source of %s: the source answers through its intake scan and is never re-filed as a subject" % region)
    lm, ref = _landmarks(repo, product, region, landmarks if landmarks is not None else "automatic")
    root = builds_root(repo) / "_intake" / product / "subject-scan" / sha[:12]
    return _run(repo, product, region, path, sha, {"kind": "subject", "sha256": sha}, source, lm, ref, root)


# --------------------------------------------------------------------------- the gate
def evaluate(repo, product, scope, subject_sha256=None, subject_kind="candidate"):
    """Join the region's bound scans against what is true now.  Returns {scanned, problems[], rework[], rows[]}:
      rework    a scan OF THIS SUBJECT finds a defect Gary rejected (REWORK at approval readiness)
      problems  reasons the subject stays in internal review: a stale scan (source bytes, mapping, contract, anatomy or the applicable review changed), an identification that is
                not IDENTIFIED, an unresolved finding, or a source that carries a rejected defect while this subject has no scan of its own showing it gone.
    Whether a scan is OWED is derived from the avatar, its source and the declared region (scan_requirement), not from the binding file: an owed scan that is missing or does not
    cover the current source keeps the request with the Lead.  A scope that owes none and has none is unchanged.  For a candidate, a proportion check that stands FAILED in the
    region's reference package is rework whatever else is true, and skin the scan could not see inside the segment is held for better evidence."""
    repo = Path(repo)
    out = {"scanned": False, "required": False, "problems": [], "rework": [], "rows": []}
    try:
        req = scan_requirement(repo, product, scope)
        pre_basis = review_basis(repo, product, scope)
    except (ScanRefused, OSError) as exc:
        out["problems"].append("source scan of %s: %s" % (scope, exc))
        return out
    out["required"], out["requirement"] = req["required"], req["why"]
    if req["unsupported"]:                                                 # declared, generated, and never examined: held, with nothing claimed about its anatomy
        out["unsupported"] = True
        out["problems"].append("the intake does not scan %s: %s. Its surface in the generated source was not examined, so its appearance request stays with the Lead" % (scope, req["why"]))
    if subject_kind == "candidate":
        for name, verdict in sorted(pre_basis["proportion_checks"].items()):
            if verdict == "FAIL":                                          # Gary's standing finding about this region; a clean review of the candidate does not overrule it
                out["rework"].append("proportion check %s stands FAILED in the reference package of %s; the candidate's appearance is not offered while it does" % (name, scope))
    bp = binding_path(repo, product, scope)
    try:
        bp.lstat()
    except FileNotFoundError:
        if req["required"]:
            out["problems"].append("required source scan of %s is missing: %s, and the intake has not scanned it (run or resume the intake)" % (scope, req["why"]))
        return out
    except OSError as exc:
        out["problems"].append("the source scan binding of %s cannot be examined (%s)" % (scope, type(exc).__name__))
        return out
    doc = _jload(bp)
    if not isinstance(doc, dict) or doc.get("schema") != BINDING_SCHEMA or not isinstance(doc.get("scans"), list):
        out["problems"].append("the source scan binding of %s is present and cannot be read: its findings are unknown, not absent" % scope)
        return out
    out["scanned"] = True
    try:
        contract = load_contract(repo)
        basis = review_basis(repo, product, scope)
        csha, tsha = _sha_text(repo / CONTRACT), tool_sha256()
    except (ScanRefused, OSError) as exc:
        out["problems"].append("source scan: %s" % exc)
        return out
    ap = repo / "contracts" / "anatomy" / ("%s.json" % product)
    asha = _sha_text(ap) if ap.is_file() else None
    own, source_defect, source_seg, own_seg, maps, colour, current_source = None, [], None, None, {}, {}, False
    for row in doc["scans"]:
        if not isinstance(row, dict) or not isinstance(row.get("subject"), dict):
            out["problems"].append("the source scan binding of %s has an unreadable row" % scope)
            continue
        kind, sha = row["subject"].get("kind"), row["subject"].get("sha256")
        mine = sha == subject_sha256
        if kind != "source" and not mine:
            continue                                                       # another subject's scan says nothing about this one
        stale = []
        if row.get("contract_sha256") != csha or row.get("tool_version") != TOOL_VERSION or row.get("tool_sha256") != tsha:
            stale.append("the scan contract or the scanning code changed")
        if row.get("anatomy_sha256") != asha:
            stale.append("the avatar's anatomy contract changed (the region mapping is derived from it)")
        lref = (row.get("mapping") or {}).get("landmarks")
        if lref and lref != "supplied by the caller":
            cur = _jload(repo / lref)
            if cur is None or _canon(cur) != (row.get("mapping") or {}).get("landmarks_sha256"):
                stale.append("the landmark record the region mapping used changed or is gone")
        if (row.get("review_basis") or {}).get("sha256") != basis["sha256"]:
            stale.append("the applicable review changed since the scan was bound (rejections, rulings or proportion verdicts)")
        if (row.get("mapping") or {}).get("landmarks") == "supplied by the caller":
            out["problems"].append("source scan of %s (%s): its landmarks were supplied by a caller, not taken from the avatar's tracked landmark record or found from the surface; it is a diagnostic "
                                   "scan and answers for nothing" % (scope, "the source" if kind == "source" else "this subject"))
            continue
        maps[kind] = {k: (row.get("mapping") or {}).get(k) for k in ("method", "landmarks", "landmarks_sha256")}
        scan_ref = row.get("scan") or {}
        sp = repo / str(scan_ref.get("path"))
        if not sp.is_file() or _sha(sp) != scan_ref.get("sha256"):
            stale.append("the bound scan record is missing or altered")
        if kind == "source":
            try:
                live = resolve_source(repo, product, (row.get("source") or {}).get("task_id"))
                if live["sha256"] != sha:
                    stale.append("the product's source authority now binds other bytes than the scan read")
            except ScanRefused as exc:
                stale.append(str(exc))
        info = {"subject": row["subject"], "identification": (row.get("identification") or {}).get("status"), "stale": stale, "findings": row.get("findings")}
        out["rows"].append(info)
        label = "the source" if kind == "source" else "this subject"
        if stale:
            out["problems"].append("source scan of %s (%s) is stale and must be repeated: %s" % (scope, label, "; ".join(stale)))
            continue
        ident = row.get("identification") or {}
        if ident.get("status") != IDENTIFIED:
            out["problems"].append("source scan of %s (%s): the part is not identified (%s): %s" % (scope, label, ident.get("status"), "; ".join(ident.get("reasons") or ["no reason recorded"])))
            continue
        if mine:
            own = row
        scan_doc = _jload(sp)                                              # findings are re-read from the hash-bound scan record under the review that applies NOW; the row's copy is only a summary
        if (not isinstance(scan_doc, dict) or (scan_doc.get("identification") or {}).get("status") != IDENTIFIED or scan_doc.get("subject") != row["subject"]
                or scan_doc.get("product") != product or scan_doc.get("region") != scope or (scan_doc.get("file") or {}).get("sha256") != sha):
            out["problems"].append("source scan of %s (%s): the bound scan record is not an identified scan of this product, region and subject" % (scope, label))
            own = None if mine else own
            continue
        seg = ((scan_doc["identification"].get("evidence") or {}).get("segment_on_limb_mm"))
        lvs = (scan_doc["identification"].get("evidence") or {}).get("landmarks_vs_surface") or {}
        if seg is not None:
            seg = {**seg, **{k: v for k, v in lvs.items() if k.endswith("_supplied_minus_surface_mm")}}       # where the segment lies on the limb, and how each landmark sits against the surface's own
        if kind == "source":
            source_seg = seg
        else:
            own_seg = seg
        findings = dispositions(scan_doc, basis, contract)
        info["findings"] = findings
        if kind == "source" and req["required"] and sha == req["source"]["sha256"]:
            current_source = True
        colour[kind] = (scan_doc.get("measurements") or {}).get("colour_bands") or {}
        for f in findings:
            if f.get("disposition") == "KNOWN_REJECTED_DEFECT":
                if mine:
                    out["rework"].append("%s: %s (%s)" % (f["finding"], f.get("why"), f.get("reading")))
                else:
                    source_defect.append(f)
            elif f.get("disposition") == "UNRESOLVED":
                if mine:
                    out["problems"].append("source scan of %s (this subject): %s (%s)" % (scope, f.get("why"), f.get("reading")))
                else:
                    source_defect.append(f)                                # a source that MAY carry the rejected defect holds an unscanned subject just the same
    own_is_subject = own is not None and (own.get("subject") or {}).get("kind") == "subject"
    src_hidden = [b for b in (colour.get("source") or {}).get("obscured_bands") or [] if b.get("inside_segment")]
    src_unknown = [b for b in (colour.get("source") or {}).get("unknown_bands") or [] if b.get("inside_segment")]
    src_hidden = src_hidden + [{"from": a, "to": b, "inside_segment": True} for (a, b) in sorted(_patch_groups(colour.get("source") or {}, {(round(x["from"], 2), round(x["to"], 2)) for x in src_hidden}))]
    src_hidden = src_hidden + [b for b in (colour.get("source") or {}).get("not_visible_bands") or [] if b.get("inside_segment")]
    if own_is_subject and (source_defect or src_hidden or src_unknown):
        # an own scan answers for the source's defect only when it measured the SAME stretch of the limb as the source scan did
        lim = contract["identification"]["own_scan_segment_margin_mm"]      # the SAME mapping must land on the SAME stretch: a subject exported at an offset is read where its limb is not
        keys = sorted(k for k in (source_seg or {}) if k != "figure_height_mm")
        if maps.get("subject") != maps.get("source"):
            out["problems"].append("source scan of %s (this subject): its own scan used another region mapping than the source scan (%s against %s), so it cannot answer for the source's defect"
                                   % (scope, maps.get("subject"), maps.get("source")))
            own = None
        elif not source_seg or not own_seg or any(k not in own_seg or abs(own_seg[k] - source_seg[k]) > lim for k in keys):
            out["problems"].append("source scan of %s (this subject): its own scan did not measure the same stretch of the limb as the source scan (%s against %s, measured from the fingertip), so it cannot "
                                   "answer for the source's defect (each figure must agree within %.0f mm)" % (scope, {k: own_seg.get(k) for k in keys} if own_seg else "no position on the limb",
                                                                       {k: source_seg[k] for k in keys} if source_seg else "no position on the limb", lim))
            own = None
    if req["required"] and not current_source:
        out["problems"].append("required source scan of %s is missing or not current for source %s: no identified, current scan of that source is bound (run or resume the intake)"
                               % (scope, req["source"]["sha256"][:12]))
    own_is_subject = own is not None and (own.get("subject") or {}).get("kind") == "subject"       # (after the same-stretch rule: an own scan of another stretch answers for nothing)
    answering = colour.get("subject") if own_is_subject else colour.get("source")
    label = "this subject's own scan" if own_is_subject else "the source scan"
    if answering is not None:
        if answering.get("status") != "MEASURED":
            out["problems"].append("coverage of %s cannot be established: %s could not read the surface colour (%s), so whether skin or something else is there is unknown"
                                   % (scope, label, answering.get("why") or "no colour bands"))
        for b in [x for x in answering.get("obscured_bands") or [] if x.get("inside_segment")]:
            out["problems"].append("skin of %s is hidden between %.1f and %.1f of the span (%.0f%% of that band matches the skin colour; median colour %s) in %s: something covers it, so the bare "
                                   "surface the review must judge was not seen; better evidence of that surface is needed"
                                   % (scope, b["from"], b["to"], 100 * (b.get("skin_fraction") or 0), b.get("median_rgb"), label))
        for b in [x for x in answering.get("unknown_bands") or [] if x.get("inside_segment")]:
            out["problems"].append("coverage of %s is unknown between %.1f and %.1f of the span in %s: those faces use a material with no readable base colour or are partly transparent, so neither skin nor cover is established"
                                   % (scope, b["from"], b["to"], label))
        for b in [x for x in answering.get("not_visible_bands") or [] if x.get("inside_segment")]:
            out["problems"].append("skin of %s is not visible between %.1f and %.1f of the span in %s: its material makes %.0f%% of that band's faces transparent, so no surface is shown there "
                                   "and nothing in that area can be judged as skin" % (scope, b["from"], b["to"], label, 100 * b["not_visible_fraction"]))
        whole = {(round(x["from"], 2), round(x["to"], 2)) for x in answering.get("obscured_bands") or []}
        for (a, b), ps in sorted(_patch_groups(answering, whole).items()):  # a covered PATCH inside a band whose average still reads as skin
            band_said = next(("%.0f%% skin-coloured" % (100 * x["skin_fraction"]) for x in answering.get("bands") or []
                              if (round(x["from"], 2), round(x["to"], 2)) == (a, b) and x.get("skin_fraction") is not None), "not measured")
            where = "; ".join("around %.0f to %.0f degrees %.0f%% skin-coloured, median colour %s" % (q["around_deg"][0], q["around_deg"][1], 100 * q["skin_fraction"], q.get("median_rgb")) for q in ps[:4])
            if len(ps) > 4:
                where += "; and %d more patch(es)" % (len(ps) - 4)
            out["problems"].append("part of the skin of %s does not read as bare skin between %.1f and %.1f of the span in %s (%s; the band as a whole is %s): something of another colour is "
                                   "there, so that surface was not seen bare; better evidence of it is needed" % (scope, a, b, label, where, band_said))
    if own_is_subject and answering is not None and answering.get("status") == "MEASURED":
        # a known occlusion (or unknown coverage) in the SOURCE is answered only by the subject's own scan SEEING skin in that same band: measured, readable, and matching
        seen = {(round(b["from"], 2), round(b["to"], 2)): b for b in answering.get("bands") or []}
        lim_s = contract["colour"]["min_skin_fraction"]
        for key in sorted({(round(b["from"], 2), round(b["to"], 2)) for b in src_hidden + src_unknown}):
            mine_b = seen.get(key)
            cells = (mine_b or {}).get("sector_skin_fraction")
            if mine_b is None or mine_b.get("skin_fraction") is None:
                said = "band not measured"
            elif mine_b["skin_fraction"] < lim_s:
                said = "%.0f%% skin-coloured" % (100 * mine_b["skin_fraction"])
            elif (mine_b.get("unknown_fraction") or 0) > contract["colour"]["max_unknown_fraction"]:
                said = "%.0f%% of its faces cannot be read" % (100 * mine_b["unknown_fraction"])
            elif (mine_b.get("not_visible_fraction") or 0) > 0:
                said = "%.0f%% of its faces are made invisible by their material" % (100 * mine_b["not_visible_fraction"])
            elif not isinstance(cells, list) or not cells:
                said = "not measured around the limb"
            elif any(c is None for c in cells):                            # the whole way round must be established: an unmeasured part of the ring is where the cover may still be
                said = "%d of %d parts of the ring around the limb not established" % (sum(c is None for c in cells), len(cells))
            elif min(cells) < lim_s:
                said = "a patch around the limb is only %.0f%% skin-coloured while the band as a whole is %.0f%%" % (100 * min(cells), 100 * mine_b["skin_fraction"])
            else:
                continue
            out["problems"].append("the source of %s has skin hidden or unreadable between %.1f and %.1f of the span, and this subject's own scan does not show skin there (%s): the same area "
                                   "must be seen bare, all the way round, before the occlusion is answered" % (scope, key[0], key[1], said))
    elif own_is_subject and (src_hidden or src_unknown):
        out["problems"].append("the source of %s has skin hidden or unreadable inside the segment and this subject's own scan measured no colour: it cannot answer for that area" % scope)
    if source_defect and subject_sha256 is not None and own is None:
        for f in source_defect:
            out["problems"].append("the source of %s %s %s, which Gary rejected (%s); this subject has no scan of its own showing it gone, and matching the source cannot clear it"
                                   % (scope, "carries" if f.get("disposition") == "KNOWN_REJECTED_DEFECT" else "may carry", f["finding"], f.get("reading")))
    return out


def _patch_groups(bands_doc, skip):
    """{(from, to): [patch]} of the in-segment patches of a colour-band record that do not read as skin, leaving out the bands in `skip` (already reported whole)"""
    out = {}
    for q in (bands_doc or {}).get("obscured_patches") or []:
        key = (round(q["from"], 2), round(q["to"], 2))
        if q.get("inside_segment") and key not in skip:
            out.setdefault(key, []).append(q)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m factory.generation.part_scan", description="Identify and scan a declared body part in a product's bound generated source (offline; no application).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("intake", help="scan a region of the source bound to a Meshy task")
    a.add_argument("product"), a.add_argument("task_id"), a.add_argument("region")
    a.add_argument("--landmarks", default="declared_or_automatic", choices=("declared", "automatic", "declared_or_automatic"))
    c = sub.add_parser("scans", help="the scan step of normal intake: run or reuse the scan of every region the avatar owes for this task")
    c.add_argument("product"), c.add_argument("task_id")
    b = sub.add_parser("status", help="what the bound scans of a region say now")
    b.add_argument("product"), b.add_argument("region"), b.add_argument("--sha256")
    ns = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    try:
        if ns.cmd == "intake":
            r = intake_scan(repo, ns.product, ns.task_id, ns.region, landmarks=ns.landmarks)
            print(json.dumps({k: r[k] for k in ("reused", "key", "scan_dir", "binding")} | {"identification": r["row"]["identification"], "findings": r["row"]["findings"], "explicit_gaps": r["row"]["explicit_gaps"]}, indent=1))
        elif ns.cmd == "scans":
            print(json.dumps(intake_scans(repo, ns.product, ns.task_id), indent=1))
        else:
            print(json.dumps(evaluate(repo, ns.product, ns.region, ns.sha256), indent=1))
    except ScanRefused as exc:
        print(json.dumps({"refused": str(exc)}, indent=1))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
