"""Source-APPEARANCE fidelity (GAP-5 extension): deterministic UNLIT capture of a GLB's real appearance and numeric comparison, host only (numpy + PIL for texture decode).

The approved Meshy GLB is the binding construction AND APPEARANCE authority; the reviewed interface is only an authorized derivative topology carrier.  The geometric GAP-5 core
cannot see texture, so this module captures, per frozen camera, the layers a viewer would see and compares candidate with source OUTSIDE the declared transition mask:

  albedo    (H,W,4) f32  linear RGBA = baseColorFactor x baseColorTexture x COLOR_0, alphaMode applied (MASK -> 0/1 by alphaCutoff, OPAQUE -> 1)
  emissive  (H,W,3) f32  linear RGB = emissiveFactor x emissiveTexture x KHR_materials_emissive_strength
  uv        (H,W,2) f32  the base-colour texture coordinate actually sampled (after KHR_texture_transform), 0 where the pixel has no base texture
  texflag   (H,W)   u8   bit0 = pixel's material has a base-colour texture, bit1 = an emissive texture
  coverage  (H,W)   u8   1 where a triangle covers the pixel
  mask      (H,W)   u8   the transition mask (identical for source and candidate; the candidate lane cannot choose its own)

Texture sampling follows what the GLB declares: TEXCOORD_n per material slot, KHR_texture_transform, sampler wrap (REPEAT/CLAMP/MIRRORED) and magFilter (NEAREST/LINEAR); sRGB
texels are linearised BEFORE filtering; no mip-mapping (single-level, so source and candidate are sampled identically).  A texture that cannot be decoded, an unsupported pixel
format, a material that references a missing image / absent TEXCOORD_n is FidelityRefused (UNMEASURED) - never skipped, never a number.

Everything is bound by hash: mesh bytes, every referenced image (file bytes and decoded pixels), every material DEFINITION (name excluded, so a pure rename is not a change), every UV
buffer, the camera set, each mask, the tool version, and each layer file.  This module emits NUMBERS; the reader (face_records.fidelity_receipt_problems -> reader_problems below)
RECOMPUTES the numbers from the bound layer files and the pass/fail from the numbers against the contract's frozen `appearance_thresholds`.  See
docs/afgen/relay-baseline/APPEARANCE-DESIGN.md for the contract fields and metric definitions.
"""
from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from factory.qa import face_fidelity as FF
from factory.qa.face_fidelity import FidelityRefused

TOOL_NAME = "face_appearance_measure"
TOOL_VERSION = "1"
CAPTURE_SCHEMA = "face-appearance-capture/1"
REQUIRED_LAYERS = ("albedo", "emissive", "uv", "texflag", "coverage", "mask")

# threshold vocabulary (contract["appearance_thresholds"])
CORE_MAX = ("albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction", "detail_ratio", "uv_displacement_p95", "missing_texture_fraction", "black_excess_fraction", "emissive_loss_fraction",
            "spurious_emissive_mean")
CORE_MIN = ("detail_ratio",)
EYE_MAX = ("eye_own_err_mean",)
EYE_MIN = ("eye_side_margin",)
GLOBAL_MAX = ("texture_pixel_mismatch_fraction",)
CAMERA_METRICS = CORE_MAX + EYE_MAX + EYE_MIN + ("mask_area_fraction",)
WORST = {"albedo_err_mean": 2.0, "albedo_err_p95": 2.0, "albedo_bad_fraction": 1.0, "detail_ratio": 0.0, "uv_displacement_p95": 0.5, "missing_texture_fraction": 1.0, "black_excess_fraction": 1.0,
         "emissive_loss_fraction": 1.0, "spurious_emissive_mean": 1.0}
BAD_ERR = 0.1                         # per-pixel OKLab+alpha error above which a pixel counts as visibly wrong (a JND is ~0.02); localized defects move this fraction, not the mean
BLACK_LUM = 0.005                      # linear luminance below which a (premultiplied) albedo pixel counts as black
DETAIL_EPS = 1e-6                      # mean squared OKLab gradient below which a region counts as flat
_OK_MODES = {"RGB", "RGBA", "L", "LA", "P", "1"}


# ================================================================== GLB appearance loader
def _sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def _canon(obj) -> str:
    return FF._canon_sha(obj)


def _image_bytes(js, binc, image, base_dir, label):
    if "bufferView" in image:
        bv = js["bufferViews"][image["bufferView"]]
        off = bv.get("byteOffset", 0)
        return bytes(binc[off:off + bv["byteLength"]])
    uri = image.get("uri")
    if not uri:
        raise FidelityRefused(f"{label}: image has neither bufferView nor uri: UNMEASURED")
    if uri.startswith("data:"):
        head, _, data = uri.partition(",")
        return base64.b64decode(data) if ";base64" in head else unquote(data).encode("latin-1")
    p = (Path(base_dir) / unquote(uri)).resolve()
    if Path(base_dir).resolve() not in p.parents or not p.is_file():
        raise FidelityRefused(f"{label}: external image {uri!r} is missing or outside the GLB's directory: UNMEASURED")
    return p.read_bytes()


def _decode_image(raw: bytes, label: str) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError:
        raise FidelityRefused("PIL is unavailable, so textures cannot be decoded: UNMEASURED") from None
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as exc:                                                    # any decoder failure is UNMEASURED
        raise FidelityRefused(f"{label}: the texture cannot be decoded ({type(exc).__name__}: {exc}): UNMEASURED") from exc
    if im.mode not in _OK_MODES:
        raise FidelityRefused(f"{label}: unsupported pixel format {im.mode!r}: UNMEASURED")
    return np.asarray(im.convert("RGBA"), np.uint8)


_SRGB_LUT = np.array([(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in (np.arange(256) / 255.0)], np.float32)


def _linearise(rgba8: np.ndarray) -> np.ndarray:
    out = np.empty(rgba8.shape, np.float32)
    out[..., :3] = _SRGB_LUT[rgba8[..., :3]]
    out[..., 3] = rgba8[..., 3] / 255.0
    return out


def _round(v):
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    if isinstance(v, dict):
        return {k: _round(x) for k, x in sorted(v.items())}
    if isinstance(v, float):
        return round(v, 9)
    return v


def _tex_ref(js, info, label):
    """Resolve a glTF textureInfo to {image, texcoord, transform, wrap_s, wrap_t, nearest}."""
    if not isinstance(info, dict) or "index" not in info:
        raise FidelityRefused(f"{label}: malformed textureInfo: UNMEASURED")
    textures = js.get("textures") or []
    if info["index"] >= len(textures):
        raise FidelityRefused(f"{label}: texture index {info['index']} does not exist: UNMEASURED")
    tex = textures[info["index"]]
    src = tex.get("source")
    if src is None:
        ext = tex.get("extensions") or {}
        if "KHR_texture_basisu" in ext or "EXT_texture_webp" in ext:
            src = (ext.get("EXT_texture_webp") or {}).get("source")
        if src is None:
            raise FidelityRefused(f"{label}: texture has no decodable image source (KTX2/basis is unsupported): UNMEASURED")
    if src >= len(js.get("images") or []):
        raise FidelityRefused(f"{label}: image {src} does not exist: UNMEASURED")
    sam = (js.get("samplers") or [])[tex["sampler"]] if "sampler" in tex else {}
    texcoord = int(info.get("texCoord", 0))
    ext = (info.get("extensions") or {}).get("KHR_texture_transform")
    tr = None
    if ext is not None:
        tr = {"offset": [float(x) for x in ext.get("offset", [0.0, 0.0])], "rotation": float(ext.get("rotation", 0.0)), "scale": [float(x) for x in ext.get("scale", [1.0, 1.0])]}
        texcoord = int(ext.get("texCoord", texcoord))
    return {"image": int(src), "texcoord": texcoord, "transform": tr, "wrap_s": int(sam.get("wrapS", 10497)), "wrap_t": int(sam.get("wrapT", 10497)),
            "nearest": int(sam.get("magFilter", 9729)) == 9728}


def _resolve_material(js, m, label):
    pbr = m.get("pbrMetallicRoughness") or {}
    bf = [float(x) for x in pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])]
    ef = [float(x) for x in m.get("emissiveFactor", [0.0, 0.0, 0.0])]
    strength = float(((m.get("extensions") or {}).get("KHR_materials_emissive_strength") or {}).get("emissiveStrength", 1.0))
    mode = m.get("alphaMode", "OPAQUE")
    if mode not in ("OPAQUE", "MASK", "BLEND"):
        raise FidelityRefused(f"{label}: unknown alphaMode {mode!r}: UNMEASURED")
    return {"base_factor": bf, "emissive_factor": [x * strength for x in ef], "alpha_mode": mode, "alpha_cutoff": float(m.get("alphaCutoff", 0.5)),
            "base_tex": _tex_ref(js, pbr["baseColorTexture"], label + " baseColorTexture") if "baseColorTexture" in pbr else None,
            "emissive_tex": _tex_ref(js, m["emissiveTexture"], label + " emissiveTexture") if "emissiveTexture" in m else None}


def load_appearance_mesh(path, matrix=None) -> dict:
    """{positions, faces, normals(zeros), face_material (glTF material index, len(materials) = the default material), uv {k: (N,2) NaN where absent}, color (N,4)|None,
    materials [resolved], material_names, images {index: {rgba8, lin, bytes_sha256, pixels_sha256, w, h}}, mesh_sha256}."""
    js, binc = FF._glb_parts(path)
    base_dir = Path(path).parent
    nodes = js.get("nodes", [])
    scene = (js.get("scenes") or [{}])[js.get("scene", 0)] if js.get("scenes") else {}
    roots = scene.get("nodes")
    if roots is None:
        child = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in child]
    n_mats = len(js.get("materials") or [])
    recs = []

    def visit(i, parent):
        n = nodes[i]
        w = parent @ FF._node_matrix(n)
        if "mesh" in n:
            for prim in js["meshes"][n["mesh"]].get("primitives", []):
                if prim.get("mode", 4) != 4:
                    raise FidelityRefused("only triangle-list primitives are supported")
                at = prim["attributes"]
                pos = FF._accessor(js, binc, at["POSITION"]).astype(np.float64)
                idx = FF._accessor(js, binc, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(pos), dtype=np.int64)
                if len(idx) % 3:
                    raise FidelityRefused("index count is not a multiple of 3")
                uvs = {int(k.split("_")[1]): FF._accessor(js, binc, v).astype(np.float64) for k, v in at.items() if k.startswith("TEXCOORD_")}
                col = None
                if "COLOR_0" in at:
                    col = FF._accessor(js, binc, at["COLOR_0"]).astype(np.float64)
                    if col.shape[1] == 3:
                        col = np.concatenate([col, np.ones((len(col), 1))], 1)
                recs.append((pos @ w[:3, :3].T + w[:3, 3], idx.reshape(-1, 3), n_mats if prim.get("material") is None else prim["material"], uvs, col))
        for c in n.get("children", []):
            visit(c, w)

    for r in roots:
        visit(r, np.eye(4))
    if not recs:
        raise FidelityRefused(f"{path}: no triangle geometry")
    sets = sorted({k for r in recs for k in r[3]})
    pos_all, faces_all, fm_all = [], [], []
    uv_all = {k: [] for k in sets}
    col_any = any(r[4] is not None for r in recs)
    col_all = []
    base = 0
    for pos, f, m, uvs, col in recs:
        pos_all.append(pos)
        faces_all.append(f + base)
        fm_all.append(np.full(len(f), m, np.int32))
        for k in sets:
            uv_all[k].append(uvs[k] if k in uvs else np.full((len(pos), 2), np.nan))
        if col_any:
            col_all.append(col if col is not None else np.ones((len(pos), 4)))
        base += len(pos)
    positions, faces = np.concatenate(pos_all), np.concatenate(faces_all)
    if matrix is not None:                                                           # candidate (budget frame) -> source frame, hash-bound by the caller
        mm = np.asarray(matrix, float)
        positions = positions @ mm[:3, :3].T + mm[:3, 3]
    if faces.max() >= len(positions) or faces.min() < 0:
        raise FidelityRefused("face index out of range")
    jm = js.get("materials") or []
    used = sorted({int(x) for x in np.unique(np.concatenate(fm_all))})
    default = {"base_factor": [1.0, 1.0, 1.0, 1.0], "emissive_factor": [0.0, 0.0, 0.0], "alpha_mode": "OPAQUE", "alpha_cutoff": 0.5, "base_tex": None, "emissive_tex": None}
    materials = [_resolve_material(js, jm[i], f"material {i} ({jm[i].get('name', '')!r})") if i in used and i < n_mats else dict(default) for i in range(n_mats + 1)]
    images = {}
    for i in used:
        for key in ("base_tex", "emissive_tex"):
            t = materials[i][key]
            if t is not None and t["image"] not in images:
                im = js["images"][t["image"]]
                raw = _image_bytes(js, binc, im, base_dir, f"image {t['image']}")
                rgba = _decode_image(raw, f"image {t['image']}")
                images[t["image"]] = {"rgba8": rgba, "lin": _linearise(rgba), "bytes_sha256": _sha(raw), "w": rgba.shape[1], "h": rgba.shape[0],
                                      "pixels_sha256": _sha(np.array(rgba.shape, "<i8").tobytes() + rgba.tobytes())}
    return {"positions": positions, "faces": faces, "normals": np.zeros(positions.shape, np.float32), "face_material": np.concatenate(fm_all), "uv": None,
            "uv_sets": {k: np.concatenate(v) for k, v in uv_all.items()}, "color": np.concatenate(col_all) if col_any else None, "materials": materials,
            "material_names": [m.get("name", "") for m in jm] + [""], "used_materials": used, "images": images, "mesh_sha256": FF._file_sha(path), "node_names": []}


# ================================================================== texture sampling
def _wrap(i, n, mode):
    if mode == 33071:
        return np.clip(i, 0, n - 1)
    if mode == 33648:
        m = np.mod(i, 2 * n)
        return np.where(m >= n, 2 * n - 1 - m, m)
    return np.mod(i, n)


def _sample(lin, uv, ref):
    h, w = lin.shape[:2]
    x, y = uv[:, 0] * w, uv[:, 1] * h
    if ref["nearest"]:
        return lin[_wrap(np.floor(y).astype(np.int64), h, ref["wrap_t"]), _wrap(np.floor(x).astype(np.int64), w, ref["wrap_s"])].astype(np.float64)
    x, y = x - 0.5, y - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    xi, yi = x0.astype(np.int64), y0.astype(np.int64)
    xa, xb = _wrap(xi, w, ref["wrap_s"]), _wrap(xi + 1, w, ref["wrap_s"])
    ya, yb = _wrap(yi, h, ref["wrap_t"]), _wrap(yi + 1, h, ref["wrap_t"])
    t = lin.astype(np.float64)
    return (t[ya, xa] * (1 - fx) + t[ya, xb] * fx) * (1 - fy) + (t[yb, xa] * (1 - fx) + t[yb, xb] * fx) * fy


def _transform_uv(uv, tr):
    if tr is None:
        return uv
    ox, oy = tr["offset"]
    sx, sy = tr["scale"]
    c, s = math.cos(tr["rotation"]), math.sin(tr["rotation"])
    u, v = uv[:, 0] * sx, uv[:, 1] * sy                                           # T * R * S * uv  (KHR_texture_transform)
    return np.stack([c * u + s * v + ox, -s * u + c * v + oy], 1)


def _pixel_uv(mesh, ref, L, f3, label):
    k = ref["texcoord"]
    if k not in mesh["uv_sets"]:
        raise FidelityRefused(f"{label}: references TEXCOORD_{k}, which the mesh does not carry: UNMEASURED")
    uv = np.einsum("kj,kjc->kc", L, mesh["uv_sets"][k][f3])
    if np.isnan(uv).any():
        raise FidelityRefused(f"{label}: a covered triangle lacks TEXCOORD_{k}: UNMEASURED")
    return _transform_uv(uv, ref["transform"])


def shade(mesh: dict, r: dict) -> dict:
    """Unlit appearance layers for one rasterised view (r from FF.rasterize, which carries tri + bary)."""
    tri = r["tri"]
    H, W = tri.shape
    flat = tri.reshape(-1)
    pix = np.nonzero(flat >= 0)[0]
    t = flat[pix]
    L = r["bary"].reshape(-1, 3)[pix].astype(np.float64)
    f3 = mesh["faces"][t]
    pm = mesh["face_material"][t]
    albedo = np.zeros((W * H, 4), np.float32)
    emis = np.zeros((W * H, 3), np.float32)
    uvl = np.zeros((W * H, 2), np.float32)
    flag = np.zeros(W * H, np.uint8)
    col = np.einsum("kj,kjc->kc", L, mesh["color"][f3]) if mesh["color"] is not None else None
    for m in np.unique(pm):
        sel = np.nonzero(pm == m)[0]
        mat = mesh["materials"][int(m)]
        name = f"material {int(m)} ({mesh['material_names'][int(m)]!r})"
        Ls, fs = L[sel], f3[sel]
        a = np.tile(np.asarray(mat["base_factor"], float), (len(sel), 1))
        fl = np.zeros(len(sel), np.uint8)
        if mat["base_tex"] is not None:
            ref = mat["base_tex"]
            uv = _pixel_uv(mesh, ref, Ls, fs, name + " baseColorTexture")
            a = a * _sample(mesh["images"][ref["image"]]["lin"], uv, ref)
            uvl[pix[sel]] = uv
            fl |= 1
        if col is not None:
            a = a * col[sel]
        if mat["alpha_mode"] == "OPAQUE":
            a[:, 3] = 1.0
        elif mat["alpha_mode"] == "MASK":
            a[:, 3] = (a[:, 3] >= mat["alpha_cutoff"]).astype(float)
        e = np.tile(np.asarray(mat["emissive_factor"], float), (len(sel), 1))
        if mat["emissive_tex"] is not None:
            ref = mat["emissive_tex"]
            uv = _pixel_uv(mesh, ref, Ls, fs, name + " emissiveTexture")
            e = e * _sample(mesh["images"][ref["image"]]["lin"], uv, ref)[:, :3]
            fl |= 2
        albedo[pix[sel]], emis[pix[sel]], flag[pix[sel]] = a, e, fl
    cov = (flat >= 0).astype(np.uint8)
    return {"albedo": albedo.reshape(H, W, 4), "emissive": emis.reshape(H, W, 3), "uv": uvl.reshape(H, W, 2), "texflag": flag.reshape(H, W), "coverage": cov.reshape(H, W)}


# ================================================================== bindings
def material_definition_sha(mesh, i) -> str:
    mat = mesh["materials"][i]

    def tex(ref):
        if ref is None:
            return None
        return {"pixels_sha256": mesh["images"][ref["image"]]["pixels_sha256"], "texcoord": ref["texcoord"], "transform": ref["transform"], "wrap_s": ref["wrap_s"],
                "wrap_t": ref["wrap_t"], "nearest": ref["nearest"]}
    return _canon(_round({"base_factor": mat["base_factor"], "emissive_factor": mat["emissive_factor"], "alpha_mode": mat["alpha_mode"],
                          "alpha_cutoff": mat["alpha_cutoff"] if mat["alpha_mode"] == "MASK" else None, "base_tex": tex(mat["base_tex"]), "emissive_tex": tex(mat["emissive_tex"])}))


def mesh_bindings(mesh) -> dict:
    used = mesh["used_materials"]
    refd = sorted({mesh["materials"][i][k]["image"] for i in used for k in ("base_tex", "emissive_tex") if mesh["materials"][i][k] is not None})
    return {"mesh_sha256": mesh["mesh_sha256"],
            "images": sorted(({"bytes_sha256": mesh["images"][i]["bytes_sha256"], "pixels_sha256": mesh["images"][i]["pixels_sha256"], "width": mesh["images"][i]["w"],
                               "height": mesh["images"][i]["h"]} for i in refd), key=lambda d: (d["pixels_sha256"], d["bytes_sha256"])),
            "materials": [{"name": mesh["material_names"][i], "definition_sha256": material_definition_sha(mesh, i)} for i in used],
            "uv_buffers": [{"texcoord": k, "sha256": _sha(np.nan_to_num(v).astype("<f4").tobytes())} for k, v in sorted(mesh["uv_sets"].items())],
            "color_sha256": _sha(mesh["color"].astype("<f4").tobytes()) if mesh["color"] is not None else None,
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION}}


def _mask_sha(mask) -> str:
    return _sha(np.array(mask.shape, "<i8").tobytes() + np.packbits(mask.astype(bool)).tobytes())


# ================================================================== capture
def capture_appearance(mesh_path, cameras, masks, out_dir, *, role="source", max_mask_area_fraction=None, registration=None) -> dict:
    """Render the unlit appearance layers of `mesh_path` from each frozen camera into `<camera>.app.<role>.fcap` and return the capture manifest.

    masks: {camera_name: bool (H, W) | None}.  A mask whose area (mask pixels / covered pixels) exceeds max_mask_area_fraction REFUSES (a big mask hides defects); None = no limit
    was supplied, which callers on the operational path never do.  A near-plane-clipped camera, an undecodable texture or an unbound reference REFUSES."""
    if role not in ("source", "candidate"):
        raise FidelityRefused(f"unknown capture role {role!r}")
    cams = [dict(c) for c in cameras]
    names = [c.get("name") for c in cams]
    if not cams or len(set(names)) != len(names):
        raise FidelityRefused("the camera set is empty or has duplicate names")
    norm = {c["name"]: FF.normalize_camera(c) for c in cams}
    mesh = load_appearance_mesh(mesh_path, registration["matrix"] if registration else None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    caps, mask_hashes = [], {}
    for c in cams:
        cam = norm[c["name"]]
        mk = (masks or {}).get(c["name"])
        mk = np.zeros((cam["H"], cam["W"]), bool) if mk is None else np.asarray(mk, bool)
        if mk.shape != (cam["H"], cam["W"]):
            raise FidelityRefused(f"mask for {c['name']!r} has shape {mk.shape}, not {(cam['H'], cam['W'])}")
        r = FF.rasterize(mesh, cam)
        if r["clipped_triangles"]:
            raise FidelityRefused(f"camera {c['name']!r} clips {r['clipped_triangles']} triangles at the near plane: UNMEASURED")
        layers = shade(mesh, r)
        covered = int(layers["coverage"].sum())
        if covered == 0:
            raise FidelityRefused(f"camera {c['name']!r} sees no part of the {role}: UNMEASURED")
        area = float(mk.sum()) / covered
        if max_mask_area_fraction is not None and area > max_mask_area_fraction:
            raise FidelityRefused(f"the transition mask for camera {c['name']!r} covers {area:.4f} of the visible surface, more than the frozen maximum "
                                  f"{max_mask_area_fraction}: REFUSED (a large mask hides defects)")
        layers["mask"] = mk.astype(np.uint8)
        f = f"{c['name']}.app.{role}.fcap"
        sha = FF.write_fcap(out / f, layers, {"role": role, "camera": c["name"], "camera_sha256": _canon(c), "mesh_sha256": mesh["mesh_sha256"], "tool": TOOL_NAME,
                                              "tool_version": TOOL_VERSION, "resolution": [cam["W"], cam["H"]]})
        mask_hashes[c["name"]] = _mask_sha(mk)
        caps.append({"camera": c["name"], "file": f, "sha256": sha, "layers": list(REQUIRED_LAYERS), "camera_sha256": _canon(c), "mask_sha256": mask_hashes[c["name"]],
                     "mask_area_fraction": FF._num(area)})
    bind = mesh_bindings(mesh)
    bind["camera_set_sha256"] = _canon(cams)
    bind["mask_sha256s"] = mask_hashes
    if registration:                                                                 # candidate only: the budget->source registration that was applied before rasterising
        bind["registration_id"], bind["registration_matrix_sha256"] = registration["registration_id"], registration["matrix_sha256"]
    return {"schema": CAPTURE_SCHEMA, "role": role, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION}, "mesh_sha256": mesh["mesh_sha256"], "layers": list(REQUIRED_LAYERS),
            "camera_set_sha256": _canon(cams), "captures": caps, "bindings": bind, "binding_sha256": _canon(bind)}


# ================================================================== numbers
def _oklab(rgb):
    rgb = np.clip(rgb, 0.0, None)
    lms = np.cbrt(rgb @ np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]]).T)
    return lms @ np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]]).T


def _lab_a(a):
    """OKLab of the alpha-premultiplied linear colour, (n,3)."""
    return _oklab(a[:, :3].astype(np.float64) * a[:, 3:4].astype(np.float64))


def _lum(rgb):
    return rgb[:, 0] * 0.2126 + rgb[:, 1] * 0.7152 + rgb[:, 2] * 0.0722


def _err(a_s, a_c):
    return np.linalg.norm(_lab_a(a_s) - _lab_a(a_c), axis=1) + np.abs(a_s[:, 3].astype(np.float64) - a_c[:, 3].astype(np.float64))


def _grad_energy(lab_img, valid):
    e, n = 0.0, 0
    for sa, sb in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        v = valid[sa] & valid[sb]
        d = lab_img[sa][v] - lab_img[sb][v]
        e += float((d * d).sum())
        n += int(v.sum())
    return e, n


def measure_layers(S: dict, C: dict, *, opposite_source: dict | None = None, mirror: str = "horizontal") -> dict:
    """Numbers for ONE matched camera.  S / C: source / candidate layer dicts.  opposite_source: the OTHER eye's source layers, mirrored here (eye cameras only)."""
    cov_s, cov_c, mask = S["coverage"].astype(bool), C["coverage"].astype(bool), S["mask"].astype(bool)
    if not (cov_s & ~mask).any():
        raise FidelityRefused("no source pixel lies outside the transition mask: appearance UNMEASURED")
    valid = cov_s & cov_c & ~mask
    out = {"mask_area_fraction": FF._num(mask.sum() / cov_s.sum())}
    n = int(valid.sum())
    if n == 0:
        out.update({k: float(v) for k, v in WORST.items()})
    else:
        a_s, a_c = S["albedo"][valid], C["albedo"][valid]
        d = _err(a_s, a_c)
        out["albedo_err_mean"], out["albedo_err_p95"] = FF._num(d.mean()), FF._num(np.percentile(d, 95))
        out["albedo_bad_fraction"] = FF._num((d > BAD_ERR).mean())
        lab_s, lab_c = np.zeros(valid.shape + (3,)), np.zeros(valid.shape + (3,))
        lab_s[valid], lab_c[valid] = _lab_a(a_s), _lab_a(a_c)
        es, pairs = _grad_energy(lab_s, valid)
        ec, _ = _grad_energy(lab_c, valid)
        out["detail_ratio"] = FF._num(((ec / max(pairs, 1)) + DETAIL_EPS) / ((es / max(pairs, 1)) + DETAIL_EPS))
        fs, fc = S["texflag"][valid], C["texflag"][valid]
        both = (fs & 1 > 0) & (fc & 1 > 0)
        if both.any():
            du = np.abs(C["uv"][valid][both].astype(np.float64) - S["uv"][valid][both].astype(np.float64))
            du = np.abs(du - np.round(du))                                      # an integer shift of a repeating texture is the same appearance
            out["uv_displacement_p95"] = FF._num(np.percentile(np.linalg.norm(du, axis=1), 95))
        else:
            out["uv_displacement_p95"] = 0.0
        out["missing_texture_fraction"] = FF._num(((fs & 1 > 0) & (fc & 1 == 0)).mean())
        bs = (_lum(a_s[:, :3].astype(np.float64) * a_s[:, 3:4]) < BLACK_LUM).mean()
        bc = (_lum(a_c[:, :3].astype(np.float64) * a_c[:, 3:4]) < BLACK_LUM).mean()
        out["black_excess_fraction"] = FF._num(max(0.0, bc - bs))
        ls, lc = _lum(S["emissive"][valid].astype(np.float64)), _lum(C["emissive"][valid].astype(np.float64))
        tot = float(ls.sum())
        out["emissive_loss_fraction"] = FF._num(float(np.maximum(ls - lc, 0).sum()) / tot) if tot > 1e-9 else 0.0
        out["spurious_emissive_mean"] = FF._num(float(np.maximum(lc - ls, 0).sum()) / n)
    if opposite_source is not None:
        opp = {k: np.flip(v, axis=1) for k, v in opposite_source.items()} if mirror == "horizontal" else opposite_source
        if opp["coverage"].shape != S["coverage"].shape:
            raise FidelityRefused("the eye view and its opposite view differ in resolution: UNMEASURED")
        v2 = valid & opp["coverage"].astype(bool)
        if n and v2.any():
            a_c2 = C["albedo"][v2]
            own = _err(S["albedo"][v2], a_c2).mean()
            oth = _err(opp["albedo"][v2], a_c2).mean()
            out["eye_own_err_mean"], out["eye_side_margin"] = out["albedo_err_mean"], FF._num(oth - own)
        else:
            out["eye_own_err_mean"], out["eye_side_margin"] = out["albedo_err_mean"], 0.0
    return out


# ================================================================== thresholds, entries, measurement
# ================================================================== explicit applicability and source facts (optimized_carrier)
# A metric that is structurally meaningless for a re-baked carrier is NOT given a permissive numeric limit; it is declared NOT_APPLICABLE with a HASHED reason.  A metric that is identically
# zero because the SOURCE has no such feature (emission) is NOT given a "calibrated" 0.0; the fact is bound to the source bytes and RE-DERIVED by the reader.  Both live INSIDE
# appearance_thresholds, so they are hashed with that block, with the class (face_fidelity.threshold_class_sha) and with every freeze of the block.
NA_SECTION = {"uv_displacement_p95": "matched_view_max", "texture_pixel_mismatch_fraction": "global_max"}
FACT_ZERO_EMISSION = "zero_emission"
FACT_COVERS = {FACT_ZERO_EMISSION: ("emissive_loss_fraction",)}                  # the matched-view metric a valid fact stands in for


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def reason_sha256(reason: str) -> str:
    return _sha(reason.encode("utf-8"))


def na_entry(reason: str) -> dict:
    """The canonical NOT_APPLICABLE record: status, the reason, and the reason's own sha256 (so a reason edited in place no longer matches)."""
    return {"status": "NOT_APPLICABLE", "reason": reason, "reason_sha256": reason_sha256(reason)}


def not_applicable_problems(thr) -> list:
    na = thr.get("not_applicable") if isinstance(thr, dict) else None
    if na is None:
        return []
    if not isinstance(na, dict):
        return ["appearance_thresholds.not_applicable must be an object"]
    out = []
    for k, e in na.items():
        if k not in NA_SECTION:
            out.append(f"appearance_thresholds.not_applicable names {k!r}, which may not be declared NOT_APPLICABLE (allowed: {sorted(NA_SECTION)})")
            continue
        if not (isinstance(e, dict) and e.get("status") == "NOT_APPLICABLE" and isinstance(e.get("reason"), str) and e["reason"].strip()):
            out.append(f"appearance_thresholds.not_applicable.{k} needs status NOT_APPLICABLE and a non-empty reason")
        elif e.get("reason_sha256") != reason_sha256(e["reason"]) or set(e) != {"status", "reason", "reason_sha256"}:
            out.append(f"appearance_thresholds.not_applicable.{k}: the reason does not match its reason_sha256 (or carries extra fields)")
        if _isnum(((thr.get(NA_SECTION[k]) or {}).get(k))):
            out.append(f"appearance_thresholds declares {k} NOT_APPLICABLE and also carries a numeric limit for it")
    return out


def derive_zero_emission_fact(glb_path) -> dict:
    """The fact DERIVED from the GLB bytes: {source_sha256, derived: {materials, emissive_factor_nonzero, emissive_texture_refs}}.  It holds when both counts are 0."""
    import json
    import struct
    raw = Path(glb_path).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise FidelityRefused(f"{glb_path} is not a GLB: the emission fact is UNMEASURED")
    off, js = 12, None
    while off + 8 <= len(raw):
        ln, ty = struct.unpack_from("<II", raw, off)
        if ty == 0x4E4F534A:
            js = json.loads(raw[off + 8:off + 8 + ln].decode("utf-8"))
            break
        off += 8 + ln + (-ln % 4)
    if js is None:
        raise FidelityRefused(f"{glb_path} has no JSON chunk: the emission fact is UNMEASURED")
    mats = js.get("materials") or []
    nonzero = sum(1 for m in mats if any((float(x) != 0.0) for x in (m.get("emissiveFactor") or [0, 0, 0])))
    tex = sum(1 for m in mats if m.get("emissiveTexture") is not None)
    return {"source_sha256": _sha(raw), "derived": {"materials": len(mats), "emissive_factor_nonzero": nonzero, "emissive_texture_refs": tex}}


def fact_holds(fact) -> bool:
    d = (fact or {}).get("derived") or {}
    return d.get("emissive_factor_nonzero") == 0 and d.get("emissive_texture_refs") == 0 and isinstance(d.get("materials"), int)


def source_facts_problems(thr) -> list:
    """Structure of appearance_thresholds.source_facts (the re-derivation from the source file is `source_fact_reader_problems`)."""
    sf = thr.get("source_facts") if isinstance(thr, dict) else None
    if sf is None:
        return []
    if not isinstance(sf, dict):
        return ["appearance_thresholds.source_facts must be an object"]
    out = []
    for name, f in sf.items():
        if name not in FACT_COVERS:
            out.append(f"appearance_thresholds.source_facts names unknown fact {name!r}")
            continue
        d = f.get("derived") if isinstance(f, dict) else None
        sha = f.get("source_sha256") if isinstance(f, dict) else None
        if not (isinstance(sha, str) and len(sha) == 64 and isinstance(d, dict) and set(d) == {"materials", "emissive_factor_nonzero", "emissive_texture_refs"}
                and all(isinstance(v, int) and not isinstance(v, bool) for v in d.values()) and set(f) == {"source_sha256", "derived"}):
            out.append(f"appearance_thresholds.source_facts.{name} must be exactly {{source_sha256, derived:{{materials, emissive_factor_nonzero, emissive_texture_refs}}}}")
        elif not fact_holds(f):
            out.append(f"appearance_thresholds.source_facts.{name} records emission in the source: a NUMERIC emissive limit is required instead")
        for k in FACT_COVERS.get(name, ()):
            if _isnum((thr.get("matched_view_max") or {}).get(k)):
                out.append(f"appearance_thresholds carries both the {name} source fact and a numeric {k} limit")
    return out


def source_fact_reader_problems(thr, src_path, src_sha, *, threshold_class=None) -> list:
    """Reader side: RE-DERIVE the emission fact from the approved source file now and require it to equal the bound one.  For optimized_carrier a zero-emission source must be bound as a
    fact, never as a numeric 0.0 presented as a calibrated limit.  (A missing limit AND missing fact is reported by threshold_problems.)"""
    thr = thr or {}
    fact = (thr.get("source_facts") or {}).get(FACT_ZERO_EMISSION)
    num = _isnum((thr.get("matched_view_max") or {}).get("emissive_loss_fraction"))
    if fact is None and not (num and threshold_class == "optimized_carrier"):
        return []
    if src_path is None or not Path(src_path).is_file():
        return ["the approved source file is not available: the emission source fact cannot be re-derived: UNMEASURED"]
    try:
        d = derive_zero_emission_fact(src_path)
    except (FidelityRefused, ValueError, OSError) as exc:
        return [f"the emission source fact cannot be re-derived: {exc}"]
    out = []
    if d["source_sha256"] != src_sha:
        out.append("the source file re-read for the emission fact is not the approved source bytes")
    if fact is not None:
        if fact != d:
            out.append("the bound zero-emission source fact is not what the approved source bytes derive (re-derived): a numeric emissive limit is required if the source emits")
    elif fact_holds(d):
        out.append("optimized_carrier carries a numeric emissive_loss_fraction limit for a zero-emission source: bind the source fact instead (a 0.0 is not a calibrated limit)")
    return out


def covered_by_declaration(thr, k) -> bool:
    """True when metric k is NOT judged by a numeric limit because the frozen block declares it NOT_APPLICABLE or covers it with a source fact."""
    if k in (thr.get("not_applicable") or {}):
        return True
    return any(k in FACT_COVERS[n] for n in (thr.get("source_facts") or {}) if n in FACT_COVERS)


def threshold_problems(thr, camera_names=(), diagnostic=frozenset()) -> list:
    """Problems that make the frozen appearance thresholds UNUSABLE (fail closed: null / missing / non-numeric / unknown names).  `diagnostic` = the class's DIAGNOSTIC keys
    (face_key_dispositions.diagnostic_keys of the selected contract): their null limit is not a problem here (threshold_failures still requires the measured number)."""
    if not isinstance(thr, dict) or not thr:
        return ["the contract carries no frozen appearance_thresholds: appearance UNMEASURED"]

    def numeric(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    out = not_applicable_problems(thr) + source_facts_problems(thr)
    for sect, need, allowed in (("matched_view_max", CORE_MAX, CORE_MAX + EYE_MAX), ("matched_view_min", CORE_MIN, CORE_MIN + EYE_MIN), ("global_max", GLOBAL_MAX, GLOBAL_MAX)):
        need = tuple(k for k in need if not (sect != "matched_view_min" and covered_by_declaration(thr, k)))
        d = thr.get(sect)
        if not isinstance(d, dict):
            out.append(f"appearance_thresholds.{sect} is missing: UNMEASURED")
            continue
        out += [f"appearance_thresholds.{sect}.{k} is missing or null: UNMEASURED" for k in need if not numeric(d.get(k)) and not (k in diagnostic and k in d and d[k] is None)]
        out += [f"appearance_thresholds.{sect}.{k} is not a number" for k in d if k in allowed and k not in need and not numeric(d[k]) and not (k in diagnostic and d[k] is None)]
        out += [f"appearance_thresholds.{sect} names unknown metric {k!r}" for k in d if k not in allowed]
    mx = thr.get("max_mask_area_fraction")
    if not (numeric(mx) and 0 < mx <= 1):
        out.append("appearance_thresholds.max_mask_area_fraction must be a number in (0, 1]: UNMEASURED")
    ev = thr.get("eye_views", {})
    if not isinstance(ev, dict):
        return out + ["appearance_thresholds.eye_views must be an object"]
    for cam, spec in ev.items():
        if not (isinstance(spec, dict) and isinstance(spec.get("opposite"), str) and spec.get("mirror") in ("horizontal", "none")):
            out.append(f"appearance_thresholds.eye_views.{cam} needs {{opposite: camera name, mirror: 'horizontal' | 'none'}} (strings: the receipt carries no booleans)")
        elif camera_names and (cam not in camera_names or spec["opposite"] not in camera_names or spec["opposite"] == cam):
            out.append(f"appearance_thresholds.eye_views.{cam} names a camera that is not in the frozen camera set (or itself)")
    if ev:
        if not numeric((thr.get("matched_view_max") or {}).get("eye_own_err_mean")):
            out.append("appearance_thresholds.matched_view_max.eye_own_err_mean is required when eye_views are declared: UNMEASURED")
        if not numeric((thr.get("matched_view_min") or {}).get("eye_side_margin")):
            out.append("appearance_thresholds.matched_view_min.eye_side_margin is required when eye_views are declared: UNMEASURED")
    return out


def entries_from_manifest(man: dict, base) -> dict:
    """{camera: {path, sha256, layers, mask_sha256}} from a capture manifest whose 'file' names are relative to `base`."""
    if not isinstance(man, dict) or man.get("schema") != CAPTURE_SCHEMA or not isinstance(man.get("captures"), list):
        raise FidelityRefused("the appearance capture manifest is missing or malformed: appearance UNMEASURED")
    out = {}
    for c in man["captures"]:
        out[c.get("camera")] = {"path": Path(base) / c["file"], "sha256": c.get("sha256"), "layers": c.get("layers") or [], "mask_sha256": c.get("mask_sha256")}
    return out


def _load_entry(entry, camera, role):
    f = Path(entry["path"])
    if not f.is_file():
        raise FidelityRefused(f"the {role} appearance capture for camera {camera['name']!r} is missing: UNMEASURED")
    if FF._file_sha(f) != entry["sha256"]:
        raise FidelityRefused(f"the {role} appearance capture for camera {camera['name']!r} changed since it was recorded")
    missing = [l for l in REQUIRED_LAYERS if l not in entry["layers"]]
    if missing:
        raise FidelityRefused(f"the {role} appearance capture for camera {camera['name']!r} does not declare required layers {missing}: UNMEASURED")
    arrs, meta = FF.read_fcap(f)
    absent = [l for l in REQUIRED_LAYERS if l not in arrs]
    if absent:
        raise FidelityRefused(f"the {role} appearance capture for camera {camera['name']!r} lacks required layers {absent}: UNMEASURED")
    if meta.get("role") != role or meta.get("camera") != camera["name"] or meta.get("camera_sha256") != _canon(camera) or meta.get("tool_version") != TOOL_VERSION:
        raise FidelityRefused(f"the {role} appearance capture for camera {camera['name']!r} is not bound to this role, camera and tool version")
    cam = FF.normalize_camera(camera)
    for l in REQUIRED_LAYERS:
        if arrs[l].shape[:2] != (cam["H"], cam["W"]):
            raise FidelityRefused(f"the {role} appearance layer {l!r} of camera {camera['name']!r} has shape {arrs[l].shape[:2]}, not the camera's {(cam['H'], cam['W'])}")
    return arrs


def global_numbers(src_bind: dict, cand_bind: dict) -> dict:
    s = {i["pixels_sha256"] for i in src_bind.get("images", [])}
    c = {i["pixels_sha256"] for i in cand_bind.get("images", [])}
    return {"texture_pixel_mismatch_fraction": FF._num(len(s - c) / len(s)) if s else 0.0}


def measure_entries(src_entries, cand_entries, thr, cameras, src_bind, cand_bind, diagnostic=frozenset()) -> dict:
    """{'cameras': {name: {metric: float}}, 'global': {...}} from the bound layer files.  Every frozen camera must have BOTH captures with every required layer, the candidate mask
    must equal the source mask, and no mask may exceed the frozen maximum area; otherwise FidelityRefused (UNMEASURED).  Shared by the measurement lane and by the reader."""
    names = [c["name"] for c in cameras]
    bad = threshold_problems(thr, names, diagnostic)
    if bad:
        raise FidelityRefused("; ".join(bad))
    for role, ent in (("source", src_entries), ("candidate", cand_entries)):
        gone = [n for n in names if n not in ent]
        if gone:
            raise FidelityRefused(f"the {role} appearance captures do not cover camera(s) {gone}: UNMEASURED")
    src = {c["name"]: _load_entry(src_entries[c["name"]], c, "source") for c in cameras}
    cand = {c["name"]: _load_entry(cand_entries[c["name"]], c, "candidate") for c in cameras}
    eyes = thr.get("eye_views") or {}
    per = {}
    for c in cameras:
        n = c["name"]
        if src_entries[n].get("mask_sha256") != cand_entries[n].get("mask_sha256") or not np.array_equal(src[n]["mask"], cand[n]["mask"]):
            raise FidelityRefused(f"camera {n!r}: the candidate's transition mask is not the frozen source mask: REFUSED")
        m = measure_layers(src[n], cand[n], opposite_source=src[eyes[n]["opposite"]] if n in eyes else None,
                           mirror=eyes[n]["mirror"] if n in eyes else "horizontal")
        if m["mask_area_fraction"] > thr["max_mask_area_fraction"]:
            raise FidelityRefused(f"the transition mask for camera {n!r} covers {m['mask_area_fraction']} of the visible surface, more than the frozen maximum "
                                  f"{thr['max_mask_area_fraction']}: REFUSED")
        per[n] = m
    return {"cameras": per, "global": global_numbers(src_bind, cand_bind)}


def threshold_failures(numbers: dict, thr: dict, diagnostic=frozenset()) -> list:
    """Pass/fail RECOMPUTED from numbers against the frozen thresholds.  Empty list = within every limit.  A missing / non-numeric measurement or limit is a failure (fail closed).
    A key in `diagnostic` with a null limit must still be a measured number; it is not judged here (its limited replacement keys judge it)."""
    out = []
    eyes = thr.get("eye_views") or {}

    def isnum(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    for n, m in (numbers.get("cameras") or {}).items():
        need_max = CORE_MAX + (EYE_MAX if n in eyes else ())
        need_min = CORE_MIN + (EYE_MIN if n in eyes else ())
        for k in need_max:
            lim, v = (thr.get("matched_view_max") or {}).get(k), m.get(k)
            if covered_by_declaration(thr, k) or (k in diagnostic and lim is None):
                if not isnum(v):
                    out.append(f"camera {n!r} appearance {k} is unmeasured")
                continue
            if not isnum(lim) or not isnum(v):
                out.append(f"camera {n!r} appearance {k} is unmeasured or has no frozen limit")
            elif v > lim:
                out.append(f"camera {n!r} appearance {k} {v} exceeds the frozen limit {lim} (recomputed)")
        for k in need_min:
            lim, v = (thr.get("matched_view_min") or {}).get(k), m.get(k)
            if k in diagnostic and lim is None:
                if not isnum(v):
                    out.append(f"camera {n!r} appearance {k} is unmeasured")
                continue
            if not isnum(lim) or not isnum(v):
                out.append(f"camera {n!r} appearance {k} is unmeasured or has no frozen minimum")
            elif v < lim:
                out.append(f"camera {n!r} appearance {k} {v} is below the frozen minimum {lim} (recomputed)")
        v, lim = m.get("mask_area_fraction"), thr.get("max_mask_area_fraction")
        if not isnum(v) or not isnum(lim) or v > lim:
            out.append(f"camera {n!r} transition mask area {v} exceeds the frozen maximum {lim}")
    for k in GLOBAL_MAX:
        lim, v = (thr.get("global_max") or {}).get(k), (numbers.get("global") or {}).get(k)
        if covered_by_declaration(thr, k):
            continue
        if k in diagnostic and lim is None:
            if not isnum(v):
                out.append(f"appearance {k} is unmeasured")
            continue
        if not isnum(lim) or not isnum(v):
            out.append(f"appearance {k} is unmeasured or has no frozen limit")
        elif v > lim:
            out.append(f"appearance {k} {v} exceeds the frozen limit {lim} (recomputed)")
    return out


# ================================================================== the evidence block (writer side) and the reader
def build_evidence(root, thr, cameras, src_man, src_base, cand_man, cand_base) -> dict:
    """evidence['appearance']: numbers + hash bindings only (no booleans).  Paths are repo-root relative."""
    numbers = measure_entries(entries_from_manifest(src_man, src_base), entries_from_manifest(cand_man, cand_base), thr, cameras, src_man["bindings"], cand_man["bindings"])
    sc, cc = {c["camera"]: c for c in src_man["captures"]}, {c["camera"]: c for c in cand_man["captures"]}
    cams = []
    for c in cameras:
        n = c["name"]
        cams.append({"name": n, "layers": list(REQUIRED_LAYERS), "mask_sha256": cc[n]["mask_sha256"],
                     "source_layers": {"path": FF._rel(root, Path(src_base) / sc[n]["file"]), "sha256": sc[n]["sha256"]},
                     "candidate_layers": {"path": FF._rel(root, Path(cand_base) / cc[n]["file"]), "sha256": cc[n]["sha256"]}, "measurements": numbers["cameras"][n]})
    return {"tool": {"name": TOOL_NAME, "version": TOOL_VERSION}, "layers": list(REQUIRED_LAYERS), "thresholds": thr, "thresholds_sha256": _canon(thr),
            "source_binding_sha256": src_man["binding_sha256"], "candidate_binding_sha256": cand_man["binding_sha256"],
            "bindings": {"source": src_man["bindings"], "candidate": cand_man["bindings"]}, "cameras": cams, "global": numbers["global"]}


def evidence_shape_problems(ev) -> list:
    """Structural check of evidence['appearance'] (numbers only, hashes full length) - used by the record writer."""
    sha = lambda v: isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)       # noqa: E731
    if not isinstance(ev, dict):
        return ["evidence.appearance is missing: appearance UNMEASURED"]
    out = [f"evidence.appearance lacks {k!r}" for k in ("tool", "layers", "thresholds", "thresholds_sha256", "source_binding_sha256", "candidate_binding_sha256", "bindings", "cameras", "global")
           if k not in ev]
    if out:
        return out
    if sorted(ev["layers"]) != sorted(REQUIRED_LAYERS):
        out.append("evidence.appearance.layers is not the required layer set")
    for k in ("thresholds_sha256", "source_binding_sha256", "candidate_binding_sha256"):
        if not sha(ev[k]):
            out.append(f"evidence.appearance.{k} is not a sha256")
    if not (isinstance(ev["cameras"], list) and ev["cameras"]):
        return out + ["evidence.appearance carries no camera"]
    for c in ev["cameras"]:
        m = c.get("measurements") if isinstance(c, dict) else None
        if not (isinstance(m, dict) and m and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in m.values())):
            out.append(f"appearance camera {c.get('name') if isinstance(c, dict) else c!r} measurements are not all finite numbers")
        for k in ("source_layers", "candidate_layers"):
            if not (isinstance(c.get(k), dict) and c[k].get("path") and sha(c[k].get("sha256"))):
                out.append(f"appearance camera {c.get('name')!r} {k} must be {{path, sha256}}")
        if not sha(c.get("mask_sha256")):
            out.append(f"appearance camera {c.get('name')!r} carries no mask hash")
    g = ev["global"]
    if not (isinstance(g, dict) and all(isinstance(g.get(k), (int, float)) and not isinstance(g.get(k), bool) for k in GLOBAL_MAX)):
        out.append("evidence.appearance.global is not numeric")
    return out


def reader_problems(repo_root, doc, contract, mdoc, man_dir, src_sha, src_path=None) -> list:
    """Everything the reader re-derives for the appearance section of a fidelity receipt.  Empty = the appearance evidence holds NOW."""
    root = Path(repo_root)
    ev = (doc.get("evidence") or {}).get("appearance")
    shape = evidence_shape_problems(ev)
    if shape:
        return shape
    thr = contract.get("appearance_thresholds")
    cams = (mdoc or {}).get("cameras") or []
    from factory.qa import face_key_dispositions as KD
    diag = KD.diagnostic_keys(contract)
    out = threshold_problems(thr, [c.get("name") for c in cams], diag)
    out += source_fact_reader_problems(thr, src_path, src_sha, threshold_class=(contract.get("threshold_class") or {}).get("name"))
    if out:
        return out
    if _canon(thr) != ev["thresholds_sha256"] or ev["thresholds"] != thr:
        out.append("the frozen appearance thresholds changed since the measurement")
    if ev["tool"] != {"name": TOOL_NAME, "version": TOOL_VERSION}:
        out.append("the appearance evidence was produced by a different tool version than this reader recomputes")
    app = (mdoc or {}).get("appearance")
    if not isinstance(app, dict):
        return out + ["the source-capture manifest carries no appearance section: appearance UNMEASURED"]
    if (mdoc.get("frozen") or {}).get("appearance_thresholds_sha256") != ev["thresholds_sha256"]:
        out.append("the appearance thresholds are not the ones frozen with the source captures")
    if _canon(app.get("bindings")) != app.get("binding_sha256") or app.get("binding_sha256") != ev["source_binding_sha256"] or _canon(ev["bindings"]["source"]) != ev["source_binding_sha256"]:
        out.append("the appearance source binding differs between the manifest and the evidence")
    if (app.get("bindings") or {}).get("mesh_sha256") != src_sha or ev["bindings"]["source"].get("mesh_sha256") != src_sha:
        out.append("the appearance source binding is not the approved source bytes")
    if _canon(ev["bindings"]["candidate"]) != ev["candidate_binding_sha256"] or ev["bindings"]["candidate"].get("mesh_sha256") != doc["candidate"]["sha256"]:
        out.append("the appearance candidate binding is not the measured candidate bytes")
    names = [c["name"] for c in cams]
    got = {c["name"]: c for c in ev["cameras"]}
    if sorted(set(names) - set(got)):
        out.append(f"the appearance evidence does not cover the camera set (missing {sorted(set(names) - set(got))})")
    msrc = {c.get("camera"): c for c in app.get("captures") or []}
    for n in names:
        c, m = got.get(n), msrc.get(n)
        if c is None:
            continue
        if m is None or m.get("sha256") != c["source_layers"]["sha256"] or m.get("mask_sha256") != c["mask_sha256"]:
            out.append(f"the appearance source layers / mask for camera {n!r} are not the ones the manifest recorded")
    if out:
        return out
    src_entries = {n: {"path": Path(man_dir) / msrc[n]["file"], "sha256": msrc[n]["sha256"], "layers": msrc[n].get("layers") or [], "mask_sha256": msrc[n].get("mask_sha256")} for n in names}
    cand_entries = {n: {"path": root / got[n]["candidate_layers"]["path"], "sha256": got[n]["candidate_layers"]["sha256"], "layers": got[n]["layers"], "mask_sha256": got[n]["mask_sha256"]}
                    for n in names}
    try:
        numbers = measure_entries(src_entries, cand_entries, thr, cams, ev["bindings"]["source"], ev["bindings"]["candidate"], diag)
    except FidelityRefused as exc:
        return [f"appearance UNMEASURED: {exc}"]
    for n in names:
        rec, claimed = numbers["cameras"][n], got[n]["measurements"]
        if set(rec) != set(claimed) or any(abs(rec[k] - claimed[k]) > 1e-9 for k in rec):
            out.append(f"the appearance numbers for camera {n!r} are not what the bound layers measure (recomputed)")
    if any(abs(numbers["global"][k] - ev["global"].get(k, math.nan)) > 1e-9 for k in numbers["global"]):
        out.append("the global appearance numbers are not what the bound bindings measure (recomputed)")
    out += threshold_failures(numbers, thr, diag)
    return out


# ================================================================== calibration (from declared controls ONLY)
DIRECTIONS = {**{k: "max" for k in CORE_MAX if k != "detail_ratio"}, "detail_ratio": "both", "eye_own_err_mean": "max", "eye_side_margin": "min",
              "mask_area_fraction": "max", "texture_pixel_mismatch_fraction": "max"}
CALIBRATION_RULE = ("For a metric where larger is worse: P = max over POSITIVE controls, N = min over the NEGATIVE controls that declare the metric in `violates`.  If N > P the "
                    "proposed limit is P + alpha*(N - P) (alpha = margin factor, default 0.5, always in (0,1)); otherwise the metric is INSEPARABLE and gets NO limit (None -> the "
                    "reader treats it as UNMEASURED).  For a metric where smaller is worse the rule is mirrored (P = min positive, N = max negative, limit = P - alpha*(P - N)).  "
                    "detail_ratio gets both a minimum (blur) and a maximum (spurious detail).  A metric with no violating negative control gets no limit.")


def calibrate(controls: dict, *, alpha: float = 0.5) -> dict:
    """Propose frozen appearance thresholds from DECLARED controls only.

    controls = {"positive": [{"id", "origin": "declared_control", "measurements": {metric: number}}...],
                "negative": [{"id", "origin": "declared_control", "measurements": {...}, "violates": [metric, ...]}...]}.
    A control whose origin is not 'declared_control' (for example a measured candidate) is REFUSED, so the thresholds can never be derived from the thing they judge.
    Returns {'proposed': {matched_view_max, matched_view_min, global_max, max_mask_area_fraction}, 'inseparable': {metric: reason}, 'rule': CALIBRATION_RULE, 'alpha': alpha,
    'controls_sha256'}.  Pure and deterministic."""
    if not (0 < alpha < 1):
        raise FidelityRefused("alpha must lie strictly between 0 and 1")
    pos, neg = list(controls.get("positive") or []), list(controls.get("negative") or [])
    if not pos or not neg:
        raise FidelityRefused("calibration needs at least one positive and one negative control")
    for c in pos + neg:
        if c.get("origin") != "declared_control" or not c.get("id") or not isinstance(c.get("measurements"), dict):
            raise FidelityRefused(f"control {c.get('id')!r} is not a declared control (origin must be 'declared_control'): thresholds are never derived from a candidate")
    mx, mn, gl, bad = {}, {}, {}, {}

    def values(group, metric, only_violating=False):
        return [c["measurements"][metric] for c in group if metric in c["measurements"] and (not only_violating or metric in (c.get("violates") or []))]

    def put(metric, direction):
        p, n = values(pos, metric), values(neg, metric, True)
        if not p or not n:
            bad[metric] = "no positive control" if not p else "no negative control declares it violated"
            return None
        if direction == "max":
            P, N = max(p), min(n)
            if not N > P:
                bad[metric] = f"inseparable: worst positive {P} >= best violating negative {N}"
                return None
            return FF._num(P + alpha * (N - P))
        P, N = min(p), max(n)
        if not P > N:
            bad[metric] = f"inseparable: worst positive {P} <= best violating negative {N}"
            return None
        return FF._num(P - alpha * (P - N))
    for k, d in DIRECTIONS.items():
        if d in ("max", "both"):
            t = put(k, "max") if d == "max" else put_both(pos, neg, k, alpha, bad, "max")
            (gl if k in GLOBAL_MAX else mx)[k] = t
        if d in ("min", "both"):
            mn[k] = put(k, "min") if d == "min" else put_both(pos, neg, k, alpha, bad, "min")
    area = mx.pop("mask_area_fraction", None)
    return {"proposed": {"matched_view_max": mx, "matched_view_min": mn, "global_max": gl, "max_mask_area_fraction": area}, "inseparable": bad, "rule": CALIBRATION_RULE, "alpha": alpha,
            "controls_sha256": _canon(_round(controls))}


def put_both(pos, neg, metric, alpha, bad, side):
    """detail_ratio: positives sit near 1.  Blur negatives lie below, spurious-detail negatives above; each side needs its own violating negative."""
    p = [c["measurements"][metric] for c in pos if metric in c["measurements"]]
    n = [c["measurements"][metric] for c in neg if metric in c["measurements"] and metric in (c.get("violates") or [])]
    if not p:
        bad[metric + ":" + side] = "no positive control"
        return None
    if side == "max":
        n = [x for x in n if x > max(p)]
        if not n:
            bad[metric + ":max"] = "no violating negative above the positives"
            return None
        return FF._num(max(p) + alpha * (min(n) - max(p)))
    n = [x for x in n if x < min(p)]
    if not n:
        bad[metric + ":min"] = "no violating negative below the positives"
        return None
    return FF._num(min(p) - alpha * (min(p) - max(n)))
