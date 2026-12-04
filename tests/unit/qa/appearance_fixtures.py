"""SYNTHETIC textured fixtures for the GAP-5 APPEARANCE extension: a procedural head with a real PNG skin texture, two eyes with DIFFERENT PNG textures (so a left/right swap is
detectable), an emissive gem, GLB writer with samplers / KHR_texture_transform / embedded images, frozen cameras, transition masks and a scratch repository.
Nothing here is Relay geometry or Relay appearance evidence."""
from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF
from tests.unit.qa import fidelity_fixtures as X

RES = 96
HEAD_Z = 0.0

# Frozen appearance limits chosen BEFORE the variants below were measured (see test_calibrate_* for the control-derived proposal that agrees with them in order of magnitude).
THR = {"matched_view_max": {"albedo_err_mean": 0.02, "albedo_err_p95": 0.06, "albedo_bad_fraction": 0.005, "detail_ratio": 1.3, "uv_displacement_p95": 0.01, "missing_texture_fraction": 0.01,
                            "black_excess_fraction": 0.01, "emissive_loss_fraction": 0.05, "spurious_emissive_mean": 0.01, "eye_own_err_mean": 0.03},
       "matched_view_min": {"detail_ratio": 0.8, "eye_side_margin": 0.05}, "global_max": {"texture_pixel_mismatch_fraction": 0.0}, "max_mask_area_fraction": 0.25,
       "eye_views": {"eye_l": {"opposite": "eye_r", "mirror": "horizontal"}, "eye_r": {"opposite": "eye_l", "mirror": "horizontal"}}}


def png(arr) -> bytes:
    b = io.BytesIO()
    Image.fromarray(np.asarray(arr, np.uint8)).save(b, "PNG")
    return b.getvalue()


def _sym(a):
    half = a[:, : a.shape[1] // 2]
    return np.concatenate([half, half[:, ::-1]], 1)


def head_texture(n=128) -> bytes:
    """Left/right mirror-symmetric, high-frequency (stripes + hard checker) so blur and shifts are measurable."""
    y, x = np.mgrid[0:n, 0:n]
    a = np.zeros((n, n, 4), np.uint8)
    a[..., 0] = (127 + 120 * np.sin(x * 0.5)).astype(np.uint8)
    a[..., 1] = (127 + 120 * np.sin(y * 0.7)).astype(np.uint8)
    a[..., 2] = np.where(((x // 8) + (y // 8)) % 2 == 0, 230, 40)
    a[..., 3] = 255
    return png(_sym(a))


def eye_texture(side: str, n=64) -> bytes:
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(x - n / 2 + 0.5, y - n / 2 + 0.5)
    a = np.zeros((n, n, 4), np.uint8)
    a[..., 3] = 255
    a[...] = (235, 225, 225, 255) if side == "L" else (225, 235, 245, 255)           # sclera
    iris = (30, 190, 215, 255) if side == "L" else (230, 120, 20, 255)
    a[r < 22] = iris
    a[r < 12] = (0, 0, 0, 255) if side == "L" else (60, 0, 80, 255)                  # pupil
    a[(r >= 17) & (r < 19)] = (255, 255, 255, 255) if side == "L" else (20, 20, 20, 255)
    return png(a)


def glow_texture(n=16) -> bytes:
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(x - n / 2 + 0.5, y - n / 2 + 0.5) / (n / 2)
    a = np.zeros((n, n, 4), np.uint8)
    a[..., 0] = 255
    a[..., 1] = (200 * np.clip(1 - r, 0, 1)).astype(np.uint8) + 40
    a[..., 2] = 20
    a[..., 3] = 255
    return png(a)


def blur(png_bytes, radius=3.0) -> bytes:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA").filter(ImageFilter.GaussianBlur(radius))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def recolor(png_bytes, box, rgb) -> bytes:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    px = np.array(im)
    x0, y0, x1, y1 = box
    px[y0:y1, x0:x1, :3] = rgb
    return png(px)


def invert(png_bytes) -> bytes:
    px = np.array(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
    px[..., :3] = 255 - px[..., :3]
    return png(px)


def black(png_bytes) -> bytes:
    px = np.array(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
    px[..., :3] = 0
    return png(px)


HEAD_PNG, EYE_L_PNG, EYE_R_PNG, GLOW_PNG = head_texture(), eye_texture("L"), eye_texture("R"), glow_texture()


def seam_sphere(n_lat, n_lon, radius=1.0, center=(0.0, 0.0, 0.0)):
    """UV sphere with a duplicated seam column (at the back, -z); the +z pole-equator point maps to uv (0.5, 0.5)."""
    la, lo = np.meshgrid(np.linspace(0, np.pi, n_lat + 1), np.linspace(0, 2 * np.pi, n_lon + 1), indexing="ij")
    d = np.stack([np.sin(la) * np.sin(lo), np.cos(la), -np.sin(la) * np.cos(lo)], -1).reshape(-1, 3)
    uv = np.stack([lo / (2 * np.pi), la / np.pi], -1).reshape(-1, 2)
    f = []
    for i in range(n_lat):
        for j in range(n_lon):
            a, b = i * (n_lon + 1) + j, i * (n_lon + 1) + j + 1
            c, e = (i + 1) * (n_lon + 1) + j, (i + 1) * (n_lon + 1) + j + 1
            f += [(a, c, b), (b, c, e)]
    return d * radius + np.asarray(center), np.array(f, np.int64), d.copy(), uv


def write_glb(path, parts, materials, images, *, samplers=None, extra_ext=None, metadata=None) -> str:
    """parts: [{name, positions, normals, uv, faces, face_material}]; materials: raw glTF material dicts referencing texture index == image index; images: PNG bytes."""
    blob, views, accessors, meshes, nodes = bytearray(), [], [], [], []

    def add(arr, ctype, typ, target=None):
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(arr.tobytes())
        v = {"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes}
        if target:
            v["target"] = target
        views.append(v)
        a = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
        if typ == "VEC3" and ctype == 5126:
            a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(a)
        return len(accessors) - 1

    for part in parts:
        pa = add(np.asarray(part["positions"], np.float32), 5126, "VEC3", 34962)
        na = add(np.asarray(part["normals"], np.float32), 5126, "VEC3", 34962)
        ua = add(np.asarray(part["uv"], np.float32), 5126, "VEC2", 34962)
        fm = np.asarray(part["face_material"])
        prims = []
        for m in sorted(set(fm.tolist())):
            idx = np.asarray(part["faces"], np.uint32)[fm == m].reshape(-1)
            prims.append({"attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua}, "indices": add(idx, 5125, "SCALAR", 34963), "material": int(m)})
        meshes.append({"primitives": prims})
        nodes.append({"name": part["name"], "mesh": len(meshes) - 1})
    img_defs = []
    for im in images:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(im)})
        blob.extend(im)
        img_defs.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
    doc = {"asset": {"version": "2.0", "generator": "appearance_fixtures"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
           "materials": materials, "images": img_defs, "samplers": samplers or [{"magFilter": 9729, "minFilter": 9729, "wrapS": 10497, "wrapT": 10497}],
           "textures": [{"source": i, "sampler": 0} for i in range(len(images))], "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    if extra_ext:
        doc["extensionsUsed"] = list(extra_ext)
    if metadata is not None:
        doc["asset"]["extras"] = {"relay_face_metadata": metadata}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def scene(*, head_png=None, eye_l_png=None, eye_r_png=None, glow_png=None, head_textured=True, uv_shift=(0.0, 0.0), head_transform=None, gem_emission=True, gem_rgb=(0.9, 0.2, 0.2),
          swap_eyes=False, skin_name="skin", split=False, n_lat=40, n_lon=80):
    """-> (parts, materials, images).  Materials 0 skin, 1 eye_l, 2 eye_r, 3 gem; images 0 head, 1 eye L, 2 eye R, 3 glow.
    split=False: one node 'Meshy_Source'; split=True: the candidate layout Relay_Body (head + gem) / Relay_LeftEye / Relay_RightEye."""
    images = [head_png or HEAD_PNG, eye_l_png or EYE_L_PNG, eye_r_png or EYE_R_PNG, glow_png or GLOW_PNG]
    hp, hf, hn, hu = seam_sphere(n_lat, n_lon)
    hu = hu + np.asarray(uv_shift)
    gp, gf, gn, gu = seam_sphere(14, 24, 0.15, (0.0, 0.62, 0.78))
    lp, lf, ln, lu = seam_sphere(16, 28, 0.15, (-0.35, 0.2, 0.92))
    rp, rf, rn, ru = seam_sphere(16, 28, 0.15, (0.35, 0.2, 0.92))

    def part(name, pos, f, n, uv, mat):
        return {"name": name, "positions": pos, "faces": f, "normals": n, "uv": uv, "face_material": np.full(len(f), mat, np.int32)}

    def merge(name, ps):
        off, P, F, N, U, M = 0, [], [], [], [], []
        for p in ps:
            P.append(p["positions"]), F.append(p["faces"] + off), N.append(p["normals"]), U.append(p["uv"]), M.append(p["face_material"])
            off += len(p["positions"])
        return {"name": name, "positions": np.concatenate(P), "faces": np.concatenate(F), "normals": np.concatenate(N), "uv": np.concatenate(U), "face_material": np.concatenate(M)}
    head, gem = part("head", hp, hf, hn, hu, 0), part("gem", gp, gf, gn, gu, 3)
    eye_l, eye_r = part("Relay_LeftEye", lp, lf, ln, lu, 1), part("Relay_RightEye", rp, rf, rn, ru, 2)
    parts = [merge("Relay_Body", [head, gem]), eye_l, eye_r] if split else [merge("Meshy_Source", [head, gem, eye_l, eye_r])]
    skin = {"name": skin_name, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}}
    if head_textured:
        info = {"index": 0}
        if head_transform:
            info["extensions"] = {"KHR_texture_transform": head_transform}
        skin["pbrMetallicRoughness"]["baseColorTexture"] = info
    else:
        skin["pbrMetallicRoughness"]["baseColorFactor"] = [0.5, 0.5, 0.5, 1]
    li, ri = (2, 1) if swap_eyes else (1, 2)
    gem_m = {"name": "gem", "pbrMetallicRoughness": {"baseColorFactor": [*gem_rgb, 1]}, "emissiveFactor": [1, 1, 1] if gem_emission else [0, 0, 0]}
    if gem_emission:
        gem_m["emissiveTexture"] = {"index": 3}
    materials = [skin, {"name": "eye_l", "pbrMetallicRoughness": {"baseColorTexture": {"index": li}}}, {"name": "eye_r", "pbrMetallicRoughness": {"baseColorTexture": {"index": ri}}}, gem_m]
    return parts, materials, images


BUDGET_SCALE, BUDGET_OFFSET = 0.9519, (0.01, -0.02, 0.03)


def budget_matrix(scale=BUDGET_SCALE, offset=BUDGET_OFFSET):
    """target_to_source_gltf: p_source = scale * p_budget + offset."""
    m = np.eye(4)
    m[:3, :3] *= scale
    m[:3, 3] = offset
    return m


def write_scene(path, *, reg_source=None, reg_matrix=None, budget=False, **kw) -> str:
    """budget=True puts the geometry in the BUDGET frame (p_budget = (p_source - offset) / scale) as a producer candidate would be; reg_source/reg_matrix attach the registration metadata
    (reg_matrix defaults to the TRUE budget matrix when budget=True, else identity)."""
    parts, materials, images = scene(**kw)
    if budget:
        for p in parts:
            p["positions"] = (np.asarray(p["positions"]) - np.asarray(BUDGET_OFFSET)) / BUDGET_SCALE
    meta = None
    if reg_source:
        meta = X.registration_meta(reg_source, reg_matrix if reg_matrix is not None else (budget_matrix() if budget else None))
    return write_glb(path, parts, materials, images, extra_ext=["KHR_texture_transform"] if kw.get("head_transform") else None, metadata=meta)


def cameras():
    base = {"projection": "orthographic", "resolution": [RES, RES], "length_scale": 1.0, "up": [0, 1, 0]}
    return [{"name": "front", "position": [0, 0, 5], "target": [0, 0, 0], "ortho_scale": 2.4, **base},
            {"name": "eye_l", "position": [-0.35, 0.2, 5], "target": [-0.35, 0.2, 0], "ortho_scale": 0.5, **base},
            {"name": "eye_r", "position": [0.35, 0.2, 5], "target": [0.35, 0.2, 0], "ortho_scale": 0.5, **base}]


def disk_mask(cam_def, center_world, radius_world):
    cam = FF.normalize_camera(cam_def)
    sx, sy, _ = FF._project(cam, np.asarray([center_world], float))
    s = RES / cam_def["ortho_scale"]
    yy, xx = np.mgrid[0:RES, 0:RES]
    return (xx + 0.5 - sx[0]) ** 2 + (yy + 0.5 - sy[0]) ** 2 <= (radius_world * s) ** 2


def gem_masks():
    """The permitted functional-transition region: a disk around the gem in the front view; no mask in the eye close-ups."""
    cams = cameras()
    return {"front": disk_mask(cams[0], (0.0, 0.62, 0.78), 0.2), "eye_l": None, "eye_r": None}


def head_masks(path):
    """An OVERSIZED mask: every pixel the skin material covers (hides any head-texture defect)."""
    mesh = APP.load_appearance_mesh(path)
    out = {}
    for c in cameras():
        r = FF.rasterize(mesh, c)
        t = r["tri"]
        out[c["name"]] = (t >= 0) & (mesh["face_material"][np.maximum(t, 0)] == 0)
    return out


class World:
    """Source captured once; candidates are captured and measured on demand (cached by tag)."""

    def __init__(self, root, thr=THR, masks=None, source_kw=None, **kw):
        self.root, self.thr, self.cams = Path(root), thr, cameras()
        self.source = self.root / "source.glb"
        write_scene(self.source, **(source_kw or {}))
        self.masks = masks if masks is not None else gem_masks()
        self.src_man = APP.capture_appearance(self.source, self.cams, self.masks, self.root / "src", role="source", max_mask_area_fraction=thr["max_mask_area_fraction"])
        self.src_entries = APP.entries_from_manifest(self.src_man, self.root / "src")
        self._cache = {}

    def candidate(self, tag, *, scene_kw=None, path=None, masks="same", max_area="frozen"):
        """(numbers, candidate_manifest, entries).  `path` measures an existing GLB instead of generating one."""
        if path is None:
            path = self.root / f"{tag}.glb"
            write_scene(path, **(scene_kw or {}))
        m = self.masks if masks == "same" else masks
        man = APP.capture_appearance(path, self.cams, m, self.root / f"{tag}.cap", role="candidate",
                                     max_mask_area_fraction=self.thr["max_mask_area_fraction"] if max_area == "frozen" else max_area)
        ent = APP.entries_from_manifest(man, self.root / f"{tag}.cap")
        nums = APP.measure_entries(self.src_entries, ent, self.thr, self.cams, self.src_man["bindings"], man["bindings"])
        return nums, man, ent

    def failures(self, tag, **kw):
        nums = self.candidate(tag, **kw)[0]
        return nums, APP.threshold_failures(nums, self.thr)


# ------------------------------------------------------------------ a scratch repository for the full measure() path
def build_env(root, *, candidate_kw=None, appearance_thresholds=THR, freeze_appearance=True, local_thresholds=None, freeze_local=True):
    root = Path(root)
    (root / "contracts/assembly").mkdir(parents=True, exist_ok=True)
    (root / X.ASSEMBLY_REL).write_text(json.dumps({"interface_inputs": [{"role": "eye_topology_interface", "sha256": X.IFACE}]}), encoding="utf-8")
    (root / "builds/_work/iface").mkdir(parents=True, exist_ok=True)
    (root / "builds/_work/iface/interface.glb").write_bytes(X.IFACE_BYTES)
    src_sha = write_scene(root / X.SRC_PATH)
    cams = cameras()
    contract = {"schema": "af-visual-identity/1", "status": "OPERATIONAL", "operational_use": "ALLOWED", "source": {"path": X.SRC_PATH, "sha256": src_sha},
                "cameras": {"names": [c["name"] for c in cams], "definitions": cams},
                "threshold_classes": X.classes(X.THRESHOLDS, appearance_thresholds, local_thresholds), "missing_for_operational_use": []}
    cpath = root / X.CONTRACT_REL
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(contract), encoding="utf-8")
    geo_masks = {c["name"]: (gem_masks()[c["name"]] if gem_masks()[c["name"]] is not None else np.zeros((RES, RES), bool)) for c in cams}
    man = FF.capture_source(root, source_path=root / X.SRC_PATH, contract_path=cpath, cameras=cams, out_dir=root / "builds/_work/relay-source-capture", thresholds=X.THRESHOLDS,
                            transition_masks=geo_masks, appearance_thresholds=appearance_thresholds if freeze_appearance else None,
                            local_defect_thresholds=(X.LOCAL_THRESHOLDS if local_thresholds is None else local_thresholds) if freeze_local else None, threshold_class=X.CLASS,
                            continuity=X.synthetic_continuity(geo_masks))
    cand = root / "builds/_work/cand/candidate.glb"
    write_scene(cand, split=True, **{"reg_source": src_sha, **(candidate_kw or {})})
    return {"root": root, "source": root / X.SRC_PATH, "contract": cpath, "manifest": man, "candidate": cand, "out": root / "builds/_work/relay-fidelity", "src_sha": src_sha}


def synthetic_capture(out_dir, cams, role, mesh_sha, *, albedo=0.5, name_prefix="", mask_fn=None) -> dict:
    """A hand-made but STRUCTURALLY REAL appearance capture (real fcap layer files, flat colour) for tests of the record / reader plumbing that do not rasterise a GLB."""
    out = Path(out_dir)
    caps, masks = [], {}
    for c in cams:
        cam = FF.normalize_camera(c)
        H, W = cam["H"], cam["W"]
        layers = {"albedo": np.tile(np.array([albedo, 0.3, 0.2, 1.0], np.float32), (H, W, 1)), "emissive": np.zeros((H, W, 3), np.float32), "uv": np.zeros((H, W, 2), np.float32),
                  "texflag": np.zeros((H, W), np.uint8), "coverage": np.ones((H, W), np.uint8),
                  "mask": (np.zeros((H, W), bool) if mask_fn is None else np.asarray(mask_fn(H, W), bool)).astype(np.uint8)}
        f = f"{name_prefix}{c['name']}.app.{role}.fcap"
        sha = FF.write_fcap(out / f, layers, {"role": role, "camera": c["name"], "camera_sha256": FF._canon_sha(c), "mesh_sha256": mesh_sha, "tool": APP.TOOL_NAME,
                                              "tool_version": APP.TOOL_VERSION, "resolution": [W, H]})
        mk = layers["mask"].astype(bool)
        masks[c["name"]] = APP._mask_sha(mk)
        caps.append({"camera": c["name"], "file": f, "sha256": sha, "layers": list(APP.REQUIRED_LAYERS), "camera_sha256": FF._canon_sha(c), "mask_sha256": masks[c["name"]],
                     "mask_area_fraction": float(mk.mean())})
    bind = {"mesh_sha256": mesh_sha, "images": [], "materials": [], "uv_buffers": [], "color_sha256": None, "tool": {"name": APP.TOOL_NAME, "version": APP.TOOL_VERSION},
            "camera_set_sha256": FF._canon_sha([dict(c) for c in cams]), "mask_sha256s": masks}
    return {"schema": APP.CAPTURE_SCHEMA, "role": role, "tool": {"name": APP.TOOL_NAME, "version": APP.TOOL_VERSION}, "mesh_sha256": mesh_sha, "layers": list(APP.REQUIRED_LAYERS),
            "camera_set_sha256": FF._canon_sha([dict(c) for c in cams]), "captures": caps, "bindings": bind, "binding_sha256": FF._canon_sha(bind)}
