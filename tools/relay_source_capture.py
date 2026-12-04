"""Relay ORIGINAL-Meshy-source capture: matched cameras, textured / clay renders and derived source masks.

    python -m tools.relay_source_capture --out-root <repo>/builds/_evidence/relay-source-capture

READ-ONLY EVIDENCE CAPTURE.  Host only (numpy / cv2 / PIL).  No Blender, no Unity, no authoring, no generation, no network.
The approved Meshy source is the BINDING construction and appearance authority (the reviewed interface is the authorized derivative topology carrier); it is never modified.  It is hash-bound,
re-hashed at the start and at the end of the run and both hashes are recorded.

Everything is written into ONE new directory ``<out-root>/<UTC stamp>/`` created with ``exist_ok=False``; every file is created with
mode ``xb`` (exclusive create), so an existing file or directory is refused and nothing is ever overwritten.  The tool writes nothing
anywhere else and opens no existing file for writing.

Masks are DERIVED EVIDENCE: measurements OF THE SOURCE render with a declared rule.  They are not thresholds for judging a candidate
and nothing here is frozen (``thresholds_frozen: false``, ``visual_review_required: true``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

SOURCE_REL = "builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb"
SOURCE_SHA = "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
REGISTRATION_REL = ".local/relay-normal-surface-20261004T020643Z/body-point.json"
EYE_FRAMES_REL = "builds/_dev/relay/eye-author/20261008T071142Z/eye-author-views.json"

SCHEMA = "af-relay-source-capture/1"
BACKGROUND = (32, 32, 32)          # uncovered pixels in textured / clay images (coverage is also written as its own mask)

# ---- camera table (source space: glTF Y-up metres; the avatar looks toward +Z, the avatar's LEFT is +X) ------------------------------
FACE_HALF_M = 0.14                 # whole-face views: 0.28 m field
FACE_RES_M = 0.00025               # 0.25 mm / pixel -> 1120 x 1120
EYE_HALF_M = 0.03                  # eye close-ups: 0.06 m field
EYE_RES_M = 0.0001                 # 0.1 mm / pixel -> 600 x 600 (the same pixel pitch as the eye-source chart)
OBLIQUE_DEG = 35.0                 # same angle as tools.relay_eye_preview._views
THREE_QUARTER_DEG = 35.0

# ---- clay shading: identical for every view; light fixed in CAMERA space ---------------------------------------------------------------
CLAY_ALBEDO = 0.72
CLAY_AMBIENT = 0.16
CLAY_LIGHT_CAM = (-0.35, 0.45, 0.82)   # x right, y up, z toward the viewer (head-light biased)

# ---- mask rules (derived from the SOURCE textured render; evidence, never thresholds for a candidate) -----------------------------------
# Colour space: the 8-bit sRGB codes of the textured render exactly as written to the PNG (no linearisation).  luma = 0.2126 R + 0.7152 G + 0.0722 B on those codes;
# chroma = max(R,G,B) - min(R,G,B);  H/S/V = OpenCV 8-bit HSV (H 0..179, S 0..255, V 0..255).  Connected components are 8-connected.
DARK_LUMA_MAX = 60.0
SKIN_H = (4, 18)
SKIN_S = (60, 150)
SKIN_V = (140, 235)
SCLERA_LUMA_MIN = 150.0
SCLERA_CHROMA_MAX = 45.0
IRIS_H = (90, 115)
IRIS_S_MIN = 80
IRIS_V_MIN = 60
CREAM_LUMA_MIN = 170.0
CREAM_CHROMA_MAX = 60.0
HAIR_MIN_AREA_PX = 3000
DARK_BAND_MIN_AREA_PX = 400
APERTURE_MIN_AREA_PX = 200
APERTURE_WINDOW_M = 0.02          # eye views: components of (sclera | iris) must reach within this many metres of the view centre (the registered opening centre)
APERTURE_TOUCH_DILATE_PX = 3      # a dark component belongs to the band if it comes within this many pixels of the aperture interior

MASK_RULES = {
    "coverage": "pixel covered by at least one source triangle.",
    "skin": f"covered & H in {SKIN_H} & S in {SKIN_S} & V in {SKIN_V} (OpenCV HSV of the textured render).",
    "non_skin": "covered & not skin (eyes, brows, lips, hair, headset, collar, clothing: anything not matching the skin rule).",
    "dark_all": f"covered & luma <= {DARK_LUMA_MAX}: every near-black pixel (upper band, lash line, pupil, brows, headset).",
    "sclera": f"covered & luma >= {SCLERA_LUMA_MIN} & chroma <= {SCLERA_CHROMA_MAX} (white / grey-white).",
    "iris": f"covered & H in {IRIS_H} & S >= {IRIS_S_MIN} & V >= {IRIS_V_MIN} (blue).",
    "aperture_interior": f"eye views only: union of sclera and iris; keep 8-connected components of area >= {APERTURE_MIN_AREA_PX} px that reach within {APERTURE_WINDOW_M} m of the view centre; "
                         "then fill enclosed holes (pupil / highlights inside the opening).  The visible opening only: the part of the iris hidden by the upper band is NOT in it.",
    "dark_band": f"eye views only: dark_all components of area >= {DARK_BAND_MIN_AREA_PX} px that come within {APERTURE_TOUCH_DILATE_PX} px of aperture_interior (the thick upper black band, "
                 "the lash line, and the pupil where it is connected to them).  Brows are separate components and are excluded.",
    "hair": f"face views only: 'cream' pixels (luma >= {CREAM_LUMA_MIN} & chroma <= {CREAM_CHROMA_MAX}) in 8-connected components of area >= {HAIR_MIN_AREA_PX} px whose top lies above "
            "the image row of the eye midpoint (the eye line).  Hair and cream headset trim are NOT separated; the collar lies below the eye line and is excluded.",
}
MASKS_BY_GROUP = {"face": ("coverage", "skin", "non_skin", "dark_all", "hair"),
                  "eye": ("coverage", "skin", "dark_all", "sclera", "iris", "aperture_interior", "dark_band")}


class Refused(RuntimeError):
    """The capture refuses (hash mismatch, existing output, missing input).  Nothing is written."""


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------------ source binding

def bind_source(path, expected_sha256):
    """Refuse unless ``path`` hashes to ``expected_sha256``.  Returns the actual hash (read only)."""
    p = Path(path)
    if not p.is_file():
        raise Refused(f"source missing: {p}")
    actual = sha256_file(p)
    if actual != expected_sha256:
        raise Refused(f"source sha256 mismatch: {actual} != {expected_sha256}")
    return actual


def load_source(path, expected_sha256):
    """Hash-bound, read-only load of the Meshy GLB: positions, normals, uv, triangles, base-colour texture."""
    bind_source(path, expected_sha256)
    from blender_scripts.authoring import relay_source_import as I
    from factory.dcc import gltf
    from PIL import Image
    s = I.load_source(path, expected_sha256)
    d = s["document"]
    binary = gltf._read_container(Path(path))[1]
    ti = d["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    image = d["images"][d["textures"][ti]["source"]]
    payload, _ = gltf._view_bytes(d, [binary], image["bufferView"])
    if sha256_bytes(payload) != s["material_roles"]["base_color"]:
        raise Refused("base colour texture identity mismatch")
    tex = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
    return dict(positions=np.asarray(s["positions"], np.float64), normals=np.asarray(s["normals"], np.float64), uv=np.asarray(s["uv"], np.float64),
                tris=np.asarray(s["indices"], np.int64), texture=tex, texture_sha256=s["material_roles"]["base_color"],
                image_hashes=list(s["image_hashes"]), material_roles=dict(s["material_roles"]), n_vertices=int(s["stored_vertices"]))


# ------------------------------------------------------------------------------------------------------------------ camera model

def view_basis(forward, up):
    """Rows = (right, up, toward-viewer).  The viewer sits at +forward and looks along -forward."""
    z = np.asarray(forward, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(up, float) - z * (np.asarray(up, float) @ z)
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z])


def make_camera(name, group, origin, forward, up, half_m, res_m, **extra):
    B = view_basis(forward, up)
    n = int(round(2 * half_m / res_m))
    cam = dict(name=name, group=group, origin=[float(v) for v in origin], forward=[float(v) for v in B[2]], up=[float(v) for v in B[1]], right=[float(v) for v in B[0]],
               half_extent_m=float(half_m), pixel_m=float(res_m), resolution=[n, n], projection="orthographic")
    cam.update(extra)
    return cam


def _rot_y(v, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]])


def eye_frames_source(views_doc, M):
    """Eye frames in SOURCE space from the registered eye frames (``eye-author-views.json``: pivot / opening_centre / axis / up / forward, glTF metres,
    the budget face body's own frame) through the registration ``M`` (target_to_source_gltf, a similarity):  p_s = M [p_t, 1];  d_s = R d_t with R = M[:3,:3] / scale."""
    M = np.asarray(M, float)
    A = M[:3, :3]
    scale = float(np.cbrt(abs(np.linalg.det(A))))
    R = A / scale
    out = {}
    for side in ("left", "right"):
        e = views_doc["eyes"][side]
        c = (M @ np.append(np.asarray(e["opening_centre"], float), 1.0))[:3]
        out[side] = dict(centre=c, forward=R @ np.asarray(e["forward"], float), up=R @ np.asarray(e["up"], float), axis=R @ np.asarray(e["axis"], float), scale=scale)
    return out


def camera_table(frames):
    """ONE table for every mode (textured / clay / masks), so every view of one name is MATCHED.

    Face views share one origin and one up (+Y); only the viewing azimuth about the vertical axis changes.  Avatar-left is +X.
    Eye views: origin = the registered opening centre mapped to source space; front looks along the eye frame's forward; oblique_in / oblique_out
    turn the camera about the eye frame's up by +/-35 degrees toward the inner / outer side (inner = towards the face midline x = 0)."""
    cl, cr = frames["left"]["centre"], frames["right"]["centre"]
    mid = 0.5 * (cl + cr)
    face_origin = np.array([0.0, mid[1] - 0.035, mid[2] - 0.01])
    up = np.array([0.0, 1.0, 0.0])
    cams = []
    for name, deg in (("face_front", 0.0), ("face_three_quarter_left", THREE_QUARTER_DEG), ("face_three_quarter_right", -THREE_QUARTER_DEG),
                      ("face_profile_left", 90.0), ("face_profile_right", -90.0)):
        cams.append(make_camera(name, "face", face_origin, _rot_y(np.array([0.0, 0.0, 1.0]), deg), up, FACE_HALF_M, FACE_RES_M, azimuth_deg=deg, eye_midpoint=[float(v) for v in mid],
                                contract_camera={"face_front": "front", "face_three_quarter_left": "three_quarter_left", "face_three_quarter_right": "three_quarter_right",
                                                 "face_profile_left": "profile_left", "face_profile_right": "profile_right"}[name]))
    for side in ("left", "right"):
        f = frames[side]
        fw = np.asarray(f["forward"], float)
        fw = fw / np.linalg.norm(fw)
        u = np.asarray(f["up"], float)
        u = u - fw * (u @ fw)
        u = u / np.linalg.norm(u)
        rt = np.cross(u, fw)                                   # camera-right of the front view (x = cross(up, forward))
        inward = -np.sign(frames[side]["centre"][0])           # +/-x direction towards the midline
        inward_sign = 1.0 if rt[0] * inward > 0 else -1.0       # +1: camera right points toward the face midline
        for name, deg in (("front", 0.0), ("oblique_in", OBLIQUE_DEG), ("oblique_out", -OBLIQUE_DEG)):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            d = fw * c + rt * s * inward_sign                   # positive deg: camera moves toward the inner side
            cams.append(make_camera(f"eye_{side}_{name}", "eye", f["centre"], d, u, EYE_HALF_M, EYE_RES_M, side=side, oblique_deg=deg,
                                    contract_camera="eye_close_up_" + side))
    return cams


# ------------------------------------------------------------------------------------------------------------------ rasteriser

def rasterise(src, cam):
    """Exact-ish orthographic painter's rasteriser (triangles drawn far -> near by mean depth, stable order; no culling).

    Crops by the view-space footprint before any rasterising.  Returns dict(fid (n,n) int64 -1 = empty, bary (n,n,3), z (n,n))."""
    import cv2
    P, T = src["positions"], src["tris"]
    B = np.stack([cam["right"], cam["up"], cam["forward"]])
    n = cam["resolution"][0]
    half, res = cam["half_extent_m"], cam["pixel_m"]
    L = (P - np.asarray(cam["origin"])) @ B.T
    q = L[T]
    lo = q[:, :, :2].min(1)
    hi = q[:, :, :2].max(1)
    sel = np.flatnonzero((hi[:, 0] > -half) & (lo[:, 0] < half) & (hi[:, 1] > -half) & (lo[:, 1] < half))
    qs = q[sel]
    order = np.argsort(qs[:, :, 2].mean(1), kind="stable")
    sel, qs = sel[order], qs[order]
    px = (qs[:, :, 0] + half) / res - 0.5
    py = (half - qs[:, :, 1]) / res - 0.5
    pts = np.round(np.stack([px, py], -1) * 16).astype(np.int32)
    fid = np.zeros((n, n), np.int32)
    for k in range(len(sel)):
        cv2.fillConvexPoly(fid, pts[k], k + 1, shift=4)
    ys, xs = np.nonzero(fid)
    k = fid[ys, xs] - 1
    a = np.stack([px[k, 0], py[k, 0]], -1)
    b = np.stack([px[k, 1], py[k, 1]], -1)
    c = np.stack([px[k, 2], py[k, 2]], -1)
    p = np.stack([xs, ys], -1).astype(float)
    v0, v1, v2 = b - a, c - a, p - a
    d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    w1 = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / d
    w2 = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / d
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], -1), 0, None)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    out_fid = np.full((n, n), -1, np.int64)
    out_fid[ys, xs] = sel[k]
    bary = np.zeros((n, n, 3))
    bary[ys, xs] = w
    z = np.full((n, n), -np.inf)
    z[ys, xs] = np.einsum("mk,mk->m", w, qs[k, :, 2])
    return dict(fid=out_fid, bary=bary, z=z)


def _bilinear(img, u):
    H, W = img.shape[:2]
    x = np.clip(u[:, 0] * W - 0.5, 0, W - 1.001)
    y = np.clip(u[:, 1] * H - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float64)
    return (im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx) * (1 - fy) + (im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx) * fy


def shade(src, cam, rast):
    """-> dict(textured uint8 (n,n,3), clay uint8 (n,n,3), hit bool (n,n))."""
    fid, bary = rast["fid"], rast["bary"]
    n = fid.shape[0]
    hit = fid >= 0
    jj, ii = np.nonzero(hit)
    f = fid[jj, ii]
    w = bary[jj, ii]
    tri = src["tris"][f]
    uv = np.einsum("mk,mkj->mj", w, src["uv"][tri])
    col = np.clip(np.round(_bilinear(src["texture"], uv)), 0, 255).astype(np.uint8)
    nrm = np.einsum("mk,mkj->mj", w, src["normals"][tri])
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    B = np.stack([cam["right"], cam["up"], cam["forward"]])
    nc = nrm @ B.T                                           # normals in camera space
    ld = np.asarray(CLAY_LIGHT_CAM, float)
    ld = ld / np.linalg.norm(ld)
    lam = np.clip(nc @ ld, 0.0, None)
    # double-sided source: a normal facing away from the viewer is flipped so inner faces shade like outer ones
    lam = np.where(nc[:, 2] < 0, np.clip(-nc @ ld, 0.0, None), lam)
    g = np.clip(np.round(255.0 * CLAY_ALBEDO * np.clip(CLAY_AMBIENT + (1 - CLAY_AMBIENT) * lam, 0, 1)), 0, 255).astype(np.uint8)
    tex = np.empty((n, n, 3), np.uint8)
    tex[:] = BACKGROUND
    tex[jj, ii] = col
    clay = np.empty((n, n, 3), np.uint8)
    clay[:] = BACKGROUND
    clay[jj, ii] = g[:, None]
    return dict(textured=tex, clay=clay, hit=hit)


# ------------------------------------------------------------------------------------------------------------------ masks

def _luma(rgb):
    r = rgb.astype(np.float64)
    return 0.2126 * r[..., 0] + 0.7152 * r[..., 1] + 0.0722 * r[..., 2]


def _components(mask, min_area):
    """8-connected components of a bool mask with area >= min_area -> list of (bool image, stats row)."""
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(lab == i, st[i]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]


def _fill_holes(mask):
    import cv2
    m = mask.astype(np.uint8)
    h, w = m.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = m
    ff = pad.copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    holes = (ff == 0)[1:-1, 1:-1]
    return mask | holes


def derive_masks(textured, hit, cam):
    """dict(name -> bool image) for the masks of cam['group'].  Pure function of the textured render, the coverage and the camera; see MASK_RULES."""
    import cv2
    rgb = np.asarray(textured)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    luma = _luma(rgb)
    chroma = rgb.max(-1).astype(int) - rgb.min(-1).astype(int)
    out = {"coverage": hit.copy()}
    out["skin"] = hit & (H >= SKIN_H[0]) & (H <= SKIN_H[1]) & (S >= SKIN_S[0]) & (S <= SKIN_S[1]) & (V >= SKIN_V[0]) & (V <= SKIN_V[1])
    out["non_skin"] = hit & ~out["skin"]
    out["dark_all"] = hit & (luma <= DARK_LUMA_MAX)
    out["sclera"] = hit & (luma >= SCLERA_LUMA_MIN) & (chroma <= SCLERA_CHROMA_MAX)
    out["iris"] = hit & (H >= IRIS_H[0]) & (H <= IRIS_H[1]) & (S >= IRIS_S_MIN) & (V >= IRIS_V_MIN)
    n = hit.shape[0]
    if cam["group"] == "eye":
        yy, xx = np.mgrid[0:n, 0:n]
        cx = cy = (n - 1) / 2.0
        near = np.hypot(xx - cx, yy - cy) * cam["pixel_m"] <= APERTURE_WINDOW_M
        ap = np.zeros((n, n), bool)
        for comp, _ in _components(out["sclera"] | out["iris"], APERTURE_MIN_AREA_PX):
            if (comp & near).any():
                ap |= comp
        out["aperture_interior"] = _fill_holes(ap)
        k = 2 * APERTURE_TOUCH_DILATE_PX + 1
        touch = cv2.dilate(out["aperture_interior"].astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        band = np.zeros((n, n), bool)
        for comp, _ in _components(out["dark_all"], DARK_BAND_MIN_AREA_PX):
            if (comp & touch).any():
                band |= comp
        out["dark_band"] = band
    else:
        B = np.stack([cam["right"], cam["up"], cam["forward"]])
        m = (np.asarray(cam["eye_midpoint"], float) - np.asarray(cam["origin"])) @ B.T
        eye_row = (cam["half_extent_m"] - m[1]) / cam["pixel_m"] - 0.5
        cream = hit & (luma >= CREAM_LUMA_MIN) & (chroma <= CREAM_CHROMA_MAX)
        hair = np.zeros((n, n), bool)
        for comp, st in _components(cream, HAIR_MIN_AREA_PX):
            if st[cv2.CC_STAT_TOP] < eye_row:
                hair |= comp
        out["hair"] = hair
    return {k: out[k] for k in MASKS_BY_GROUP[cam["group"]]}


OVERLAY_COLOURS = {"skin": (214, 140, 90), "hair": (240, 240, 120), "dark_band": (230, 40, 40), "aperture_interior": (40, 220, 220), "dark_all": (150, 60, 200),
                   "sclera": (255, 255, 255), "iris": (60, 120, 255)}


def overlay_image(textured, masks):
    """Review aid: the textured render darkened to 45 % with each applicable mask tinted on top (later masks over earlier)."""
    img = np.asarray(textured).astype(np.float64) * 0.45
    for name in ("skin", "dark_all", "hair", "sclera", "iris", "aperture_interior", "dark_band"):
        if name in masks:
            col = np.array(OVERLAY_COLOURS[name], float)
            m = masks[name]
            img[m] = 0.5 * img[m] + 0.5 * col
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------------------------ output

def png_bytes(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, "PNG", compress_level=6)
    return buf.getvalue()


def write_new(path, data):
    """Create ``path`` exclusively (mode xb): an existing file is refused, never overwritten."""
    with open(path, "xb") as f:
        f.write(data)


def render_view_files(src, cam):
    """Render one camera and return {file name: (png bytes, record)} for textured, clay, every mask and the overlay (nothing is written)."""
    r = rasterise(src, cam)
    sh = shade(src, cam, r)
    masks = derive_masks(sh["textured"], sh["hit"], cam)
    files = {}
    n = cam["resolution"][0]

    def add(name, mode, arr, mask=None):
        b = png_bytes(arr)
        rec = dict(file=name, camera=cam["name"], mode=mode, sha256=sha256_bytes(b), bytes=len(b), size=[int(arr.shape[1]), int(arr.shape[0])])
        if mask is not None:
            rec["mask"] = mask
            rec["pixels"] = int(np.count_nonzero(arr))
            rec["fraction_of_image"] = float(rec["pixels"]) / float(n * n)
        files[name] = (b, rec)

    add(f"{cam['name']}.textured.png", "textured", sh["textured"])
    add(f"{cam['name']}.clay.png", "clay", sh["clay"])
    for k, m in masks.items():
        add(f"{cam['name']}.mask.{k}.png", "mask", m.astype(np.uint8) * 255, mask=k)
    add(f"{cam['name']}.overlay.png", "mask_overlay", overlay_image(sh["textured"], masks))
    return files


def git_info():
    def run_git(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    rel = "tools/relay_source_capture.py"
    return dict(commit=run_git("rev-parse", "HEAD"), branch=run_git("rev-parse", "--abbrev-ref", "HEAD"), tool_blob_sha=run_git("hash-object", rel),
                tool_file_sha256=sha256_file(REPO / rel), tool_dirty=bool(run_git("status", "--porcelain", "--", rel)))


def capture(src, cameras, out_dir, determinism_cameras=()):
    """Render every camera into the NEW directory ``out_dir`` (refused if it exists).  Returns (image records, determinism list)."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise Refused(f"output directory exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for cam in cameras:
        for name, (b, rec) in render_view_files(src, cam).items():
            write_new(out_dir / name, b)
            records.append(rec)
    det = []
    by = {r["file"]: r["sha256"] for r in records}
    for cam in cameras:
        if cam["name"] in determinism_cameras:
            again = render_view_files(src, cam)
            ok = all(by[n] == rec["sha256"] for n, (_, rec) in again.items())
            det.append(dict(camera=cam["name"], files_compared=len(again), identical=bool(ok)))
    return records, det


NOT_CAPTURED = [
    dict(item="whole_avatar_front / whole_avatar_profile / whole_avatar_three_quarter", why="this lane captures the FACE scope only (face and eye cameras); no whole-body camera was requested or defined."),
    dict(item="face_close_up (contract camera 'face_close_up', clay and textured)", why="no separate face close-up camera: face_front at 0.25 mm/px is the closest whole-face view; a tighter camera is a Lead decision."),
    dict(item="hair_close_up and garment_collar_close_up views", why="not requested; the hair and collar appear only inside the face views."),
    dict(item="masks: eyebrows, ears_and_headset, garments_collar, markings", why="no declared rule separates them from other dark / cream / teal regions; not derived (dark_all holds brows and headset undifferentiated)."),
    dict(item="lower_lid_mask, inner / outer canthus masks", why="lid and canthus boundaries need a measurement design, not a colour rule; left to the eye-source-target lane (tools.relay_eye_source_target)."),
    dict(item="Blink-100 source reference", why="the Meshy source is one static painted surface with no morph targets or eyelid geometry (clay views show no lids); a Blink-100 target needs a Gary / Lead ruling."),
    dict(item="material / texture identity and source UV layout hash as CONTRACT fields", why="hashes are recorded informationally in source_identities; binding them into contracts/identity/visual/relay.json is not done (that file is not edited here)."),
    dict(item="source normals sample set for shading_continuity and its frozen max_p99_deg", why="clay renders show the shading; no sample set, no threshold, nothing frozen."),
    dict(item="declared extents of the allowed functional transition zones", why="declared per operation by the writer and ruled by the Lead; this capture only supplies eye close-up views to draw them on."),
    dict(item="frozen thresholds with positive and negative controls", why="thresholds_frozen is false by construction; none were proposed or frozen."),
]


def build_manifest(*, src_path, sha_start, sha_end, reg_path, frames_path, frames, cameras, records, determinism, started, finished, src, out_dir):
    return dict(
        schema=SCHEMA, product="relay", purpose="matched source captures (textured, clay, derived masks) for the Relay false-green repair; READ-ONLY EVIDENCE",
        thresholds_frozen=False, visual_review_required=True, operational_use="NONE (evidence only; no threshold, no approval)",
        source=dict(path=str(src_path), expected_sha256=SOURCE_SHA, sha256_start=sha_start, sha256_end=sha_end, unchanged=bool(sha_start == sha_end == SOURCE_SHA),
                    role="BINDING_CONSTRUCTION_AND_APPEARANCE_AUTHORITY (approved Meshy source; the reviewed interface is the authorized derivative topology carrier)", frame="glTF Y-up metres; the avatar looks toward +Z; avatar-left is +X"),
        source_identities=dict(note="informational; NOT bound into contracts/identity/visual/relay.json", materials=1, image_sha256=src["image_hashes"], material_roles=src["material_roles"],
                               base_color_texture_sha256=src["texture_sha256"], base_color_size=[int(src["texture"].shape[1]), int(src["texture"].shape[0])],
                               uv_float32_sha256=sha256_bytes(np.ascontiguousarray(src["uv"].astype(np.float32)).tobytes()),
                               triangle_indices_uint32_sha256=sha256_bytes(np.ascontiguousarray(src["tris"].astype(np.uint32)).tobytes()), vertices=src["n_vertices"], triangles=int(len(src["tris"]))),
        tool=git_info(),
        registration=dict(path=str(reg_path), sha256=sha256_file(reg_path), field="acceptance.normal_surface.target_to_source_gltf",
                          use="maps the budget-space eye frames to source space (similarity: p_s = M p_t, d_s = R d_t, R = M[:3,:3] / scale)"),
        eye_frames=dict(path=str(frames_path), sha256=sha256_file(frames_path), read_only=True, field="eyes.<side>.{opening_centre, forward, up, axis}",
                        derivation="registered eye frames of the eye-author interface (budget face-body frame, glTF metres) mapped to source space through the registration; camera origin = opening_centre, "
                                   "front forward = eye forward, up = eye up (orthogonalised against forward); oblique_in / oblique_out rotate the view direction about the eye up by +/-35 degrees toward the "
                                   "inner / outer side (inner = toward the face midline x = 0).",
                        source_space={s: dict(centre=[float(v) for v in frames[s]["centre"]], forward=[float(v) for v in frames[s]["forward"]], up=[float(v) for v in frames[s]["up"]]) for s in ("left", "right")},
                        registration_scale=float(frames["left"]["scale"])),
        cameras=cameras,
        camera_rule="one camera table for textured, clay and every mask: files of one camera name are pixel-for-pixel the same view in every mode; orthographic; textured = unlit albedo; clay = fixed camera-space light",
        shading=dict(textured="unlit sRGB base-colour texture, bilinear, no tone mapping",
                     clay=dict(albedo=CLAY_ALBEDO, ambient=CLAY_AMBIENT, light_camera_space=list(CLAY_LIGHT_CAM), normals="source vertex normals, barycentric, double-sided flip", identical_for_every_view=True),
                     background=list(BACKGROUND)),
        mask_rules=MASK_RULES, mask_note="measurements OF THE SOURCE render with a declared rule; NOT thresholds for judging a candidate; never frozen here",
        images=records, determinism_self_check=determinism, not_captured=NOT_CAPTURED, output_dir=str(out_dir), started_utc=started, finished_utc=finished)


def default_data_root():
    """The checkout that holds builds/ and .local/: this worktree if it has the source, else the main checkout (parent of the git common dir)."""
    if (REPO / SOURCE_REL).is_file():
        return REPO
    try:
        common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True, timeout=60).stdout.strip()
        if common:
            return Path(common).parent
    except Exception:  # noqa: BLE001
        pass
    return REPO


def run(out_root, data_root=None, stamp=None):
    data_root = Path(data_root) if data_root else default_data_root()
    src_path = data_root / SOURCE_REL
    reg_path = data_root / REGISTRATION_REL
    frames_path = data_root / EYE_FRAMES_REL
    now = lambda: dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    started = now()
    stamp = stamp or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(out_root) / stamp
    if out_dir.exists():
        raise Refused(f"output directory exists: {out_dir}")
    sha_start = bind_source(src_path, SOURCE_SHA)
    for p in (reg_path, frames_path):
        if not p.is_file():
            raise Refused(f"required read-only input missing: {p}")
    src = load_source(src_path, SOURCE_SHA)
    M = np.array(json.loads(reg_path.read_text("utf-8"))["acceptance"]["normal_surface"]["target_to_source_gltf"], float)
    frames = eye_frames_source(json.loads(frames_path.read_text("utf-8")), M)
    cameras = camera_table(frames)
    records, det = capture(src, cameras, out_dir, determinism_cameras=("face_front", "eye_left_front"))
    sha_end = bind_source(src_path, SOURCE_SHA)
    man = build_manifest(src_path=src_path, sha_start=sha_start, sha_end=sha_end, reg_path=reg_path, frames_path=frames_path, frames=frames, cameras=cameras,
                         records=records, determinism=det, started=started, finished=now(), src=src, out_dir=out_dir)
    write_new(out_dir / "manifest.json", json.dumps(man, indent=1).encode("utf-8"))
    return out_dir, man


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only matched capture of the original Relay Meshy source (textured, clay, derived masks).")
    ap.add_argument("--out-root", required=True, help="parent of the new immutable <UTC stamp> directory (e.g. <main checkout>/builds/_evidence/relay-source-capture)")
    ap.add_argument("--data-root", default=None, help="checkout holding builds/ and .local/ (default: this worktree if it has the source, else the main checkout)")
    ap.add_argument("--stamp", default=None, help="directory name override (default: UTC stamp)")
    a = ap.parse_args(argv)
    try:
        out_dir, man = run(a.out_root, a.data_root, a.stamp)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    det_ok = all(d["identical"] for d in man["determinism_self_check"])
    print(json.dumps(dict(output_dir=str(out_dir), manifest_sha256=sha256_file(out_dir / "manifest.json"), images=len(man["images"]), source_unchanged=man["source"]["unchanged"], determinism_identical=det_ok)))
    return 0 if man["source"]["unchanged"] and det_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
