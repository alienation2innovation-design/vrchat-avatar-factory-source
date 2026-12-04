"""Read an eye-author glb (face body 'Relay_Body' with Blink morph targets + one eyeball node per authored side) and render orthographic textured views of it.

Host only (numpy / PIL / the exact rasteriser of factory.dcc.relay_eye_author).  Used by the source-matched measurements and the regression checks, so the SAME code
measures the candidate and a fixture glb such as the rejected 610ff75a / 9b97fde0.  Rendering is unlit albedo (texture x base colour), no shading: measurements, not pictures.
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

COMP = {5126: ("<f4", 4), 5125: ("<u4", 4), 5123: ("<u2", 2), 5121: ("u1", 1)}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _chunks(path):
    b = Path(path).read_bytes()
    off = 12
    js, binc = None, b""
    while off < len(b):
        n, typ = struct.unpack_from("<II", b, off)
        body = b[off + 8: off + 8 + n]
        if typ == 0x4E4F534A:
            js = json.loads(body)
        elif typ == 0x004E4942:
            binc = body
        off += 8 + n
    return js, binc


def _accessor(js, binc, i):
    a = js["accessors"][i]
    bv = js["bufferViews"][a["bufferView"]]
    dt, size = COMP[a["componentType"]]
    n = NCOMP[a["type"]]
    base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or size * n
    raw = np.frombuffer(binc, np.uint8, count=a["count"] * stride, offset=base).reshape(a["count"], stride)
    return raw[:, : size * n].copy().view(dt).reshape(a["count"], n) if n > 1 else raw[:, :size].copy().view(dt).reshape(-1)


def _srgb(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)


def load(path):
    """dict(face=dict(positions, uv, normals, deltas[list of (n,3)], target_names, groups=[dict(name, tris, material)]), eyes=[dict(name, centre, vertices, uv, tris, material)],
    materials=[dict(name, rgba_srgb, image)], images=[uint8 arrays])"""
    from PIL import Image
    js, binc = _chunks(path)
    images = []
    for im in js.get("images", []):
        bv = js["bufferViews"][im["bufferView"]]
        images.append(np.array(Image.open(io.BytesIO(binc[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]])).convert("RGB")))
    mats = []
    for m in js.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        tex = pbr.get("baseColorTexture")
        img = None
        if tex is not None:
            img = js["textures"][tex["index"]]["source"]
        fac = pbr.get("baseColorFactor", [1, 1, 1, 1])
        mats.append(dict(name=m.get("name", ""), rgba_srgb=[float(x) for x in _srgb(np.array(fac[:3]))] + [float(fac[3])], image=img, factor_linear=[float(x) for x in fac[:3]]))
    face, eyes = None, []
    for node in js["nodes"]:
        if "mesh" not in node:
            continue
        mesh = js["meshes"][node["mesh"]]
        prims = mesh["primitives"]
        if "targets" in prims[0]:
            at = prims[0]["attributes"]
            pos = _accessor(js, binc, at["POSITION"]).astype(float)
            uv = _accessor(js, binc, at["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in at else np.zeros((len(pos), 2))
            nrm = _accessor(js, binc, at["NORMAL"]).astype(float) if "NORMAL" in at else None
            deltas = [_accessor(js, binc, tg["POSITION"]).astype(float) for tg in prims[0]["targets"]]
            groups = [dict(name=p.get("extras", {}).get("group", "?"), tris=_accessor(js, binc, p["indices"]).reshape(-1, 3).astype(np.int64), material=p.get("material", 0)) for p in prims]
            face = dict(name=node.get("name"), positions=pos, uv=uv, normals=nrm, deltas=deltas, target_names=list(mesh.get("extras", {}).get("targetNames", [])), groups=groups)
        else:
            p = prims[0]
            at = p["attributes"]
            eyes.append(dict(name=node.get("name", ""), centre=np.array(node.get("translation", [0, 0, 0]), float), vertices=_accessor(js, binc, at["POSITION"]).astype(float),
                             uv=_accessor(js, binc, at["TEXCOORD_0"]).astype(float), tris=_accessor(js, binc, p["indices"]).reshape(-1, 3).astype(np.int64), material=p.get("material", 0),
                             extras=node.get("extras", {})))
    return dict(face=face, eyes=eyes, materials=mats, images=images, path=str(path))


def posed_positions(g, weights):
    """Face-body positions with the morph weights (list aligned with target_names) applied; glTF morph targets are deltas."""
    P = g["face"]["positions"].copy()
    for w, d in zip(weights, g["face"]["deltas"]):
        if w:
            P = P + w * d
    return P


def _sample(img, uv):
    H, W = img.shape[:2]
    x = np.clip(uv[:, 0] * W - 0.5, 0, W - 1.001)
    y = np.clip(uv[:, 1] * H - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    c = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return c


def view_basis(forward, up):
    z = np.asarray(forward, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(up, float) - z * (np.asarray(up, float) @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z])


def render(g, weights, forward, up, origin, half_m, res_m, look=None, skip_groups=()):
    """Orthographic albedo render looking down -forward (the viewer sits at +forward).  Returns dict(rgb (H,W,3) float 0..255, hit (H,W) bool, label (H,W) int8 -- 0 face
    group index offset: groups are numbered in g['face']['groups'] order starting at 0, eyeballs 100 + k --, z (H,W))."""
    from factory.dcc import relay_eye_author as A
    M = view_basis(forward, up)
    Pf = posed_positions(g, weights)
    verts, tris, labels, uvs, mats = [Pf], [], [], [g["face"]["uv"]], []
    off = len(Pf)
    tri_blocks, lab_blocks, mat_blocks, uv_blocks = [], [], [], []
    for gi, grp in enumerate(g["face"]["groups"]):
        if grp["name"] in skip_groups or not len(grp["tris"]):
            continue
        tri_blocks.append(grp["tris"])
        lab_blocks.append(np.full(len(grp["tris"]), gi, np.int16))
        mat_blocks.append(np.full(len(grp["tris"]), grp["material"], np.int32))
    for k, e in enumerate(g["eyes"]):
        R = np.eye(3) if look is None else look.get(e["name"], np.eye(3))
        V = e["centre"] + e["vertices"] @ R.T
        verts.append(V)
        uv_blocks.append(e["uv"])
        tri_blocks.append(e["tris"] + off)
        lab_blocks.append(np.full(len(e["tris"]), 100 + k, np.int16))
        mat_blocks.append(np.full(len(e["tris"]), e["material"], np.int32))
        off += len(V)
    V = np.vstack(verts)
    UV = np.vstack([g["face"]["uv"]] + uv_blocks)
    T = np.vstack(tri_blocks)
    lab = np.concatenate(lab_blocks)
    mat = np.concatenate(mat_blocks)
    L = (V - origin) @ M.T
    fid, z, bary = A.raster_front(L, T, half_m, res_m)[:3]
    hit = fid >= 0
    n = fid.shape[0]
    rgb = np.zeros((n, n, 3))
    jj, ii = np.nonzero(hit)
    f = fid[jj, ii]
    uvh = np.einsum("mk,mkj->mj", bary[jj, ii], UV[T[f]])
    col = np.zeros((len(f), 3))
    mh = mat[f]
    for mi in np.unique(mh):
        sel = mh == mi
        m = g["materials"][mi]
        if m["image"] is not None:
            col[sel] = _sample(g["images"][m["image"]].astype(float), uvh[sel])
        else:
            col[sel] = np.array(m["rgba_srgb"][:3]) * 255.0
    rgb[jj, ii] = col
    label = np.full((n, n), -1, np.int16)
    label[jj, ii] = lab[f]
    return dict(rgb=rgb, hit=hit, label=label, z=z, M=M)
