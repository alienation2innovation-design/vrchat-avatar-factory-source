"""Deterministic SYNTHETIC world for the Relay complete-face producer (factory.qa.face_producer).  Scaffold geometry only: never Relay evidence.

Formats mirrored from the REAL writers (nothing invented):
  * packet GLB + `region-packet.json` sidecar: written by the REAL `factory.dcc.relay_eye_author_export.write_author_glb` (node `Relay_RegionWindow` with
    primitives named by extras.group, one eyeball node, asset.extras.region_packet marker, sidecar with candidate_sha256/candidate_file).
  * `relay-eye-author.npz`: `rest_positions` + `vertex_index_map` (packet vertex -> index in the working mesh, whose first N rows are the interface; entries >= N
    are vertices the packet added) as tools/relay_eye_author.py saves them (the real file has more arrays the producer does not read).
  * `eye-author.json`: only the `glb` section the real report writes (path, sha256, npz, npz_sha256, vertices).
  * interface GLB: ONE mesh node, primitives per face group (extras.group) sharing POSITION/NORMAL/TEXCOORD_0, materials `budget`(textured) then `patch`, as the
    exporter expects of `repaired-working-mesh.glb`.  The real interface's exact layout is not visible from the repo; this is the minimum the exporter reads.
  * SECOND WORLD, `layout="per_primitive"`: the REAL interface's layout (docs PACKET-FORMAT.md "real interface layout", inspected read-only on
    builds/_work/relay-v1/eye-topology-20261007T145716Z/repaired-working-mesh.glb): two ANONYMOUS primitives (no extras.group) sharing POSITION/NORMAL but each with
    its OWN TEXCOORD_0 accessor, materials `BakedMaterial` (textured) and `eye_patch_original_chart` (own texture); the packet carries one merged UV chosen per vertex
    by owner (np.where(owner == 1, uv_patch, uv_budget), as relay_eye_author.load_interface does) and the producer is told which set each vertex carries by the
    npz `vertex_uv_set` declaration.  Synthetic stand-in; never Relay evidence.
  * assembly contract: `contracts/assembly/relay-face-assembly.json` with `interface_inputs[].sha256`.

Geometry: a 21 x 13 vertex grid (N = 273).  Left window = grid vertices i 3..8, j 3..8; right = i 12..17, j 3..8 (6 x 6 vertices, 5 x 5 cells).  Each packet
replaces its window: interior vertices are moved/tilted (ring vertices stay bit-identical), the centre cell is cut out as the aperture and lined with
4 NEW vertices (ids N..N+3, packet-local), 8 `collar` wall triangles and a 2-triangle `shell` cap, plus one octahedron eyeball.
"""
from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from factory.dcc import relay_eye_author_export as X
from factory.qa import face_producer as FP

NX, NY = 21, 13
N = NX * NY
WINDOWS = {"left": (3, 8, 3, 8), "right": (12, 17, 3, 8)}           # i0, i1, j0, j1 (vertex ranges, inclusive)
APERTURE_CELL = {"left": (5, 5), "right": (14, 5)}                  # lower-left vertex of the cut-out cell
PRODUCT, LINEAGE = "relay", "relay-v1"
LAYOUTS = ("shared", "per_primitive")
REAL_MATERIALS = ("BakedMaterial", "eye_patch_original_chart")          # the real interface's material names
CONTROL = hashlib.sha256(b"synthetic control set").hexdigest()
TARGET_SHA = hashlib.sha256(b"synthetic budget target").hexdigest()
MATRIX = [[0.95, 1.0e-5, 2.0e-4, -5.0e-4], [-1.0e-5, 0.95, -4.0e-5, -3.5e-4], [-2.0e-4, 4.0e-5, 0.95, -2.0e-3], [0.0, 0.0, 0.0, 1.0]]


def registration(source_sha, matrix=None, target_sha=TARGET_SHA):
    """A synthetic registration object whose identity is RECOMPUTED from the transform bytes (never Relay's transform)."""
    m = MATRIX if matrix is None else matrix
    return {"schema": "af-registration/1", "registration_id": FP.registration_identity(m, source_sha256=source_sha, target_sha256=target_sha), "role": FP.REGISTRATION_ROLE,
            "source_sha256": source_sha, "target_sha256": target_sha, "target_to_source_gltf": m, "target_to_source_scale": 0.95,
            "evidence": {"file_name": "synthetic-body-point.json", "file_sha256": hashlib.sha256(b"synthetic registration evidence").hexdigest(), "field": "synthetic"}}


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def vid(i, j) -> int:
    return j * NX + i


TEX_PX = 48                          # the synthetic interface atlas edge: the reconstruction bakes at the interface texture's own size


def png(rgb) -> bytes:
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(rgb) * TEX_PX for _ in range(TEX_PX))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", TEX_PX, TEX_PX, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


SRC_EXTENT = (0.13, 0.10)                # source half-extents (x, y) in the SOURCE frame: covers the registered interface with margin


def source_z(x, y):
    """The analytic height of the synthetic source sheet (the sheet is its piecewise-linear sampling, a few micrometres off)."""
    return -0.0001 + 0.0006 * np.sin(np.asarray(x) * 50.0) * np.cos(np.asarray(y) * 50.0)


def source_arrays(gx=53, gy=41, extent=None, shift_z=0.0):
    """A dense, gently curved sheet in the source frame (z ~ 0), normals analytic, UV v-down; the stand-in for the Meshy source's surface.  `extent` shrinks the sheet (a source that does not
    cover the carrier), `shift_z` moves it away (no source surface near the carrier)."""
    ex = SRC_EXTENT if extent is None else extent
    xs, ys = np.linspace(-ex[0], ex[0], gx), np.linspace(-ex[1], ex[1], gy)
    X, Y = np.meshgrid(xs, ys)
    Z = source_z(X, Y)
    dzdx = 0.0006 * 50.0 * np.cos(X * 50.0) * np.cos(Y * 50.0)
    dzdy = -0.0006 * 50.0 * np.sin(X * 50.0) * np.sin(Y * 50.0)
    n = np.stack([-dzdx, -dzdy, np.ones_like(Z)], -1)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    pos = np.stack([X, Y, Z + shift_z], -1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([(X + ex[0]) / (2 * ex[0]), 1.0 - (Y + ex[1]) / (2 * ex[1])], -1).reshape(-1, 2).astype(np.float32)
    tris = []
    for j in range(gy - 1):
        for i in range(gx - 1):
            a, b, c, d = j * gx + i, j * gx + i + 1, (j + 1) * gx + i + 1, (j + 1) * gx + i
            tris += [(a, b, c), (a, c, d)]
    return pos, n.reshape(-1, 3).astype(np.float32), uv, np.array(tris, np.int64)


def source_images(*, alpha=False, size=64):
    """base colour (a gradient), metallic/roughness, a tilted normal map, an emissive patch: uint8 arrays; PNG-encoded by the caller."""
    u, v = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    base = np.stack([u * 255, v * 255, np.full_like(u, 90.0)], -1)
    if alpha:
        base = np.concatenate([base, (60 + 190 * u)[..., None]], -1)
    mr = np.stack([np.zeros_like(u), 40 + 160 * v, 20 + 200 * u], -1)
    nm = np.stack([128 + 60 * np.sin(u * 6.0), 128 + 40 * np.cos(v * 6.0), np.full_like(u, 230.0)], -1)
    em = np.stack([200 * (u > 0.5), np.zeros_like(u), 40 * np.ones_like(u)], -1)
    return [np.clip(a, 0, 255).astype(np.uint8) for a in (base, mr, nm, em)]


def write_source(path, *, alpha=False, emissive=True, normal_map=True, metal_rough=True, base_only=False, layers=None, extent=None, shift_z=0.0):
    """The textured Meshy stand-in: ONE material with the channels asked for (the reconstruction must carry every one of them).  layers="front_first" / "back_first" adds a coincident
    back-to-back second sheet (opposite normals and winding): every point is AMBIGUOUS, and with "back_first" the lowest-id nearest triangle faces away from the carrier."""
    from factory.qa import face_carrier_bake as CB
    pos, nrm, uv, tris = source_arrays(extent=extent, shift_z=shift_z)
    if layers:
        n0 = len(pos)
        back = (np.concatenate([pos, pos]), np.concatenate([nrm, -nrm]), np.concatenate([uv, uv]))
        t_back = tris[:, ::-1] + n0
        tris = np.concatenate([tris, t_back] if layers == "front_first" else [t_back, tris])
        pos, nrm, uv = back
    base, mr, nm, em = source_images(alpha=alpha)
    images, pbr, mat = [CB.encode_png(base)], {"baseColorTexture": {"index": 0}, "metallicFactor": 1.0, "roughnessFactor": 1.0}, {"name": "meshy_source_material"}
    if metal_rough and not base_only:
        images.append(CB.encode_png(mr))
        pbr["metallicRoughnessTexture"] = {"index": len(images) - 1}
    if normal_map and not base_only:
        images.append(CB.encode_png(nm))
        mat["normalTexture"] = {"index": len(images) - 1, "scale": 1.0}
    if emissive and not base_only:
        images.append(CB.encode_png(em))
        mat["emissiveTexture"] = {"index": len(images) - 1}
        mat["emissiveFactor"] = [1.0, 1.0, 1.0]
    if alpha:
        mat["alphaMode"] = "BLEND"
    mat["pbrMetallicRoughness"] = pbr
    write_simple_glb(path, pos, nrm, uv, [(None, tris, 0)], [mat], images=images, mesh_name="")


# ------------------------------------------------------------------ geometry
def interface_arrays():
    pos, nrm, uv = np.zeros((N, 3), np.float32), np.zeros((N, 3), np.float32), np.zeros((N, 2), np.float32)
    for j in range(NY):
        for i in range(NX):
            v = vid(i, j)
            pos[v] = ((i - 10) * 0.01, (j - 6) * 0.01, 0.001 * ((i * 7 + j * 3) % 5))
            n = np.array([0.1 * np.sin(i), 0.1 * np.cos(j), 1.0])
            nrm[v] = n / np.linalg.norm(n)
            uv[v] = (i / 20.0, j / 12.0)
    groups = {"budget": [], "patch": []}
    for j in range(NY - 1):
        for i in range(NX - 1):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            g = groups["patch" if (i + j) % 7 == 0 else "budget"]
            g += [(a, b, c), (a, c, d)]
    return pos, nrm, uv, {k: np.array(v, np.int64) for k, v in groups.items()}


def patch_uv():
    """The per_primitive world's SECOND UV set (the patch chart): deliberately different from the budget UV everywhere."""
    _p, _n, uv, _g = interface_arrays()
    return (uv * np.float32(0.5) + np.array([0.3, 0.2], np.float32)).astype(np.float32)


def patch_owner():
    """owner[v] = 1 when the interface vertex is used by any patch face (relay_eye_author.load_interface), else 0."""
    _p, _n, _u, groups = interface_arrays()
    o = np.zeros(N, np.int8)
    o[np.unique(groups["patch"])] = 1
    return o


def window_verts(side):
    i0, i1, j0, j1 = WINDOWS[side]
    return sorted(vid(i, j) for j in range(j0, j1 + 1) for i in range(i0, i1 + 1))


def packet_data(side, layout="shared"):
    """The arrays a (well-behaved) packet for `side` carries: local vertex order = sorted window ids, then 4 new vertices.
    layout="per_primitive": the packet UV is the exporter's merge (owner-1 vertices carry the patch UV, the rest the budget UV) and `uv_set` declares it
    (interface primitive index per packet vertex, -1 = packet-native)."""
    pos, nrm, uv, groups = interface_arrays()
    owner = patch_owner()
    uv_p = patch_uv()
    if layout == "per_primitive":
        uv = np.where((owner == 1)[:, None], uv_p, uv).astype(np.float32)
    i0, i1, j0, j1 = WINDOWS[side]
    ids = window_verts(side)
    local = {g: k for k, g in enumerate(ids)}
    ring = np.array([not (i0 < (g % NX) < i1 and j0 < (g // NX) < j1) for g in ids])
    p = pos[ids].copy()
    n = nrm[ids].copy()
    delta = np.zeros((len(ids), 3), np.float32)
    for k in np.nonzero(~ring)[0]:
        p[k, 2] -= 0.004
        n[k] = n[k] * np.array([1, 1, 0.9]) / np.linalg.norm(n[k] * np.array([1, 1, 0.9]))
        delta[k] = (0.0, -0.001, 0.0)
    ai, aj = APERTURE_CELL[side]
    rim = [vid(ai, aj), vid(ai + 1, aj), vid(ai + 1, aj + 1), vid(ai, aj + 1)]
    nl = len(ids)
    new_ids = [nl + k for k in range(4)]
    p = np.concatenate([p, pos[rim] - np.array([0, 0, 0.02], np.float32)]).astype(np.float32)
    n = np.concatenate([n, np.tile(np.array([[0, 0, 1.0]], np.float32), (4, 1))]).astype(np.float32)
    u = np.concatenate([uv[ids], np.full((4, 2), 0.5, np.float32)]).astype(np.float32)
    delta = np.concatenate([delta, np.tile(np.array([[0, -0.002, 0.0]], np.float32), (4, 1))]).astype(np.float32)
    inw = np.zeros(N, bool)
    inw[ids] = True
    out = {"budget": [], "patch": []}
    for g, tris in groups.items():
        for t in tris:
            if inw[t].all() and not set(t) <= set(rim):
                out[g].append([local[v] for v in t])
    lrim = [local[v] for v in rim]
    collar = []
    for k in range(4):                                       # walls pair with the neighbours' reversed rim edges; cap pairs with the walls (see module notes)
        pa, pb = lrim[k], lrim[(k + 1) % 4]
        qa, qb = new_ids[k], new_ids[(k + 1) % 4]
        collar += [[pa, pb, qb], [pa, qb, qa]]
    shell = [[new_ids[0], new_ids[1], new_ids[2]], [new_ids[0], new_ids[2], new_ids[3]]]
    cen = p[:nl].mean(0) - np.array([0, 0, 0.02], np.float32)
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
    eye = {"name": X.EYE_NODES[0 if side == "left" else 1], "centre": cen.astype(np.float32), "vertices": (octa * 0.02).astype(np.float32), "normals": octa,
           "uv": (octa[:, :2] * 0.5 + 0.5).astype(np.float32), "tris": np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.int64),
           "extras": {"pivot": [float(x) for x in cen], "radius": 0.02}, "png": png((90, 120, 200) if side == "left" else (200, 120, 90))}
    uv_set = np.concatenate([owner[ids].astype(np.int64), np.full(4, -1, np.int64)])
    return {"side": side, "pos": p, "nrm": n, "uv": u, "delta": delta, "map": np.array(ids + [N + k for k in range(4)], np.int64), "layout": layout,
            **({"uv_set": uv_set} if layout == "per_primitive" else {}),
            "groups": {"budget": np.array(out["budget"], np.int64).reshape(-1, 3), "patch": np.array(out["patch"], np.int64).reshape(-1, 3),
                       "collar": np.array(collar, np.int64), "shell": np.array(shell, np.int64)}, "eye": eye}


# ------------------------------------------------------------------ simple GLB writer (interface / source stand-ins)
def write_simple_glb(path, pos, nrm, uv, groups, materials, images=(), deltas=(), target_names=(), mesh_name="mesh"):
    """groups: [(name or None, tris, material index[, own uv (N,2)])]; a 4th element gives that primitive its OWN TEXCOORD_0 accessor (the real interface layout).
    materials: list of glTF material dicts (texture index k -> image k); images: list of PNG bytes."""
    chunks, views, accs = [], [], []

    def add(data, target=None):
        off = sum(len(c) for c in chunks)
        chunks.append(bytes(data) + b"\x00" * (-len(data) % 4))
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def acc(arr, typ, mm=False):
        a = np.ascontiguousarray(arr, np.float32)
        d = {"bufferView": add(a.tobytes(), 34962), "componentType": 5126, "count": len(a), "type": typ}
        if mm:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        accs.append(d)
        return len(accs) - 1

    imgs = [{"bufferView": add(b), "mimeType": "image/png"} for b in images]
    ap, an, au = acc(pos, "VEC3", True), acc(nrm, "VEC3"), acc(uv, "VEC2")
    tg = [{"POSITION": acc(d, "VEC3", True)} for d in deltas]
    prims = []
    for k, grp in enumerate(groups):
        name, tris, mi = grp[:3]
        guv = au if len(grp) < 4 else acc(grp[3], "VEC2")          # this primitive's own TEXCOORD_0 accessor (made before its indices accessor)
        t = np.ascontiguousarray(tris, np.uint32).ravel()
        accs.append({"bufferView": add(t.tobytes(), 34963), "componentType": 5125, "count": len(t), "type": "SCALAR", "min": [int(t.min())], "max": [int(t.max())]})
        pr = {"attributes": {"POSITION": ap, "NORMAL": an, "TEXCOORD_0": guv}, "indices": len(accs) - 1, "material": mi, "mode": 4}
        if name:
            pr["extras"] = {"group": name}
        if tg:
            pr["targets"] = tg
        prims.append(pr)
    mesh = {"name": mesh_name, "primitives": prims}
    if tg:
        mesh["extras"] = {"targetNames": list(target_names)}
    doc = {"asset": {"version": "2.0", "generator": "face_fixtures"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, **({"name": mesh_name} if mesh_name else {})}],
           "meshes": [mesh], "materials": materials, "bufferViews": views, "accessors": accs, "buffers": [{"byteLength": sum(len(c) for c in chunks)}]}
    if imgs:
        doc["images"], doc["textures"], doc["samplers"] = imgs, [{"source": i, "sampler": 0} for i in range(len(imgs))], [{"magFilter": 9729, "minFilter": 9987}]
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    b = b"".join(chunks)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(b)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(b), b"BIN\x00") + b)


def rewrite_glb(path, mutate):
    """Apply `mutate(json_dict)` to a GLB's JSON chunk, keeping the BIN chunk (to build must-fail packets the real exporter refuses to write)."""
    b = Path(path).read_bytes()
    n, _ = struct.unpack_from("<II", b, 12)
    js = json.loads(b[20:20 + n].decode())
    rest = b[20 + n:]
    mutate(js)
    nj = json.dumps(js, separators=(",", ":")).encode()
    nj += b" " * (-len(nj) % 4)
    out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(nj) + len(rest)) + struct.pack("<I4s", len(nj), b"JSON") + nj + rest
    Path(path).write_bytes(out)


# ------------------------------------------------------------------ the world
def build_world(root, *, interface_registration=None, interface_target_names=None, layout="shared", source_kwargs=None):
    """Write the whole synthetic world under `root` (acts as repo_root) and return a dict of paths and hashes."""
    root = Path(root)
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    pos, nrm, uv, groups = interface_arrays()
    mats = [{"name": "budget", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.9}},
            {"name": "patch", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.5, 0.4, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}}]
    deltas, tnames = (), ()
    if interface_target_names:
        tnames = tuple(interface_target_names)
        deltas = [np.zeros((N, 3), np.float32) for _ in tnames]
    iface = root / "inputs" / "interface.glb"
    if layout == "per_primitive":              # the real repaired-working-mesh.glb layout
        mats = [{"doubleSided": True, "name": REAL_MATERIALS[0], "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}},
                {"name": REAL_MATERIALS[1], "pbrMetallicRoughness": {"baseColorTexture": {"index": 2, "texCoord": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.9}, "doubleSided": True}]
        write_simple_glb(iface, pos, nrm, uv, [(None, groups["budget"], 0, uv), (None, groups["patch"], 1, patch_uv())], mats,
                         images=[png((180, 150, 120)), png((10, 200, 10)), png((200, 120, 200))], deltas=deltas, target_names=tnames, mesh_name="repaired_working_mesh")
    else:
        write_simple_glb(iface, pos, nrm, uv, [("budget", groups["budget"], 0), ("patch", groups["patch"], 1)], mats, images=[png((180, 150, 120))], deltas=deltas,
                         target_names=tnames, mesh_name="Face")
    if interface_registration is not None:
        rewrite_glb(iface, lambda js: js["asset"].__setitem__("extras", {"registration": interface_registration}))
    np.savez_compressed(root / "inputs" / "interface.npz", P=pos, N=nrm, UV=uv)
    # the Meshy stand-in: one unnamed mesh, denser, no eyes, no targets, no skin
    src = root / "inputs" / "source.glb"
    write_source(src, **(source_kwargs or {}))
    (root / "contracts" / "assembly").mkdir(parents=True, exist_ok=True)
    contract = {"contract": "relay-face-assembly", "product": PRODUCT, "required_objects": ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"],
                "interface_inputs": [{"role": "eye_topology_interface", "sha256": sha_file(iface), "basis": "SYNTHETIC test interface"}]}
    (root / "contracts" / "assembly" / "relay-face-assembly.json").write_text(json.dumps(contract, indent=1), "utf-8")
    w = {"layout": layout, "root": root, "source": src, "interface": iface, "source_sha": sha_file(src), "control": CONTROL, "out_dir": root / "out",
         "left": root / "packets" / "left" / "relay-eye-author.glb", "right": root / "packets" / "right" / "relay-eye-author.glb"}
    for side in ("left", "right"):
        write_packet(w, side)
    return w


def write_packet(w, side, data=None, *, packet=None, drop_vertices=None, decl=None, registration_obj=None, removed=None, npz_extra=None):
    """(Re)write the packet for `side` (GLB via the REAL exporter, sidecar, npz with the explicit declaration, report).  `data` = packet_data() possibly tampered; `packet` overrides
    marker/sidecar fields; `decl` replaces the exporter-built declaration (to build must-fail packets); `removed` = interface face ids the authoring removed inside the window."""
    d = data or packet_data(side, w.get("layout", "shared"))
    path = Path(w[side])
    path.parent.mkdir(parents=True, exist_ok=True)
    decl = decl or X.window_declaration(d["map"], w["interface"], removed)
    reg = registration_obj or registration(w["source_sha"])
    meta = dict(packet_kind=X.PACKET_KIND, authored_sides=[side], result_kind="FOCUSED_DIAGNOSTIC_PENDING", certifiable=False, source_sha256=w["source_sha"],
                synthetic_control=True, window=dict(node=X.REGION_WINDOW_NODE), editable_regions=[f"{side}_{k}" for k in ("eyeball", "socket", "lids")],
                protected_regions=["face_outside_window"])
    meta.update(X.producer_packet_fields(d["map"], decl, product=PRODUCT, lineage=LINEAGE, control_set_hash=w["control"], interface_sha256=sha_file(w["interface"]), registration=reg))
    meta.update(packet or {})
    g = d["groups"]
    face = dict(name=X.REGION_WINDOW_NODE, positions=d["pos"], normals=d["nrm"], uv=d["uv"],
                groups=[("budget", g["budget"], "budget"), ("patch", g["patch"], "patch"), ("collar", g["collar"], "socket_interior"), ("shell", g["shell"], "socket")],
                deltas=[d["delta"]])
    eye = dict(d["eye"])
    sha = X.write_author_glb(path, face, [eye], w["interface"], None, ["Blink"], "face_fixtures (SYNTHETIC)", flat_materials={"socket_interior": (0.1, 0.05, 0.05, 1.0)}, packet=meta)
    sc = path.with_name(X.SIDECAR_NAME)
    doc = json.loads(sc.read_text("utf-8"))
    doc.update(result_kind="FOCUSED_DIAGNOSTIC_PASS", certifiable=False)
    sc.write_text(json.dumps(doc, indent=1), "utf-8")
    npz = path.with_name("relay-eye-author.npz")
    extra = dict(npz_extra or {})
    if d.get("uv_set") is not None and "vertex_uv_set" not in extra:
        extra["vertex_uv_set"] = np.asarray(d["uv_set"], np.int64)
    np.savez_compressed(npz, rest_positions=d["pos"], **X.declaration_arrays(d["map"], decl), **extra)
    if "vertex_uv_set" in extra:
        rebind_content(w, side)             # the exporter's own hash does not know vertex_uv_set yet: bind the content hash that includes it
    else:
        rebind(w, side)
    return sha


def npz_arrays(w, side):
    with np.load(Path(w[side]).with_name("relay-eye-author.npz")) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def rewrite_npz(w, side, **changes):
    """Replace arrays of the packet's npz (keeping the rest) and re-bind the report's npz hash; the sidecar's index_map_sha256 is NOT recomputed (a stale-map must-fail)."""
    a = npz_arrays(w, side)
    a.update(changes)
    a = {k: v for k, v in a.items() if v is not None}
    np.savez_compressed(Path(w[side]).with_name("relay-eye-author.npz"), **a)
    rebind(w, side)


def rebind_content(w, side):
    """Recompute the sidecar AND marker `index_map_sha256` from the npz as it is now, so a test isolates ONE declaration fault from the stale-hash refusal."""
    a = npz_arrays(w, side)
    h = FP.index_map_content_sha256(a["vertex_index_map"], a["window_vertex_ids"], a["replaced_interface_faces"], a["boundary_directed_edges"], int(a["n_interface"]),
                                    a.get("vertex_uv_set"))
    edit_sidecar(w, side, index_map_sha256=h)
    rewrite_glb(w[side], lambda js: js["asset"]["extras"]["region_packet"].update(index_map_sha256=h))
    rebind(w, side)


def rebind(w, side):
    """Recompute the hash bindings (sidecar candidate_sha256 + run report) after a deliberate edit, so a test isolates ONE failure reason."""
    path = Path(w[side])
    sc = path.with_name(X.SIDECAR_NAME)
    doc = json.loads(sc.read_text("utf-8"))
    doc["candidate_sha256"] = sha_file(path)
    sc.write_text(json.dumps(doc, indent=1), "utf-8")
    npz = path.with_name("relay-eye-author.npz")
    with np.load(npz) as z:
        nv = len(z["vertex_index_map"])
    rep = {"glb": {"path": str(path), "sha256": sha_file(path), "npz": str(npz), "npz_sha256": sha_file(npz), "vertices": int(nv)}}
    path.with_name("eye-author.json").write_text(json.dumps(rep, indent=1), "utf-8")


def edit_sidecar(w, side, **fields):
    sc = Path(w[side]).with_name(X.SIDECAR_NAME)
    doc = json.loads(sc.read_text("utf-8"))
    doc.update(fields)
    sc.write_text(json.dumps(doc, indent=1), "utf-8")


def edit_marker(w, side, **fields):
    """Edit the GLB-embedded marker (and re-bind hashes)."""
    rewrite_glb(w[side], lambda js: js["asset"]["extras"]["region_packet"].update(fields))
    rebind(w, side)


def produce_kwargs(w, **over):
    kw = dict(source_path=w["source"], interface_path=w["interface"], left_packet=w["left"], right_packet=w["right"], out_dir=w["out_dir"], control_set_hash=w["control"],
              product=PRODUCT, lineage=LINEAGE, synthetic_control=True)
    kw.update(over)
    return kw


# ------------------------------------------------------------------ scaffold candidate + reconstruction evidence for the record / launcher tests
SCAFFOLD_NODES = ("Relay_Body", "Relay_LeftEye", "Relay_RightEye")


def scaffold_candidate(path, nodes=SCAFFOLD_NODES, *, tag=b"a"):
    """A tiny GLB whose `Relay_Body` node carries a real one-triangle mesh (positions, NORMALS, a PNG image) and whose other nodes are plain: the scaffold the record / launcher tests use so the
    receipt's reconstruction check has real bytes to re-read.  `tag` varies the bytes.  A node list without Relay_Body gets the JSON-only inventory GLB.  Returns the sha256."""
    from tests.unit.chronicle.region_glb import make_glb
    nodes = list(nodes)
    if "Relay_Body" not in nodes:
        return make_glb(path, nodes)
    pos = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], np.float32)
    nrm = np.array([[0, 0, 1.0]] * 3, np.float32)
    uv = np.array([[0, 0], [1, 0], [0, 1]], np.float32)
    mat = {"name": "scaffold", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
    write_simple_glb(path, pos, nrm, uv, [("budget", np.array([[0, 1, 2]], np.int64), 0)], [mat], images=[png((tag[0] % 255, 7, 9))], mesh_name="Relay_Body")
    others = [n for n in nodes if n != "Relay_Body"]

    def mutate(js):
        js["nodes"][0]["name"] = "Relay_Body"
        js["nodes"] += [{"name": n} for n in others]
        js["scenes"][0]["nodes"] = list(range(len(js["nodes"])))
    rewrite_glb(path, mutate)
    return sha_file(path)


def scaffold_reconstruction(cand, *, source_sha, interface_sha, registration_id, synthetic=False, totals=None, ev_over=None, doc_over=None):
    """Write `reconstruction-evidence.json` + `reconstruction-hits.npz` beside the scaffold candidate (consistent with its real normals / images) and return the block the producer result,
    operation record and receipt carry.  `totals` / `ev_over` / `doc_over` build must-fail variants."""
    cand = Path(cand)
    g = FP._Glb(cand)
    face = g.face([n for n in g.js["nodes"] if n.get("name") == "Relay_Body"][0])
    tot = {"vertex_miss": 0, "texel_miss": 0, "exterior_miss": 0, "vertex_ambiguous": 2, "texel_ambiguous": 5, "vertex_facing_negative_after_reorient": 1, "texel_facing_negative": 3,
           "texel_hit": 900, "chart_texels": 900, "vertex_distance_max_m": 0.0004}
    tot.update(totals or {})
    ev = {"schema": FP.RECON_SCHEMA, "policy": FP.RECON_POLICY, "policy_sha256": FP.reconstruction_policy_sha256(), "synthetic_control": bool(synthetic),
          "source": {"sha256": source_sha, "triangle_array_sha256": hashlib.sha256(b"scaffold source triangles").hexdigest(), "channels": ["base", "mr", "normal"]},
          "registration_id": registration_id, "carrier": {"reconstructed_groups": ["budget"], "native_groups_untouched": ["collar"]},
          "outputs": {"normals_sha256": FP._arr_sha(np.ascontiguousarray(face["nrm"], np.float32)), "material_images_sha256": sorted(hashlib.sha256(d).hexdigest() for d, _m in g.images)},
          "totals": tot}
    ev.update(ev_over or {})
    ev["evidence_sha256"] = FP._canon_sha({k: v for k, v in ev.items() if k != "evidence_sha256"})
    hits = cand.with_name(FP.RECON_HITS_NAME)
    np.savez_compressed(hits, unique_position_source_triangle=np.arange(5, dtype="<i8"))
    hsha = sha_file(hits)
    doc = {"schema": FP.RECON_SCHEMA + "-file", "candidate_sha256": sha_file(cand), "interface_sha256": interface_sha, "source_sha256": source_sha, "registration_id": registration_id,
           "synthetic_control": bool(synthetic), "hits_file": hits.name, "hits_file_sha256": hsha, "evidence": ev}
    doc.update(doc_over or {})
    evp = cand.with_name(FP.RECON_EVIDENCE_NAME)
    evp.write_text(json.dumps(doc, indent=1, sort_keys=True, default=float), "utf-8")
    return FP._reconstruction_summary(ev, evp.name, sha_file(evp), hits.name, hsha)
