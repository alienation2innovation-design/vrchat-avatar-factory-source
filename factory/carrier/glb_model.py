"""Flat GLB model (static triangle geometry, materials, textures) with a deterministic GLB writer.

Extracted VERBATIM from tools/relay_fidelity_calibrate.py (product-neutral code; Relay's file is hash-guarded by Phase 5 Amendment 6 and is left untouched).  tests/unit/qa/test_carrier_extraction_parity.py proves
the definitions here are AST-identical to the originals, so the two cannot drift.  No Relay coordinate, region or setting lives here: every threshold is a named constant carried from the declared
factory policy and every region is derived from the avatar's own source."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF

# the generator string is embedded in the written GLB; it is kept IDENTICAL to the Relay writer's so that the same carrier arrays write byte-identical files (parity evidence)
TOOL_NAME = "tools.relay_fidelity_calibrate"
TOOL_VERSION = "4"


def decode_rgba(data: bytes) -> np.ndarray:
    return np.array(APP._decode_image(data, "control image"), np.uint8)


def encode_png(rgba: np.ndarray) -> bytes:
    from PIL import Image
    a = np.asarray(rgba, np.uint8)
    im = Image.fromarray(a[..., :3] if (a.shape[2] == 3 or (a[..., 3] == 255).all()) else a)
    b = io.BytesIO()
    im.save(b, "PNG", compress_level=6)
    return b.getvalue()


def canon(o) -> str:
    return FF._canon_sha(o)


def sha_file(p) -> str:
    return FF._file_sha(p)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Model:
    """Flat copy of a GLB's static triangle geometry: P (N,3) f32, Nn (N,3) f32, U (N,2) f32, F (M,3) u32, FM (M,) face material index, plus the material / texture tables and the raw
    image bytes.  COLOR_0 is refused (the controls would have to carry it).  Node transforms are baked in exactly as the loaders do."""

    def __init__(self):
        self.P = self.Nn = self.U = self.F = self.FM = None
        self.materials, self.textures, self.samplers, self.images, self.mimes = [], [], [], [], []
        self.node_name = "Meshy_Source"
        self.baked_node_matrix = False

    @staticmethod
    def load(path) -> "Model":
        js, binc = FF._glb_parts(path)
        m = Model()
        nodes = js.get("nodes", [])
        scene = (js.get("scenes") or [{}])[js.get("scene", 0)] if js.get("scenes") else {}
        roots = scene.get("nodes")
        if roots is None:
            child = {c for n in nodes for c in n.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in child]
        P, N, U, F, FM = [], [], [], [], []
        base = [0]

        def visit(i, parent):
            n = nodes[i]
            w = parent @ FF._node_matrix(n)
            if "mesh" in n:
                m.node_name = str(n.get("name", m.node_name))
                for prim in js["meshes"][n["mesh"]].get("primitives", []):
                    at = prim["attributes"]
                    if "COLOR_0" in at:
                        raise FF.FidelityRefused("controls from a source that carries COLOR_0 are not supported")
                    pos = FF._accessor(js, binc, at["POSITION"]).astype(np.float32)
                    if not np.allclose(w, np.eye(4)):
                        m.baked_node_matrix = True
                        pos = (pos.astype(np.float64) @ w[:3, :3].T + w[:3, 3]).astype(np.float32)
                    nor = FF._accessor(js, binc, at["NORMAL"]).astype(np.float32) if "NORMAL" in at else None
                    uv = FF._accessor(js, binc, at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else None
                    if nor is None or uv is None:
                        raise FF.FidelityRefused("controls need NORMAL and TEXCOORD_0")
                    idx = FF._accessor(js, binc, prim["indices"]).reshape(-1, 3).astype(np.uint32) if "indices" in prim else np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)
                    P.append(pos), N.append(nor), U.append(uv), F.append(idx + np.uint32(base[0])), FM.append(np.full(len(idx), prim.get("material", 0), np.int32))
                    base[0] += len(pos)
            for c in n.get("children", []):
                visit(c, w)
        for r in roots:
            visit(r, np.eye(4))
        m.P, m.Nn, m.U, m.F, m.FM = np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(F), np.concatenate(FM)
        m.materials = copy.deepcopy(js.get("materials") or [{}])
        m.textures = copy.deepcopy(js.get("textures") or [])
        m.samplers = copy.deepcopy(js.get("samplers") or [])
        for im in js.get("images") or []:
            m.images.append(APP._image_bytes(js, binc, im, Path(path).parent, "control source image"))
            m.mimes.append(im.get("mimeType") or "image/png")
        return m

    def clone(self) -> "Model":
        c = Model()
        for k in ("P", "Nn", "U", "F", "FM"):
            setattr(c, k, getattr(self, k).copy())
        c.materials, c.textures, c.samplers = copy.deepcopy(self.materials), copy.deepcopy(self.textures), copy.deepcopy(self.samplers)
        c.images, c.mimes, c.node_name, c.baked_node_matrix = list(self.images), list(self.mimes), self.node_name, self.baked_node_matrix
        return c

    def material_name(self, i) -> str:
        """The name face_fidelity.load_glb_mesh gives material i."""
        return (self.materials[i].get("name") or f"material_{i}") if i < len(self.materials) else ""

    def add_image(self, data: bytes, mime="image/png") -> int:
        self.images.append(data), self.mimes.append(mime)
        self.textures.append({"sampler": 0, "source": len(self.images) - 1} if self.samplers else {"source": len(self.images) - 1})
        return len(self.textures) - 1                                            # the TEXTURE index (glTF textureInfo.index)

    def emit(self, path, *, nodes=None, extras=None) -> str:
        """Write a GLB whose bytes depend only on the content.  nodes: [(name, face index array)] (default one node with every face).  Returns the file sha256."""
        blob, views, accessors = bytearray(), [], []

        def add(arr, ctype, typ, target):
            while len(blob) % 4:
                blob.append(0)
            arr = np.ascontiguousarray(arr)
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes, "target": target})
            blob.extend(arr.tobytes())
            a = {"bufferView": len(views) - 1, "componentType": ctype, "count": int(len(arr)), "type": typ}
            if typ == "VEC3" and ctype == 5126:
                a["min"], a["max"] = arr.min(0).astype(float).tolist(), arr.max(0).astype(float).tolist()
            accessors.append(a)
            return len(accessors) - 1
        pa, na, ua = add(self.P.astype("<f4"), 5126, "VEC3", 34962), add(self.Nn.astype("<f4"), 5126, "VEC3", 34962), add(self.U.astype("<f4"), 5126, "VEC2", 34962)
        spec = nodes if nodes is not None else [(self.node_name, np.arange(len(self.F)))]
        meshes, node_defs = [], []
        for name, fidx in spec:
            fidx = np.asarray(fidx, np.int64)
            prims = []
            for mat in dict.fromkeys(self.FM[fidx].tolist()):
                sel = fidx[self.FM[fidx] == mat]
                prims.append({"attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua}, "indices": add(self.F[sel].reshape(-1).astype("<u4"), 5125, "SCALAR", 34963),
                              "material": int(mat), "mode": 4})
            meshes.append({"primitives": prims})
            node_defs.append({"name": name, "mesh": len(meshes) - 1})
        imgs = []
        for data, mime in zip(self.images, self.mimes):
            while len(blob) % 4:
                blob.append(0)
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
            blob.extend(data)
            imgs.append({"mimeType": mime, "bufferView": len(views) - 1})
        asset = {"version": "2.0", "generator": f"{TOOL_NAME}/{TOOL_VERSION}"}
        if extras:
            asset["extras"] = extras
        doc = {"asset": asset, "scene": 0, "scenes": [{"nodes": list(range(len(node_defs)))}], "nodes": node_defs, "meshes": meshes, "materials": self.materials, "accessors": accessors,
               "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
        if imgs:
            doc["images"], doc["textures"] = imgs, self.textures
            if self.samplers:
                doc["samplers"] = self.samplers
        js = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        blob.extend(b"\0" * (-len(blob) % 4))
        data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return sha_bytes(data)

    # ---- texture helpers
    def base_image_index(self, mat: int):
        t = ((self.materials[mat].get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}).get("index") if mat < len(self.materials) else None
        return None if t is None else self.textures[t]["source"]
