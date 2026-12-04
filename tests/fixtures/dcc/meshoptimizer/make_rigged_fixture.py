"""A synthetic RIGGED glTF fixture for the scene-inventory checks.

Nothing here is an avatar. It is the smallest scene that carries every
thing a simplifier must not lose: a two-node hierarchy with a non-identity
transform, one named owner mesh with two named materials, POSITION /
NORMAL / TANGENT / TEXCOORD_0 / TEXCOORD_1 / COLOR_0 / JOINTS_0 /
WEIGHTS_0, a two-joint skin with inverse-bind matrices, two morph targets
with named POSITION deltas, one rotation animation with three keyframes,
asset copyright and extras on the asset and on a node.

`build()` returns (document, binary) deterministically; `write_glb`
serialises; `mutate` applies one named adversarial change so a test can
prove each wall independently. Regenerating `rigged_owner.glb` is
byte-identical (asserted by test).
"""
from __future__ import annotations

import copy
import json
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "rigged_owner.glb"

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def _grid(nx: int, ny: int):
    """A 2 x 1 quad grid sheet in the XY plane, triangulated."""
    xs = np.linspace(0.0, 2.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    positions = np.array([(x, y, 0.05 * np.sin(2 * x) * np.cos(3 * y)) for y in ys for x in xs],
                         dtype=np.float32)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b, c, d = a + 1, a + nx, a + nx + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    return positions, np.asarray(faces, dtype=np.uint32)


class _Bin:
    def __init__(self):
        self.chunks: list[bytes] = []
        self.views: list[dict] = []
        self.accessors: list[dict] = []
        self.offset = 0

    def push(self, array: np.ndarray, component: int, kind: str, target: int | None,
             extrema: bool = False, normalized: bool = False) -> int:
        data = np.ascontiguousarray(array).tobytes()
        pad = (-len(data)) % 4
        data += b"\x00" * pad
        view = {"buffer": 0, "byteOffset": self.offset, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.views.append(view)
        self.chunks.append(data)
        self.offset += len(data)
        accessor = {"bufferView": len(self.views) - 1, "componentType": component,
                    "count": int(array.shape[0]), "type": kind}
        if normalized:
            accessor["normalized"] = True
        if extrema:
            accessor["min"] = [float(v) for v in np.asarray(array).min(axis=0)]
            accessor["max"] = [float(v) for v in np.asarray(array).max(axis=0)]
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def build() -> tuple[dict, bytes]:
    positions, faces = _grid(9, 5)
    n = len(positions)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (n, 1))
    tangents = np.tile(np.array([1, 0, 0, 1], dtype=np.float32), (n, 1))
    uv0 = np.stack([positions[:, 0] / 2.0, positions[:, 1]], axis=1).astype(np.float32)
    uv1 = np.stack([positions[:, 1], positions[:, 0] / 2.0], axis=1).astype(np.float32)
    colours = np.stack([positions[:, 0] / 2.0, positions[:, 1], 1 - positions[:, 0] / 2.0,
                        np.ones(n)], axis=1).astype(np.float32)
    weight_tip = np.clip(positions[:, 0] / 2.0, 0, 1).astype(np.float32)
    weights = np.stack([1 - weight_tip, weight_tip, np.zeros(n), np.zeros(n)], axis=1).astype(np.float32)
    joints = np.tile(np.array([0, 1, 0, 0], dtype=np.uint8), (n, 1))
    # two material runs: left half material A, right half material B
    centroids_x = positions[faces].mean(axis=1)[:, 0]
    faces_a = faces[centroids_x < 1.0]
    faces_b = faces[centroids_x >= 1.0]
    # morph targets: a bulge and a twist, POSITION deltas only
    bulge = np.stack([np.zeros(n), np.zeros(n), 0.2 * np.exp(-((positions[:, 0] - 1.0) ** 2))],
                     axis=1).astype(np.float32)
    twist = np.stack([np.zeros(n), 0.1 * (positions[:, 0] - 1.0), np.zeros(n)], axis=1).astype(np.float32)

    b = _Bin()
    acc = {
        "POSITION": b.push(positions, FLOAT, "VEC3", ARRAY_BUFFER, extrema=True),
        "NORMAL": b.push(normals, FLOAT, "VEC3", ARRAY_BUFFER),
        "TANGENT": b.push(tangents, FLOAT, "VEC4", ARRAY_BUFFER),
        "TEXCOORD_0": b.push(uv0, FLOAT, "VEC2", ARRAY_BUFFER),
        "TEXCOORD_1": b.push(uv1, FLOAT, "VEC2", ARRAY_BUFFER),
        "COLOR_0": b.push(colours, FLOAT, "VEC4", ARRAY_BUFFER),
        "JOINTS_0": b.push(joints, UBYTE, "VEC4", ARRAY_BUFFER),
        "WEIGHTS_0": b.push(weights, FLOAT, "VEC4", ARRAY_BUFFER),
    }
    idx_a = b.push(faces_a.reshape(-1).astype(np.uint16), USHORT, "SCALAR", ELEMENT_ARRAY_BUFFER)
    idx_b = b.push(faces_b.reshape(-1).astype(np.uint16), USHORT, "SCALAR", ELEMENT_ARRAY_BUFFER)
    t_bulge = b.push(bulge, FLOAT, "VEC3", ARRAY_BUFFER, extrema=True)
    t_twist = b.push(twist, FLOAT, "VEC3", ARRAY_BUFFER, extrema=True)
    ibm = np.array([np.eye(4, dtype=np.float32).T.reshape(-1),
                    np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [-2, 0, 0, 1]],
                             dtype=np.float32).reshape(-1)], dtype=np.float32)
    ibm_acc = b.push(ibm, FLOAT, "MAT4", None)
    times = np.array([0.0, 0.5, 1.0], dtype=np.float32).reshape(-1, 1)
    rots = np.array([[0, 0, 0, 1], [0, 0, 0.3826834, 0.9238795], [0, 0, 0.7071068, 0.7071068]],
                    dtype=np.float32)
    time_acc = b.push(times, FLOAT, "SCALAR", None, extrema=True)
    rot_acc = b.push(rots, FLOAT, "VEC4", None)

    primitive_common = {"attributes": acc, "mode": 4,
                        "targets": [{"POSITION": t_bulge}, {"POSITION": t_twist}]}
    document = {
        "asset": {"version": "2.0", "generator": "af synthetic rigged fixture",
                  "copyright": "synthetic fixture, no rights reserved",
                  "extras": {"af_fixture": "rigged_owner", "seed": 7}},
        "scene": 0,
        "scenes": [{"nodes": [0, 3]}],
        "nodes": [
            {"name": "arm_root", "children": [1], "translation": [0.5, 0.0, 0.0],
             "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0],
             "extras": {"af_owner": "arm"}},
            {"name": "hand_owner", "mesh": 0, "skin": 0, "translation": [0.0, 0.25, 0.0]},
            {"name": "j_tip", "translation": [2.0, 0.0, 0.0]},
            {"name": "j_root", "children": [2]},
        ],
        "meshes": [{"name": "hand_mesh",
                    "primitives": [dict(copy.deepcopy(primitive_common), indices=idx_a, material=0),
                                   dict(copy.deepcopy(primitive_common), indices=idx_b, material=1)],
                    "weights": [0.0, 0.0],
                    "extras": {"targetNames": ["bulge", "twist"]}}],
        "materials": [{"name": "skin_mat", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.6, 0.5, 1.0]}},
                      {"name": "cuff_mat", "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.2, 0.7, 1.0]}}],
        "skins": [{"name": "hand_skin", "joints": [3, 2], "skeleton": 3, "inverseBindMatrices": ibm_acc}],
        "animations": [{"name": "wave",
                        "samplers": [{"input": time_acc, "output": rot_acc, "interpolation": "LINEAR"}],
                        "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]}],
        "bufferViews": b.views,
        "accessors": b.accessors,
        "buffers": [{"byteLength": b.offset}],
    }
    return document, b"".join(b.chunks)


def encode_glb(document: dict, binary: bytes) -> bytes:
    json_bytes = json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    binary = binary + b"\x00" * ((-len(binary)) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(binary)
    return (struct.pack("<III", 0x46546C67, 2, total)
            + struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


def write_glb(path: Path = OUTPUT) -> Path:
    document, binary = build()
    path.write_bytes(encode_glb(document, binary))
    return path


# ------------------------------------------------------- adversarial edits

def _accessor_bytes(document: dict, binary: bytes, accessor_index: int) -> tuple[int, int]:
    accessor = document["accessors"][accessor_index]
    view = document["bufferViews"][accessor["bufferView"]]
    return view["byteOffset"], view["byteLength"]


def mutate(name: str, document: dict, binary: bytes) -> tuple[dict, bytes]:
    """One named loss, applied to a copy. Names are the walls they prove."""
    d = copy.deepcopy(document)
    b = bytearray(binary)
    prim0 = d["meshes"][0]["primitives"][0]
    prim1 = d["meshes"][0]["primitives"][1]
    if name == "drop-tangents":
        for p in (prim0, prim1):
            del p["attributes"]["TANGENT"]
    elif name == "drop-uv-set-1":
        for p in (prim0, prim1):
            del p["attributes"]["TEXCOORD_1"]
    elif name == "drop-colours":
        for p in (prim0, prim1):
            del p["attributes"]["COLOR_0"]
    elif name == "drop-weights":
        for p in (prim0, prim1):
            del p["attributes"]["WEIGHTS_0"]
            del p["attributes"]["JOINTS_0"]
    elif name == "denormalise-weights":
        off, length = _accessor_bytes(d, binary, prim0["attributes"]["WEIGHTS_0"])
        w = np.frombuffer(bytes(b[off:off + length]), dtype=np.float32).copy()
        w[0::4] *= 0.5
        b[off:off + length] = w.tobytes()
    elif name == "bad-normals":
        off, length = _accessor_bytes(d, binary, prim0["attributes"]["NORMAL"])
        n = np.frombuffer(bytes(b[off:off + length]), dtype=np.float32).copy() * 3.0
        b[off:off + length] = n.tobytes()
    elif name == "bad-tangent-w":
        off, length = _accessor_bytes(d, binary, prim0["attributes"]["TANGENT"])
        t = np.frombuffer(bytes(b[off:off + length]), dtype=np.float32).copy()
        t[3::4] = 0.5
        b[off:off + length] = t.tobytes()
    elif name == "move-node":
        d["nodes"][0]["translation"] = [0.5, 0.0, 0.3]
    elif name == "reparent-node":
        d["nodes"][0]["children"] = []
        d["scenes"][0]["nodes"] = [0, 1, 3]
    elif name == "rename-node":
        d["nodes"][1]["name"] = "hand_owner_lod"
    elif name == "swap-material":
        prim1["material"] = 0
    elif name == "merge-owners":
        d["nodes"].append({"name": "hand_owner_extra", "mesh": 0})
        d["scenes"][0]["nodes"].append(4)
    elif name == "drop-morph-target":
        for p in (prim0, prim1):
            p["targets"] = p["targets"][:1]
        d["meshes"][0]["extras"]["targetNames"] = ["bulge"]
        d["meshes"][0]["weights"] = [0.0]
    elif name == "collapse-morph-deltas":
        off, length = _accessor_bytes(d, binary, prim0["targets"][0]["POSITION"])
        b[off:off + length] = b"\x00" * length
        d["accessors"][prim0["targets"][0]["POSITION"]]["min"] = [0.0, 0.0, 0.0]
        d["accessors"][prim0["targets"][0]["POSITION"]]["max"] = [0.0, 0.0, 0.0]
    elif name == "drop-animation":
        d["animations"] = []
    elif name == "change-ibm":
        off, length = _accessor_bytes(d, binary, d["skins"][0]["inverseBindMatrices"])
        m = np.frombuffer(bytes(b[off:off + length]), dtype=np.float32).copy()
        m[16 + 12] = -1.0          # second matrix, translation x
        b[off:off + length] = m.tobytes()
    elif name == "drop-skin":
        d["skins"] = []
        del d["nodes"][1]["skin"]
    elif name == "drop-copyright":
        del d["asset"]["copyright"]
    elif name == "drop-extras":
        del d["asset"]["extras"]
        del d["nodes"][0]["extras"]
    elif name == "require-extension":
        d["extensionsRequired"] = ["KHR_mesh_quantization"]
        d["extensionsUsed"] = ["KHR_mesh_quantization"]
    elif name == "none":
        pass
    else:
        raise ValueError(f"unknown mutation {name!r}")
    return d, bytes(b)


MUTATIONS = ("drop-tangents", "drop-uv-set-1", "drop-colours", "drop-weights",
             "denormalise-weights", "bad-normals", "bad-tangent-w", "move-node",
             "reparent-node", "rename-node", "swap-material", "merge-owners",
             "drop-morph-target", "collapse-morph-deltas", "drop-animation",
             "change-ibm", "drop-skin", "drop-copyright", "drop-extras",
             "require-extension")


if __name__ == "__main__":
    print(write_glb())
