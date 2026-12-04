"""glTF scene INVENTORY and preservation checks, independent of the tool.

`factory.dcc.gltf` reads the triangles a simplifier changed on purpose.
This module reads everything a simplifier must NOT have changed and
compares an input scene with an output scene by NODE NAME: hierarchy
and transforms, owner and material assignment, which vertex attribute
families each primitive carries (normals, tangents, UV sets, colours,
joints and weights) and whether they are still valid, skins with their
joints and inverse-bind matrices, morph-target inventory and delta
magnitude, animations by channel target, embedded image bytes, core
material texture-role bindings, and asset metadata. Unnamed primitive
owners have no safe cross-file join and explicitly remain unverified.

WHAT IT PROVES AND WHAT IT DOES NOT. Every check here runs AFTER the
tool ran and detects loss; a clean result says the output still carries
what the input carried within the stated tolerances. It does not say the
tool honoured any preventive protection, and it is not a measurement of
how the simplified surface looks -- boards and Gary do that. Vertex
COUNTS are expected to change (that is what simplification is), so this
module never compares counts of per-vertex data across the two scenes;
it compares presence, validity, structure and magnitude.

Inventories are plain dicts (JSON-serialisable, `inventory_digest`
below) so a run can pin the input's inventory in the attempt and the
verifier can re-derive the output's and compare -- the same shape the
Unity MCP inventory identity took.
"""
from __future__ import annotations

import hashlib
import base64
from collections import Counter
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from factory.dcc import gltf as gltf_mod
from factory.dcc.model import DccContractError

#: Tolerances. Transforms are compared element-wise on WORLD matrices.
TRANSFORM_EPS = 1e-5
IBM_EPS = 1e-5
NORMAL_UNIT_TOLERANCE = 0.02       # mean | |n| - 1 |
TANGENT_W_TOLERANCE = 1e-3         # w must be +-1
WEIGHT_SUM_TOLERANCE = 1e-3        # per vertex, sum of weights ~ 1
MORPH_COLLAPSE_FRACTION = 0.5      # output max|delta| below this x input's = collapsed

_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
              5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_NORMALISE = {np.int8: 127.0, np.uint8: 255.0, np.int16: 32767.0, np.uint16: 65535.0}

ATTRIBUTE_FAMILIES = ("POSITION", "NORMAL", "TANGENT", "TEXCOORD", "COLOR", "JOINTS", "WEIGHTS")


class GltfCheckRefused(DccContractError):
    """The inventory could not be built; the file is not one this
    module can vouch for."""


# ------------------------------------------------------------ decoding


def load_document(path) -> tuple[dict, list[bytes]]:
    """The raw glTF JSON document and its buffers (glb or gltf)."""
    file = Path(path)
    document, bin_chunk = gltf_mod._read_container(file)
    buffers = gltf_mod._load_buffers(document, file, bin_chunk)
    return document, buffers


def read_accessor(document: dict, buffers: list[bytes], index: int, what: str) -> np.ndarray:
    """Any accessor as a float64 (n, width) array; normalized integer
    data is de-normalised per the specification. Sparse is refused."""
    accessors = document.get("accessors") or []
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(accessors):
        raise GltfCheckRefused(f"{what}: accessor index {index!r} out of range")
    accessor = accessors[index]
    if "sparse" in accessor:
        raise GltfCheckRefused(f"{what}: accessor {index} is sparse; refused")
    component = accessor.get("componentType")
    kind = accessor.get("type")
    count = accessor.get("count")
    if component not in _COMPONENT or kind not in _WIDTH or not isinstance(count, int):
        raise GltfCheckRefused(f"{what}: accessor {index} is malformed")
    width = _WIDTH[kind]
    dtype = np.dtype(_COMPONENT[component])
    element = width * dtype.itemsize
    if "bufferView" not in accessor:
        return np.zeros((count, width), dtype=np.float64)
    data, stride = gltf_mod._view_bytes(document, buffers, accessor["bufferView"])
    offset = accessor.get("byteOffset", 0)
    step = stride or element
    if count and offset + (count - 1) * step + element > len(data):
        raise GltfCheckRefused(f"{what}: accessor {index} overruns its bufferView")
    if count == 0:
        return np.zeros((0, width), dtype=np.float64)
    raw = np.ndarray(shape=(count, width), dtype=dtype, buffer=data, offset=offset,
                     strides=(step, dtype.itemsize))
    array = np.ascontiguousarray(raw).astype(np.float64)
    if accessor.get("normalized") and dtype.type in _NORMALISE:
        array = np.maximum(array / _NORMALISE[dtype.type], -1.0)
    return array


def _local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        m = node["matrix"]
        if not isinstance(m, list) or len(m) != 16:
            raise GltfCheckRefused("node matrix is not 16 numbers")
        return np.asarray(m, dtype=np.float64).reshape(4, 4).T      # column-major
    t = np.asarray(node.get("translation", [0, 0, 0]), dtype=np.float64)
    q = np.asarray(node.get("rotation", [0, 0, 0, 1]), dtype=np.float64)
    s = np.asarray(node.get("scale", [1, 1, 1]), dtype=np.float64)
    x, y, z, w = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = rot @ np.diag(s)
    m[:3, 3] = t
    return m


def _round(array, places=6):
    return [float(round(v, places)) for v in np.asarray(array, dtype=np.float64).ravel()]


def _families(attributes: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key in attributes:
        family = key.split("_")[0]
        out.setdefault(family, []).append(key)
    return {k: sorted(v) for k, v in sorted(out.items())}


# ------------------------------------------------------------ inventory


def _texture_inventory(document: dict, buffers: list[bytes]) -> dict:
    """Encoded embedded image identity and core glTF texture roles.

    Indices only resolve references WITHIN one file. Cross-file comparisons
    use byte identities and binding inventories, never equal array indices.
    Direct external image URIs and texture/material extensions stay unverified.
    Images in already-loaded buffers are hashed even when the existing glTF
    loader intentionally read a local sibling buffer: the inventory binds those
    bytes, but a container-file hash alone does not. No new resource fetching,
    pixel comparison or UV geometry measurement happens here.
    """
    images, material_rows, unverified = [], [], []
    for i, image in enumerate(document.get("images") or []):
        mime = image.get("mimeType")
        data = None
        if "bufferView" in image:
            data, stride = gltf_mod._view_bytes(document, buffers, image["bufferView"])
            if stride or "uri" in image:
                raise GltfCheckRefused(f"image {i}: ambiguous or strided embedded image")
        elif isinstance(image.get("uri"), str) and image["uri"].startswith("data:"):
            header, comma, payload = image["uri"].partition(",")
            if not comma or not header.endswith(";base64"):
                raise GltfCheckRefused(f"image {i}: embedded image URI is not base64")
            mime = mime or header[5:-7]
            try:
                data = base64.b64decode(payload, validate=True)
            except ValueError:
                raise GltfCheckRefused(f"image {i}: invalid base64 image") from None
        else:
            unverified.append(f"image {i}: external or missing image bytes are unverified")
        if data is not None and not data:
            raise GltfCheckRefused(f"image {i}: embedded image is empty")
        images.append({"sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
                       "bytes": len(data) if data is not None else None, "mime_type": mime})

    def at(items, index, what):
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(items):
            raise GltfCheckRefused(f"{what}: index {index!r} out of range")
        return items[index]

    textures = document.get("textures") or []
    samplers = document.get("samplers") or []
    for i, material in enumerate(document.get("materials") or []):
        if material.get("extensions"):
            unverified.append(f"material {i}: extension texture bindings are unverified")
        pbr = material.get("pbrMetallicRoughness") or {}
        roles = {k: material[k] for k in ("normalTexture", "occlusionTexture", "emissiveTexture")
                 if k in material}
        roles.update({k: pbr[k] for k in ("baseColorTexture", "metallicRoughnessTexture") if k in pbr})
        bindings = {}
        for role, info in roles.items():
            if not isinstance(info, dict):
                raise GltfCheckRefused(f"material {i} {role}: texture info is not an object")
            texture = at(textures, info.get("index"), f"material {i} {role} texture")
            if texture.get("extensions"):
                unverified.append(f"material {i} {role}: extension texture source is unverified")
            image = at(images, texture.get("source"), f"material {i} {role} image") \
                if "source" in texture else None
            if image is None:
                unverified.append(f"material {i} {role}: no supported image source")
            sampler = at(samplers, texture["sampler"], f"material {i} {role} sampler") \
                if "sampler" in texture else {}
            settings = {k: v for k, v in info.items() if k != "index"}
            settings.setdefault("texCoord", 0)
            if role == "normalTexture":
                settings.setdefault("scale", 1.0)
            if role == "occlusionTexture":
                settings.setdefault("strength", 1.0)
            bindings[role] = {
                "image": image, "settings": settings,
                "sampler": {"wrapS": sampler.get("wrapS", 10497),
                            "wrapT": sampler.get("wrapT", 10497),
                            "magFilter": sampler.get("magFilter"),
                            "minFilter": sampler.get("minFilter")}}
        material_rows.append({"name": material.get("name") or None, "roles": bindings})
    return {"images": images, "materials": material_rows, "unverified": unverified}


def inventory(path) -> dict:
    """The preservation inventory of one glTF file. Keyed by node name
    wherever the specification lets a name exist."""
    document, buffers = load_document(path)
    asset = document.get("asset") or {}
    nodes = document.get("nodes") or []
    meshes = document.get("meshes") or []
    materials = document.get("materials") or []
    skins = document.get("skins") or []
    animations = document.get("animations") or []
    texture_inventory = _texture_inventory(document, buffers)

    def node_name(i) -> str:
        if not isinstance(i, int) or not 0 <= i < len(nodes):
            raise GltfCheckRefused(f"node index {i!r} out of range")
        return nodes[i].get("name") or f"<unnamed node {i}>"

    parent: dict[int, int] = {}
    for i, node in enumerate(nodes):
        for child in node.get("children") or []:
            if child in parent:
                raise GltfCheckRefused(f"node {child} has two parents")
            parent[child] = i
    world: dict[int, np.ndarray] = {}

    def resolve(i: int, depth: int = 0) -> np.ndarray:
        if depth > len(nodes):
            raise GltfCheckRefused("node hierarchy is cyclic")
        if i not in world:
            local = _local_matrix(nodes[i])
            world[i] = (resolve(parent[i], depth + 1) @ local) if i in parent else local
        return world[i]

    node_rows = {}
    for i, node in enumerate(nodes):
        name = node_name(i)
        if name in node_rows:
            raise GltfCheckRefused(f"two nodes are named {name!r}; names are the join key")
        node_rows[name] = {
            "parent": node_name(parent[i]) if i in parent else None,
            "children": sorted(node_name(c) for c in (node.get("children") or [])),
            "world_matrix": _round(resolve(i)),
            "mesh": node.get("mesh"),
            "skin": node.get("skin"),
            "extras_keys": sorted((node.get("extras") or {}).keys()),
        }

    material_names = []
    for m in materials:
        material_names.append(m.get("name") or "")

    primitives_by_node: dict[str, list[dict]] = {}
    for name, row in node_rows.items():
        mesh_index = row["mesh"]
        if mesh_index is None:
            continue
        if not isinstance(mesh_index, int) or not 0 <= mesh_index < len(meshes):
            raise GltfCheckRefused(f"node {name!r} mesh index {mesh_index!r} out of range")
        mesh = meshes[mesh_index]
        target_names = ((mesh.get("extras") or {}).get("targetNames")) or []
        rows = []
        for p_index, primitive in enumerate(mesh.get("primitives") or []):
            attributes = primitive.get("attributes") or {}
            entry: dict = {
                "material": (material_names[primitive["material"]]
                             if isinstance(primitive.get("material"), int)
                             and 0 <= primitive["material"] < len(material_names) else None),
                "mode": primitive.get("mode", 4),
                "families": _families(attributes),
                "attribute_checks": {},
                "targets": [],
                "texture_bindings": (texture_inventory["materials"][primitive["material"]]["roles"]
                                     if isinstance(primitive.get("material"), int)
                                     and 0 <= primitive["material"] < len(materials) else {}),
            }
            if "POSITION" in attributes:
                pos = read_accessor(document, buffers, attributes["POSITION"], f"{name} POSITION")
                entry["position_bbox"] = [_round(pos.min(axis=0)), _round(pos.max(axis=0))] if len(pos) else None
            if "NORMAL" in attributes:
                n = read_accessor(document, buffers, attributes["NORMAL"], f"{name} NORMAL")
                lengths = np.linalg.norm(n, axis=1) if len(n) else np.zeros(0)
                entry["attribute_checks"]["normals_mean_unit_error"] = float(
                    np.mean(np.abs(lengths - 1.0))) if len(n) else 0.0
            if "TANGENT" in attributes:
                t = read_accessor(document, buffers, attributes["TANGENT"], f"{name} TANGENT")
                if t.shape[1] != 4:
                    raise GltfCheckRefused(f"{name}: TANGENT is not VEC4")
                entry["attribute_checks"]["tangent_w_off_unit_fraction"] = float(
                    np.mean(np.abs(np.abs(t[:, 3]) - 1.0) > TANGENT_W_TOLERANCE)) if len(t) else 0.0
            weight_keys = sorted(k for k in attributes if k.startswith("WEIGHTS_"))
            joint_keys = sorted(k for k in attributes if k.startswith("JOINTS_"))
            if weight_keys:
                total = None
                for key in weight_keys:
                    w = read_accessor(document, buffers, attributes[key], f"{name} {key}")
                    total = w.sum(axis=1) if total is None else total + w.sum(axis=1)
                entry["attribute_checks"]["weight_rows_not_normalised_fraction"] = float(
                    np.mean(np.abs(total - 1.0) > WEIGHT_SUM_TOLERANCE)) if total is not None and len(total) else 0.0
            if joint_keys:
                joint_max = 0
                for key in joint_keys:
                    j = read_accessor(document, buffers, attributes[key], f"{name} {key}")
                    joint_max = max(joint_max, int(j.max()) if len(j) else 0)
                entry["attribute_checks"]["joint_index_max"] = joint_max
            for t_index, target in enumerate(primitive.get("targets") or []):
                stats = {}
                for attr, acc in sorted(target.items()):
                    deltas = read_accessor(document, buffers, acc, f"{name} target {t_index} {attr}")
                    stats[attr] = {"max_abs": float(np.max(np.abs(deltas))) if len(deltas) else 0.0,
                                   "mean_abs": float(np.mean(np.abs(deltas))) if len(deltas) else 0.0}
                entry["targets"].append({
                    "name": target_names[t_index] if t_index < len(target_names) else None,
                    "attributes": sorted(target.keys()), "delta": stats})
            rows.append(entry)
        primitives_by_node[name] = rows

    skin_rows = []
    for s_index, skin in enumerate(skins):
        joints = [node_name(j) for j in (skin.get("joints") or [])]
        ibm = None
        if "inverseBindMatrices" in skin:
            ibm_array = read_accessor(document, buffers, skin["inverseBindMatrices"],
                                      f"skin {s_index} inverseBindMatrices")
            ibm = [_round(row) for row in ibm_array]
        skin_rows.append({"name": skin.get("name") or "", "joints": joints,
                          "skeleton": node_name(skin["skeleton"]) if "skeleton" in skin else None,
                          "inverse_bind_matrices": ibm})

    animation_rows = []
    for animation in animations:
        samplers = animation.get("samplers") or []
        channels = []
        for channel in animation.get("channels") or []:
            target = channel.get("target") or {}
            sampler = samplers[channel["sampler"]] if isinstance(channel.get("sampler"), int) \
                and 0 <= channel["sampler"] < len(samplers) else {}
            keyframes = None
            if isinstance(sampler.get("input"), int):
                keyframes = int(len(read_accessor(document, buffers, sampler["input"], "animation input")))
            channels.append({"node": node_name(target["node"]) if "node" in target else None,
                             "path": target.get("path"),
                             "interpolation": sampler.get("interpolation", "LINEAR"),
                             "keyframes": keyframes})
        animation_rows.append({"name": animation.get("name") or "",
                               "channels": sorted(channels, key=lambda c: (str(c["node"]), str(c["path"])))})

    return {
        "schema": "af-gltf-inventory/1",
        "asset": {"version": asset.get("version"), "generator": asset.get("generator"),
                  "copyright": asset.get("copyright"),
                  "extras_keys": sorted((asset.get("extras") or {}).keys())},
        "extensions_used": sorted(document.get("extensionsUsed") or []),
        "extensions_required": sorted(document.get("extensionsRequired") or []),
        "nodes": node_rows,
        "primitives_by_node": primitives_by_node,
        "materials": sorted(material_names),
        "texture_inventory": texture_inventory,
        "skins": skin_rows,
        "animations": animation_rows,
        "counts": {"images": len(document.get("images") or []),
                   "textures": len(document.get("textures") or []),
                   "cameras": len(document.get("cameras") or []),
                   "scenes": len(document.get("scenes") or [])},
        "top_level_extras_keys": sorted((document.get("extras") or {}).keys()),
    }


def inventory_digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


# ------------------------------------------------------------ comparison


def _named(rows: dict) -> dict:
    return {k: v for k, v in rows.items() if not k.startswith("<unnamed node")}


def _signatures(rows) -> list[str]:
    return sorted(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows)


def _compare_textures(before: dict, after: dict) -> list[str]:
    walls = []
    for label, record in (("input", before), ("output", after)):
        textures = record.get("texture_inventory")
        if textures is None:
            if record["counts"].get("images") or record["counts"].get("textures"):
                walls.append(f"[texture-inventory-unverified] {label} record has no image/binding inventory")
        else:
            walls.extend(f"[texture-inventory-unverified] {label}: {reason}"
                         for reason in textures["unverified"])
    b, a = before.get("texture_inventory"), after.get("texture_inventory")
    if b is None or a is None:
        return walls
    # Image deduplication/reindexing can preserve identity. Changed or missing
    # encoded bytes cannot: inventory bytes, not names/counts or guessed pixels.
    if set(_signatures(b["images"])) != set(_signatures(a["images"])):
        walls.append("[texture-image-changed] embedded image byte identities changed or were lost")
    b_roles = Counter(role for m in b["materials"] for role in m["roles"])
    a_roles = Counter(role for m in a["materials"] for role in m["roles"])
    for role in sorted(b_roles):
        if a_roles[role] < b_roles[role]:
            walls.append(f"[texture-role-lost] {role} bindings {b_roles[role]} -> {a_roles[role]}")
    # A material inventory comparison is not a claim of unnamed node/primitive
    # correspondence. The owner comparison reports that uncertainty separately.
    if _signatures(m for m in b["materials"] if m["roles"]) != \
            _signatures(m for m in a["materials"] if m["roles"]):
        walls.append("[texture-binding-changed] material texture-role binding inventory changed")
    return walls


def compare(before: dict, after: dict, *, extras_expected_kept: bool = False,
            transform_eps: float = TRANSFORM_EPS) -> list[str]:
    """Every wall the OUTPUT scene breaks against the INPUT scene, named.
    Empty means nothing this module checks was lost; it is not a
    statement about the surface."""
    walls: list[str] = _compare_textures(before, after)

    # ---- extensions
    if after["extensions_required"]:
        walls.append(f"[extensions-present] output requires {after['extensions_required']}; "
                     f"a -noq run declares no required extension")

    # ---- hierarchy and transforms, by name
    b_nodes, a_nodes = _named(before["nodes"]), _named(after["nodes"])
    missing = sorted(set(b_nodes) - set(a_nodes))
    if missing:
        walls.append(f"[hierarchy-changed] named nodes missing from the output: {missing}")
    for name in sorted(set(b_nodes) & set(a_nodes)):
        b, a = b_nodes[name], a_nodes[name]
        if b["parent"] != a["parent"] and not (b["parent"] or "").startswith("<unnamed"):
            walls.append(f"[hierarchy-changed] node {name!r} parent {b['parent']!r} -> {a['parent']!r}")
        if np.max(np.abs(np.asarray(b["world_matrix"]) - np.asarray(a["world_matrix"]))) > transform_eps:
            walls.append(f"[transform-changed] node {name!r} world matrix moved by more than {transform_eps}")
        if (b["skin"] is None) != (a["skin"] is None):
            walls.append(f"[skin-changed] node {name!r} {'lost' if a['skin'] is None else 'gained'} its skin")

    # ---- owner separation, materials, attribute families per node
    b_prims, a_prims = before["primitives_by_node"], after["primitives_by_node"]
    for label, primitives in (("input", b_prims), ("output", a_prims)):
        for name, rows in primitives.items():
            if name.startswith("<unnamed node") and rows:
                walls.append(f"[correspondence-unverified] {label} {name!r} carries {len(rows)} "
                             "primitive(s); unnamed owners cannot be joined across files by ordinal "
                             "or synthetic name, so owner/attribute/morph preservation is unverified")
    for name, rows in b_prims.items():
        if name.startswith("<unnamed node"):
            continue
        after_rows = a_prims.get(name)
        if not after_rows:
            if not rows:
                continue
            walls.append(f"[owner-merged] node {name!r} carried {len(rows)} primitive(s) and "
                         f"carries none in the output; its geometry went elsewhere or vanished")
            continue
        b_materials = sorted({r["material"] for r in rows} - {None})
        a_materials = sorted({r["material"] for r in after_rows} - {None})
        if b_materials != a_materials:
            walls.append(f"[material-assignment-changed] node {name!r} materials {b_materials} -> {a_materials}")
        if set(_signatures(r["texture_bindings"] for r in rows if r.get("texture_bindings"))) != \
                set(_signatures(r["texture_bindings"] for r in after_rows if r.get("texture_bindings"))):
            walls.append(f"[texture-binding-changed] node {name!r} primitive texture bindings changed")
        b_fam = {f for r in rows for f in r["families"]}
        a_fam = {f for r in after_rows for f in r["families"]}
        for family in sorted(b_fam - a_fam):
            tag = {"TEXCOORD": "uv-set-lost", "COLOR": "colour-lost", "JOINTS": "weights-lost",
                   "WEIGHTS": "weights-lost", "TANGENT": "attribute-lost", "NORMAL": "attribute-lost"
                   }.get(family, "attribute-lost")
            walls.append(f"[{tag}] node {name!r} lost every {family} attribute")
        b_sets = {k for r in rows for f in r["families"].values() for k in f}
        a_sets = {k for r in after_rows for f in r["families"].values() for k in f}
        for key in sorted(b_sets - a_sets):
            if key.startswith("TEXCOORD_") and "TEXCOORD" in a_fam:
                walls.append(f"[uv-set-lost] node {name!r} lost UV set {key}")
            if key.startswith("COLOR_") and "COLOR" in a_fam:
                walls.append(f"[colour-lost] node {name!r} lost colour set {key}")
        for r in after_rows:
            checks = r["attribute_checks"]
            if checks.get("normals_mean_unit_error", 0.0) > NORMAL_UNIT_TOLERANCE:
                walls.append(f"[normals-invalid] node {name!r} output normals are not unit "
                             f"(mean error {checks['normals_mean_unit_error']:.4f})")
            if checks.get("tangent_w_off_unit_fraction", 0.0) > 0:
                walls.append(f"[tangents-invalid] node {name!r} has tangents whose w is not +-1")
            if checks.get("weight_rows_not_normalised_fraction", 0.0) > 0:
                walls.append(f"[weights-invalid] node {name!r} has skin weight rows not summing to 1")
        # morph targets
        b_targets = [t for r in rows for t in r["targets"]]
        a_targets = [t for r in after_rows for t in r["targets"]]
        if len(b_targets) != len(a_targets) or \
                [t["name"] for t in b_targets] != [t["name"] for t in a_targets] or \
                [t["attributes"] for t in b_targets] != [t["attributes"] for t in a_targets]:
            walls.append(f"[morph-inventory-changed] node {name!r} targets "
                         f"{[(t['name'], t['attributes']) for t in b_targets]} -> "
                         f"{[(t['name'], t['attributes']) for t in a_targets]}")
        else:
            for bt, at in zip(b_targets, a_targets):
                for attr, stats in bt["delta"].items():
                    before_max = stats["max_abs"]
                    after_max = at["delta"].get(attr, {}).get("max_abs", 0.0)
                    if before_max > 0 and after_max < MORPH_COLLAPSE_FRACTION * before_max:
                        walls.append(f"[morph-deltas-collapsed] node {name!r} target {bt['name']!r} "
                                     f"{attr} max|delta| {before_max:.5f} -> {after_max:.5f}")
    extra_nodes = sorted(set(_named(a_prims)) - set(_named(b_prims)))
    extra_nodes = [n for n in extra_nodes if a_prims.get(n)]
    if extra_nodes:
        walls.append(f"[owner-merged] output carries geometry under new node(s) {extra_nodes}")

    # ---- skins
    def skin_key(s):
        return (s["joints"], s["skeleton"])
    b_skins = sorted(before["skins"], key=lambda s: (s["name"], s["joints"]))
    a_skins = sorted(after["skins"], key=lambda s: (s["name"], s["joints"]))
    if len(b_skins) != len(a_skins):
        walls.append(f"[skin-changed] {len(b_skins)} skin(s) before, {len(a_skins)} after")
    else:
        for b, a in zip(b_skins, a_skins):
            if skin_key(b) != skin_key(a):
                walls.append(f"[skin-changed] skin {b['name']!r} joints/skeleton {skin_key(b)} -> {skin_key(a)}")
            elif (b["inverse_bind_matrices"] is None) != (a["inverse_bind_matrices"] is None):
                walls.append(f"[skin-changed] skin {b['name']!r} inverse-bind matrices "
                             f"{'lost' if a['inverse_bind_matrices'] is None else 'appeared'}")
            elif b["inverse_bind_matrices"] is not None:
                diff = np.max(np.abs(np.asarray(b["inverse_bind_matrices"]) - np.asarray(a["inverse_bind_matrices"])))
                if diff > IBM_EPS:
                    walls.append(f"[skin-changed] skin {b['name']!r} inverse-bind matrices differ by {diff:.6f}")
    for name, rows in a_prims.items():
        for r in rows:
            joint_max = r["attribute_checks"].get("joint_index_max")
            if joint_max is not None and a_skins:
                node_skin = after["nodes"].get(name, {}).get("skin")
                if isinstance(node_skin, int) and 0 <= node_skin < len(after["skins"]) and \
                        joint_max >= len(after["skins"][node_skin]["joints"]):
                    walls.append(f"[weights-invalid] node {name!r} joint index {joint_max} exceeds "
                                 f"its skin's {len(after['skins'][node_skin]['joints'])} joints")

    # ---- animations
    def channels(rows):
        return sorted((a["name"], c["node"], c["path"]) for a in rows for c in a["channels"])
    if channels(before["animations"]) != channels(after["animations"]):
        walls.append(f"[animation-lost] channels {channels(before['animations'])} -> "
                     f"{channels(after['animations'])}")
    else:
        for b, a in zip(sorted(before["animations"], key=lambda x: x["name"]),
                        sorted(after["animations"], key=lambda x: x["name"])):
            for bc, ac in zip(b["channels"], a["channels"]):
                if bc["keyframes"] and ac["keyframes"] is not None and ac["keyframes"] < 2 <= bc["keyframes"]:
                    walls.append(f"[animation-lost] channel {bc['node']!r}/{bc['path']} collapsed to "
                                 f"{ac['keyframes']} keyframe(s)")

    # ---- metadata
    if before["asset"].get("copyright") and before["asset"].get("copyright") != after["asset"].get("copyright"):
        walls.append("[metadata-lost] asset.copyright changed or was dropped")
    if extras_expected_kept:
        if before["asset"]["extras_keys"] != after["asset"]["extras_keys"]:
            walls.append(f"[metadata-lost] asset extras {before['asset']['extras_keys']} -> "
                         f"{after['asset']['extras_keys']}")
        for name in sorted(set(b_nodes) & set(a_nodes)):
            if b_nodes[name]["extras_keys"] != a_nodes[name]["extras_keys"]:
                walls.append(f"[metadata-lost] node {name!r} extras {b_nodes[name]['extras_keys']} -> "
                             f"{a_nodes[name]['extras_keys']}")
    return walls


def expected_losses(before: dict, *, extras_expected_kept: bool = False) -> list[str]:
    """What the run is EXPECTED to drop under its settings, stated so a
    reader does not mistake a documented drop for a silent one."""
    notes = []
    if not extras_expected_kept:
        keys = before["asset"]["extras_keys"] or any(n["extras_keys"] for n in before["nodes"].values())
        if keys:
            notes.append("extras are dropped by gltfpack unless -ke is passed; this run does not "
                         "pass -ke, so their loss is expected and is not a wall")
    return notes


__all__ = ["GltfCheckRefused", "compare", "expected_losses", "inventory", "inventory_digest",
           "load_document", "read_accessor"]
