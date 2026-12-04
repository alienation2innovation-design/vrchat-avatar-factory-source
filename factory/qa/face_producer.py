"""Relay complete-face producer core (GAP-3, Option B): PURE NUMPY, HOST ONLY, no application is launched here.

RULING (Codex binding technical ruling, TOOLS-PLAN section 2): `Relay_Body` is built from the EXACT Codex-reviewed interface mesh (hash in
contracts/assembly/relay-face-assembly.json#interface_inputs).  The two accepted REGION_ONLY packets are SPLICED into it through their
packet-to-interface index maps (npz `vertex_index_map`).  Every vertex, face, UV, normal, shape-key delta and material outside the declared
editable windows is preserved BIT FOR BIT.  The interface is a DERIVATIVE TOPOLOGY CARRIER: the Meshy source path + sha256 stays the binding
appearance/construction source and is carried in the result; the interface is never an independent appearance authority (a call that offers the
interface as the source is refused).  The result is COMPLETE_ASSEMBLY_REVIEW_REQUIRED and is NEVER VERIFIED_COMPLETE_BASELINE; this module records
nothing, certifies nothing and promotes nothing.

SOURCE RECONSTRUCTION (Codex ruling: no normals-only repair; docs/afgen/relay-baseline/RECONSTRUCTION-LANE.md).  After the splice, `_reconstruct` restores the carrier's interface-material
groups from the approved Meshy source with hit evidence: positions KEPT (measured distance recorded), normals from the source barycentrics outside the packet windows, base colour / alpha,
metallic-roughness, normal map, emission and the material images baked into the interface's own atlas, material assignment unchanged; packet-native groups and eyes untouched.  Any unresolved
exterior miss refuses and writes nothing.  It lazily imports `factory.qa.face_carrier_bake` (numpy + PIL).

Imports only the stdlib, numpy and `factory.qa.face_assembly` (itself stdlib + numpy; jsonschema is only loaded lazily by `validate`, never here) at module level; the reconstruction adds PIL
lazily, so the splice core stays importable without it.

PACKET FILE LOOKUP (mirrors tools/relay_eye_author.py + factory/dcc/relay_eye_author_export.py exactly).  Given the packet GLB path P, D = P.parent:
    P                        the packet GLB: node `Relay_RegionWindow` (face window, primitives with extras.group, shared POSITION/NORMAL/TEXCOORD_0 accessors,
                             optional morph targets = Blink frames) + ONE eyeball node (`Relay_LeftEye` or `Relay_RightEye`); asset.extras.region_packet marker
    D/region-packet.json     the sidecar (region-packet/1 + candidate_sha256 = sha256(P) + candidate_file = P.name + the final result_kind)
    D/relay-eye-author.npz   `vertex_index_map` (packet vertex -> index in the working mesh whose first N rows ARE the interface) and `rest_positions`
    D/eye-author.json        the run report; `glb.sha256`, `glb.npz_sha256` and `glb.vertices` BIND the packet and its index map (the npz hash is recorded
                             nowhere else: not in the GLB, not in the sidecar)
A map entry >= N (N = interface vertex count) is a vertex the packet ADDED; ids >= N are packet-local (left and right numbering are unrelated).

EXPLICIT DECLARATIONS (docs/afgen/relay-baseline/PACKET-FORMAT.md, packet_format `region-packet-index/1`).  The producer NEVER derives a splice window.  The npz
also carries `n_interface`, `window_vertex_ids`, `replaced_interface_faces` (ids in the interface's canonical face order: primitives in glTF order, triangles in
file order) and `boundary_directed_edges`; the sidecar AND the GLB marker carry product, lineage, control_set_hash, source_sha256, interface_sha256,
`index_map_sha256` (a CONTENT hash over those arrays, see `index_map_content_sha256`) and the live registration identity (`registration_id`).  A packet that lacks
any of them, or whose arrays hash differently from the sidecar, is refused.  The exporter may CHOOSE the window however it likes (centroid radius today); what it
records is explicit lists, and the producer only verifies them and splices through them.

SPLICE RULES (all enforced, each refusal named):
  window vertices W_s = packet vertices mapped to existing interface vertices (< N).  Replaced interface faces F_s = interface faces whose three vertices are all in W_s.
  The packet's faces (mapped to interface ids) replace F_s; the DIRECTED BOUNDARY of the packet must equal the directed boundary of F_s (watertight seam, no hole).
  Any W_s vertex still used by a preserved face (the seam) must be bit-identical (position, normal, uv, shape-key deltas) to the interface.
  Windows of the two packets must not overlap.  Interface faces/vertices outside the windows are copied verbatim (vertex ids are stable; ids of window vertices
  that lose all faces stay in the array as unreferenced vertices, counted in `orphan_vertices`).
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from factory.qa import face_assembly as FA

ASSEMBLY_CONTRACT = "contracts/assembly/relay-face-assembly.json"
SIDECAR_NAME = "region-packet.json"
INDEX_MAP_NAME = "relay-eye-author.npz"
REPORT_NAME = "eye-author.json"
CANDIDATE_NAME = "candidate.glb"
FACE_NODE = "Relay_Body"
WINDOW_NODE = "Relay_RegionWindow"
EYE_NODE = {"left": "Relay_LeftEye", "right": "Relay_RightEye"}
SIDES = ("left", "right")
PACKET_FORMAT = "region-packet-index/1"
REGISTRATION_ROLE = "budget_to_source_registration"
REGISTRATION_RECORD = "contracts/assembly/relay-registration.json"      # optional ratified record; when present every packet's registration_id must equal its id
DECLARATION_ARRAYS = ("vertex_index_map", "window_vertex_ids", "replaced_interface_faces", "boundary_directed_edges", "n_interface")
PRODUCER_FIELDS = ("packet_format", "product", "lineage", "control_set_hash", "source_sha256", "interface_sha256", "index_map_sha256", "index_map_file", "registration_id", "registration")
OPTIONAL_DECLARATIONS = ("vertex_uv_set",)      # required when (and only when) the interface carries one TEXCOORD_0 accessor per primitive
NATIVE_GROUPS = ("collar", "shell")             # packet groups with no interface counterpart: new primitives whose UV is the packet's own
APERTURE_GROUPS = ("collar",)           # the faces that line the cut opening; an eye whose packet has none has an EMPTY aperture
RESULT_KIND = "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
GENERATOR = "relay face_producer (COMPLETE_ASSEMBLY_REVIEW_REQUIRED; derivative topology carrier; not a verified baseline)"
_COMP = {5126: np.dtype("<f4"), 5125: np.dtype("<u4"), 5123: np.dtype("<u2"), 5121: np.dtype("u1")}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_HEX = set("0123456789abcdef")


class ProducerRefused(Exception):
    """The producer refused; nothing was written (or the partial output was removed)."""


# ------------------------------------------------------------------ small helpers
def _sha_bytes(b) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sha(s) -> bool:
    return isinstance(s, str) and len(s) == 64 and set(s) <= _HEX


def _bits(a):
    a = np.ascontiguousarray(a)
    if a.size == 0:                  # nothing to compare (a primitive with no seam vertices): equal-shaped empties are identical
        return np.zeros((len(a) if a.ndim else 0, 0), np.uint8)
    return a.view(np.uint8).reshape(len(a), -1) if a.ndim else a.view(np.uint8)


def _same_bits(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(_bits(a), _bits(b)))


def _fail(problems):
    if problems:
        raise ProducerRefused("; ".join(problems))


# ------------------------------------------------------------------ explicit index-map declaration and registration identity (shared with the exporter)
def _canon_ids(a, cols=1):
    return np.ascontiguousarray(np.asarray(a).astype("<i8").reshape(-1, cols))


def index_map_content_sha256(vertex_index_map, window_vertex_ids, replaced_interface_faces, boundary_directed_edges, n_interface, vertex_uv_set=None) -> str:
    """The identity of a packet's index map: sha256 over the canonical little-endian int64 bytes of the packet-to-interface vertex map AND the explicit replaced
    face / window vertex / boundary declarations (each framed by its name and shape), plus the interface vertex count.  Independent of npz compression.
    `vertex_uv_set` (optional; PACKET-FORMAT.md "real interface layout") is framed like the others BEFORE n_interface when given; omitted, the hash is exactly the original one."""
    h = hashlib.sha256(b"af-region-index-map/1\n")
    for name, a, cols in (("vertex_index_map", vertex_index_map, 1), ("window_vertex_ids", window_vertex_ids, 1), ("replaced_interface_faces", replaced_interface_faces, 1),
                          ("boundary_directed_edges", boundary_directed_edges, 2)):
        c = _canon_ids(a, cols)
        h.update(f"{name}:{c.shape[0]}x{c.shape[1]}\n".encode())
        h.update(c.tobytes())
    if vertex_uv_set is not None:
        c = _canon_ids(vertex_uv_set, 1)
        h.update(f"vertex_uv_set:{c.shape[0]}x{c.shape[1]}\n".encode())
        h.update(c.tobytes())
    h.update(f"n_interface:{int(n_interface)}\n".encode())
    return h.hexdigest()


def registration_identity(matrix, *, source_sha256, target_sha256, role=REGISTRATION_ROLE) -> str:
    """The stable identity of a budget<->source registration: sha256 over the 16 float64 bytes of the 4x4 target_to_source matrix (row-major, little endian), the
    file's ROLE and the source and target hashes the matrix registers.  The file's path and its own file hash are evidence, not identity, so a copy of the same
    transform has the same identity and a different transform (or another source/target pair) never does."""
    try:
        m = np.asarray(matrix, dtype="<f8")
    except (ValueError, TypeError) as exc:
        raise ProducerRefused(f"a registration matrix must be numeric: {exc}") from exc
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.array_equal(m[3], [0.0, 0.0, 0.0, 1.0]):
        raise ProducerRefused("a registration matrix must be a finite 4x4 with the bottom row 0 0 0 1")
    if not (_is_sha(source_sha256) and _is_sha(target_sha256)):
        raise ProducerRefused("a registration identity needs the source and target sha256")
    return hashlib.sha256(b"af-registration-id/1\n" + str(role).encode() + b"\n" + source_sha256.encode() + b"\n" + target_sha256.encode() + b"\n" + m.tobytes()).hexdigest()


def registration_problems(reg, *, source_sha256=None) -> list:
    """Problems with a registration object {registration_id, role, source_sha256, target_sha256, target_to_source_gltf}: the id is RECOMPUTED from the matrix."""
    if not isinstance(reg, dict) or not reg:
        return ["no registration object"]
    try:
        got = registration_identity(reg.get("target_to_source_gltf"), source_sha256=reg.get("source_sha256"), target_sha256=reg.get("target_sha256"), role=reg.get("role"))
    except ProducerRefused as exc:
        return [f"registration is unusable: {exc}"]
    out = []
    if reg.get("role") != REGISTRATION_ROLE:
        out.append(f"registration role is {reg.get('role')!r}, not {REGISTRATION_ROLE!r}")
    if reg.get("registration_id") != got:
        out.append("registration_id is not the hash of the transform bytes it carries")
    if source_sha256 is not None and reg.get("source_sha256") != source_sha256:
        out.append("the registration registers another source")
    return out


def directed_boundary_edges(tris) -> np.ndarray:
    """(E,2) int64: the directed edges of a triangle set that have no opposite edge in the set, sorted lexicographically (the canonical boundary declaration)."""
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(tris):
        return np.zeros((0, 2), np.int64)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    m = int(e.max()) + 1
    fw, bw = e[:, 0] * m + e[:, 1], e[:, 1] * m + e[:, 0]
    u = np.unique(fw[~np.isin(fw, bw)])
    return np.stack([u // m, u % m], 1).astype(np.int64)


# ------------------------------------------------------------------ GLB reading
class _Glb:
    def __init__(self, path):
        self.path = Path(path)
        b = self.path.read_bytes()
        if len(b) < 20 or b[:4] != b"glTF":
            raise ProducerRefused(f"{path}: not a GLB")
        self.sha256 = _sha_bytes(b)
        off, js, binc = 12, None, b""
        while off + 8 <= len(b):
            n, typ = struct.unpack_from("<II", b, off)
            body = b[off + 8: off + 8 + n]
            if typ == 0x4E4F534A and js is None:
                try:
                    js = json.loads(body.decode("utf-8"))
                except ValueError as exc:
                    raise ProducerRefused(f"{path}: unreadable JSON chunk") from exc
            elif typ == 0x004E4942 and not binc:
                binc = bytes(body)
            off += 8 + n
        if not isinstance(js, dict):
            raise ProducerRefused(f"{path}: no JSON chunk")
        self.js, self.bin = js, binc
        self.extras = (js.get("asset") or {}).get("extras") or {}
        self.images = []
        for im in js.get("images", []):
            if "bufferView" not in im:
                raise ProducerRefused(f"{path}: external/data-URI images are not supported")
            bv = js["bufferViews"][im["bufferView"]]
            o = bv.get("byteOffset", 0)
            self.images.append((bytes(binc[o:o + bv["byteLength"]]), im.get("mimeType", "image/png")))

    def accessor(self, i) -> np.ndarray:
        a = self.js["accessors"][i]
        if "sparse" in a or "bufferView" not in a:
            raise ProducerRefused(f"{self.path}: sparse/empty accessors are not supported")
        bv = self.js["bufferViews"][a["bufferView"]]
        dt = _COMP.get(a["componentType"])
        if dt is None:
            raise ProducerRefused(f"{self.path}: unsupported componentType {a['componentType']}")
        n = _NCOMP[a["type"]]
        base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * n
        raw = np.frombuffer(self.bin, np.uint8, count=a["count"] * stride, offset=base).reshape(a["count"], stride)
        out = raw[:, : dt.itemsize * n].copy().view(dt).reshape(a["count"], n)
        return out if n > 1 else out.reshape(-1)

    def material_name(self, prim):
        mi = prim.get("material")
        if mi is None or mi >= len(self.js.get("materials", [])):
            raise ProducerRefused(f"{self.path}: a primitive has no material")
        name = self.js["materials"][mi].get("name")
        if not name:
            raise ProducerRefused(f"{self.path}: material {mi} has no name (identity is by name)")
        return name

    def canon_material(self, mi) -> dict:
        """The material with texture references replaced by image bytes hash + sampler, so equality is by content, not by index."""
        def res(o):
            if isinstance(o, dict):
                if isinstance(o.get("index"), int) and "$image_sha256" not in o:
                    tex = self.js["textures"][o["index"]]
                    data, mime = self.images[tex["source"]]
                    samp = self.js.get("samplers", [])[tex["sampler"]] if "sampler" in tex else None
                    d = {k: v for k, v in o.items() if k != "index"}
                    d.update({"$image_sha256": _sha_bytes(data), "$mime": mime, "$sampler": samp})
                    return d
                return {k: res(v) for k, v in o.items()}
            if isinstance(o, list):
                return [res(v) for v in o]
            return o
        return res(self.js["materials"][mi])

    def blob(self, sha):
        for data, mime in self.images:
            if _sha_bytes(data) == sha:
                return data, mime
        raise ProducerRefused(f"{self.path}: image {sha[:12]} is missing")

    def mesh_nodes(self):
        return [n for n in self.js.get("nodes", []) if "mesh" in n]

    def face(self, node) -> dict:
        mesh = self.js["meshes"][node["mesh"]]
        prims = mesh["primitives"]
        if not prims:
            raise ProducerRefused(f"{self.path}: mesh {mesh.get('name')} has no primitives")
        at0 = prims[0]["attributes"]

        def shared_attrs(a):                         # everything but TEXCOORD_0 must be one shared vertex array; TEXCOORD_0 may be one accessor PER primitive
            return {k: v for k, v in a.items() if k != "TEXCOORD_0"}
        for p in prims:
            if shared_attrs(p["attributes"]) != shared_attrs(at0) or p.get("targets") != prims[0].get("targets") or p.get("mode", 4) != 4:
                raise ProducerRefused(f"{self.path}: face primitives must share one vertex array/targets (TEXCOORD_0 aside) and be triangle lists")
        for need in ("POSITION", "NORMAL"):
            if need not in at0:
                raise ProducerRefused(f"{self.path}: the face mesh has no {need}")
        if any("TEXCOORD_0" not in p["attributes"] for p in prims):
            raise ProducerRefused(f"{self.path}: the face mesh has no TEXCOORD_0 (every primitive needs one)")
        pos = self.accessor(at0["POSITION"])
        if pos.dtype != np.dtype("<f4") or not np.isfinite(pos).all():
            raise ProducerRefused(f"{self.path}: positions must be finite float32")
        nrm = self.accessor(at0["NORMAL"])
        uv_acc = [p["attributes"]["TEXCOORD_0"] for p in prims]
        cache = {}
        uv_sets = [cache[a] if a in cache else cache.setdefault(a, self.accessor(a)) for a in uv_acc]
        uv = uv_sets[0]
        uv_layout = "shared" if len(set(uv_acc)) == 1 else "per_primitive"
        if len(nrm) != len(pos) or any(len(u) != len(pos) or u.ndim != 2 or u.shape[1] != 2 for u in uv_sets):
            raise ProducerRefused(f"{self.path}: attribute counts differ")
        deltas = [self.accessor(t["POSITION"]) for t in prims[0].get("targets", [])]
        names = list((mesh.get("extras") or {}).get("targetNames", [f"target_{i}" for i in range(len(deltas))]))
        if len(names) != len(deltas) or any(len(d) != len(pos) for d in deltas):
            raise ProducerRefused(f"{self.path}: morph targets are inconsistent")
        groups = []
        for i, p in enumerate(prims):
            tris = self.accessor(p["indices"]).astype(np.int64).reshape(-1, 3)
            if len(tris) and (tris.min() < 0 or tris.max() >= len(pos)):
                raise ProducerRefused(f"{self.path}: a face index is out of range")
            groups.append(((p.get("extras") or {}).get("group", f"primitive_{i}"), tris, self.material_name(p), p["material"]))
        if len({g[0] for g in groups}) != len(groups):
            raise ProducerRefused(f"{self.path}: duplicate face group names")
        return {"name": node.get("name"), "pos": pos, "nrm": nrm, "uv": uv, "uv_sets": uv_sets, "uv_layout": uv_layout, "deltas": deltas, "target_names": names, "groups": groups}

    def eye(self, node) -> dict:
        prim = self.js["meshes"][node["mesh"]]["primitives"][0]
        at = prim["attributes"]
        e = {"name": node.get("name"), "translation": [float(x) for x in node.get("translation", [0, 0, 0])], "extras": node.get("extras") or {},
             "pos": self.accessor(at["POSITION"]), "nrm": self.accessor(at["NORMAL"]) if "NORMAL" in at else None,
             "uv": self.accessor(at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None,
             "tris": self.accessor(prim["indices"]).astype(np.int64).reshape(-1, 3), "material": self.material_name(prim), "mat_index": prim["material"]}
        return e


# ------------------------------------------------------------------ GLB writing
class _Book:
    """Interns images/samplers/textures/materials (by content) for the candidate."""

    def __init__(self):
        self.blobs, self.samplers, self.textures, self.materials, self.mat_by_name, self.mat_canon = {}, [], [], [], {}, {}
        self.images = []    # list of sha

    def _intern(self, o, src: _Glb):
        if isinstance(o, dict):
            if "$image_sha256" in o:
                sha = o["$image_sha256"]
                if sha not in self.blobs:
                    self.blobs[sha] = src.blob(sha)
                    self.images.append(sha)
                tex = {"source": self.images.index(sha)}
                if o.get("$sampler") is not None:
                    if o["$sampler"] not in self.samplers:
                        self.samplers.append(o["$sampler"])
                    tex["sampler"] = self.samplers.index(o["$sampler"])
                if tex not in self.textures:
                    self.textures.append(tex)
                d = {k: v for k, v in o.items() if not k.startswith("$")}
                d["index"] = self.textures.index(tex)
                return d
            return {k: self._intern(v, src) for k, v in o.items()}
        if isinstance(o, list):
            return [self._intern(v, src) for v in o]
        return o

    def add(self, name, canon, src: _Glb) -> int:
        if name in self.mat_by_name:
            return self.mat_by_name[name]
        self.materials.append(self._intern(canon, src))
        self.mat_by_name[name] = len(self.materials) - 1
        self.mat_canon[name] = canon
        return self.mat_by_name[name]


def _pad(b, fill=b"\x00"):
    return b + fill * (-len(b) % 4)


def _write_glb(path, body, eyes, book: _Book, extras) -> None:
    chunks, views, accs = [], [], []

    def add(data, target=None):
        off = sum(len(c) for c in chunks)
        chunks.append(_pad(bytes(data)))
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def acc(arr, comp, typ, target, minmax=False):
        a = {"bufferView": add(arr.tobytes(), target), "componentType": comp, "count": int(len(arr)), "type": typ}
        if minmax:
            a["min"], a["max"] = [float(x) for x in arr.min(0)], [float(x) for x in arr.max(0)]
        accs.append(a)
        return len(accs) - 1

    def f32(arr, typ, minmax=False):
        return acc(np.ascontiguousarray(arr, np.float32), 5126, typ, 34962, minmax)

    def idx(tris):
        a = np.ascontiguousarray(tris, np.uint32).ravel()
        accs.append({"bufferView": add(a.tobytes(), 34963), "componentType": 5125, "count": int(len(a)), "type": "SCALAR", "min": [int(a.min())], "max": [int(a.max())]})
        return len(accs) - 1

    images = []
    for sha in book.images:
        data, mime = book.blobs[sha]
        images.append({"bufferView": add(data), "mimeType": mime})
    a_pos, a_nrm, a_uv = f32(body["pos"], "VEC3", True), f32(body["nrm"], "VEC3"), f32(body["uv"], "VEC2")
    targets = [{"POSITION": f32(d, "VEC3", True)} for d in body["deltas"]]
    prims = [{"attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv if guv is None else f32(guv, "VEC2")}, "indices": idx(t), "material": book.mat_by_name[m], "mode": 4,
              "targets": targets, "extras": {"group": g}} for g, t, m, guv in body["groups"]]       # guv: this primitive's OWN TEXCOORD_0 (real interface layout) or None = the shared one
    mesh0 = {"name": FACE_NODE, "primitives": prims, "weights": [0.0] * len(targets), "extras": {"targetNames": list(body["target_names"])}}
    if not targets:
        for p in prims:
            p.pop("targets")
        mesh0.pop("weights")
    meshes, nodes = [mesh0], [{"name": FACE_NODE, "mesh": 0}]
    for k, e in enumerate(eyes):
        at = {"POSITION": f32(e["pos"], "VEC3", True)}
        if e["nrm"] is not None:
            at["NORMAL"] = f32(e["nrm"], "VEC3")
        if e["uv"] is not None:
            at["TEXCOORD_0"] = f32(e["uv"], "VEC2")
        meshes.append({"name": e["name"], "primitives": [{"attributes": at, "indices": idx(e["tris"]), "material": book.mat_by_name[e["material"]], "mode": 4}]})
        nodes.append({"name": e["name"], "mesh": k + 1, "translation": e["translation"], "extras": e["extras"]})
    doc = {"asset": {"version": "2.0", "generator": GENERATOR, "extras": extras}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
           "materials": book.materials, "images": images, "textures": book.textures, "samplers": book.samplers or [{"magFilter": 9729, "minFilter": 9987}],
           "bufferViews": views, "accessors": accs, "buffers": [{"byteLength": sum(len(c) for c in chunks)}]}
    exts = sorted({k for m in book.materials for k in (m.get("extensions") or {})})
    if exts:
        doc["extensionsUsed"] = exts
    if not images:
        doc.pop("images")
    if not book.textures:
        doc.pop("textures")
    js = _pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    bin_ = b"".join(chunks)
    out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(bin_)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(bin_), b"BIN\x00") + bin_
    Path(path).write_bytes(out)


# ------------------------------------------------------------------ packet loading and checks
def interface_faces(glb) -> tuple:
    """(group names, T_if (F,3) int64, G_if (F,) group index, vertex count N) in the interface's canonical face order: primitives in glTF order, triangles in file order.
    TOPOLOGY ONLY: it needs one shared POSITION accessor and triangle-list primitives, nothing about normals/UVs/materials, so it also reads an interface whose primitives
    carry their own TEXCOORD_0 (the real repaired-working-mesh.glb does)."""
    g = glb if isinstance(glb, _Glb) else _Glb(glb)
    nodes = g.mesh_nodes()
    if len(nodes) != 1:
        raise ProducerRefused(f"the interface must contain exactly one mesh node (found {len(nodes)})")
    prims = g.js["meshes"][nodes[0]["mesh"]]["primitives"]
    if not prims or any(p["attributes"].get("POSITION") != prims[0]["attributes"].get("POSITION") or p.get("mode", 4) != 4 for p in prims):
        raise ProducerRefused(f"{g.path}: interface primitives must share one POSITION accessor and be triangle lists")
    n = int(g.js["accessors"][prims[0]["attributes"]["POSITION"]]["count"])
    names, tris = [], []
    for i, p in enumerate(prims):
        t = g.accessor(p["indices"]).astype(np.int64).reshape(-1, 3)
        if len(t) and (t.min() < 0 or t.max() >= n):
            raise ProducerRefused(f"{g.path}: a face index is out of range")
        names.append((p.get("extras") or {}).get("group", f"primitive_{i}"))
        tris.append(t)
    T = np.concatenate(tris)
    G = np.concatenate([np.full(len(t), i, np.int64) for i, t in enumerate(tris)])
    return names, T, G, n


def _load_packet(side, glb_path, *, source_sha, interface_sha, product, lineage, control_set_hash, synthetic_control) -> dict:
    p = Path(glb_path)
    problems = []
    tag = f"{side} packet"
    if not p.is_file():
        raise ProducerRefused(f"{tag}: {p} is not a file")
    glb = _Glb(p)
    D = p.parent
    # --- sidecar and marker (REGION_ONLY, not certifiable, final result)
    sc_path = D / SIDECAR_NAME
    if not sc_path.is_file():
        raise ProducerRefused(f"{tag}: no {SIDECAR_NAME} beside the packet")
    try:
        side_doc = json.loads(sc_path.read_text("utf-8"))
    except ValueError as exc:
        raise ProducerRefused(f"{tag}: unreadable sidecar") from exc
    marker = glb.extras.get("region_packet")
    for label, doc in (("GLB marker", marker), ("sidecar", side_doc)):
        if not isinstance(doc, dict) or doc.get("packet_kind") != "REGION_ONLY":
            problems.append(f"{tag}: the {label} is missing or is not REGION_ONLY (a packet must carry the REGION_ONLY marker)")
        elif doc.get("certifiable") is not False:
            problems.append(f"{tag}: the {label} is marked certifiable ({doc.get('certifiable')!r}); a region packet is never certifiable")
    _fail(problems)
    if marker.get("authored_sides") != side_doc.get("authored_sides"):
        problems.append(f"{tag}: GLB marker and sidecar disagree on authored_sides")
    if side_doc.get("authored_sides") != [side]:
        problems.append(f"{tag}: authored_sides is {side_doc.get('authored_sides')!r}, not [{side!r}] (side/authored_sides mismatch)")
    if side_doc.get("result_kind") != "FOCUSED_DIAGNOSTIC_PASS":
        problems.append(f"{tag}: sidecar result_kind is {side_doc.get('result_kind')!r}, not FOCUSED_DIAGNOSTIC_PASS")
    if side_doc.get("candidate_sha256") != glb.sha256:
        problems.append(f"{tag}: sidecar candidate_sha256 is not the packet bytes' sha256")
    if side_doc.get("candidate_file") not in (None, p.name):
        problems.append(f"{tag}: sidecar names another file ({side_doc.get('candidate_file')})")
    if side_doc.get("source_sha256") != source_sha or marker.get("source_sha256") != source_sha:
        problems.append(f"{tag}: packet source_sha256 {str(side_doc.get('source_sha256'))[:12]} differs from the source file {source_sha[:12]}")
    for label, doc in (("sidecar", side_doc), ("GLB marker", marker)):          # the explicit producer-eligibility fields: every one is REQUIRED, in both places
        lacking = [k for k in PRODUCER_FIELDS if k not in doc]
        if lacking:
            problems.append(f"{tag}: the {label} lacks {', '.join(lacking)} (packet_format {PACKET_FORMAT} fields are required for a producer-eligible packet)")
    for key, want in (("packet_format", PACKET_FORMAT), ("product", product), ("lineage", lineage), ("control_set_hash", control_set_hash), ("interface_sha256", interface_sha),
                      ("index_map_file", INDEX_MAP_NAME)):
        for label, doc in (("sidecar", side_doc), ("GLB marker", marker)):
            if key in doc and doc[key] != want:
                what = {"control_set_hash": "another control set", "interface_sha256": "another interface (foreign interface)"}.get(key, f"another {key}")
                problems.append(f"{tag}: {label} {key} is {str(doc[key])[:24]!r}, not {str(want)[:24]!r} ({what})")
    for key in ("index_map_sha256", "registration_id"):
        if key in side_doc and key in marker and side_doc[key] != marker[key]:
            problems.append(f"{tag}: GLB marker and sidecar disagree on {key}")
    if isinstance(side_doc.get("registration"), dict) and side_doc["registration"].get("registration_id") != side_doc.get("registration_id"):
        problems.append(f"{tag}: sidecar registration object and registration_id disagree")
    if side_doc.get("synthetic_control") and not synthetic_control:
        problems.append(f"{tag}: a synthetic packet cannot feed a non-synthetic production")
    # --- nodes: one window node, exactly the side's eye, never a whole face
    names = [n.get("name") for n in glb.js.get("nodes", [])]
    if FACE_NODE in names:
        problems.append(f"{tag}: contains {FACE_NODE} (a region packet is a window, not a face)")
    if names.count(WINDOW_NODE) != 1:
        problems.append(f"{tag}: needs exactly one {WINDOW_NODE} node (found {names.count(WINDOW_NODE)})")
    other = EYE_NODE["right" if side == "left" else "left"]
    if other in names:
        problems.append(f"{tag}: contains the other side's {other}")
    if names.count(EYE_NODE[side]) != 1:
        problems.append(f"{tag}: needs exactly one {EYE_NODE[side]} (missing or duplicated eye object; found {names.count(EYE_NODE[side])})")
    _fail(problems)
    wnode = next(n for n in glb.js["nodes"] if n.get("name") == WINDOW_NODE)
    enode = next(n for n in glb.js["nodes"] if n.get("name") == EYE_NODE[side])
    if "mesh" not in wnode or "mesh" not in enode:
        raise ProducerRefused(f"{tag}: the window or eye node has no mesh")
    face, eye = glb.face(wnode), glb.eye(enode)
    if face["uv_layout"] != "shared":
        raise ProducerRefused(f"{tag}: a packet carries ONE TEXCOORD_0 accessor shared by its primitives (found one per primitive); the per-primitive UV of the interface is "
                              "carried only through the declared vertex_uv_set")
    if not len(eye["tris"]) or not len(eye["pos"]):
        problems.append(f"{tag}: {EYE_NODE[side]} has no geometry")
    # --- empty aperture
    for g in APERTURE_GROUPS:
        n = sum(len(t) for name, t, _m, _i in face["groups"] if name == g)
        if n == 0:
            problems.append(f"{tag}: empty aperture - {EYE_NODE[side]} has zero opening faces (group {g!r} is empty or absent)")
    # --- index map: bound by the run report's recorded hash and vertex count
    npz_path, rep_path = D / INDEX_MAP_NAME, D / REPORT_NAME
    if not npz_path.is_file() or not rep_path.is_file():
        raise ProducerRefused(f"{tag}: needs {INDEX_MAP_NAME} and {REPORT_NAME} beside the packet (the report is the only record of the index map's hash)")
    try:
        rep = json.loads(rep_path.read_text("utf-8"))["glb"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ProducerRefused(f"{tag}: {REPORT_NAME} has no glb section") from exc
    npz_sha = _sha_file(npz_path)
    if rep.get("npz_sha256") != npz_sha:
        problems.append(f"{tag}: index map hash mismatch (npz {npz_sha[:12]}, report {str(rep.get('npz_sha256'))[:12]})")
    if rep.get("sha256") not in (None, glb.sha256):
        problems.append(f"{tag}: the run report binds other packet bytes")
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            vmap = np.asarray(z["vertex_index_map"])
            rest = np.asarray(z["rest_positions"]) if "rest_positions" in z.files else None
            absent = [k for k in DECLARATION_ARRAYS if k not in z.files]
            decl = {k: np.asarray(z[k]) for k in DECLARATION_ARRAYS if k in z.files}
            uv_set = np.asarray(z["vertex_uv_set"]) if "vertex_uv_set" in z.files else None
    except (ValueError, KeyError, OSError) as exc:
        raise ProducerRefused(f"{tag}: the index map is unreadable or has no vertex_index_map ({exc})") from exc
    if absent:
        problems.append(f"{tag}: the index map lacks the explicit declaration(s) {', '.join(absent)} (a window is declared by the packet, never derived by the producer)")
    nv = len(face["pos"])
    if vmap.ndim != 1 or vmap.dtype.kind not in "iu" or len(vmap) != nv or (rep.get("vertices") is not None and int(rep["vertices"]) != len(vmap)):
        problems.append(f"{tag}: index map size mismatch (map {vmap.shape} {vmap.dtype}, packet vertices {nv}, report {rep.get('vertices')})")
    else:
        vmap = vmap.astype(np.int64)
        if uv_set is not None and (uv_set.ndim != 1 or uv_set.dtype.kind not in "iu" or len(uv_set) != nv or (len(uv_set) and uv_set.min() < -1)):
            problems.append(f"{tag}: vertex_uv_set must be one integer per packet vertex, -1 or an interface primitive index ({uv_set.dtype} {uv_set.shape})")
            uv_set = None
        elif uv_set is not None:
            uv_set = uv_set.astype(np.int64)
        if vmap.min() < 0 or len(np.unique(vmap)) != len(vmap):
            problems.append(f"{tag}: index map has negative or duplicate entries")
        if rest is not None and not _same_bits(rest.astype(np.float32), face["pos"]):
            problems.append(f"{tag}: npz rest_positions are not the packet GLB's positions")
    if not absent and not problems:
        shapes = {"window_vertex_ids": (1,), "replaced_interface_faces": (1,), "boundary_directed_edges": (2, 2), "n_interface": ()}
        for k, nd in shapes.items():
            a = decl[k]
            if a.dtype.kind not in "iu" or (k == "boundary_directed_edges" and (a.ndim != 2 or a.shape[1] != 2)) or (k in ("window_vertex_ids", "replaced_interface_faces") and a.ndim != 1) \
                    or (k == "n_interface" and a.ndim != 0):
                problems.append(f"{tag}: declaration {k} has the wrong type or shape ({a.dtype} {a.shape})")
        if not problems:
            decl = {k: (int(v) if k == "n_interface" else v.astype(np.int64)) for k, v in decl.items() if k != "vertex_index_map"}
            want = index_map_content_sha256(vmap, decl["window_vertex_ids"], decl["replaced_interface_faces"], decl["boundary_directed_edges"], decl["n_interface"], uv_set)
            for label, doc in (("sidecar", side_doc), ("GLB marker", marker)):
                if doc.get("index_map_sha256") != want:
                    problems.append(f"{tag}: stale or foreign index map - the {label} index_map_sha256 {str(doc.get('index_map_sha256'))[:12]} is not the content hash {want[:12]} "
                                    "of the index map and declarations beside the packet")
    _fail(problems)
    reg = side_doc.get("registration")
    why = registration_problems(reg, source_sha256=source_sha)
    if why:
        problems += [f"{tag}: {m}" for m in why]
    elif reg.get("registration_id") != side_doc.get("registration_id") or marker.get("registration_id") != side_doc.get("registration_id"):
        problems.append(f"{tag}: registration identity disagrees between the registration object, the sidecar and the GLB marker")
    _fail(problems)
    return {"side": side, "path": str(p), "sha256": glb.sha256, "glb": glb, "face": face, "eye": eye, "map": vmap, "uv_set": uv_set, "map_path": str(npz_path), "map_sha256": npz_sha,
            "content_sha256": want, "decl": decl, "sidecar": side_doc, "registration": reg, "scope_declared": {"product": True, "lineage": True}}


def _directed_boundary(tris, k):
    if not len(tris):
        return np.zeros(0, np.int64)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    fw = e[:, 0] * k + e[:, 1]
    bw = e[:, 1] * k + e[:, 0]
    return np.unique(fw[~np.isin(fw, bw)])


def _registration(repo_root, iface: _Glb, packets, iface_sha, source_sha):
    """The live registration identity: both packets must carry the SAME recomputed identity; the interface GLB (when it declares one) and the ratified record
    (contracts/assembly/relay-registration.json, when it exists) must agree.  Anything else is a refusal, never an inference."""
    ids = {p["registration"]["registration_id"] for p in packets}
    if len(ids) != 1:
        raise ProducerRefused("the two packets carry different registration identities (foreign registration)")
    rid = ids.pop()
    reg = packets[0]["registration"]
    origin = ["packet sidecars (recomputed from the transform bytes)"]
    ex = iface.extras.get("registration")
    if isinstance(ex, dict) and ex:
        if ex.get("registration_id") != rid:
            raise ProducerRefused("the interface GLB declares another registration than the packets (foreign registration)")
        origin.append("interface_glb.asset.extras.registration")
    rec_path = Path(repo_root) / REGISTRATION_RECORD
    if rec_path.is_file():
        try:
            rec = json.loads(rec_path.read_text("utf-8"))
        except ValueError as exc:
            raise ProducerRefused(f"{REGISTRATION_RECORD} is unreadable: {exc}") from exc
        bad = registration_problems(rec, source_sha256=source_sha)
        if bad or rec.get("registration_id") != rid:
            raise ProducerRefused(f"the packets' registration {rid[:12]} is not the ratified record {REGISTRATION_RECORD}: " + ("; ".join(bad) or f"record id {str(rec.get('registration_id'))[:12]}"))
        if rec.get("interface_sha256") not in (None, iface_sha):
            raise ProducerRefused(f"the ratified registration record binds interface {str(rec.get('interface_sha256'))[:12]}, not {iface_sha[:12]}")
        origin.append(REGISTRATION_RECORD)
    return {"available": True, "registration_id": rid, "role": REGISTRATION_ROLE, "transform": {k: v for k, v in reg.items() if k != "registration_id"},
            "origin": "; ".join(origin), "reason": None}


def _ruling_problems(repo_root, product, items) -> list:
    """The LIVE rulings join (factory.qa.packet_guard.rejection_ruling) over every input hash the production depends on: source, interface, both packets and both index
    maps (file hash and content hash).  A standing REJECTED/SUPERSEDED/NOT_IN_CHAIN ruling on ANY of them refuses the production."""
    from factory.qa import packet_guard as PG          # lazily: the numpy core stays importable without it
    out = []
    for label, sha in items:
        r = PG.rejection_ruling(repo_root, product, sha)
        if r:
            out.append(f"the {label} {sha[:12]} carries a standing refusal ruling ({r.get('ruling')}: {r.get('basis', '')})".replace(": )", ")"))
    return out


def _build_book(ig, mat_names, packets, recon_canon=None, recon_blobs=None):
    """(book, problems): interface materials verbatim first (indices stable; a reconstructed material replaces its interface definition under the SAME name and slot), then each
    packet's materials by name (a packet material that differs from the interface's or the other packet's definition is a problem)."""
    book, problems = _Book(), []
    for i, nm in enumerate(mat_names):
        if recon_canon and nm in recon_canon:
            book.add(nm, recon_canon[nm], recon_blobs)
        else:
            book.add(nm, ig.canon_material(i), ig)
    iface_canon = {nm: ig.canon_material(i) for i, nm in enumerate(mat_names)}
    for p in packets:
        g = p["glb"]
        used = {m: mi for _n, _t, m, mi in p["tris"]}
        used[p["eye"]["material"]] = p["eye"]["mat_index"]
        for nm, mi in used.items():
            canon = g.canon_material(mi)
            if nm in book.mat_canon:
                if (iface_canon.get(nm) if nm in iface_canon else book.mat_canon[nm]) != canon:
                    problems.append(f"{p['side']} packet material {nm!r} differs from the {'interface' if nm in mat_names else 'other packet'}'s definition "
                                    "(materials changed; per-pixel texture-atlas merging is not supported)")
            else:
                book.add(nm, canon, g)
    return book, problems


def _png_size(data):
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    return None


def _material_texture_size(ig, mat_name):
    """Edge length (px) of an interface material's base-colour texture (its atlas size), else of its first texture, else None."""
    for i, m in enumerate(ig.js.get("materials", [])):
        if m.get("name") != mat_name:
            continue
        canon = ig.canon_material(i)
        base = (canon.get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}
        shas = [base.get("$image_sha256")] if base.get("$image_sha256") else []
        for data, _mime in ig.images:
            shas.append(_sha_bytes(data))
        for sha in shas:
            try:
                wh = _png_size(ig.blob(sha)[0])
            except ProducerRefused:
                wh = None
            if wh:
                return int(max(wh))
    return None


# ------------------------------------------------------------------ source reconstruction of the derivative carrier (Codex ruling: no normals-only repair)
RECON_SCHEMA = "relay-producer-reconstruction/1"
RECON_EVIDENCE_NAME = "reconstruction-evidence.json"
RECON_HITS_NAME = "reconstruction-hits.npz"
RECON_MAX_DISTANCE_M = 0.02                  # farthest admissible source surface for a vertex / texel (the value Worker R's carrier controls and interface dry run used)
FACING_OPPOSITE_MAX_M = 0.001                # an oppositely facing nearest source surface is accepted only within this distance: the eye-topology frozen correspondence residual (residual_mm 1.0)
RECON_POLICY = {
    "position": "keep_reviewed_carrier_positions_with_measured_distance",
    "normals": "source_barycentric_smooth_normals_outside_the_packet_windows; packet_authored_normals_kept_for_window_and_packet_added_vertices",
    "uv": "carrier_uv_unchanged; source_uv_at_each_hit_recorded_by_digest",
    "textures": "per_texel_bake_from_the_source_into_the_carrier_atlas_for_every_interface_material_group (base colour, metallic/roughness, normal map glTF green=+B, emissive, alpha), 6-pass gutter",
    "material_assignment": "interface_group_to_material_name_assignment_and_order_unchanged; texture images and factors come from the source material",
    "native_groups": "packet-native groups (collar, shell) and the eye nodes are not exterior surface: packet geometry, normals, UV and materials are untouched",
    "facing": "nearest_source_surface_with_orientation_reported; an oppositely facing nearest hit is re-queried for a compatible layer within 1 mm, else kept (orientation comes from the source); beyond 1 mm refuses",
    "miss": "any vertex or in-chart texel with no source surface within the maximum distance refuses (UNRESOLVED_EXTERIOR_MISS); no candidate is written",
}


def _canon_sha(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), default=float).encode("utf-8")).hexdigest()


def _arr_sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def reconstruction_policy_sha256() -> str:
    return _canon_sha({"schema": RECON_SCHEMA, "policy": RECON_POLICY, "max_distance_m": RECON_MAX_DISTANCE_M, "facing_opposite_max_m": FACING_OPPOSITE_MAX_M})


class _Blobs:
    """Minimal image source for `_Book.add`: blobs by sha."""

    def __init__(self, blobs):
        self._b = blobs

    def blob(self, sha):
        if sha not in self._b:
            raise ProducerRefused(f"reconstructed image {sha[:12]} is missing")
        return self._b[sha]


def _stats(a, hit) -> dict:
    d = np.asarray(a)[hit]
    return {"max": float(d.max()) if d.size else None, "p95": float(np.percentile(d, 95)) if d.size else None, "mean": float(d.mean()) if d.size else None}


def _reconstruct(source_path, source_sha, registration, *, pos, nrm, uv_shared, groups, g_mat, keep, iface_canon, texture_sizes) -> dict:
    """Reconstruct every channel of the carrier's interface-material groups from the approved Meshy source, with hit evidence.  See docs RECONSTRUCTION-LANE.md.

    pos/nrm: the SPLICED vertex arrays (target frame); keep: vertices whose spliced normals are packet-authored (window + packet-added); groups: (name, tris, material, own uv or None).
    Raises ProducerRefused (nothing written) on an unresolved exterior miss, an oppositely facing hit beyond the declared bound, or a bake that would refuse."""
    from factory.qa import face_carrier_bake as CB          # lazily: the splice core itself stays importable without PIL / the bake library
    try:
        S = CB.SourceSurface.from_glb(source_path)
        mat = S.single_material()
    except CB.CarrierBakeRefused as exc:
        raise ProducerRefused(f"reconstruction: {exc}") from exc
    if S.sha != source_sha:
        raise ProducerRefused("reconstruction: the source bytes changed while the production ran")
    try:
        M = np.asarray(registration["transform"]["target_to_source_gltf"], np.float64)
        if M.shape != (4, 4) or not np.isfinite(M).all():
            raise ValueError("not a finite 4x4")
        M3, tvec = M[:3, :3], M[:3, 3]
        M3inv = np.linalg.inv(M3)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        raise ProducerRefused(f"reconstruction needs the recorded budget<->source registration transform: {exc}") from exc
    rg = [g for g in groups if g[0] in g_mat]
    native = [g[0] for g in groups if g[0] not in g_mat]
    if not rg:
        raise ProducerRefused("reconstruction: the candidate has no interface-material group to reconstruct")
    mnames = [g_mat[g[0]] for g in rg]
    if len(set(mnames)) != len(mnames):
        raise ProducerRefused("reconstruction: two groups share one interface material (one image set per material)")
    n_out = len(pos)
    Tcat = np.concatenate([g[1] for g in rg]).astype(np.int64)
    gid = np.concatenate([np.full(len(g[1]), k, np.int32) for k, g in enumerate(rg)])
    tri_uv = np.concatenate([(uv_shared if g[3] is None else g[3])[g[1]] for g in rg]).astype(np.float64)
    P_s = pos.astype(np.float64) @ M3.T + tvec
    P3 = P_s[Tcat].reshape(-1, 3)
    F3 = np.arange(len(P3), dtype=np.int64).reshape(-1, 3)
    st = CB.Settings(max_distance=RECON_MAX_DISTANCE_M, facing_mode="report_only", position_mode="approximate", texture_sizes=dict(texture_sizes), strict=True)
    mesh0 = CB.CarrierMesh(P3, F3, None, tri_uv.reshape(-1, 2), gid, [g[0] for g in rg])
    vp = CB.project_vertices(S, mesh0, st)
    q, wid = vp["q"], vp["wid"]
    refusals = []
    nmiss = int(q["miss"].sum())
    if nmiss:
        refusals.append(f"{nmiss} carrier position(s) have no source surface within {RECON_MAX_DISTANCE_M} m (unresolved exterior miss)")
    # --- orientation: an oppositely facing nearest hit is re-queried for a compatible layer within the declared bound
    opp = (~q["miss"]) & (q["facing"] < 0)
    oi = np.nonzero(opp)[0]
    reoriented = 0
    if len(oi):
        c = S.query(vp["pw"][oi], vp["nw"][oi], max_distance=FACING_OPPOSITE_MAX_M, facing_min=0.0, eps=st.ambiguity_eps, amb_cos=st.ambiguity_cos)
        ok = ~c["miss"]
        for k in ("tri", "bary", "dist", "amb", "point", "facing"):
            q[k][oi[ok]] = c[k][ok]
        reoriented = int(ok.sum())
    still = (~q["miss"]) & (q["facing"] < 0)
    # carrier triangles whose WINDING opposes the source surface at their centroid (an inward-facing triangle lying on the exterior: the 'facing miss' the require-mode rule produced)
    wn = np.cross(P3[F3[:, 1]] - P3[F3[:, 0]], P3[F3[:, 2]] - P3[F3[:, 0]])
    wn = wn / np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-30)
    qc = S.query(P3[F3].mean(1), None, max_distance=RECON_MAX_DISTANCE_M, eps=st.ambiguity_eps, amb_cos=st.ambiguity_cos)
    rev = (~qc["miss"]) & ((wn * S.gn[np.maximum(qc["tri"], 0)]).sum(1) < 0)
    rev_w = np.zeros(len(q["miss"]), bool)
    rev_w[wid.reshape(-1, 3)[rev].ravel()] = True
    far_opp = still & (q["dist"] > FACING_OPPOSITE_MAX_M)
    if far_opp.any():
        refusals.append(f"{int(far_opp.sum())} carrier position(s) face away from every source surface within {FACING_OPPOSITE_MAX_M} m (nearest {float(q['dist'][far_opp].max()):.6f} m): unresolved exterior")
    undrawn = [g_mat[g[0]] for k, g in enumerate(rg) if rev[gid == k].any() and not iface_canon[g_mat[g[0]]].get("doubleSided")]
    if undrawn:
        refusals.append(f"{int(rev.sum())} carrier triangle(s) face away from the source surface they lie on and material(s) {undrawn} are single-sided: they would render as holes (unresolved exterior)")
    if refusals:
        raise ProducerRefused("UNRESOLVED_EXTERIOR_MISS: " + "; ".join(refusals))
    # --- normals: source smooth normals at the hit, mapped back into the carrier (budget) frame
    nsrc = S.normal_at(q["tri"], q["bary"])
    nt = nsrc @ M3
    nt = nt / np.maximum(np.linalg.norm(nt, axis=1, keepdims=True), 1e-30)
    vw = np.full(n_out, -1, np.int64)
    vw[Tcat.ravel()] = wid
    used = vw >= 0
    rep = used & ~keep
    final = nrm.astype(np.float64).copy()
    final[rep] = nt[vw[rep]]
    final32 = final.astype(np.float32)
    # --- bake every channel into the carrier's own atlas (the carrier frame is the SOURCE frame, so the tangent-space map is expressed against the final normals)
    N_corner = final32[Tcat.reshape(-1)].astype(np.float64) @ M3inv
    N_corner = N_corner / np.maximum(np.linalg.norm(N_corner, axis=1, keepdims=True), 1e-30)
    mesh = CB.CarrierMesh(P3, F3, N_corner, tri_uv.reshape(-1, 2), gid, [g[0] for g in rg])
    maps, bake_ev, _cover = CB.bake_textures(S, mat, mesh, tri_uv, st)
    if bake_ev["would_refuse"]:
        raise ProducerRefused("UNRESOLVED_EXTERIOR_MISS: " + "; ".join(bake_ev["would_refuse_reasons"]))
    assets = CB.carrier_assets(mat, [g[0] for g in rg], maps)
    blobs, canon_by_mat, image_sha = {}, {}, {}
    sam = assets["samplers"][0]

    def conv(o):
        if isinstance(o, dict):
            if isinstance(o.get("index"), int):
                data = assets["images"][assets["textures"][o["index"]]["source"]]
                sha = hashlib.sha256(data).hexdigest()
                blobs[sha] = (data, "image/png")
                d = {k: v for k, v in o.items() if k != "index"}
                d.update({"$image_sha256": sha, "$mime": "image/png", "$sampler": sam})
                return d
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(v) for v in o]
        return o
    for k, g in enumerate(rg):
        m = dict(assets["materials"][k])
        m["name"] = g_mat[g[0]]
        if iface_canon[m["name"]].get("doubleSided"):
            m["doubleSided"] = True
        else:
            m.pop("doubleSided", None)
        canon_by_mat[m["name"]] = conv(m)
        image_sha[g[0]] = {c: hashlib.sha256(CB.encode_png(a)).hexdigest() for c, a in sorted(maps[g[0]].items())}
    hit = ~q["miss"]
    vstats = {"unique_positions": int(len(q["miss"])), "hit": int(hit.sum()), "miss": nmiss, "ambiguous": int(q["amb"][hit].sum()), "distance_m": _stats(q["dist"], hit),
              "facing_dot": {"min": float(q["facing"][hit].min()), "mean": float(q["facing"][hit].mean()), "negative": int((q["facing"][hit] < 0).sum())},
              "facing_opposite": {"nearest_surface_opposite": int(opp.sum()), "reoriented_to_compatible_layer_within_1mm": reoriented, "kept_opposite_within_1mm": int(still.sum()),
                                  "max_kept_opposite_distance_m": float(q["dist"][still].max()) if still.any() else None, "bound_m": FACING_OPPOSITE_MAX_M,
                                  "opposite_touching_a_reversed_winding_triangle": int((opp & rev_w).sum()), "opposite_on_no_reversed_triangle_back_layer_or_thin_sheet": int((opp & ~rev_w).sum())},
              "carrier_triangles_with_winding_opposing_the_source": {"count": int(rev.sum()), "of": int(len(rev)), "per_group": {g[0]: int(rev[gid == k].sum()) for k, g in enumerate(rg)},
                                                                     "materials_double_sided": {g_mat[g[0]]: bool(iface_canon[g_mat[g[0]]].get("doubleSided")) for g in rg}}}
    tex = {"texel_hit": 0, "texel_miss": 0, "texel_ambiguous": 0, "texel_facing_negative": 0, "chart_texels": 0}
    for b in bake_ev["bake"].values():
        tex["texel_hit"] += b["hit_texels"]
        tex["texel_miss"] += b["miss_texels"]
        tex["texel_ambiguous"] += b["ambiguous_texels"]
        tex["texel_facing_negative"] += b["facing_dot"]["negative"]
        tex["chart_texels"] += b["chart_texels"]
    ev = {"schema": RECON_SCHEMA, "tool": {"name": CB.TOOL_NAME, "version": CB.TOOL_VERSION, "numpy": np.__version__}, "policy": RECON_POLICY, "policy_sha256": reconstruction_policy_sha256(),
          "settings": st.declared(), "synthetic_control": None,
          "source": {"sha256": source_sha, "vertices": int(len(S.P)), "triangles": int(len(S.F)), "triangle_array_sha256": _arr_sha(S.F.astype("<i8")), "material": mat.name,
                     "channels": mat.channels(), "alpha_mode": mat.alpha_mode, "winding_flipped_against_normals": S.flipped_winding},
          "registration_id": registration["registration_id"], "registration_matrix_sha256": _arr_sha(M.astype("<f8")),
          "carrier": {"reconstructed_groups": [g[0] for g in rg], "native_groups_untouched": native, "faces": int(len(Tcat)), "vertices_used": int(used.sum()),
                      "normals_reconstructed": int(rep.sum()), "normals_packet_authored_kept": int((used & keep).sum()), "material_names": mnames},
          "vertex_correspondence": vstats, "bake": bake_ev["bake"],
          "hits": {"vertex_source_triangles_sha256": _arr_sha(q["tri"].astype("<i8")), "vertex_source_barycentrics_sha256": _arr_sha(q["bary"].astype("<f8")),
                   "vertex_distance_sha256": _arr_sha(q["dist"].astype("<f8")), "vertex_facing_sha256": _arr_sha(q["facing"].astype("<f8"))},
          "outputs": {"positions_sha256": _arr_sha(np.ascontiguousarray(pos, np.float32)), "normals_sha256": _arr_sha(final32), "image_png_sha256": image_sha,
                      "material_images_sha256": sorted(blobs)},
          "totals": {"vertex_miss": nmiss, "texel_miss": tex["texel_miss"], "exterior_miss": nmiss + tex["texel_miss"], "vertex_ambiguous": vstats["ambiguous"],
                     "texel_ambiguous": tex["texel_ambiguous"], "vertex_facing_negative_after_reorient": vstats["facing_dot"]["negative"], "texel_facing_negative": tex["texel_facing_negative"],
                     "texel_hit": tex["texel_hit"], "chart_texels": tex["chart_texels"], "vertex_distance_max_m": vstats["distance_m"]["max"]}}
    hits = {"unique_position_source_triangle": q["tri"].astype("<i8"), "unique_position_barycentric": q["bary"].astype("<f8"), "unique_position_distance_m": q["dist"].astype("<f8"),
            "unique_position_facing_dot": q["facing"].astype("<f8"), "unique_position_ambiguous": q["amb"].astype(np.uint8), "vertex_weld_id": vw}
    return {"nrm": final32, "canon_by_mat": canon_by_mat, "blobs": blobs, "evidence": ev, "hits": hits, "keep": keep, "spliced_nrm": nrm, "used": used}


def _reconstruction_summary(ev, evidence_path, evidence_file_sha256, hits_path, hits_file_sha256) -> dict:
    """The compact block the result, operation record and receipt carry (the full evidence is the bound file)."""
    return {"schema": RECON_SCHEMA, "evidence_path": str(evidence_path), "evidence_file_sha256": evidence_file_sha256, "evidence_sha256": ev["evidence_sha256"],
            "hits_path": str(hits_path), "hits_file_sha256": hits_file_sha256, "policy_sha256": ev["policy_sha256"], "position_policy": RECON_POLICY["position"],
            "source_sha256": ev["source"]["sha256"], "source_triangle_array_sha256": ev["source"]["triangle_array_sha256"], "registration_id": ev["registration_id"],
            "synthetic_control": ev["synthetic_control"], "totals": ev["totals"], "reconstructed_groups": ev["carrier"]["reconstructed_groups"],
            "native_groups_untouched": ev["carrier"]["native_groups_untouched"], "channels_baked": ev["source"]["channels"]}


# ------------------------------------------------------------------ the producer
def produce(repo_root, *, source_path, interface_path, left_packet, right_packet, out_dir, control_set_hash, product="relay", lineage="relay-v1",
            eligibility=None, synthetic_control=False, texture_sizes=None) -> dict:
    """Splice two accepted REGION_ONLY packets into the exact reviewed interface and write `out_dir/candidate.glb`.  Raises ProducerRefused otherwise.

    eligibility(side, packet_sha256) -> list[str]: the Lead's live REGION_ACCEPTED / rulings join (non-empty = refusal).  None is accepted ONLY with synthetic_control=True.
    The splice is followed by a SOURCE RECONSTRUCTION of the derivative carrier (positions kept with measured distance; normals, UV correspondence, base colour, normal map,
    metallic/roughness, emissive, alpha and material images from the approved Meshy source, with hit evidence; any unresolved exterior miss refuses and writes nothing).
    texture_sizes ({interface group: px}) may override the atlas sizes ONLY for a synthetic control; a real run bakes at the interface textures' own size.
    Never marks anything VERIFIED; result_kind is COMPLETE_ASSEMBLY_REVIEW_REQUIRED."""
    repo_root, out_dir = Path(repo_root), Path(out_dir)
    if texture_sizes is not None and not synthetic_control:
        raise ProducerRefused("texture_sizes may only be overridden by a synthetic control")
    if not _is_sha(control_set_hash):
        raise ProducerRefused("control_set_hash must be a lowercase sha256")
    if eligibility is None and not synthetic_control:
        raise ProducerRefused("no eligibility resolver supplied: a non-synthetic production requires the live REGION_ACCEPTED / rulings join")
    # --- interface: the EXACT contract hash
    try:
        contract = json.loads((repo_root / ASSEMBLY_CONTRACT).read_text("utf-8"))
        allow = {str(x["sha256"]).lower() for x in contract["interface_inputs"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProducerRefused(f"the assembly contract's interface_inputs cannot be read: {exc}") from exc
    if contract.get("product", product) != product:
        raise ProducerRefused(f"the assembly contract is for {contract.get('product')!r}, not {product!r}")
    ip, sp = Path(interface_path), Path(source_path)
    if not ip.is_file() or not sp.is_file():
        raise ProducerRefused("source and interface must both be existing files")
    iface_sha, source_sha = _sha_file(ip), _sha_file(sp)
    if iface_sha not in allow:
        raise ProducerRefused(f"the interface {iface_sha[:12]} is not the exact Codex-reviewed topology interface in {ASSEMBLY_CONTRACT}#interface_inputs")
    # --- the interface is a topology carrier, never the appearance source
    if source_sha in allow or source_sha == iface_sha or sp.resolve() == ip.resolve():
        raise ProducerRefused("the interface is a derivative topology carrier, never the appearance source: the Meshy source must be supplied as source_path")
    srcg = _Glb(sp)
    if any(str(n.get("name", "")).startswith("Relay_") for n in srcg.js.get("nodes", [])):
        raise ProducerRefused("source_path carries Relay_* nodes: it looks like an assembly/interface derivative, not the original Meshy source")
    cand = out_dir / CANDIDATE_NAME
    if cand.exists():
        raise ProducerRefused(f"{cand} already exists (outputs are immutable)")
    for extra_out in (RECON_EVIDENCE_NAME, RECON_HITS_NAME):
        if (out_dir / extra_out).exists():
            raise ProducerRefused(f"{out_dir / extra_out} already exists (outputs are immutable)")
    if (out_dir / SIDECAR_NAME).exists():
        raise ProducerRefused(f"{out_dir} contains a {SIDECAR_NAME}: a complete candidate must not sit beside a REGION_ONLY marker")
    # --- interface mesh
    ig = _Glb(ip)
    mnodes = ig.mesh_nodes()
    if len(mnodes) != 1:
        raise ProducerRefused(f"the interface must contain exactly one mesh node (found {len(mnodes)})")
    iface = ig.face(mnodes[0])
    N = len(iface["pos"])
    mat_names = [m.get("name") for m in ig.js.get("materials", [])]
    if any(not n for n in mat_names) or len(set(mat_names)) != len(mat_names):
        raise ProducerRefused("interface materials must be uniquely named")
    # --- packets
    if Path(left_packet).resolve() == Path(right_packet).resolve():
        raise ProducerRefused("left and right packets are the same file")
    packets = [_load_packet(s, pth, source_sha=source_sha, interface_sha=iface_sha, product=product, lineage=lineage, control_set_hash=control_set_hash,
                            synthetic_control=synthetic_control) for s, pth in (("left", left_packet), ("right", right_packet))]
    if packets[0]["sha256"] == packets[1]["sha256"]:
        raise ProducerRefused("both packets are the same bytes")
    _fail(_ruling_problems(repo_root, product, [("source", source_sha), ("interface", iface_sha)] + [(f"{p['side']} packet", p["sha256"]) for p in packets]
                           + [(f"{p['side']} index map file", p["map_sha256"]) for p in packets] + [(f"{p['side']} index map content", p["content_sha256"]) for p in packets]))
    if eligibility is not None:
        why = []
        for p in packets:
            why += [f"{p['side']} packet {p['sha256'][:12]} is not eligible: {m}" for m in (eligibility(p["side"], p["sha256"]) or [])]
        _fail(why)
    registration = _registration(repo_root, ig, packets, iface_sha, source_sha)
    if not synthetic_control and not registration.get("available"):
        raise ProducerRefused("a real (non-synthetic) run needs the budget<->source registration transform in the record: " + str(registration.get("reason")))
    # --- shape keys
    if iface["deltas"]:
        names_out = list(iface["target_names"])
    else:
        names_out = list(packets[0]["face"]["target_names"])
    for p in packets:
        if list(p["face"]["target_names"]) != names_out:
            raise ProducerRefused(f"{p['side']} packet shape keys {p['face']['target_names']} differ from {names_out}")
    # --- interface faces, groups, materials
    g_names = [g[0] for g in iface["groups"]]
    g_mat = {g[0]: g[2] for g in iface["groups"]}
    per_prim = iface["uv_layout"] == "per_primitive"
    # EXPLICIT group mapping for the real interface (docs PACKET-FORMAT.md "real interface layout"): its two primitives carry no extras.group, so they are named
    # primitive_0 / primitive_1; the exporter writes the budget group with the interface's material 0 and the patch group with material 1.  The mapping is declared
    # here, it is not inferred, and it only stands when the packet group's material is the primitive's material (checked below like every other group).
    alias = {"budget": g_names[0], "patch": g_names[1]} if g_names == ["primitive_0", "primitive_1"] else {}
    T_if = np.concatenate([g[1] for g in iface["groups"]]) if iface["groups"] else np.zeros((0, 3), np.int64)
    G_if = np.concatenate([np.full(len(g[1]), i, np.int64) for i, g in enumerate(iface["groups"])]) if iface["groups"] else np.zeros(0, np.int64)
    problems, in_w, removed = [], [], np.zeros(len(T_if), bool)
    new_total, extra_counts = 0, {}
    for p in packets:
        vm, f, dc, tag = p["map"], p["face"], p["decl"], f"{p['side']} packet"
        existing = vm < N
        if dc["n_interface"] != N:
            problems.append(f"{tag} was declared against an interface of {dc['n_interface']} vertices, this interface has {N} (foreign interface)")
            continue
        wv = dc["window_vertex_ids"]
        if len(wv) and (wv.min() < 0 or wv.max() >= N or len(np.unique(wv)) != len(wv) or not np.array_equal(wv, np.sort(wv))):
            problems.append(f"{tag}: window_vertex_ids must be sorted, unique interface vertex ids")
            continue
        w = np.zeros(N, bool)
        w[wv] = True
        mapped = np.zeros(N, bool)
        mapped[vm[existing]] = True
        if (mapped & ~w).any():
            problems.append(f"{tag}: the index map reuses {int((mapped & ~w).sum())} interface vertices that its declared window does not contain")
        in_w.append(w)
        rf = dc["replaced_interface_faces"]
        if not len(rf):
            problems.append(f"{tag} declares no replaced interface faces")
        elif rf.min() < 0 or rf.max() >= len(T_if) or len(np.unique(rf)) != len(rf) or not np.array_equal(rf, np.sort(rf)):
            problems.append(f"{tag}: replaced_interface_faces must be sorted, unique ids inside the interface's {len(T_if)} faces")
            continue
        fs = np.zeros(len(T_if), bool)
        fs[rf] = True
        p["F"] = fs
        if len(rf) and not w[T_if[fs]].all():
            problems.append(f"{tag}: a declared replaced face uses a vertex outside the declared window")
        if per_prim and p["uv_set"] is None:
            problems.append(f"{tag}: the interface carries one TEXCOORD_0 per primitive, so the packet must declare vertex_uv_set (which interface primitive's UV each packet vertex's UV "
                            "carries, -1 = packet-native); none is declared and the producer will not guess")
            continue
        if per_prim and len(p["uv_set"]) and p["uv_set"].max() >= len(g_names):
            problems.append(f"{tag}: vertex_uv_set names an interface primitive that does not exist")
            continue
        p["gidx"] = np.where(existing, vm, 0)
        newc = int((~existing).sum())
        p["gidx"][~existing] = N + new_total + np.arange(newc)
        p["new_base"] = new_total
        new_total += newc
        p["existing"] = existing
        tris = [(alias.get(name, name), p["gidx"][t], m, mi) for name, t, m, mi in f["groups"]]
        if len({t_[0] for t_ in tris}) != len(tris):
            problems.append(f"{tag}: packet groups collide after mapping onto the interface's primitives")
            continue
        if per_prim:
            for name, _t, _m, _i in tris:
                if name not in g_mat and name not in NATIVE_GROUPS:
                    problems.append(f"{tag}: group {name!r} has no declared mapping onto the interface's primitives {g_names} (only {sorted(alias)} and {list(NATIVE_GROUPS)} are mapped)")
        p["tris"] = tris
        pt = np.concatenate([t for _n, t, _m, _i in tris]) if tris else np.zeros((0, 3), np.int64)
        declared_b, replaced_b, packet_b = dc["boundary_directed_edges"], directed_boundary_edges(T_if[fs]), directed_boundary_edges(pt)
        if not np.array_equal(declared_b, replaced_b):
            problems.append(f"{tag}: the declared boundary_directed_edges are not the boundary of the declared replaced faces")
        if not np.array_equal(packet_b, replaced_b):
            problems.append(f"{tag} boundary is not the boundary of the interface faces it declares replaced (hole or tear at the seam)")
        for name, _t, m, _i in tris:
            if name in g_mat and g_mat[name] != m:
                problems.append(f"{tag} group {name!r} uses material {m!r}, the interface group uses {g_mat[name]!r} (materials changed)")
    if len(in_w) == 2 and ((in_w[0] & in_w[1]).any() or (packets[0].get("F") is not None and packets[1].get("F") is not None and (packets[0]["F"] & packets[1]["F"]).any())):
        problems.append("the two packet windows overlap")
    _fail(problems)
    removed = packets[0]["F"] | packets[1]["F"]
    # --- materials: interface verbatim first (indices stable), then packet materials by name (this validation book is rebuilt with the reconstructed images below)
    _book0, problems = _build_book(ig, mat_names, packets)
    _fail(problems)
    # --- seam: window vertices still used by a preserved face must be bit-identical
    pres_used = np.zeros(N, bool)
    if len(T_if):
        pres_used[np.unique(T_if[~removed])] = True
    I_d = list(iface["deltas"]) if iface["deltas"] else [np.zeros((N, 3), np.float32) for _ in names_out]
    for p, w in zip(packets, in_w):
        mapped = np.zeros(N, bool)
        mapped[p["map"][p["existing"]]] = True
        held = w & ~mapped & pres_used
        if held.any():
            problems.append(f"{p['side']} packet declares {int(held.sum())} window vertices released that a preserved interface face still uses")
    _fail(problems)
    for p in packets:
        loc = np.nonzero(p["existing"])[0]
        gv = p["map"][loc]
        seam = pres_used[gv]
        ls, gs = loc[seam], gv[seam]
        f = p["face"]
        checks = [("position", f["pos"][ls], iface["pos"][gs]), ("normal", f["nrm"][ls], iface["nrm"][gs])]
        if not per_prim:
            checks.append(("uv", f["uv"][ls], iface["uv"][gs]))
        else:                  # a seam vertex's UV in interface primitive q is protected when a PRESERVED face of q uses it and the packet declares it carries q's UV
            for q_, nm_ in enumerate(g_names):
                used_q = np.zeros(N, bool)
                used_q[np.unique(T_if[(G_if == q_) & ~removed])] = True
                sel = (p["uv_set"][ls] == q_) & used_q[gs]
                checks.append((f"uv (primitive {q_})", f["uv"][ls[sel]], iface["uv_sets"][q_][gs[sel]]))
        for label, a, b in checks:
            if not _same_bits(np.ascontiguousarray(a), np.ascontiguousarray(b)):
                bad = int((_bits(np.ascontiguousarray(a)) != _bits(np.ascontiguousarray(b))).any(1).sum())
                problems.append(f"{p['side']} packet altered the protected exterior: {bad} seam vertices differ in {label}")
        for k_, d in enumerate(f["deltas"]):
            if not _same_bits(np.ascontiguousarray(d[ls]), np.ascontiguousarray(I_d[k_][gs])):
                problems.append(f"{p['side']} packet altered the protected exterior: seam shape-key deltas differ ({names_out[k_]})")
    _fail(problems)
    # --- assemble vertices
    n_out = N + new_total
    pos = np.concatenate([iface["pos"], np.zeros((new_total, 3), np.float32)])
    nrm = np.concatenate([iface["nrm"], np.zeros((new_total, 3), np.float32)])
    uv = np.concatenate([iface["uv"], np.zeros((new_total, 2), np.float32)])
    uv_out = {}                      # real layout: one TEXCOORD_0 array per OUTPUT primitive
    if per_prim:
        for q_, nm_ in enumerate(g_names):
            uv_out[nm_] = np.concatenate([iface["uv_sets"][q_], np.zeros((new_total, 2), np.float32)])
        for p in packets:
            f, local_of = p["face"], np.full(n_out, -1, np.int64)
            local_of[p["gidx"]] = np.arange(len(p["gidx"]))
            for name, t, _m, _i in p["tris"]:
                u = np.unique(t)
                li = local_of[u]
                if name in g_mat:
                    q_ = g_names.index(name)
                    used_q = np.zeros(n_out, bool)
                    used_q[np.unique(T_if[(G_if == q_) & ~removed])] = True
                    carried = p["uv_set"][li] == q_
                    take = carried & ~used_q[u]              # a preserved face of q keeps the interface's own UV (the seam check above proved the packet agrees)
                    uv_out[name][u[take]] = f["uv"][li[take]]
                    nodecl = ~carried & (u >= N)
                    if nodecl.any():
                        problems.append(f"{p['side']} packet: {int(nodecl.sum())} packet-added vertices used by group {name!r} declare no UV for that primitive (vertex_uv_set != {q_})")
                else:
                    uv_out.setdefault(name, np.zeros((n_out, 2), np.float32))
                    uv_out[name][u] = f["uv"][li]
        _fail(problems)
        uv = uv_out[g_names[0]]
    deltas = [np.concatenate([d, np.zeros((new_total, 3), np.float32)]) for d in I_d]
    for p in packets:
        gi = p["gidx"]
        pos[gi], nrm[gi] = p["face"]["pos"], p["face"]["nrm"]
        if not per_prim:
            uv[gi] = p["face"]["uv"]
        for k_, d in enumerate(p["face"]["deltas"]):
            deltas[k_][gi] = d
    # --- assemble groups: preserved interface faces (original order), then packet faces
    out_groups, order = [], list(g_names)
    for p in packets:
        for name, _t, _m, _i in p["tris"]:
            if name not in order:
                order.append(name)
    for name in order:
        parts = []
        if name in g_mat:
            gi_ = g_names.index(name)
            parts.append(T_if[(G_if == gi_) & ~removed])
        mname = g_mat.get(name)
        for p in packets:
            for n2, t, m, _i in p["tris"]:
                if n2 == name:
                    parts.append(t)
                    mname = mname or m
        t_all = np.concatenate(parts) if parts else np.zeros((0, 3), np.int64)
        if len(t_all):
            out_groups.append((name, t_all, mname, uv_out.get(name) if per_prim else None))
    # --- source reconstruction of the carrier's interface-material groups (RECONSTRUCTION-LANE.md)
    keep = np.zeros(n_out, bool)
    keep[:N] = in_w[0] | in_w[1]
    keep[N:] = True
    sizes = {}
    for gname in (g[0] for g in out_groups if g[0] in g_mat):
        sizes[gname] = int((texture_sizes or {}).get(gname) or _material_texture_size(ig, g_mat[gname]) or 1024)
    iface_canon = {nm: ig.canon_material(i) for i, nm in enumerate(mat_names)}
    recon = _reconstruct(sp, source_sha, registration, pos=pos, nrm=nrm, uv_shared=uv, groups=out_groups, g_mat=g_mat, keep=keep, iface_canon=iface_canon, texture_sizes=sizes)
    ev = recon["evidence"]
    ev["synthetic_control"] = bool(synthetic_control)
    ev["evidence_sha256"] = _canon_sha(ev)
    book, problems = _build_book(ig, mat_names, packets, recon["canon_by_mat"], _Blobs(recon["blobs"]))
    _fail(problems)
    nrm = recon["nrm"]
    eyes = [dict(p["eye"]) for p in sorted(packets, key=lambda q: SIDES.index(q["side"]))]
    node_names = [FACE_NODE] + [e["name"] for e in eyes]
    _fail(FA.assembly_problems(node_names, operation="BASELINE_CONSTRUCTION"))
    meta = {"schema": "relay-face-metadata/1", "product": product, "lineage": lineage, "result_kind": RESULT_KIND, "synthetic_control": bool(synthetic_control),
            "source": {"path": str(sp), "sha256": source_sha}, "appearance_authority": "meshy_source", "interface_role": "derivative_topology_carrier",
            "interface_sha256": iface_sha, "control_set_hash": control_set_hash,
            "packets": {p["side"]: {"sha256": p["sha256"], "index_map_sha256": p["map_sha256"], "index_map_content_sha256": p["content_sha256"]} for p in packets},
            "registration": registration, "registration_id": registration["registration_id"],
            "reconstruction": {"schema": RECON_SCHEMA, "evidence_sha256": ev["evidence_sha256"], "policy_sha256": ev["policy_sha256"], "position_policy": RECON_POLICY["position"]},
            "nodes": node_names, "verified": False}
    out_dir.mkdir(parents=True, exist_ok=True)
    body = {"pos": pos, "nrm": nrm, "uv": uv, "deltas": deltas, "target_names": names_out, "groups": out_groups}
    _write_glb(cand, body, eyes, book, {"relay_face_metadata": meta})
    try:
        proof = _verify_written(cand, iface, ig, book, mat_names, g_names, g_mat, removed, T_if, G_if, in_w, N, n_out, node_names, names_out, recon)
    except ProducerRefused:
        cand.unlink(missing_ok=True)
        raise
    flags = {k: v for k, v in proof.items() if k.endswith("_identical")}
    proof = dict(proof, identical=bool(flags) and all(v is True for v in flags.values()))      # the aggregate the receipt/record writer requires; every flag is still carried
    cand_sha = _sha_file(cand)
    ev_path, hits_path = out_dir / RECON_EVIDENCE_NAME, out_dir / RECON_HITS_NAME
    try:
        np.savez_compressed(hits_path, **recon["hits"])
        hits_sha = _sha_file(hits_path)
        ev_doc = {"schema": RECON_SCHEMA + "-file", "candidate_sha256": cand_sha, "interface_sha256": iface_sha, "source_sha256": source_sha, "registration_id": registration["registration_id"],
                  "synthetic_control": bool(synthetic_control), "hits_file": hits_path.name, "hits_file_sha256": hits_sha, "evidence": ev}
        ev_path.write_text(json.dumps(ev_doc, indent=1, sort_keys=True, default=float), "utf-8")
        recon_block = _reconstruction_summary(ev, ev_path.name, _sha_file(ev_path), hits_path.name, hits_sha)
    except Exception:
        for stray in (cand, ev_path, hits_path):
            stray.unlink(missing_ok=True)
        raise
    result = {"candidate_path": str(cand), "candidate_sha256": cand_sha, "reconstruction": recon_block, "source": {"path": str(sp), "sha256": source_sha}, "interface_sha256": iface_sha,
              "packets": {p["side"]: {"path": p["path"], "sha256": p["sha256"], "index_map_path": p["map_path"], "index_map_sha256": p["map_sha256"],
                              "index_map_content_sha256": p["content_sha256"], "replaced_interface_faces": int(len(p["decl"]["replaced_interface_faces"])),
                              "window_vertices": int(len(p["decl"]["window_vertex_ids"])), "boundary_edges": int(len(p["decl"]["boundary_directed_edges"]))} for p in packets},
              "registration": registration, "registration_id": registration["registration_id"], "protected_region_proof": proof, "control_set_hash": control_set_hash, "synthetic_control": bool(synthetic_control),
              "result_kind": RESULT_KIND, "appearance_authority": "meshy_source", "interface_role": "derivative_topology_carrier",
              "packet_scope_declared": {p["side"]: p["scope_declared"] for p in packets}}
    assert "VERIFIED_COMPLETE_BASELINE" not in result["result_kind"]
    return result


def _verify_written(cand, iface, ig, book, mat_names, g_names, g_mat, removed, T_if, G_if, in_w, N, n_out, node_names, names_out, recon) -> dict:
    """Re-read the WRITTEN bytes and prove, independently of the assembly code, that positions, UV, faces, shape keys and (non-reconstructed) materials outside the windows equal the
    interface, that the normals are exactly the declared reconstruction (packet-authored normals kept inside the windows), and that the reconstructed material images are the ones the
    evidence hashes."""
    problems = FA.assembly_problems(FA.glb_node_names(cand), operation="BASELINE_CONSTRUCTION")
    cg = _Glb(cand)
    if "region_packet" in cg.extras:
        problems.append("the candidate carries a region_packet marker")
    mn = [n for n in cg.js["nodes"] if n.get("name") == FACE_NODE]
    _fail(problems + ([] if len(mn) == 1 else ["candidate has no single Relay_Body"]))
    c = cg.face(mn[0])
    if len(c["pos"]) != n_out:
        raise ProducerRefused("candidate vertex count differs from the plan")
    w_all = in_w[0] | in_w[1]
    out_v = ~w_all
    vo = int(out_v.sum())
    ci, ii = c["pos"][:N][out_v], iface["pos"][out_v]
    delta = float(np.abs(ci.astype(np.float64) - ii.astype(np.float64)).max()) if vo else 0.0
    pos_same = _same_bits(np.ascontiguousarray(ci), np.ascontiguousarray(ii))
    if iface["uv_layout"] == "per_primitive":      # every interface primitive's OWN UV: outside the windows AND on every vertex a preserved face of that primitive uses
        cuv = {g_[0]: c["uv_sets"][k_] for k_, g_ in enumerate(c["groups"])}
        uv_same = True
        for q_, nm_ in enumerate(g_names):
            keep_q = T_if[(G_if == q_) & ~removed]
            if not len(keep_q):
                continue
            got_q, ref_q, used = cuv.get(nm_), iface["uv_sets"][q_], np.unique(keep_q)
            uv_same &= got_q is not None and _same_bits(np.ascontiguousarray(got_q[:N][out_v]), np.ascontiguousarray(ref_q[out_v])) \
                and _same_bits(np.ascontiguousarray(got_q[used]), np.ascontiguousarray(ref_q[used]))
    else:
        uv_same = _same_bits(np.ascontiguousarray(c["uv"][:N][out_v]), np.ascontiguousarray(iface["uv"][out_v]))
    nrm_same = _same_bits(np.ascontiguousarray(c["nrm"]), np.ascontiguousarray(recon["nrm"]))
    keep = recon["keep"]
    win_nrm_same = _same_bits(np.ascontiguousarray(c["nrm"][keep]), np.ascontiguousarray(recon["spliced_nrm"][keep]))
    iface_nrm_replaced = int((_bits(np.ascontiguousarray(c["nrm"][:N][out_v])) != _bits(np.ascontiguousarray(iface["nrm"][out_v]))).any(1).sum()) if vo else 0
    I_d = list(iface["deltas"]) if iface["deltas"] else [np.zeros((N, 3), np.float32) for _ in names_out]
    key_same = list(c["target_names"]) == list(names_out) and all(_same_bits(np.ascontiguousarray(c["deltas"][k][:N][out_v]), np.ascontiguousarray(I_d[k][out_v])) for k in range(len(I_d)))
    cmap = {g[0]: g for g in c["groups"]}
    faces_same, n_pres = True, int((~removed).sum())
    for gi_, name in enumerate(g_names):
        keep = T_if[(G_if == gi_) & ~removed]
        got = cmap.get(name)
        if len(keep) == 0:
            continue
        if got is None or not np.array_equal(got[1][:len(keep)], keep) or got[2] != g_mat[name]:
            faces_same = False
    rcanon = recon["canon_by_mat"]
    mats_same = len(cg.js["materials"]) >= len(mat_names) and all(
        [m.get("name") for m in cg.js["materials"]][i] == nm and cg.canon_material(i) == (rcanon[nm] if nm in rcanon else ig.canon_material(i)) for i, nm in enumerate(mat_names))
    written_images = {_sha_bytes(d) for d, _m in cg.images}
    images_same = set(recon["evidence"]["outputs"]["material_images_sha256"]) <= written_images and all(cg.canon_material(book.mat_by_name[nm]) == book.mat_canon[nm] for nm in book.mat_by_name)
    # preserved faces must touch no vertex that is not an original, identical one
    proof = {"vertices_outside_windows": vo, "faces_outside_windows": n_pres, "max_abs_position_delta": delta, "uv_identical": bool(uv_same), "normals_as_declared_identical": bool(nrm_same),
             "window_normals_identical": bool(win_nrm_same), "interface_normals_replaced_outside_windows": iface_nrm_replaced,
             "material_assignment_identical": bool(mats_same and faces_same), "reconstructed_images_identical": bool(images_same), "positions_identical": bool(pos_same), "shape_keys_identical": bool(key_same), "faces_identical": bool(faces_same),
             "orphan_vertices": int(n_out - len(np.unique(np.concatenate([g[1].ravel() for g in c["groups"]]))))}
    bad = [k for k in ("positions_identical", "uv_identical", "normals_as_declared_identical", "window_normals_identical", "material_assignment_identical", "reconstructed_images_identical",
                       "shape_keys_identical", "faces_identical") if not proof[k]]
    if bad or delta != 0.0:
        raise ProducerRefused(f"protected region proof failed after writing: {bad or ['position delta']}")
    return proof
