"""glTF export of the authored face body (shape keys) and the eyeball objects (origin at the sphere centre)."""
from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np

from factory.dcc import gltf


WHOLE_FACE_NODE = "Relay_Body"
REGION_WINDOW_NODE = "Relay_RegionWindow"
EYE_NODES = ("Relay_LeftEye", "Relay_RightEye")
SIDECAR_NAME = "region-packet.json"
PACKET_KIND = "REGION_ONLY"
PACKET_FIELDS = ("packet_kind", "authored_sides", "result_kind", "certifiable", "source_sha256", "editable_regions", "protected_regions")
PACKET_FORMAT = "region-packet-index/1"      # docs/afgen/relay-baseline/PACKET-FORMAT.md: explicit index map + replaced-interface declarations + registration identity
PRODUCER_FIELDS = ("packet_format", "product", "lineage", "control_set_hash", "source_sha256", "interface_sha256", "index_map_sha256", "index_map_file", "registration_id", "registration")
INDEX_MAP_FILE = "relay-eye-author.npz"


class ExportRefused(Exception):
    """An export that would present a partial authoring as a whole face (or a partial one without its packet marker)."""


def _pad(b, f=b"\x00"):
    return b + f * (-len(b) % 4)


def region_window(positions, tris_by_group, authored_centres, excluded_centres, include_radius_m, exclude_radius_m):
    """Bounded local face window for a REGION_ONLY packet (pure numpy).  A triangle is kept when its centroid is within `include_radius_m` of an authored opening centre
    and farther than `exclude_radius_m` from every excluded (unauthored) opening centre.  Returns {group: kept triangle array}.  Raises when nothing remains."""
    P = np.asarray(positions, float)
    out, kept = {}, 0
    for name, tris in tris_by_group.items():
        tris = np.asarray(tris, np.int64).reshape(-1, 3)
        if not len(tris):
            out[name] = tris
            continue
        cen = P[tris].mean(1)
        keep = np.zeros(len(tris), bool)
        for c in authored_centres:
            keep |= np.linalg.norm(cen - np.asarray(c, float), axis=1) < include_radius_m
        for c in excluded_centres:
            keep &= np.linalg.norm(cen - np.asarray(c, float), axis=1) >= exclude_radius_m
        out[name] = tris[keep]
        kept += int(keep.sum())
    if not kept:
        raise ExportRefused("the region window is empty")
    return out


# ------------------------------------------------------------------ explicit window declaration (the exporter CHOOSES the window; it RECORDS explicit lists; the producer never re-derives)
def _fp():
    from factory.qa import face_producer as FP         # lazily: pure numpy, shared canonical hashing so exporter and producer cannot drift
    return FP


def _tri_keys(tris, m):
    t = np.sort(np.asarray(tris, np.int64).reshape(-1, 3), axis=1)
    return (t[:, 0] * m + t[:, 1]) * m + t[:, 2]


def interface_faces_missing_from(interface_glb, final_tris):
    """Triples of the interface faces that no longer exist in `final_tris` (the working mesh's faces after authoring): the faces the authoring REMOVED."""
    _names, T, _G, N = _fp().interface_faces(interface_glb)
    keep = np.isin(_tri_keys(T, N + 1), _tri_keys(final_tris, N + 1))
    return T[~keep]


def interface_face_ids(interface_glb, tris):
    """Ids (canonical interface face order) of the interface faces with exactly these vertex triples.  A triple that is absent or ambiguous is a refusal."""
    _names, T, _G, N = _fp().interface_faces(interface_glb)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(tris):
        return np.zeros(0, np.int64)
    keys = _tri_keys(T, N + 1)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    q = _tri_keys(tris, N + 1)
    lo, hi = np.searchsorted(sk, q, "left"), np.searchsorted(sk, q, "right")
    if (hi - lo != 1).any():
        raise ExportRefused("%d declared interface faces are absent from, or ambiguous in, the interface" % int((hi - lo != 1).sum()))
    return np.sort(order[lo])


def window_declaration(vertex_index_map, interface_glb, removed_interface_face_ids=None):
    """The explicit declaration recorded in the npz.  Window vertices = the interface vertices the packet maps to (+ the vertices of interface faces the authoring
    removed inside the window); replaced faces = every interface face lying wholly in the window (+ those removed faces); the directed boundary of the replaced set."""
    FP = _fp()
    _names, T, _G, N = FP.interface_faces(interface_glb)
    vm = np.asarray(vertex_index_map, np.int64)
    w = np.zeros(N, bool)
    w[vm[vm < N]] = True
    rem = np.asarray(removed_interface_face_ids if removed_interface_face_ids is not None else [], np.int64)
    if len(rem):
        w[T[rem].ravel()] = True
    rep = w[T].all(1) if len(T) else np.zeros(0, bool)
    if len(rem):
        rep[rem] = True
    if not rep.any():
        raise ExportRefused("the window replaces no interface face")
    return {"n_interface": int(N), "window_vertex_ids": np.nonzero(w)[0].astype(np.int64), "replaced_interface_faces": np.nonzero(rep)[0].astype(np.int64),
            "boundary_directed_edges": FP.directed_boundary_edges(T[rep])}


def vertex_uv_set_for(vertex_index_map, owner, n_interface):
    """Per packet vertex: the interface PRIMITIVE whose UV set its UV belongs to (0 = budget chart, 1 = patch chart: the exporter merges UV with `owner == 1` -> patch), -1 for a
    packet-added vertex (index >= n_interface).  Declared explicitly so the producer never infers which UV set a packet vertex carries."""
    vm = np.asarray(vertex_index_map, np.int64)
    ow = np.asarray(owner)
    out = np.full(vm.shape, -1, np.int64)
    inside = vm < int(n_interface)
    out[inside] = (ow[vm[inside]] == 1).astype(np.int64)
    return out


def declaration_arrays(vertex_index_map, decl, vertex_uv_set=None):
    """The arrays the npz must carry (names fixed by face_producer.DECLARATION_ARRAYS; `vertex_uv_set` is the per-primitive-UV declaration of the real interface layout)."""
    out = {"vertex_index_map": np.asarray(vertex_index_map, np.int64), "window_vertex_ids": decl["window_vertex_ids"], "replaced_interface_faces": decl["replaced_interface_faces"],
           "boundary_directed_edges": decl["boundary_directed_edges"], "n_interface": np.int64(decl["n_interface"])}
    if vertex_uv_set is not None:
        out["vertex_uv_set"] = np.asarray(vertex_uv_set, np.int64)
    return out


def registration_from_evidence(path, *, source_sha256, target_sha256, scale=None, field="acceptance.normal_surface.target_to_source_gltf"):
    """The registration object (identity RECOMPUTED from the transform bytes, role and source/target hashes) read from the registration evidence file
    (`.local/relay-normal-surface-*/body-point.json`).  The file itself is evidence, never committed; only the object and its hash-derived identity travel."""
    FP = _fp()
    raw = Path(path).read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    cs = doc.get("construction_source") or {}
    if (cs.get("source") or {}).get("sha256") != source_sha256 or (cs.get("target") or {}).get("sha256") != target_sha256:
        raise ExportRefused("the registration evidence registers another source/target than this run (foreign registration)")
    node = doc
    for k in field.split("."):
        node = node[k]
    m = np.asarray(node, float)
    try:
        rid = FP.registration_identity(m, source_sha256=source_sha256, target_sha256=target_sha256)
    except FP.ProducerRefused as exc:
        raise ExportRefused(str(exc)) from exc
    s_mean = float(np.mean(np.linalg.norm(m[:3, :3], axis=0)))
    if scale is not None and abs(float(scale) - s_mean) > 1e-6:
        raise ExportRefused("the run's target_to_source_scale %r is not the registration matrix's scale %r" % (scale, s_mean))
    return {"schema": "af-registration/1", "registration_id": rid, "role": FP.REGISTRATION_ROLE, "source_sha256": source_sha256, "target_sha256": target_sha256,
            "target_to_source_gltf": m.tolist(), "target_to_source_scale": float(scale) if scale is not None else s_mean,
            "evidence": {"file_name": Path(path).name, "file_sha256": hashlib.sha256(raw).hexdigest(), "field": field}}


def producer_packet_fields(vertex_index_map, decl, *, product, lineage, control_set_hash, interface_sha256, registration, vertex_uv_set=None):
    """The fields that make a packet producer-eligible (merged into the marker and the sidecar).  `index_map_sha256` is the CONTENT hash of the declaration."""
    FP = _fp()
    return {"packet_format": PACKET_FORMAT, "product": product, "lineage": lineage, "control_set_hash": control_set_hash, "interface_sha256": interface_sha256,
            "index_map_sha256": FP.index_map_content_sha256(vertex_index_map, decl["window_vertex_ids"], decl["replaced_interface_faces"], decl["boundary_directed_edges"], decl["n_interface"],
                                                     vertex_uv_set=vertex_uv_set),
            "index_map_file": INDEX_MAP_FILE, "registration_id": registration["registration_id"], "registration": registration}


def check_producer_fields(packet):
    """Raise ExportRefused unless the packet carries every producer-eligibility field and a self-consistent registration identity."""
    FP = _fp()
    miss = [f for f in PRODUCER_FIELDS if f not in packet]
    if miss:
        raise ExportRefused("region packet metadata lacks the producer-eligibility field(s) %s" % ", ".join(miss))
    if packet["packet_format"] != PACKET_FORMAT:
        raise ExportRefused("packet_format must be %s" % PACKET_FORMAT)
    for k in ("control_set_hash", "source_sha256", "interface_sha256", "index_map_sha256"):
        if not FP._is_sha(packet[k]):
            raise ExportRefused("%s must be a lowercase sha256" % k)
    why = FP.registration_problems(packet["registration"], source_sha256=packet["source_sha256"])
    if why or packet["registration"].get("registration_id") != packet["registration_id"]:
        raise ExportRefused("registration: %s" % ("; ".join(why) or "registration_id disagrees with the registration object"))


def index_map_binding_problems(packet_glb):
    """Re-read what was WRITTEN (sidecar + npz beside the packet) and recompute the binding; [] when the sidecar's index_map_sha256 is the npz's content hash."""
    FP = _fp()
    d = Path(packet_glb).parent
    try:
        sc = json.loads((d / SIDECAR_NAME).read_text("utf-8"))
        with np.load(d / INDEX_MAP_FILE, allow_pickle=False) as z:
            got = FP.index_map_content_sha256(z["vertex_index_map"], z["window_vertex_ids"], z["replaced_interface_faces"], z["boundary_directed_edges"], int(z["n_interface"]),
                                              vertex_uv_set=(z["vertex_uv_set"] if "vertex_uv_set" in z.files else None))
    except (OSError, ValueError, KeyError) as exc:
        return ["index map binding unreadable: %s" % exc]
    return [] if sc.get("index_map_sha256") == got else ["sidecar index_map_sha256 %s is not the npz content hash %s" % (str(sc.get("index_map_sha256"))[:12], got[:12])]


def update_sidecar(glb_path, **fields):
    """Add final fields (result_kind, run_status) to the sidecar written at export time.  `certifiable` stays false."""
    p = Path(glb_path).with_name(SIDECAR_NAME)
    doc = json.loads(p.read_text("utf-8"))
    doc.update(fields)
    doc["certifiable"] = False
    p.write_text(json.dumps(doc, indent=1, default=str), "utf-8")
    return p


def check_packet(face_name, eye_names, packet):
    """Raise ExportRefused unless the node inventory and the packet agree.  A whole face (`Relay_Body`) requires BOTH eyes and no REGION_ONLY claim; anything partial
    requires a REGION_ONLY packet naming exactly the authored eyes and must not use the whole-face node name."""
    names = set(eye_names)
    complete = set(EYE_NODES) <= names
    if face_name == WHOLE_FACE_NODE and not complete:
        raise ExportRefused("refusing a whole-face export (%s) without %s: a partial authoring must be a %s window, not a face"
                            % (WHOLE_FACE_NODE, ", ".join(sorted(set(EYE_NODES) - names)), REGION_WINDOW_NODE))
    if complete and face_name == WHOLE_FACE_NODE:
        if packet is not None and packet.get("packet_kind") == PACKET_KIND:
            raise ExportRefused("a complete face cannot carry a REGION_ONLY marker")
        return
    if packet is None:
        raise ExportRefused("a partial export requires region packet metadata")
    miss = [f for f in PACKET_FIELDS if f not in packet]
    if miss:
        raise ExportRefused("region packet metadata lacks %s" % ", ".join(miss))
    if packet["packet_kind"] != PACKET_KIND or packet["certifiable"] is not False:
        raise ExportRefused("a partial export must be REGION_ONLY and certifiable=false")
    if face_name == WHOLE_FACE_NODE:
        raise ExportRefused("a REGION_ONLY packet must not use the whole-face node name %s" % WHOLE_FACE_NODE)
    want = sorted("Relay_%sEye" % ("Left" if s_ == "left" else "Right") for s_ in packet["authored_sides"])
    if sorted(names) != want:
        raise ExportRefused("eye nodes %s do not match authored_sides %s" % (sorted(names), packet["authored_sides"]))


def write_author_glb(path, face, eyes, interface_glb, eye_atlas_png, target_names, generator, flat_materials=None, textured_materials=None, patch_atlas_png=None, packet=None,
                     require_producer_fields=False):
    """face: dict(positions, normals, uv, groups=[(name, tris, material)], deltas=[(n,3) per target], name)
    eyes: list of dict(name, centre, vertices (relative to centre), normals, uv, tris, extras).
    require_producer_fields: a producer-eligible packet (the real tool always sets it) must carry the packet_format fields (see check_producer_fields)."""
    check_packet(face["name"], [e_["name"] for e_ in eyes], packet)
    if packet is not None and require_producer_fields:
        check_producer_fields(packet)
    d, binary = gltf._read_container(Path(interface_glb))
    chunks, views, acc = [], [], []

    def add(data, target=None):
        off = sum(len(c) for c in chunks)
        chunks.append(_pad(bytes(data)))
        v = dict(buffer=0, byteOffset=off, byteLength=len(data))
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def accessor(view, comp, count, typ, mn=None, mx=None):
        a = dict(bufferView=view, componentType=comp, count=count, type=typ)
        if mn is not None:
            a["min"], a["max"] = mn, mx
        acc.append(a)
        return len(acc) - 1

    def vec(arr, typ, target=34962, minmax=False):
        a = np.ascontiguousarray(arr, np.float32)
        mn = a.min(0).tolist() if minmax else None
        mx = a.max(0).tolist() if minmax else None
        return accessor(add(a.tobytes(), target), 5126, len(a), typ, mn, mx)

    def idx(arr):
        a = np.ascontiguousarray(arr, np.uint32).ravel()
        return accessor(add(a.tobytes(), 34963), 5125, len(a), "SCALAR", [int(a.min())], [int(a.max())])
    images, textures = [], []
    for im in d["images"]:
        payload, _ = gltf._view_bytes(d, [binary], im["bufferView"])
        images.append(dict(bufferView=add(bytes(payload)), mimeType=im["mimeType"]))
    for tx in d["textures"]:
        textures.append(dict(tx))
    mats = [dict(m) for m in d["materials"]]
    MAT = dict(budget=0, patch=1)
    if patch_atlas_png is not None:                                 # the repainted clean-lid atlas replaces the painted patch image (same size, same uv)
        src_i = textures[mats[MAT["patch"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
        images[src_i] = dict(bufferView=add(patch_atlas_png), mimeType="image/png")
    if eye_atlas_png is not None:                                   # legacy: the shared painted-eye atlas (rejected method; kept for the must-fail fixtures only)
        images.append(dict(bufferView=add(eye_atlas_png), mimeType="image/png"))
        textures.append(dict(source=len(images) - 1, sampler=0))
        mats.append(dict(name="eye_painted_original", pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(textures) - 1, texCoord=0), metallicFactor=0.0, roughnessFactor=0.35),
                         doubleSided=True))
        MAT["eye"] = len(mats) - 1
    for k_, e_ in enumerate(eyes):                                   # one PROCEDURAL texture per eyeball
        if e_.get("png") is not None:
            images.append(dict(bufferView=add(e_["png"]), mimeType="image/png"))
            textures.append(dict(source=len(images) - 1, sampler=0))
            mats.append(dict(name="eyeball_procedural_%s" % e_["name"], pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(textures) - 1, texCoord=0), metallicFactor=0.0, roughnessFactor=0.28),
                             doubleSided=False))
            e_["material_index"] = len(mats) - 1
    for name_, png_ in (textured_materials or {}).items():            # clean authored textures (the lid gradient)
        images.append(dict(bufferView=add(png_), mimeType="image/png"))
        textures.append(dict(source=len(images) - 1, sampler=0))
        mats.append(dict(name=name_, pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(textures) - 1, texCoord=0), metallicFactor=0.0, roughnessFactor=0.9), doubleSided=True))
        MAT[name_] = len(mats) - 1
    flat = dict(socket=(0.12, 0.07, 0.06, 1.0))
    flat.update(flat_materials or {})
    for name_, rgba in flat.items():
        mats.append(dict(name=name_, pbrMetallicRoughness=dict(baseColorFactor=list(rgba), metallicFactor=0.0, roughnessFactor=0.85), doubleSided=True))
        MAT[name_] = len(mats) - 1
    # ---- face body
    pos = np.asarray(face["positions"], np.float32)
    a_pos = vec(pos, "VEC3", minmax=True)
    a_nrm = vec(face["normals"], "VEC3")
    a_uv = vec(face["uv"], "VEC2")
    targets = []
    for dl in face["deltas"]:
        dl = np.asarray(dl, np.float32)
        targets.append(dict(POSITION=vec(dl, "VEC3", minmax=True)))
    prims = []
    for name, tris, mat in face["groups"]:
        if not len(tris):
            continue
        prims.append(dict(attributes=dict(POSITION=a_pos, NORMAL=a_nrm, TEXCOORD_0=a_uv), indices=idx(tris), material=MAT[mat], mode=4, targets=targets,
                          extras=dict(group=name)))
    meshes = [dict(name=face["name"], primitives=prims, weights=[0.0] * len(targets), extras=dict(targetNames=list(target_names)))]
    nodes = [dict(name=face["name"], mesh=0)]
    for k, e in enumerate(eyes):
        ap = vec(np.asarray(e["vertices"], np.float32), "VEC3", minmax=True)
        an = vec(e["normals"], "VEC3")
        au = vec(e["uv"], "VEC2")
        meshes.append(dict(name=e["name"], primitives=[dict(attributes=dict(POSITION=ap, NORMAL=an, TEXCOORD_0=au), indices=idx(e["tris"]), material=e.get("material_index", MAT.get("eye", 0)), mode=4)]))
        nodes.append(dict(name=e["name"], mesh=k + 1, translation=[float(x) for x in e["centre"]], extras=e.get("extras", {})))
    asset = dict(version="2.0", generator=generator)
    if packet is not None:
        packet = dict(packet, schema="region-packet/1")     # the schema's own identity (schema/region-packet-1.schema.json); stamped here so marker and sidecar validate
        asset["extras"] = dict(region_packet={k_: v_ for k_, v_ in packet.items() if k_ != "candidate_sha256"})      # the candidate hash is a self-hash: sidecar only
    doc = dict(asset=asset, scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, materials=mats, images=images,
               textures=textures, samplers=d.get("samplers", [dict(magFilter=9729, minFilter=9987)]), bufferViews=views, accessors=acc,
               buffers=[dict(byteLength=sum(len(c) for c in chunks))])
    js = _pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    bin_ = b"".join(chunks)
    out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(bin_))
    out += struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(bin_), b"BIN\x00") + bin_
    Path(path).write_bytes(out)
    sha = hashlib.sha256(out).hexdigest()
    if packet is not None:
        Path(path).with_name(SIDECAR_NAME).write_text(json.dumps(dict(packet, candidate_sha256=sha, candidate_file=Path(path).name), indent=1, default=str), "utf-8")
    return sha
