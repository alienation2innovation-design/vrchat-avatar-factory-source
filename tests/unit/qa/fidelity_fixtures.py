"""SYNTHETIC fixtures for the GAP-5 fidelity measurement core: a procedural 'head' sphere with an iris patch, GLB writers, frozen cameras, a scratch repo layout.
Nothing here is Relay geometry or Relay appearance evidence."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from factory.qa import face_fidelity as FF
from factory.qa import face_local_defects as FLD

CLASS = FF.CLASS_SOURCE_COPY

IFACE_BYTES = b"scaffold-topology-interface"
IFACE = hashlib.sha256(IFACE_BYTES).hexdigest()
SRC_PATH = "builds/_vault/src/model.glb"
CONTRACT_REL = "contracts/identity/visual/relay.json"
ASSEMBLY_REL = "contracts/assembly/relay-face-assembly.json"
RES = 96
THRESHOLDS = {"matched_view_max": {"depth_p95_norm": 0.01, "silhouette_mismatch": 0.02, "normal_p99_deg": 10.0, "material_mismatch": 0.01},
              "normal_p99_deg_max": 10.0, "material_mismatch_max": 0.01}
# frozen APPEARANCE limits for the (untextured) synthetic head; appearance-specific controls live in appearance_fixtures.py
APPEARANCE_THRESHOLDS = {"matched_view_max": {"albedo_err_mean": 0.02, "albedo_err_p95": 0.05, "albedo_bad_fraction": 0.01, "detail_ratio": 1.25, "uv_displacement_p95": 0.01, "missing_texture_fraction": 0.01,
                                              "black_excess_fraction": 0.01, "emissive_loss_fraction": 0.05, "spurious_emissive_mean": 0.01},
                         "matched_view_min": {"detail_ratio": 0.8}, "global_max": {"texture_pixel_mismatch_fraction": 0.0}, "max_mask_area_fraction": 0.5, "eye_views": {}}


def permissive_local_thresholds(spec=None):
    """A syntactically complete local-defect block whose limits no synthetic candidate reaches (tests of the plumbing, not of a limit).  Real limits come from calibration."""
    spec = spec or FLD.DEFAULT_SPEC
    mx, mn = FLD.required_keys(spec)
    return {"schema": FLD.THRESHOLD_SCHEMA, "spec": spec, "max": {k: 1.0e9 for k in mx}, "min": {k: -1.0e9 for k in mn}}


LOCAL_THRESHOLDS = permissive_local_thresholds()


def classes(thresholds=None, appearance=None, local=None):
    """The contract's `threshold_classes` block: the named class source_copy_integrity and the EMPTY optimized_carrier slot."""
    return {FF.CLASS_SOURCE_COPY: {"thresholds": THRESHOLDS if thresholds is None else thresholds, "appearance_thresholds": APPEARANCE_THRESHOLDS if appearance is None else appearance,
                                   "local_defect_thresholds": LOCAL_THRESHOLDS if local is None else local},
            FF.CLASS_OPTIMIZED_CARRIER: None}


def uv_sphere(n_lat=48, n_lon=96, radius=1.0, center=(0.0, 0.0, 0.0)):
    lat = np.linspace(0, np.pi, n_lat + 1)
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    d = np.stack([np.sin(la) * np.cos(lo), np.cos(la), np.sin(la) * np.sin(lo)], -1).reshape(-1, 3)
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            c, e = (i + 1) * n_lon + j, (i + 1) * n_lon + (j + 1) % n_lon
            faces += [(a, c, b), (b, c, e)]
    return d * radius + np.asarray(center), np.array(faces, np.int64), d.copy()


def _iris_mask(positions, faces, center=(0.0, 0.0, 1.0), cos_min=0.93):
    c = positions[faces].mean(1)
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    return (c @ (np.asarray(center) / np.linalg.norm(center))) > cos_min


def head(*, flatten=1.0, bump=0.0, swap_iris=False, n_lat=48, n_lon=96):
    """(positions, faces, normals, face_material_names).  The 'iris' patch is the cap facing +z."""
    p, f, n = uv_sphere(n_lat, n_lon)
    iris = _iris_mask(p, f)
    if bump:
        q = np.exp(-(np.linalg.norm(p - np.array([0.0, 0.0, 1.0]), axis=1) / 0.35) ** 2)
        p = p + n * (bump * q)[:, None]
    p = p * np.array([1.0, 1.0, flatten])
    mats = np.where(iris, "iris", "skin")
    if swap_iris:
        mats = np.full(len(f), "skin")
    return p, f, n, mats


def _pack(blob: bytearray, arr: np.ndarray) -> tuple:
    while len(blob) % 4:
        blob.append(0)
    off = len(blob)
    blob += arr.tobytes()
    return off, arr.nbytes


_SRC_SHA = []


def source_sha() -> str:
    """sha256 of the (deterministic) synthetic source GLB written by build_env."""
    if not _SRC_SHA:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            _SRC_SHA.append(write_glb(Path(d) / "s.glb", source_parts()))
    return _SRC_SHA[0]


def registration_meta(src_sha=None, matrix=None, *, target_sha="b" * 64, role="budget_to_source_registration", synthetic=False) -> dict:
    """asset.extras.relay_face_metadata of a SYNTHETIC producer candidate: a REAL-shaped budget->source registration (id recomputed by the producer's own function)."""
    from factory.qa import face_producer as FP
    src_sha = src_sha or source_sha()
    m = np.eye(4) if matrix is None else np.asarray(matrix, float)
    rid = FP.registration_identity(m, source_sha256=src_sha, target_sha256=target_sha, role=role)
    t = {"role": role, "source_sha256": src_sha, "target_sha256": target_sha, "target_to_source_gltf": m.tolist()}
    return {"schema": "relay-face-metadata/1", "synthetic_control": synthetic, "registration_id": rid,
            "registration": {"available": True, "registration_id": rid, "role": role, "transform": t, "origin": "scaffold"}}


def write_glb(path, parts, *, marker=None, metadata="default") -> str:
    """parts: [{'name', 'positions', 'faces', 'normals', 'materials': per-face names}].  One node + one mesh per part, one primitive per material.
    A candidate (first part Relay_Body) carries an identity budget->source registration unless metadata is given (None = none)."""
    if metadata == "default":
        metadata = registration_meta() if parts and parts[0]["name"] == "Relay_Body" else None
    blob, views, accessors, meshes, nodes, mats = bytearray(), [], [], [], [], []
    mindex = {}

    def acc(arr, ctype, typ, target):
        off, size = _pack(blob, arr)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": size, "target": target})
        a = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
        if ctype == 5126 and typ == "VEC3":
            a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(a)
        return len(accessors) - 1

    for part in parts:
        p = np.asarray(part["positions"], np.float32)
        nrm = np.asarray(part["normals"], np.float32)
        pa, na = acc(p, 5126, "VEC3", 34962), acc(nrm, 5126, "VEC3", 34962)
        prims = []
        names = np.asarray(part["materials"])
        for mname in sorted(set(names.tolist())):
            if mname not in mindex:
                mindex[mname] = len(mats)
                mats.append({"name": mname})
            idx = np.asarray(part["faces"], np.uint32)[names == mname].reshape(-1)
            prims.append({"attributes": {"POSITION": pa, "NORMAL": na}, "indices": acc(idx, 5125, "SCALAR", 34963), "material": mindex[mname]})
        meshes.append({"primitives": prims})
        nodes.append({"name": part["name"], "mesh": len(meshes) - 1})
    asset = {"version": "2.0", "generator": "fidelity_fixtures"}
    if marker is not None:
        asset["extras"] = {"region_packet": marker}
    if metadata is not None:
        asset.setdefault("extras", {})["relay_face_metadata"] = metadata
    doc = {"asset": asset, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": accessors,
           "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def source_parts():
    p, f, n, m = head()
    return [{"name": "Meshy_Source", "positions": p, "faces": f, "normals": n, "materials": m}]


def candidate_parts(*, eyes=True, nodes=("Relay_Body", "Relay_LeftEye", "Relay_RightEye"), **head_kw):
    p, f, n, m = head(**head_kw)
    parts = [{"name": "Relay_Body", "positions": p, "faces": f, "normals": n, "materials": m}]
    for name, x in (("Relay_LeftEye", -0.3), ("Relay_RightEye", 0.3)):
        if name in nodes:
            ep, ef, en = uv_sphere(8, 12, 0.1, (x, 0.2, 0.2 if eyes else 1.4))         # hidden inside the head unless eyes=False
            parts.append({"name": name, "positions": ep, "faces": ef, "normals": en, "materials": np.full(len(ef), "skin")})
    return parts


def cameras():
    base = {"projection": "orthographic", "ortho_scale": 2.4, "resolution": [RES, RES], "length_scale": 1.0, "up": [0, 1, 0], "target": [0, 0, 0]}
    return [{"name": "front", "position": [0, 0, 5], **base}, {"name": "profile_right", "position": [5, 0, 0], **base},
            {"name": "three_quarter_right", "projection": "perspective", "fov_y_deg": 30.0, "near": 0.1, "resolution": [RES, RES], "length_scale": 1.0, "up": [0, 1, 0],
             "target": [0, 0, 0], "position": [3.2, 1.0, 4.0]}]


def transition_masks():
    """A disk around the iris cap boundary in each view (front: centred; right profile / 3/4: wherever the cap projects - computed from the camera)."""
    out = {}
    cap_edge = np.array([[np.sin(np.arccos(0.93)) * np.cos(t), np.sin(np.arccos(0.93)) * np.sin(t), 0.93] for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
    for c in cameras():
        cam = FF.normalize_camera(c)
        sx, sy, _ = FF._project(cam, cap_edge)
        cx, cy = sx.mean(), sy.mean()
        r = float(np.hypot(sx - cx, sy - cy).max()) + 3.0
        yy, xx = np.mgrid[0:RES, 0:RES]
        out[c["name"]] = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r
    return out


def synthetic_continuity(masks, guard_px=2, ring_px=5):
    """SYNTHETIC continuity definition v2 for pixel-space fixtures: the guard band is the transition mask dilated by guard_px and the skin ring the next ring_px.  Real Relay masks come
    from factory.qa.face_masks.build_masks (mm in the eye plane); this exists only so synthetic worlds can freeze a v2 pair."""
    from scipy import ndimage as ndi
    g = {n: ndi.binary_dilation(np.asarray(m, bool), iterations=guard_px) for n, m in masks.items()}
    r = {n: ndi.binary_dilation(g[n], iterations=ring_px) & ~g[n] for n in masks}
    return {"version": FF.CONTINUITY_VERSION, "definition": {"synthetic": True, "guard_px": guard_px, "ring_px": ring_px}, "guard": g, "ring": r}


def build_env(root, *, candidate=None, thresholds=THRESHOLDS, operational=True, freeze_thresholds=True, masks=True, cams=None, source_parts_=None,
              appearance_thresholds=APPEARANCE_THRESHOLDS, freeze_appearance=True, local_thresholds=None, freeze_local=True, continuity=True, rim_inputs=None):
    """Scratch repo layout under `root`: assembly contract with the interface hash, source GLB, contract, frozen source captures + manifest, candidate GLB."""
    root = Path(root)
    (root / "contracts/assembly").mkdir(parents=True, exist_ok=True)
    (root / ASSEMBLY_REL).write_text(json.dumps({"interface_inputs": [{"role": "eye_topology_interface", "sha256": IFACE}]}), encoding="utf-8")
    (root / "builds/_work/iface").mkdir(parents=True, exist_ok=True)
    (root / "builds/_work/iface/interface.glb").write_bytes(IFACE_BYTES)
    src_sha = write_glb(root / SRC_PATH, source_parts_ or source_parts())
    cams = cams or cameras()
    contract = {"schema": "af-visual-identity/1", "status": "OPERATIONAL" if operational else "DRAFT_UNMEASURED", "operational_use": "ALLOWED" if operational else "REFUSED",
                "source": {"path": SRC_PATH, "sha256": src_sha}, "cameras": {"names": [c["name"] for c in cams], "definitions": cams},
                "threshold_classes": classes(thresholds, appearance_thresholds, local_thresholds),
                "missing_for_operational_use": []}
    cpath = root / CONTRACT_REL
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(contract), encoding="utf-8")
    man = FF.capture_source(root, source_path=root / SRC_PATH, contract_path=cpath, cameras=cams, out_dir=root / "builds/_work/relay-source-capture",
                            thresholds=thresholds if freeze_thresholds else None, transition_masks=transition_masks() if masks else None,
                            appearance_thresholds=appearance_thresholds if freeze_appearance else None,
                            local_defect_thresholds=(LOCAL_THRESHOLDS if local_thresholds is None else local_thresholds) if freeze_local else None, threshold_class=CLASS,
                            continuity=(synthetic_continuity(transition_masks()) if continuity is True else (continuity or None)) if masks else None, rim_inputs=rim_inputs)
    cand = root / "builds/_work/cand/candidate.glb"
    write_glb(cand, candidate if candidate is not None else candidate_parts())
    return {"root": root, "source": root / SRC_PATH, "contract": cpath, "manifest": man, "candidate": cand, "out": root / "builds/_work/relay-fidelity", "src_sha": src_sha}


def measure(env, **over):
    kw = dict(candidate_path=env["candidate"], source_path=env["source"], contract_path=env["contract"], capture_manifest_path=env["manifest"], out_dir=env["out"], threshold_class=CLASS)
    kw.update(over)
    return FF.measure(env["root"], **kw)
