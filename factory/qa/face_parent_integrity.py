"""CANDIDATE_PARENT_INTEGRITY (Phase 5): prove an authored candidate has not damaged its EXACT PARENT carrier outside the declared writable region.  Host only: numpy + scipy; no rendering,
no Blender, no source comparison.  Measures nothing against the Meshy source: that is CARRIER_SOURCE_FIDELITY, a separate obligation that keeps failing closed on its own.

WHY A PAIRED GATE.  Phase 4 compared every candidate with the Meshy source; the carrier itself carries about 1.25 mm of local error, so an absolute residual cannot see a 1-2 mm dent introduced by
an edit.  Against the exact parent that floor is zero by construction: outside the writable mask a legitimate candidate IS the parent, bit for bit, because the same bytes were never touched.

IDENTITY GATE, NOT A STATISTICAL ONE.  Every tolerance below is declared from a numeric-format mechanism (float32 positions, float32 unit normals, float32 UV, lossless 8-bit PNG, exact integer
topology) BEFORE any control is measured.  None is a fitted threshold.  Inside and across the writable boundary this gate says nothing: the source-fidelity and interface-continuity gates own that,
and exact-parent identity never prohibits authorised eye/socket work.

CONVENTIONS.  A carrier is flat arrays: P (n,3) f4 metres, N (n,3) f4, UV (n,2) f4 (v down), F (m,3) u4, FM (m,) i4, materials (list of glTF material dicts), tex {(material index, slot): uint8 (H,W,C)}.
A vertex is WRITABLE when the declared mask says so; a face is writable when ANY of its vertices is (it is a boundary or interior face of the region); every other vertex / face / texel is EXTERIOR.
A texel is writable when it lies within GUTTER_TEXELS of a texel covered by a writable face's UV triangle (the bake's own gutter dilation reaches that far)."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy import ndimage

from factory.qa import face_carrier_bake as CB

TOOL_NAME = "face_parent_integrity"
TOOL_VERSION = "2"
METRIC_VERSION = "parent-integrity-metrics/2: stored-normal angle = atan2(|a x b|, a . b) on inputs normalised in float64; zero-length or non-finite exterior normals are refused (UNMEASURED = violated)"
NORMAL_MIN_LENGTH = 1e-12          # a stored normal shorter than this has no direction

# ---- declared tolerances.  Violation means value > limit.  Mechanisms in comments; none comes from a measurement.
LIMITS = {
    "pos_disp_max_mm": 0.001,                 # float32 positions at |x| <= 1 m have ulp 6e-8 m = 6e-5 mm: 1 micron is above any export round-trip and far below any edit
    "pos_disp_component_area_mm2": 0.0,       # any connected area of exterior faces with a displaced vertex
    "face_flip_component_mm2": 0.0,           # a geometric face normal reversed (fold-over) outside the mask
    "normal_angle_max_deg": 0.01,             # stored unit normals are float32: round-trip angle ~1e-5 deg; 0.01 deg is 1000x that and below any authored change
    "normal_flip_component_mm2": 0.0,         # stored normal reversed (dot < 0): connected area of faces touching a flipped exterior vertex
    "uv_disp_max": 1e-6,                      # float32 UV in [0,1]: ulp 6e-8
    "material_face_mismatch_faces": 0,        # integer
    "material_def_mismatch": 0,               # integer: canonical material definition (factors, alpha, texture SLOTS) of every material an exterior face uses
    "topology_mismatch": 0,                   # integer: vertex count, face index buffer and face material array hash
    "unmapped_faces": 0,                      # integer: faces valid in the parent but without a valid material / finite UV / non-degenerate chart in the candidate
    "tex_slot_mismatch": 0,                   # integer: a (material, slot) texture present in one carrier and absent in the other, or of a different size
    "tex_absdiff_max_levels": 0,              # lossless PNG: exterior texels are bit-identical
    "tex_blockmean_max_x4_levels": 0.0,       # parent-space texture difference at three scales: 1 texel, 4x4 and 16x16 block means of the per-texel mean |difference|
    "tex_blockmean_max_x16_levels": 0.0,
    "tex_changed_area_mm2": 0.0,              # connected surface area of faces whose own chart texels changed
}
GUTTER_TEXELS = 6                              # == face_carrier_bake.Settings.gutter_texels
BLOCKS = (4, 16)
SLOTS = ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "emissiveTexture", "occlusionTexture")
ATOL_CORRESPONDENCE = 0.0

FAMILIES = {
    "geometry": ("pos_disp_max_mm", "pos_disp_component_area_mm2", "face_flip_component_mm2"),
    "normals": ("normal_angle_max_deg", "normal_flip_component_mm2"),
    "uv_material": ("uv_disp_max", "material_face_mismatch_faces", "material_def_mismatch", "unmapped_faces"),
    "topology": ("topology_mismatch",),
    "texture": ("tex_slot_mismatch", "tex_absdiff_max_levels", "tex_blockmean_max_x4_levels", "tex_blockmean_max_x16_levels", "tex_changed_area_mm2"),
}


def declaration() -> dict:
    return {"schema": "relay-parent-integrity-declaration/2", "metric_version": METRIC_VERSION, "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "limits": dict(LIMITS), "gutter_texels": GUTTER_TEXELS, "blocks": list(BLOCKS),
            "slots": list(SLOTS), "families": {k: list(v) for k, v in FAMILIES.items()}, "writable_vertex": "declared mask (bool per vertex)", "writable_face": "any vertex writable",
            "writable_texel": f"within {GUTTER_TEXELS} texels of a texel covered by a writable face's UV triangle"}


class NormalRefused(ValueError):
    """A stored normal with no usable direction (zero length or non-finite)."""


def angle_deg(a, b) -> np.ndarray:
    """Per-row angle in degrees between two sets of vectors.  Inputs are normalised in float64 first (so the result is scale invariant) and the angle is atan2(|a x b|, a . b), which is exactly 0 for
    identical directions and well conditioned near 0 and 180 degrees (arccos(dot) turns 1e-7 of float rounding into 0.026 degrees: the Phase 5 run 1 defect).  Zero-length and non-finite inputs are REFUSED."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise NormalRefused("normal arrays must both be (n, 3)")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise NormalRefused("NON_FINITE_NORMAL")
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    if (la < NORMAL_MIN_LENGTH).any() or (lb < NORMAL_MIN_LENGTH).any():
        raise NormalRefused("ZERO_LENGTH_NORMAL")
    a, b = a / la[:, None], b / lb[:, None]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))


def canon(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Carrier:
    def __init__(self, P, N, UV, F, FM, materials, tex):
        self.P, self.N, self.UV = np.asarray(P, np.float32), np.asarray(N, np.float32), np.asarray(UV, np.float32)
        self.F, self.FM = np.asarray(F, np.uint32), np.asarray(FM, np.int32)
        self.materials, self.tex = list(materials), dict(tex)

    def clone(self):
        return Carrier(self.P.copy(), self.N.copy(), self.UV.copy(), self.F.copy(), self.FM.copy(), json.loads(json.dumps(self.materials)), {k: v.copy() for k, v in self.tex.items()})


# ---------------------------------------------------------------- hashes and binding
def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def canonical_material(m: dict) -> dict:
    """The material definition with every textureInfo `index` replaced by its SLOT name: texture CONTENT is compared separately, so a content change is not also a definition change."""
    def walk(o, slot=None):
        if isinstance(o, dict):
            return {k: ("<tex:" + slot + ">" if k == "index" and slot else walk(v, k if k in SLOTS else slot)) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v, slot) for v in o]
        return o
    return walk(json.loads(json.dumps(m)))


def correspondence(c: Carrier) -> dict:
    return {"vertices": int(len(c.P)), "faces": int(len(c.F)), "topology_sha256": canon([_sha(c.F), _sha(c.FM), int(len(c.P))]), "uv_sha256": _sha(c.UV),
            "material_sha256": canon([canonical_material(m) for m in c.materials]),
            "bake_sha256": canon({f"{k[0]}:{k[1]}": [list(v.shape), _sha(v)] for k, v in sorted(c.tex.items())})}


def mask_sha(writable) -> str:
    return _sha(np.asarray(writable, bool))


def bind(parent: Carrier, *, parent_path, parent_file_sha256, source_sha256, writable, candidate_file_sha256=None) -> dict:
    """The record a candidate must carry: exact parent path + sha256, correspondence / material / UV / bake hashes OF THE PARENT, the approved source hash and the writable mask hash."""
    cor = correspondence(parent)
    return {"schema": "relay-candidate-binding/1", "parent_path": str(parent_path), "parent_sha256": parent_file_sha256, "source_sha256": source_sha256, "topology_sha256": cor["topology_sha256"],
            "vertices": cor["vertices"], "faces": cor["faces"], "uv_sha256": cor["uv_sha256"], "material_sha256": cor["material_sha256"], "bake_sha256": cor["bake_sha256"],
            "writable_mask_sha256": mask_sha(writable), "writable_vertices": int(np.asarray(writable, bool).sum()), "candidate_sha256": candidate_file_sha256}


def binding_problems(binding: dict, parent: Carrier, *, parent_file_sha256, source_sha256, writable) -> list:
    """Why this binding does not describe the given parent / source / mask (empty = it does).  A candidate bound to another parent is refused before any comparison."""
    p = []
    if binding.get("schema") != "relay-candidate-binding/1":
        p.append("binding schema is not relay-candidate-binding/1")
    if binding.get("parent_sha256") != parent_file_sha256:
        p.append("PARENT_MISMATCH: the binding names a different parent file sha256")
    if binding.get("source_sha256") != source_sha256:
        p.append("SOURCE_MISMATCH: the binding names a different approved-source sha256")
    cor = correspondence(parent)
    for k in ("topology_sha256", "uv_sha256", "material_sha256", "bake_sha256"):
        if binding.get(k) != cor[k]:
            p.append(f"PARENT_CONTENT_MISMATCH: {k} differs from the parent actually loaded")
    if binding.get("writable_mask_sha256") != mask_sha(writable):
        p.append("MASK_MISMATCH: the declared writable mask is not the mask the binding hashed")
    return p


# ---------------------------------------------------------------- geometry helpers
def face_areas_mm2(P, F) -> np.ndarray:
    a, b, c = (P[F[:, i]].astype(np.float64) for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1) * 1e6


def face_normals(P, F) -> np.ndarray:
    a, b, c = (P[F[:, i]].astype(np.float64) for i in range(3))
    n = np.cross(b - a, c - a)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def largest_component_area(F, flagged_faces, areas) -> float:
    """Largest total area over groups of flagged faces connected by a shared vertex."""
    idx = np.nonzero(flagged_faces)[0]
    if not len(idx):
        return 0.0
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    verts = F[idx].reshape(-1)
    uniq, inv = np.unique(verts, return_inverse=True)
    face_nodes = len(idx)
    rows = np.repeat(np.arange(face_nodes), 3)
    cols = face_nodes + inv
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(face_nodes + len(uniq),) * 2)
    _, lab = connected_components(g, directed=False)
    sums = np.bincount(lab[:face_nodes], weights=areas[idx])
    return float(sums.max())


def _writable_faces(F, writable) -> np.ndarray:
    return np.asarray(writable, bool)[F].any(axis=1)


# ---------------------------------------------------------------- texture helpers
def _uv_tris(c: Carrier, face_ids):
    return c.UV[c.F[face_ids]].astype(np.float64)


def _face_texels(c: Carrier, mat: int, size: int):
    """(texel index array, face id array) of every covered texel of the faces of material `mat`, from the bake's own deterministic UV rasteriser."""
    ids = np.nonzero(c.FM == mat)[0]
    if not len(ids):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    pix, tri, _, _ = CB.rasterize_uv(_uv_tris(c, ids), size)
    return pix, ids[tri]


def writable_texels(c: Carrier, mat: int, size: int, writable_faces) -> np.ndarray:
    """(H,W) bool: texels within GUTTER_TEXELS of a texel covered by a writable face of material `mat`."""
    pix, fid = _face_texels(c, mat, size)
    m = np.zeros(size * size, bool)
    if len(pix):
        m[pix[writable_faces[fid]]] = True
    m = m.reshape(size, size)
    if not m.any():
        return m
    return ndimage.binary_dilation(m, structure=np.ones((3, 3), bool), iterations=GUTTER_TEXELS)


def _block_mean_max(d: np.ndarray, k: int) -> float:
    H, W = d.shape
    h, w = H // k * k, W // k * k
    return float(d[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3)).max()) if h and w else 0.0


# ---------------------------------------------------------------- the comparison
def compare(parent: Carrier, cand: Carrier, writable) -> dict:
    """Every key of LIMITS, measured outside the writable region.  Missing correspondence is a topology failure, never a skipped key (every key then reports its worst: UNMEASURED = violated)."""
    writable = np.asarray(writable, bool)
    k = {key: 0.0 for key in LIMITS}
    cp, cc = correspondence(parent), correspondence(cand)
    topo_ok = cp["topology_sha256"] == cc["topology_sha256"]
    k["topology_mismatch"] = 0 if topo_ok else 1
    if not topo_ok:                                           # no vertex / face / texel correspondence: nothing below is meaningful, and nothing is allowed to pass
        for key in LIMITS:
            if key != "topology_mismatch":
                k[key] = float("inf")
        k["unmapped_faces"] = int(len(cand.F))
        return {"keys": k, "correspondence": {"parent": cp, "candidate": cc}, "unmeasured": "topology differs"}
    if len(writable) != len(parent.P):
        raise ValueError("writable mask length differs from the vertex count")
    ext = ~writable
    P0, P1 = parent.P.astype(np.float64), cand.P.astype(np.float64)
    d_mm = np.linalg.norm(P1 - P0, axis=1) * 1e3
    areas = face_areas_mm2(parent.P, parent.F)
    ext_face = ~_writable_faces(parent.F, writable)
    # --- geometry
    k["pos_disp_max_mm"] = float(d_mm[ext].max()) if ext.any() else 0.0
    moved = ext & (d_mm > LIMITS["pos_disp_max_mm"])
    k["pos_disp_component_area_mm2"] = largest_component_area(parent.F, moved[parent.F].any(axis=1), areas)
    fn0, fn1 = face_normals(parent.P, parent.F), face_normals(cand.P, cand.F)
    k["face_flip_component_mm2"] = largest_component_area(parent.F, ext_face & ((fn0 * fn1).sum(1) < 0), areas)
    # --- stored normals
    n0, n1 = parent.N.astype(np.float64), cand.N.astype(np.float64)
    try:                                                                # exterior normals must have a direction in BOTH carriers; the writable region may hold anything
        angle_deg(n0[ext], n1[ext]) if ext.any() else None
    except NormalRefused as exc:
        for key in LIMITS:
            k[key] = float("inf")
        k["topology_mismatch"] = 0
        return {"keys": k, "correspondence": {"parent": cp, "candidate": cc}, "unmeasured": f"NORMAL_REFUSED: {exc}"}
    ang = np.zeros(len(n0))
    if ext.any():
        ang[ext] = angle_deg(n0[ext], n1[ext])
    nn0, nn1 = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), NORMAL_MIN_LENGTH), n1 / np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), NORMAL_MIN_LENGTH)
    dot = (nn0 * nn1).sum(1)
    k["normal_angle_max_deg"] = float(ang[ext].max()) if ext.any() else 0.0
    flipped = ext & (dot < 0)
    k["normal_flip_component_mm2"] = largest_component_area(parent.F, flipped[parent.F].any(axis=1), areas)
    # --- UV / material assignment / unmapped
    k["uv_disp_max"] = float(np.abs(cand.UV.astype(np.float64) - parent.UV.astype(np.float64))[ext].max()) if ext.any() else 0.0
    k["material_face_mismatch_faces"] = int((ext_face & (parent.FM != cand.FM)).sum())
    used = sorted(set(parent.FM[ext_face].tolist()) | set(cand.FM[ext_face].tolist()))
    bad = 0
    for mi in used:
        a = canonical_material(parent.materials[mi]) if 0 <= mi < len(parent.materials) else None
        b = canonical_material(cand.materials[mi]) if 0 <= mi < len(cand.materials) else None
        bad += int(a != b)
    k["material_def_mismatch"] = bad

    def valid(c):
        uv = c.UV[c.F].astype(np.float64)
        area = 0.5 * np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1]))
        return np.isfinite(uv).all(axis=(1, 2)) & (area > 0) & (c.FM >= 0) & (c.FM < len(c.materials))
    k["unmapped_faces"] = int((valid(parent) & ~valid(cand)).sum())
    # --- texture, parent space, outside the writable texels
    wf = _writable_faces(parent.F, writable)
    slot_bad, absmax, bm4, bm16, changed_faces_all = 0, 0.0, 0.0, 0.0, np.zeros(len(parent.F), bool)
    for key in sorted(set(parent.tex) | set(cand.tex)):
        a, b = parent.tex.get(key), cand.tex.get(key)
        if a is None or b is None or a.shape != b.shape:
            slot_bad += 1
            continue
        size = a.shape[0]
        wt = writable_texels(parent, key[0], size, wf)
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
        per = diff.mean(axis=2) if diff.ndim == 3 else diff.astype(np.float64)
        per = np.where(wt, 0.0, per)
        dmax = np.where(wt[..., None] if diff.ndim == 3 else wt, 0, diff)
        absmax = max(absmax, float(dmax.max()))
        bm4, bm16 = max(bm4, _block_mean_max(per, 4)), max(bm16, _block_mean_max(per, 16))
        chg = (dmax.max(axis=2) if dmax.ndim == 3 else dmax) > 0
        if chg.any():
            pix, fid = _face_texels(parent, key[0], size)
            hit = chg.reshape(-1)[pix]
            changed_faces_all[np.unique(fid[hit])] = True
    k["tex_slot_mismatch"], k["tex_absdiff_max_levels"], k["tex_blockmean_max_x4_levels"], k["tex_blockmean_max_x16_levels"] = slot_bad, absmax, bm4, bm16
    k["tex_changed_area_mm2"] = largest_component_area(parent.F, changed_faces_all, areas)
    return {"keys": k, "correspondence": {"parent": cp, "candidate": cc}, "unmeasured": None}


def violated(keys: dict) -> list:
    return sorted(key for key, lim in LIMITS.items() if not (keys[key] <= lim))


def verdict(result: dict) -> dict:
    v = violated(result["keys"])
    return {"verdict": "PASS" if not v else "FAIL", "violated": v}


def family_of(key: str) -> str:
    return next(f for f, ks in FAMILIES.items() if key in ks)
