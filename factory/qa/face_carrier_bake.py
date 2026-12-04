"""Source-faithful CARRIER RECONSTRUCTION for the Relay baseline (host only, numpy + PIL; no Blender, no Unity, no spending, no publishing).

WHAT THIS IS.  The approved Meshy GLB is the binding construction AND appearance authority (930k triangles, one 4096 px atlas).  The reviewed interface (~50k vertices) is the
authorised derivative TOPOLOGY CARRIER.  A carrier is only usable as a successor if its surface and every material channel are RECONSTRUCTED from the source, not inherited from the
interface.  This module reconstructs a carrier deterministically:

  1. CORRESPONDENCE.  Every carrier vertex is projected onto the source surface (closest point, with a uniform-grid acceleration structure, a declared maximum distance and a declared
     facing constraint).  Per vertex it records the source triangle id, barycentric coordinates, distance, facing agreement (dot of the carrier and source normals), AMBIGUITY (a second
     triangle with a clearly different normal within ``ambiguity_eps`` of the best distance) and MISS (no admissible source surface within the maximum distance).
  2. TRANSFER.  Positions become the source-projected positions (or, as a declared approximation, stay and carry a measured distance).  Normals are the source smooth normals interpolated
     by the barycentrics.  Every texel of the carrier's own UV atlas is mapped to its 3-D point on the flat carrier triangle, projected onto the source the same way, and the source's
     base colour, metallic/roughness, normal map, emissive and alpha are SAMPLED there (bilinear, linear light for colour) and written into the carrier's texture images.  The normal map
     is re-expressed in the CARRIER's tangent frame (glTF convention: T = d p / d u, B = cross(N, T), green = +B).
  3. EVIDENCE.  Counts and statistics of the correspondence and of the bake (hit / miss texels, distances, facing, ambiguity, overlaps, gutter fill, per-channel coverage), hashed.
     Nothing is averaged away: a miss is a miss.  ANY unresolved exterior miss (a carrier vertex or an in-triangle texel with no admissible source surface) raises a typed refusal
     (``CarrierBakeRefused``, ``code == "UNRESOLVED_EXTERIOR_MISS"``) unless the caller explicitly asks for a non-strict DRY RUN, which still reports ``would_refuse``.
  4. VERIFICATION AS WRITTEN.  ``measure_channels`` re-reads a carrier GLB and compares it with the source at a deterministic area-weighted sample of carrier surface points:
     position distance, albedo, metallic/roughness, shading normal (normal map included), emissive, alpha and material identity.  The existing view-based fidelity / appearance
     measurements cannot see a normal map, metallic or roughness at all (they render unlit albedo, depth, vertex normals); this module is where those channels are measured.

The module also holds the PREDECLARED outcome class ``optimized_carrier`` (a SECOND threshold class, separate from ``source_copy_integrity``): see ``OUTCOME_CLASSES``.  Its numeric
limits are not here; they are derived from declared controls by ``tools/relay_fidelity_carrier_control.py`` and written to a ledger as PROPOSED only.  ``source_copy_integrity`` is the
existing byte-faithful class and is never loosened by anything in this file.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF

TOOL_NAME = "factory.qa.face_carrier_bake"
TOOL_VERSION = "1"
EVIDENCE_SCHEMA = "relay-carrier-bake-evidence/1"
CHANNEL_SCHEMA = "relay-carrier-channel-measurement/1"

# ---------------------------------------------------------------- outcome classes (declared once; the numbers live in the control ledger)
OUTCOME_CLASSES = {
    "source_copy_integrity": {
        "meaning": "the candidate IS the source (byte copy, re-authored copy of its arrays, or a permitted functional change inside the transition mask); same UV atlas and same texture pixels",
        "limits_owner": "docs/afgen/relay-baseline/operational-contract-proposal.json (thresholds, appearance_thresholds); calibrated by tools/relay_fidelity_calibrate.py",
        "may_be_loosened_by_this_module": False},
    "optimized_carrier": {
        "meaning": "the candidate is a materially different topology (decimated / re-meshed carrier) whose geometry and every texture channel were RECONSTRUCTED from the source with a new UV atlas",
        "limits_owner": "docs/afgen/relay-baseline/carrier-control-ledger.json (PROPOSED_NOT_FROZEN), derived by the midpoint rule from declared good carriers and declared degraded carriers",
        "inapplicable_metrics": {
            "uv_displacement_p95": "compares the carrier's UV with the source's UV per pixel; a new atlas has different UVs by construction (appearance is judged by albedo / detail metrics and channel sampling)",
            "texture_pixel_mismatch_fraction": "compares texture pixel hashes with the source; baked textures differ in bytes by construction (their CONTENT is judged by the channel measurement)"}},
}


class CarrierBakeRefused(FF.FidelityRefused):
    """A typed refusal.  ``code`` is one of the CODES."""
    CODES = ("UNRESOLVED_EXTERIOR_MISS", "BAD_INPUT", "MULTI_MATERIAL_SOURCE", "ATLAS_TOO_SMALL", "UV_OVERLAP", "NO_SOURCE_TEXTURE", "FACING_REJECTED")

    def __init__(self, code, message):
        assert code in self.CODES, code
        super().__init__(f"{code}: {message}")
        self.code = code


def canon_sha(o) -> str:
    return FF._canon_sha(o)


def _unit(a):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(n > 0, n, 1.0)


def _num(x):
    return FF._num(float(x))


def _pct(a, q):
    a = np.asarray(a, np.float64)
    return _num(np.percentile(a, q)) if a.size else 0.0


# ================================================================== textures and materials
def srgb_encode(lin: np.ndarray) -> np.ndarray:
    """linear [0,1] -> sRGB uint8 (round half up)."""
    c = np.clip(lin, 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(np.floor(s * 255.0 + 0.5), 0, 255).astype(np.uint8)


def encode_png(arr: np.ndarray) -> bytes:
    from PIL import Image
    a = np.ascontiguousarray(arr, np.uint8)
    im = Image.fromarray(a)
    b = io.BytesIO()
    im.save(b, "PNG", compress_level=6)
    return b.getvalue()


class Tex:
    """A decoded texture bound to a glTF textureInfo (sampler wrap / filter, KHR_texture_transform).  ``srgb`` textures are sampled in linear light; others as raw value / 255."""

    def __init__(self, rgba8: np.ndarray, ref: dict, srgb: bool):
        self.rgba8, self.ref, self.srgb = rgba8, ref, srgb
        self._f = None

    @property
    def size(self):
        return int(self.rgba8.shape[1]), int(self.rgba8.shape[0])

    def f(self) -> np.ndarray:
        if self._f is None:
            self._f = APP._linearise(self.rgba8) if self.srgb else (self.rgba8.astype(np.float32) / 255.0)
        return self._f

    def sample(self, uv: np.ndarray) -> np.ndarray:
        return APP._sample(self.f(), APP._transform_uv(np.asarray(uv, np.float64), self.ref["transform"]), self.ref)


@dataclass
class MaterialDef:
    name: str
    base_factor: tuple = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 1.0
    roughness: float = 1.0
    emissive_factor: tuple = (0.0, 0.0, 0.0)
    emissive_strength: float = 1.0
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    normal_scale: float = 1.0
    base: Tex | None = None
    mr: Tex | None = None
    normal: Tex | None = None
    emissive: Tex | None = None

    def channels(self):
        return [k for k in ("base", "mr", "normal", "emissive") if getattr(self, k) is not None]

    def albedo(self, uv):
        """(n,4) linear colour x factor; alpha forced to 1 when OPAQUE; MASK thresholded."""
        a = np.tile(np.asarray(self.base_factor, np.float64), (len(uv), 1))
        if self.base is not None:
            a = a * self.base.sample(uv)
        if self.alpha_mode == "OPAQUE":
            a[:, 3] = 1.0
        elif self.alpha_mode == "MASK":
            a[:, 3] = (a[:, 3] >= self.alpha_cutoff).astype(np.float64)
        return a

    def mr_values(self, uv):
        """(n,2) roughness, metallic (factor x texture G / B)."""
        r = np.full(len(uv), self.roughness, np.float64)
        m = np.full(len(uv), self.metallic, np.float64)
        if self.mr is not None:
            t = self.mr.sample(uv)
            r, m = r * t[:, 1], m * t[:, 2]
        return np.stack([r, m], 1)

    def normal_ts(self, uv):
        """(n,3) tangent-space normal in [-1,1] (xy scaled by normalTexture.scale) or None when there is no normal map."""
        if self.normal is None:
            return None
        t = self.normal.sample(uv)[:, :3] * 2.0 - 1.0
        t[:, :2] *= self.normal_scale
        return _unit(t)

    def emissive_values(self, uv):
        e = np.tile(np.asarray(self.emissive_factor, np.float64) * self.emissive_strength, (len(uv), 1))
        if self.emissive is not None:
            e = e * self.emissive.sample(uv)[:, :3]
        return e


def _tex(js, binc, base_dir, info, label, srgb):
    if not isinstance(info, dict):
        return None
    ref = APP._tex_ref(js, info, label)
    raw = APP._image_bytes(js, binc, js["images"][ref["image"]], base_dir, label)
    return Tex(APP._decode_image(raw, label), ref, srgb)


def resolve_materials(js, binc, base_dir) -> list:
    out = []
    for i, m in enumerate(js.get("materials") or []):
        pbr = m.get("pbrMetallicRoughness") or {}
        label = f"material {i} ({m.get('name', '')!r})"
        ext = (m.get("extensions") or {}).get("KHR_materials_emissive_strength") or {}
        nt = m.get("normalTexture")
        out.append(MaterialDef(
            name=m.get("name") or f"material_{i}", base_factor=tuple(float(x) for x in pbr.get("baseColorFactor", [1, 1, 1, 1])), metallic=float(pbr.get("metallicFactor", 1.0)),
            roughness=float(pbr.get("roughnessFactor", 1.0)), emissive_factor=tuple(float(x) for x in m.get("emissiveFactor", [0, 0, 0])), emissive_strength=float(ext.get("emissiveStrength", 1.0)),
            alpha_mode=m.get("alphaMode", "OPAQUE"), alpha_cutoff=float(m.get("alphaCutoff", 0.5)), double_sided=bool(m.get("doubleSided", False)),
            normal_scale=float((nt or {}).get("scale", 1.0)), base=_tex(js, binc, base_dir, pbr.get("baseColorTexture"), label + " base", True),
            mr=_tex(js, binc, base_dir, pbr.get("metallicRoughnessTexture"), label + " metallicRoughness", False),
            normal=_tex(js, binc, base_dir, nt, label + " normal", False), emissive=_tex(js, binc, base_dir, m.get("emissiveTexture"), label + " emissive", True)))
    return out


# ================================================================== tangent frames (glTF convention)
def tri_frames(P, F, UV):
    """Per-triangle d p / d u and d p / d v from the UV mapping.  Returns (dpdu (T,3), ok (T,) bool, mirrored (T,) bool).  ``mirrored`` = the UV winding is opposite to the 3-D winding
    when the image is read with v pointing DOWN (glTF) and the surface is seen from outside."""
    p0, p1, p2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    u0, u1, u2 = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    du1, dv1 = u1[:, 0] - u0[:, 0], u1[:, 1] - u0[:, 1]
    du2, dv2 = u2[:, 0] - u0[:, 0], u2[:, 1] - u0[:, 1]
    det = du1 * dv2 - du2 * dv1
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    dpdu = (dv2[:, None] * e1 - dv1[:, None] * e2) * inv[:, None]
    # With v down, a non-mirrored mapping has NEGATIVE UV determinant when the 3-D triangle is counter-clockwise from outside.
    return dpdu, ok, det > 0


def frame(N, dpdu, ok):
    """Orthonormal tangent frame at the shading normal N: T = normalise(dpdu - N (N.dpdu)), B = cross(N, T) (glTF reference viewer).  Degenerate -> an arbitrary perpendicular."""
    N = _unit(N)
    t = dpdu - N * (N * dpdu).sum(-1, keepdims=True)
    ln = np.linalg.norm(t, axis=-1)
    bad = (ln < 1e-12) | ~ok
    alt = np.where((np.abs(N[:, :1]) < 0.9), np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    t_alt = alt - N * (N * alt).sum(-1, keepdims=True)
    t = np.where(bad[:, None], t_alt, t)
    T = _unit(t)
    B = np.cross(N, T)
    return T, B, bad


# ================================================================== source surface and the closest-point query
def closest_on_triangles(p, a, b, c):
    """Vectorised closest point of p to triangles (a, b, c) (Ericson, Real-Time Collision Detection 5.1.5).  Returns (q (n,3), bary (n,3) for a, b, c, dist (n,))."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    n = len(p)
    v, w = np.zeros(n), np.zeros(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        okd = np.abs(den) > 1e-300
        v = np.where(okd, vb / np.where(okd, den, 1.0), 0.0)
        w = np.where(okd, vc / np.where(okd, den, 1.0), 0.0)
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)                       # edge bc
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        v, w = np.where(m, 1.0 - t, v), np.where(m, t, w)
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                                     # edge ac
        t = d2 / (d2 - d6)
        v, w = np.where(m, 0.0, v), np.where(m, t, w)
        m = (d6 >= 0) & (d5 <= d6)                                                # vertex c
        v, w = np.where(m, 0.0, v), np.where(m, 1.0, w)
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                                     # edge ab
        t = d1 / (d1 - d3)
        v, w = np.where(m, t, v), np.where(m, 0.0, w)
        m = (d3 >= 0) & (d4 <= d3)                                                # vertex b
        v, w = np.where(m, 1.0, v), np.where(m, 0.0, w)
        m = (d1 <= 0) & (d2 <= 0)                                                 # vertex a
        v, w = np.where(m, 0.0, v), np.where(m, 0.0, w)
    v, w = np.nan_to_num(v), np.nan_to_num(w)
    u = 1.0 - v - w
    q = a * u[:, None] + b * v[:, None] + c * w[:, None]
    return q, np.stack([u, v, w], 1), np.linalg.norm(p - q, axis=1)


class SourceSurface:
    """The approved source: positions, smooth normals, UV, faces, materials, a per-triangle geometric normal ALIGNED with the smooth normals, and a uniform-grid index for
    closest-point queries.  Degenerate (zero-area) triangles are not indexed."""

    def __init__(self, P, F, N, UV, face_mat=None, materials=None, sha=None, cell_scale=1.0):
        self.P = np.asarray(P, np.float64)
        self.F = np.asarray(F, np.int64)
        self.N = _unit(np.asarray(N, np.float64))
        self.UV = np.asarray(UV, np.float64)
        self.face_mat = np.zeros(len(self.F), np.int32) if face_mat is None else np.asarray(face_mat, np.int32)
        self.materials = materials or []
        self.sha = sha
        a, b, c = self.P[self.F[:, 0]], self.P[self.F[:, 1]], self.P[self.F[:, 2]]
        cr = np.cross(b - a, c - a)
        self.area = 0.5 * np.linalg.norm(cr, axis=1)
        g = _unit(cr)
        sgn = np.where((g * self.N[self.F].mean(1)).sum(1) < 0, -1.0, 1.0)
        self.gn = g * sgn[:, None]
        self.flipped_winding = int((sgn < 0).sum())
        self.F_oriented = np.where((sgn < 0)[:, None], self.F[:, [0, 2, 1]], self.F)            # winding made consistent with the stored normals
        self.cent = (a + b + c) / 3.0
        self.rad = np.maximum.reduce([np.linalg.norm(x - self.cent, axis=1) for x in (a, b, c)])
        self.valid = self.area > 1e-18
        edges = np.concatenate([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)])
        self.median_edge = float(np.median(edges[edges > 0]))
        self.h = float(cell_scale * self.median_edge)
        self._build_grid(a, b, c)
        self.dpdu, self.uv_ok, _ = tri_frames(self.P, self.F, self.UV)

    @classmethod
    def from_glb(cls, path, cell_scale=1.0):
        js, binc = FF._glb_parts(path)
        nodes = js.get("nodes", [])
        scene = (js.get("scenes") or [{}])[js.get("scene", 0)] if js.get("scenes") else {}
        roots = scene.get("nodes")
        if roots is None:
            child = {c for n in nodes for c in n.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in child]
        P, N, U, F, FM, base = [], [], [], [], [], [0]
        has_n = [True]

        def visit(i, parent):
            n = nodes[i]
            w = parent @ FF._node_matrix(n)
            if "mesh" in n:
                for prim in js["meshes"][n["mesh"]].get("primitives", []):
                    if prim.get("mode", 4) != 4:
                        raise CarrierBakeRefused("BAD_INPUT", "only triangle-list primitives are supported")
                    at = prim["attributes"]
                    if "TEXCOORD_0" not in at:
                        raise CarrierBakeRefused("BAD_INPUT", "the source needs TEXCOORD_0")
                    pos = FF._accessor(js, binc, at["POSITION"]).astype(np.float64)
                    idx = FF._accessor(js, binc, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(pos), dtype=np.int64)
                    P.append(pos @ w[:3, :3].T + w[:3, 3])
                    if "NORMAL" in at:
                        N.append(_unit(FF._accessor(js, binc, at["NORMAL"]).astype(np.float64) @ np.linalg.inv(w[:3, :3])))
                    else:
                        has_n[0] = False
                        N.append(None)
                    U.append(FF._accessor(js, binc, at["TEXCOORD_0"]).astype(np.float64))
                    F.append(idx.reshape(-1, 3) + base[0])
                    FM.append(np.full(len(idx) // 3, prim.get("material", 0), np.int32))
                    base[0] += len(pos)
            for c in n.get("children", []):
                visit(c, w)
        for r in roots:
            visit(r, np.eye(4))
        Pa, Fa = np.concatenate(P), np.concatenate(F)
        Na = np.concatenate(N) if has_n[0] else FF.smooth_normals(Pa, Fa)
        mats = resolve_materials(js, binc, Path(path).parent)
        return cls(Pa, Fa, Na, np.concatenate(U), np.concatenate(FM), mats, FF._file_sha(path), cell_scale)

    # ---- grid
    def _build_grid(self, a, b, c):
        idx = np.nonzero(self.valid)[0]
        lo = np.minimum(np.minimum(a[idx], b[idx]), c[idx])
        hi = np.maximum(np.maximum(a[idx], b[idx]), c[idx])
        self.origin = lo.min(0) - 1e-9
        h = self.h
        i0 = np.floor((lo - self.origin) / h).astype(np.int64)
        i1 = np.floor((hi - self.origin) / h).astype(np.int64)
        self.dims = i1.max(0) + 1
        nx, ny, nz = self.dims
        if int(nx) * int(ny) * int(nz) >= 2 ** 62:
            raise CarrierBakeRefused("BAD_INPUT", "the source grid is too large")
        cnt = (i1 - i0 + 1)
        per = cnt[:, 0] * cnt[:, 1] * cnt[:, 2]
        tri_rep = np.repeat(idx, per)
        start = np.repeat(np.cumsum(per) - per, per)
        loc = np.arange(per.sum()) - start
        cx, cy = np.repeat(cnt[:, 0], per), np.repeat(cnt[:, 1], per)
        ox, oy, oz = loc % cx, (loc // cx) % cy, loc // (cx * cy)
        gx, gy, gz = np.repeat(i0[:, 0], per) + ox, np.repeat(i0[:, 1], per) + oy, np.repeat(i0[:, 2], per) + oz
        key = (gz * ny + gy) * nx + gx
        order = np.lexsort((tri_rep, key))
        key, tri_rep = key[order], tri_rep[order]
        self.ucell, first, self.ucount = np.unique(key, return_index=True, return_counts=True)
        self.ustart = first.astype(np.int64)
        self.entry_tri = tri_rep
        self.index_entries = int(len(key))

    def _ring_pairs(self, cell, r):
        """(query index, entry index) pairs for the (2r+1)^3 cell neighbourhood."""
        nx, ny, nz = (int(x) for x in self.dims)
        qs, es = [], []
        rng = range(-r, r + 1)
        for dz in rng:
            for dy in rng:
                for dx in rng:
                    c = cell + np.array([dx, dy, dz])
                    ok = (c[:, 0] >= 0) & (c[:, 0] < nx) & (c[:, 1] >= 0) & (c[:, 1] < ny) & (c[:, 2] >= 0) & (c[:, 2] < nz)
                    qi = np.nonzero(ok)[0]
                    if not len(qi):
                        continue
                    key = (c[qi, 2] * ny + c[qi, 1]) * nx + c[qi, 0]
                    pos = np.searchsorted(self.ucell, key)
                    pos = np.minimum(pos, len(self.ucell) - 1)
                    hit = self.ucell[pos] == key
                    qi, pos = qi[hit], pos[hit]
                    if not len(qi):
                        continue
                    cnt = self.ucount[pos]
                    tot = int(cnt.sum())
                    q_rep = np.repeat(qi, cnt)
                    off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                    qs.append(q_rep)
                    es.append(np.repeat(self.ustart[pos], cnt) + off)
        if not qs:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(qs), np.concatenate(es)

    def _query_ring(self, pts, nrm, r, facing_min, eps, amb_cos):
        n = len(pts)
        cell = np.floor((pts - self.origin) / self.h).astype(np.int64)
        qi, ei = self._ring_pairs(cell, r)
        res = {"tri": np.full(n, -1, np.int64), "bary": np.zeros((n, 3)), "dist": np.full(n, np.inf), "amb": np.zeros(n, bool), "dist2": np.full(n, np.inf)}
        if not len(qi):
            return res
        ti = self.entry_tri[ei]
        if nrm is not None:
            ok = (nrm[qi] * self.gn[ti]).sum(1) >= facing_min
            qi, ti = qi[ok], ti[ok]
            if not len(qi):
                return res
        o = np.argsort(qi, kind="stable")
        qi, ti = qi[o], ti[o]
        d = np.linalg.norm(pts[qi] - self.cent[ti], axis=1)
        seg = np.concatenate(([0], np.nonzero(qi[1:] != qi[:-1])[0] + 1))
        U = np.minimum.reduceat(d, seg)
        qseg = qi[seg]
        Uq = np.full(n, np.inf)
        Uq[qseg] = U
        keep = (d - self.rad[ti]) <= Uq[qi] + eps
        qi, ti = qi[keep], ti[keep]
        # exact distances on the survivors
        a, b, c = self.P[self.F[ti, 0]], self.P[self.F[ti, 1]], self.P[self.F[ti, 2]]
        q, bary, dist = closest_on_triangles(pts[qi], a, b, c)
        o = np.lexsort((ti, dist, qi))
        qi, ti, dist, bary = qi[o], ti[o], dist[o], bary[o]
        seg = np.concatenate(([0], np.nonzero(qi[1:] != qi[:-1])[0] + 1))
        qb = qi[seg]
        res["tri"][qb], res["dist"][qb], res["bary"][qb] = ti[seg], dist[seg], bary[seg]
        # ambiguity: a different triangle whose normal differs clearly, within eps of the best distance
        best_t = np.full(n, -1, np.int64)
        best_t[qb] = ti[seg]
        diff = (self.gn[ti] * self.gn[best_t[qi]]).sum(1) < amb_cos
        d2 = np.where(diff, dist, np.inf)
        m2 = np.minimum.reduceat(d2, seg)
        res["dist2"][qb] = m2
        res["amb"][qb] = (m2 - dist[seg]) <= eps
        return res

    def query(self, pts, nrm=None, *, max_distance, facing_min=0.0, eps=None, amb_cos=0.5, chunk=120_000, max_ring=None):
        """Closest admissible source surface point for each query point.  ``nrm`` (optional) enables the facing constraint dot(nrm, source triangle normal) >= facing_min.
        Returns arrays: tri (-1 = MISS), bary, dist, point, facing, amb (ambiguous), miss.  Deterministic (ties go to the lowest triangle id), independent of ``chunk``."""
        pts = np.asarray(pts, np.float64)
        nrm = None if nrm is None else _unit(np.asarray(nrm, np.float64))
        eps = 0.25e-3 if eps is None else float(eps)
        n = len(pts)
        ring_cap = max_ring if max_ring is not None else int(math.ceil(max_distance / self.h))
        out = {"tri": np.full(n, -1, np.int64), "bary": np.zeros((n, 3)), "dist": np.full(n, np.inf), "amb": np.zeros(n, bool)}
        for s in range(0, n, chunk):
            sl = slice(s, min(n, s + chunk))
            p, nn = pts[sl], None if nrm is None else nrm[sl]
            frac = (p - self.origin) / self.h
            frac -= np.floor(frac)
            dbound = self.h * np.minimum(frac, 1.0 - frac).min(1)          # distance from p to the boundary of its own cell
            todo = np.arange(len(p))
            for r in range(0, ring_cap + 1):
                res = self._query_ring(p[todo], None if nn is None else nn[todo], r, facing_min, eps, amb_cos)
                # exact within the searched block: the best distance (plus the ambiguity margin) must not exceed the distance to the block boundary
                done = (res["tri"] >= 0) & (res["dist"] + eps <= r * self.h + dbound[todo])
                last = r == ring_cap
                take = done | (last & (res["tri"] >= 0))
                gi = todo[take] + s
                out["tri"][gi], out["bary"][gi], out["dist"][gi], out["amb"][gi] = res["tri"][take], res["bary"][take], res["dist"][take], res["amb"][take]
                todo = todo[~take]
                if not len(todo):
                    break
        miss = (out["tri"] < 0) | (out["dist"] > max_distance)
        t = np.maximum(out["tri"], 0)
        pt = np.einsum("kj,kjc->kc", out["bary"], self.P[self.F[t]])
        facing = np.where(out["tri"] >= 0, (nrm * self.gn[t]).sum(1), np.nan) if nrm is not None else np.full(n, np.nan)
        out.update(point=pt, facing=facing, miss=miss)
        return out

    # ---- attribute interpolation at hits
    def normal_at(self, tri, bary):
        t = np.maximum(tri, 0)
        return _unit(np.einsum("kj,kjc->kc", bary, self.N[self.F[t]]))

    def uv_at(self, tri, bary):
        t = np.maximum(tri, 0)
        return np.einsum("kj,kjc->kc", bary, self.UV[self.F[t]])

    def frame_at(self, tri, bary):
        t = np.maximum(tri, 0)
        return frame(self.normal_at(tri, bary), self.dpdu[t], self.uv_ok[t])

    def single_material(self) -> MaterialDef:
        used = np.unique(self.face_mat)
        if len(used) != 1:
            raise CarrierBakeRefused("MULTI_MATERIAL_SOURCE", f"the source uses {len(used)} materials; the reconstruction supports exactly one")
        if not self.materials:
            return MaterialDef(name="material_0")
        return self.materials[int(used[0])]


# ================================================================== the carrier
@dataclass
class CarrierMesh:
    """A carrier topology.  Vertices may be UV-split (several vertices at one position); ``weld`` groups them.  ``group`` is the material slot of each face."""
    P: np.ndarray
    F: np.ndarray
    N: np.ndarray | None = None
    UV: np.ndarray | None = None
    group: np.ndarray | None = None
    group_names: list = field(default_factory=lambda: ["BakedMaterial"])
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.P = np.asarray(self.P, np.float64)
        self.F = np.asarray(self.F, np.int64)
        if self.group is None:
            self.group = np.zeros(len(self.F), np.int32)
        self.group = np.asarray(self.group, np.int32)

    def weld(self):
        """(weld id per vertex (V,), number of unique positions W)."""
        _, inv = np.unique(self.P, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        return inv, int(inv.max()) + 1

    def topology_sha(self) -> str:
        return canon_sha({"P": _sha_arr(self.P.astype("<f8")), "F": _sha_arr(self.F.astype("<i8")), "group": _sha_arr(self.group.astype("<i4")), "names": list(self.group_names)})


def _sha_arr(a) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def welded_normals(mesh: CarrierMesh, P=None, mode="geometric"):
    """Area-weighted smooth normals on the WELDED surface, returned per vertex.  ``mode='stored'`` averages the file's normals per weld group instead."""
    P = mesh.P if P is None else P
    wid, W = mesh.weld()
    if mode == "stored":
        if mesh.N is None:
            raise CarrierBakeRefused("BAD_INPUT", "normal_mode 'stored' needs the carrier's NORMAL attribute")
        s = np.zeros((W, 3))
        np.add.at(s, wid, mesh.N)
        return _unit(s)[wid]
    f = mesh.F
    fn = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
    s = np.zeros((W, 3))
    for k in range(3):
        np.add.at(s, wid[f[:, k]], fn)
    return _unit(s)[wid]


def load_carrier_glb(path, matrix=None) -> tuple:
    """(CarrierMesh in the SOURCE frame, js, binc).  ``matrix`` = the recorded budget->source registration (4x4, column-vector convention).  UVs and stored normals are kept per vertex,
    the material slot of each face is its primitive's material."""
    js, binc = FF._glb_parts(path)
    nodes = js.get("nodes", [])
    scene = (js.get("scenes") or [{}])[js.get("scene", 0)] if js.get("scenes") else {}
    roots = scene.get("nodes")
    if roots is None:
        child = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in child]
    mats = js.get("materials") or []
    names = []
    P, N, U, F, G = [], [], [], [], []
    base = [0]

    def visit(i, parent):
        n = nodes[i]
        w = parent @ FF._node_matrix(n)
        if "mesh" in n:
            for prim in js["meshes"][n["mesh"]].get("primitives", []):
                if prim.get("mode", 4) != 4:
                    raise CarrierBakeRefused("BAD_INPUT", "only triangle-list primitives are supported")
                at = prim["attributes"]
                pos = FF._accessor(js, binc, at["POSITION"]).astype(np.float64)
                idx = FF._accessor(js, binc, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(pos), dtype=np.int64)
                P.append(pos @ w[:3, :3].T + w[:3, 3])
                N.append(_unit(FF._accessor(js, binc, at["NORMAL"]).astype(np.float64) @ np.linalg.inv(w[:3, :3])) if "NORMAL" in at else np.full((len(pos), 3), np.nan))
                U.append(FF._accessor(js, binc, at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else np.full((len(pos), 2), np.nan))
                mi = prim.get("material")
                nm = (mats[mi].get("name") or f"material_{mi}") if mi is not None and mi < len(mats) else ""
                if nm not in names:
                    names.append(nm)
                F.append(idx.reshape(-1, 3) + base[0])
                G.append(np.full(len(idx) // 3, names.index(nm), np.int32))
                base[0] += len(pos)
        for c in n.get("children", []):
            visit(c, w)
    for r in roots:
        visit(r, np.eye(4))
    if not P:
        raise CarrierBakeRefused("BAD_INPUT", f"{path}: no triangle geometry")
    Pa = np.concatenate(P)
    Na = np.concatenate(N)
    if matrix is not None:
        m = np.asarray(matrix, np.float64)
        Pa = Pa @ m[:3, :3].T + m[:3, 3]
        Na = _unit(Na @ np.linalg.inv(m[:3, :3]))
    Ua = np.concatenate(U)
    return CarrierMesh(Pa, np.concatenate(F), None if np.isnan(Na).any() else Na, None if np.isnan(Ua).any() else Ua, np.concatenate(G), names, {"loaded_from": str(Path(path).name)}), js, binc


# ================================================================== decimation: quadric vertex clustering (the CONTROL carrier topology)
def decimate_cluster(src: SourceSurface, *, target_vertices, focus_center=None, focus_half=None, focus_ratio=1.0, seed=1, name="BakedMaterial") -> CarrierMesh:
    """Deterministic quadric vertex clustering of the source into a materially different, coarser topology.

    Two uniform cell sizes (coarse everywhere, finer by ``focus_ratio`` inside the axis-aligned box ``focus_center +- focus_half``) with a seeded grid offset; every source vertex belongs to
    exactly one cluster, every source triangle maps to the triple of its vertices' clusters (collapsed and duplicate triples are dropped, the first occurrence keeps its winding).  A cluster's
    position is the minimiser of the area-weighted plane quadric of its triangles, regularised toward the cluster mean and clamped to one cell.  The coarse cell size is found by bisection
    so that the number of clusters that survive is ``target_vertices``.  Returns a CarrierMesh with the SOURCE's vertex positions replaced (not yet projected back onto the source)."""
    rng = np.random.default_rng(int(seed))
    off = rng.random(3)
    P, F = src.P, src.F_oriented
    inside = np.zeros(len(P), bool)
    if focus_center is not None and focus_ratio > 1.0:
        inside = (np.abs(P - np.asarray(focus_center)) <= np.asarray(focus_half)).all(1)

    ax = np.abs(src.N).argmax(1)
    bucket = (ax * 2 + (src.N[np.arange(len(P)), ax] < 0)).astype(np.int64)      # normal-aware: opposite-facing layers (thin sheets, lips, lids) never share a cluster

    def cluster(sc):
        sf = sc / focus_ratio
        size = np.where(inside, sf, sc)[:, None]
        g = np.floor(P / size + off).astype(np.int64)
        g -= g.min(0)
        key = (((g[:, 2] * (1 << 21) + g[:, 1]) * (1 << 21) + g[:, 0]) * 2 + inside.astype(np.int64)) * 8 + bucket
        u, inv = np.unique(key, return_inverse=True)
        return inv.reshape(-1), len(u)

    def survivors(inv):
        c = inv[F]
        keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
        return c[keep]

    lo, hi = src.median_edge * 0.5, float(np.linalg.norm(P.max(0) - P.min(0)))
    for _ in range(30):                                   # invariant: hi yields <= target vertices, lo yields more
        mid = math.sqrt(lo * hi)
        used = len(np.unique(survivors(cluster(mid)[0])))
        if used > target_vertices:
            lo = mid
        else:
            hi = mid
        if used <= target_vertices and used >= 0.995 * target_vertices:
            break
    inv, k = cluster(hi)
    # quadrics
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    nn = _unit(cr)
    d = -(nn * a).sum(1)
    pl = np.concatenate([nn, d[:, None]], 1)
    Q = np.zeros((k, 4, 4))
    wsum = np.zeros(k)
    for corner in range(3):
        cid = inv[F[:, corner]]
        wsum += np.bincount(cid, weights=ar, minlength=k)
        for i in range(4):
            for j in range(i, 4):
                v = np.bincount(cid, weights=ar * pl[:, i] * pl[:, j], minlength=k)
                Q[:, i, j] += v
                if i != j:
                    Q[:, j, i] += v
    nv = np.maximum(np.bincount(inv, minlength=k), 1)
    mean = np.stack([np.bincount(inv, weights=P[:, ax], minlength=k) for ax in range(3)], 1) / nv[:, None]
    lam = 0.05 * np.maximum(wsum, 1e-30)
    A = Q[:, :3, :3] + lam[:, None, None] * np.eye(3)
    bvec = -(Q[:, :3, 3] + lam[:, None] * mean)
    with np.errstate(all="ignore"):
        x = np.linalg.solve(A, bvec[..., None])[..., 0]
    in_focus = np.bincount(inv, weights=inside.astype(float), minlength=k) > 0
    cell = np.where(in_focus, hi / focus_ratio, hi)
    far = (np.linalg.norm(x - mean, axis=1) > cell) | ~np.isfinite(x).all(1)
    x = np.where(far[:, None], mean, x)
    tri = survivors(inv)
    # a cluster triangle whose geometric normal (at the quadric positions) opposes the mean source normal of its clusters is a fold-over: its winding is flipped so it agrees
    nm_all = _unit(np.stack([np.bincount(inv, weights=src.N[:, ax], minlength=k) for ax in range(3)], 1))
    gnorm = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    agree = (gnorm * nm_all[tri].sum(1)).sum(1) >= 0
    flipped_folds = int((~agree).sum())
    tri = np.where(agree[:, None], tri, tri[:, [0, 2, 1]])
    # canonical triple dedupe, first occurrence keeps its winding
    srt = np.sort(tri, axis=1)
    _, first = np.unique(srt, axis=0, return_index=True)
    tri = tri[np.sort(first)]
    used = np.unique(tri)
    remap = np.full(k, -1, np.int64)
    remap[used] = np.arange(len(used))
    nmean = np.stack([np.bincount(inv, weights=src.N[:, ax], minlength=k) for ax in range(3)], 1)       # the cluster's own stored normal = mean of its source vertex normals
    mesh = CarrierMesh(x[used], remap[tri], _unit(nmean[used]), None, np.zeros(len(tri), np.int32), [name],
                       {"method": "quadric_vertex_clustering", "target_vertices": int(target_vertices), "seed": int(seed), "focus_ratio": float(focus_ratio),
                        "coarse_cell_m": _num(hi), "source_vertices": int(len(P)), "source_triangles": int(len(F)),
                        "vertices": int(len(used)), "triangles": int(len(tri)), "fold_overs_flipped": flipped_folds, "grid_offset": [float(v) for v in off],
                        "stored_normals": "mean of the cluster's source vertex normals (the carrier's own normals; replaced by the transferred normals in the reconstruction)"})
    return mesh


# ================================================================== atlas
def triangle_pair_atlas(n_tri: int, size: int, *, inset=1.0):
    """The DECLARED SIMPLE CHART ATLAS: triangles 2c and 2c+1 share one square cell of a regular grid (cell side ``k`` texels, ``cols`` x ``cols`` cells); the even one fills the lower-left right
    triangle, the odd one the upper-right, separated by a diagonal gap, each inset by ``inset`` texels.  Every triangle has its own unique, non-overlapping chart.  Corner order is chosen so the
    UV winding is NON-mirrored (counter-clockwise from outside stays counter-clockwise on the image read with v down).  Returns (uv (T,3,2) in [0,1], info)."""
    ncell = (n_tri + 1) // 2
    cols = int(math.ceil(math.sqrt(ncell)))
    k = size // cols
    if k < 9:
        raise CarrierBakeRefused("ATLAS_TOO_SMALL", f"{n_tri} triangles need {cols}x{cols} cells; a {size}px atlas leaves {k} texels per cell (< 9)")
    a = inset + 1.0
    s = k - 2.0 * a - 2.0                                         # leg length in texels; the two hypotenuses are 4 texels apart in x + y
    t = np.arange(n_tri)
    c = t // 2
    ox, oy = (c % cols) * k, (c // cols) * k
    odd = (t % 2) == 1
    # even: (a, a) (a, a+s) (a+s, a);  odd: (k-a, k-a) (k-a, k-a-s) (k-a-s, k-a)  [x right, y down => visually counter-clockwise]
    ev = np.array([[a, a], [a, a + s], [a + s, a]])
    od = np.array([[k - a, k - a], [k - a, k - a - s], [k - a - s, k - a]])
    corners = np.where(odd[:, None, None], od[None], ev[None])
    xy = corners + np.stack([ox, oy], 1)[:, None, :]
    return xy / float(size), {"kind": "triangle_pair_cells", "size": int(size), "cell_texels": int(k), "cols": int(cols), "leg_texels": float(s), "inset": float(inset), "triangles": int(n_tri)}


def rasterize_uv(uv, size, tri_ids=None, *, budget=3_000_000):
    """Deterministic UV-space rasteriser (texel centres).  uv (T,3,2) in [0,1] with v down.  Returns flat arrays (texel index y*size+x, triangle id, barycentric (n,3), n_overlap_texels)
    where each covered texel belongs to the LOWEST triangle id that contains it; a texel strictly inside two triangles is counted as an overlap."""
    uv = np.asarray(uv, np.float64) * size
    T = len(uv)
    ids = np.arange(T) if tri_ids is None else np.asarray(tri_ids)
    x0 = np.ceil(uv[ids, :, 0].min(1) - 0.5 - 1e-9).astype(np.int64).clip(0, size - 1)
    x1 = np.floor(uv[ids, :, 0].max(1) - 0.5 + 1e-9).astype(np.int64).clip(0, size - 1)
    y0 = np.ceil(uv[ids, :, 1].min(1) - 0.5 - 1e-9).astype(np.int64).clip(0, size - 1)
    y1 = np.floor(uv[ids, :, 1].max(1) - 0.5 + 1e-9).astype(np.int64).clip(0, size - 1)
    bw, bh = np.maximum(x1 - x0 + 1, 0), np.maximum(y1 - y0 + 1, 0)
    per = bw * bh
    out_pix, out_tri, out_bary, out_strict = [], [], [], []
    cum = np.cumsum(per)
    s = 0
    while s < len(ids):
        base = cum[s - 1] if s else 0
        e = int(np.searchsorted(cum, base + budget, side="right"))
        e = max(e, s + 1)
        sel = np.arange(s, min(e, len(ids)))
        pp = per[sel]
        tot = int(pp.sum())
        if tot:
            rep = np.repeat(sel, pp)
            loc = np.arange(tot) - np.repeat(np.cumsum(pp) - pp, pp)
            w_ = bw[rep]
            px = x0[rep] + loc % w_
            py = y0[rep] + loc // w_
            tid = ids[rep]
            A, B, C = uv[tid, 0], uv[tid, 1], uv[tid, 2]
            cx, cy = px + 0.5, py + 0.5
            det = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                l0 = ((B[:, 1] - C[:, 1]) * (cx - C[:, 0]) + (C[:, 0] - B[:, 0]) * (cy - C[:, 1])) / det
                l1 = ((C[:, 1] - A[:, 1]) * (cx - C[:, 0]) + (A[:, 0] - C[:, 0]) * (cy - C[:, 1])) / det
            l2 = 1.0 - l0 - l1
            m = np.minimum(np.minimum(l0, l1), l2)
            inside = (np.abs(det) > 1e-12) & (m >= -1e-9)
            out_pix.append((py * size + px)[inside]), out_tri.append(tid[inside]), out_bary.append(np.stack([l0, l1, l2], 1)[inside]), out_strict.append(m[inside] > 1e-7)
        s = int(sel[-1]) + 1
    if not out_pix:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)), 0
    pix, tri, bary, strict = (np.concatenate(x) for x in (out_pix, out_tri, out_bary, out_strict))
    o = np.lexsort((tri, pix))
    pix, tri, bary, strict = pix[o], tri[o], bary[o], strict[o]
    first = np.concatenate(([True], pix[1:] != pix[:-1]))
    seg = np.cumsum(first) - 1
    n_strict = np.bincount(seg, weights=strict.astype(float))
    overlap = int((n_strict >= 2).sum())
    return pix[first], tri[first], bary[first], overlap


def dilate(img, covered, radius):
    """Fill uncovered texels by up to ``radius`` passes of 8-neighbour averaging of the texels that were filled at the START of the pass (never overwrites a filled texel).
    img (H, W, C) uint8, covered (H, W) bool.  Returns (img, filled mask)."""
    H, W = covered.shape
    flat = img.reshape(H * W, -1).copy()
    have = covered.reshape(-1).copy()
    for _ in range(int(radius)):
        hv = have.reshape(H, W)
        nb = np.zeros((H, W), bool)
        nb[1:, :] |= hv[:-1, :]
        nb[:-1, :] |= hv[1:, :]
        nb[:, 1:] |= hv[:, :-1]
        nb[:, :-1] |= hv[:, 1:]
        nb[1:, 1:] |= hv[:-1, :-1]
        nb[1:, :-1] |= hv[:-1, 1:]
        nb[:-1, 1:] |= hv[1:, :-1]
        nb[:-1, :-1] |= hv[1:, 1:]
        cand = np.nonzero((~have) & nb.reshape(-1))[0]
        if not len(cand):
            break
        y, x = cand // W, cand % W
        acc = np.zeros((len(cand), flat.shape[1]))
        cnt = np.zeros(len(cand))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                yy, xx = y + dy, x + dx
                ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                nid = np.clip(yy, 0, H - 1) * W + np.clip(xx, 0, W - 1)
                m = ok & have[nid]
                acc += np.where(m[:, None], flat[nid], 0)
                cnt += m
        flat[cand] = np.floor(acc / cnt[:, None] + 0.5).astype(flat.dtype)
        have[cand] = True
    return flat.reshape(img.shape), have.reshape(H, W)


# ================================================================== reconstruction
@dataclass
class Settings:
    max_distance: float = 0.01                 # metres: farthest admissible source surface for a vertex / texel
    facing_min: float = 0.0                    # dot(carrier normal, source triangle normal) must reach this ("require"); None = report only
    facing_mode: str = "require"               # "require" | "report_only"
    ambiguity_eps: float = 0.25e-3             # second triangle (different normal) within this of the best distance = AMBIGUOUS
    ambiguity_cos: float = 0.5                 # "different normal": dot below this
    position_mode: str = "project"             # "project" (positions become source points) | "approximate" (positions stay; distance measured)
    normal_mode: str = "geometric"             # carrier normals used for the query: "geometric" (welded faces) | "stored"
    gutter_texels: int = 6                     # dilation passes outside every chart
    miss_fill_texels: int = 6                  # dilation passes for in-chart misses (non-strict dry run only)
    atlas_size: int = 4096
    atlas_inset: float = 1.0
    strict: bool = True
    ambiguity_refuses: bool = False
    chunk: int = 120_000
    texture_sizes: dict | None = None          # {group name: size} for a carrier that brings its own UV atlas

    def declared(self):
        return {k: (v if not isinstance(v, float) else _num(v)) for k, v in self.__dict__.items()}


def _vertex_stats(q, extra):
    hit = ~q["miss"]
    d = q["dist"][hit]
    f = q["facing"][hit & ~np.isnan(q["facing"])]
    st = {"vertices": int(len(q["miss"])), "hit": int(hit.sum()), "miss": int(q["miss"].sum()), "ambiguous": int(q["amb"][hit].sum()),
          "distance_m": {"max": _num(d.max()) if d.size else None, "p95": _pct(d, 95), "mean": _num(d.mean()) if d.size else None},
          "facing_dot": {"min": _num(f.min()) if f.size else None, "p05": _pct(f, 5), "mean": _num(f.mean()) if f.size else None, "negative": int((f < 0).sum())}}
    st.update(extra)
    return st


def project_vertices(src: SourceSurface, mesh: CarrierMesh, st: Settings) -> dict:
    """Correspondence for every UNIQUE carrier position.  Returns the per-vertex arrays (expanded to the mesh's vertices) and the statistics."""
    wid, W = mesh.weld()
    first = np.zeros(W, np.int64)
    first[wid[::-1]] = np.arange(len(wid))[::-1]            # the lowest vertex index of each weld group
    pw = mesh.P[first]
    nrm_all = welded_normals(mesh, mode=st.normal_mode)
    nw = nrm_all[first]
    q = src.query(pw, nw, max_distance=st.max_distance, facing_min=(st.facing_min if st.facing_mode == "require" else -2.0), eps=st.ambiguity_eps, amb_cos=st.ambiguity_cos, chunk=st.chunk)
    # facing diagnostics on the UNCONSTRAINED nearest surface (does the nearest source surface face the way the carrier does?)
    q0 = q if st.facing_mode != "require" else src.query(pw, None, max_distance=st.max_distance, eps=st.ambiguity_eps, amb_cos=st.ambiguity_cos, chunk=st.chunk)
    t0 = np.maximum(q0["tri"], 0)
    f0 = np.where(q0["tri"] >= 0, (nw * src.gn[t0]).sum(1), np.nan)
    rejected = (~q0["miss"]) & ((q["miss"]) | (q["dist"] > q0["dist"] + 1e-12))
    extra = {"unique_positions": int(W), "carrier_normal_mode": st.normal_mode, "facing_mode": st.facing_mode, "facing_min": _num(st.facing_min),
             "nearest_surface_facing_opposite": int((f0[~q0["miss"]] < 0).sum()), "facing_constraint_rejected_a_nearer_triangle": int(rejected.sum()),
             "unconstrained_nearest_distance_m": {"max": _num(q0["dist"][~q0["miss"]].max()) if (~q0["miss"]).any() else None, "p95": _pct(q0["dist"][~q0["miss"]], 95)}}
    stats = _vertex_stats(q, extra)
    return {"q": q, "wid": wid, "first": first, "nw": nw, "stats": stats, "pw": pw}


def _miss_hash(idx):
    return _sha_arr(np.asarray(idx, "<i8"))


@dataclass
class Reconstruction:
    mesh: CarrierMesh
    maps: dict                        # {group name: {channel: uint8 array}}
    evidence: dict
    cover: dict | None = None         # {group name: (H, W) bool} texels that carry a real source hit (before gutter dilation)
    tri_group_cells: dict | None = None


def reconstruct(src: SourceSurface, carrier: CarrierMesh, st: Settings | None = None, *, own_atlas=False) -> Reconstruction:
    """Reconstruct the carrier from the source.  ``carrier`` is a topology (positions near the source).  Unless ``own_atlas`` the declared triangle-pair atlas is generated (the carrier
    becomes UV-split); with ``own_atlas`` the carrier's UV and material slots are used and each slot gets its own texture images."""
    st = st or Settings()
    mat = src.single_material()
    if not mat.channels() and not any(np.asarray(mat.base_factor) != 1.0):
        raise CarrierBakeRefused("NO_SOURCE_TEXTURE", "the source material has no texture channel")
    vp = project_vertices(src, carrier, st)
    q, wid = vp["q"], vp["wid"]
    refusal = []
    nmiss = int(q["miss"].sum())
    if nmiss and st.strict:
        refusal.append(f"{nmiss} carrier position(s) have no admissible source surface within {st.max_distance} m")
    if st.ambiguity_refuses and vp["stats"]["ambiguous"]:
        refusal.append(f"{vp['stats']['ambiguous']} ambiguous correspondence(s)")
    if refusal:
        raise CarrierBakeRefused("UNRESOLVED_EXTERIOR_MISS", "; ".join(refusal))
    t = np.maximum(q["tri"], 0)
    proj = q["point"]
    # transferred normals (smooth source normals at the hit); a missed vertex keeps its own welded normal
    nsrc = np.where(q["miss"][:, None], vp["nw"], src.normal_at(q["tri"], q["bary"]))
    if st.position_mode == "project":
        pw_new = np.where(q["miss"][:, None], vp["pw"], proj)
    elif st.position_mode == "approximate":
        pw_new = vp["pw"].copy()
    else:
        raise CarrierBakeRefused("BAD_INPUT", f"unknown position_mode {st.position_mode!r}")
    P_new = pw_new[wid]
    N_new = nsrc[wid]
    src_uv_vertex = src.uv_at(q["tri"], q["bary"])[wid]
    # --- atlas
    if own_atlas:
        if carrier.UV is None:
            raise CarrierBakeRefused("BAD_INPUT", "own_atlas needs the carrier's UV")
        out = CarrierMesh(P_new, carrier.F.copy(), N_new, carrier.UV.copy(), carrier.group.copy(), list(carrier.group_names), dict(carrier.info))
        tri_uv = out.UV[out.F]
        atlas = {"kind": "carrier_own_uv"}
    else:
        n_tri = len(carrier.F)
        tri_uv, atlas = triangle_pair_atlas(n_tri, st.atlas_size, inset=st.atlas_inset)
        P3 = P_new[carrier.F].reshape(-1, 3)
        N3 = N_new[carrier.F].reshape(-1, 3)
        out = CarrierMesh(P3, np.arange(n_tri * 3, dtype=np.int64).reshape(-1, 3), N3, tri_uv.reshape(-1, 2), carrier.group.copy(), list(carrier.group_names), dict(carrier.info))
    out.info = {**out.info, "reconstruct": {"settings": st.declared(), "tool": f"{TOOL_NAME}/{TOOL_VERSION}"}}
    # --- bake
    maps, bake_ev, cover = bake_textures(src, mat, out, tri_uv, st)
    if bake_ev["would_refuse"] and st.strict:
        raise CarrierBakeRefused("UNRESOLVED_EXTERIOR_MISS", "; ".join(bake_ev["would_refuse_reasons"]))
    would = bake_ev["would_refuse"] or bool(nmiss) or bool(st.ambiguity_refuses and vp["stats"]["ambiguous"])
    reasons = list(bake_ev["would_refuse_reasons"]) + ([f"{nmiss} vertex miss(es)"] if nmiss else [])
    # normals/uv of the vertex correspondence are summarised, not stored per vertex
    ev = {"schema": EVIDENCE_SCHEMA, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION, "numpy": np.__version__},
          "source": {"sha256": src.sha, "vertices": int(len(src.P)), "triangles": int(len(src.F)), "median_edge_m": _num(src.median_edge), "grid_cell_m": _num(src.h),
                     "grid_entries": src.index_entries, "winding_flipped_against_normals": src.flipped_winding, "material": mat.name, "channels": mat.channels()},
          "carrier": {"topology_sha256": carrier.topology_sha(), "vertices_unique": int(vp["stats"]["unique_positions"]), "vertices_stored": int(len(out.P)), "triangles": int(len(out.F)),
                      "info": carrier.info},
          "settings": st.declared(), "atlas": atlas, "vertex_correspondence": vp["stats"], "bake": bake_ev["bake"],
          "outputs": {"positions_sha256": _sha_arr(out.P.astype("<f8")), "normals_sha256": _sha_arr(out.N.astype("<f8")), "uv_sha256": _sha_arr(out.UV.astype("<f8")),
                      "maps_sha256": {g: {c: _sha_arr(a) for c, a in sorted(m.items())} for g, m in sorted(maps.items())}},
          "vertex_source_uv_sha256": _sha_arr(src_uv_vertex.astype("<f8")),
          "strict": bool(st.strict), "would_refuse": bool(would), "would_refuse_reasons": reasons}
    ev["evidence_sha256"] = canon_sha({k: v for k, v in ev.items() if k != "tool"})
    return Reconstruction(out, maps, ev, cover)


def bake_textures(src: SourceSurface, mat: MaterialDef, mesh: CarrierMesh, tri_uv, st: Settings):
    """Bake one image set per material slot of ``mesh``.  Returns ({group: {channel: array}}, {'bake': evidence, 'would_refuse': bool, 'would_refuse_reasons': [...]})."""
    maps, per_group, reasons, any_refuse, cover = {}, {}, [], False, {}
    P, F, N = mesh.P, mesh.F, mesh.N
    dpdu_c, ok_c, mirrored = tri_frames(P, F, mesh.UV)
    for gi, gname in enumerate(mesh.group_names):
        tris = np.nonzero(mesh.group == gi)[0]
        if not len(tris):
            continue
        size = int((st.texture_sizes or {}).get(gname, st.atlas_size))
        pix, tri, bary, overlap = rasterize_uv(tri_uv, size, tris)
        covered = np.zeros(size * size, bool)
        covered[pix] = True
        n = len(pix)
        f3 = F[tri]
        pos = np.einsum("kj,kjc->kc", bary, P[f3])
        nrm_c = _unit(np.einsum("kj,kjc->kc", bary, N[f3]))
        # ---- query the source for every texel of this group
        res = src.query(pos, nrm_c, max_distance=st.max_distance, facing_min=(st.facing_min if st.facing_mode == "require" else -2.0), eps=st.ambiguity_eps, amb_cos=st.ambiguity_cos,
                        chunk=st.chunk)
        miss = res["miss"]
        hit = ~miss
        uvs = src.uv_at(res["tri"], res["bary"])
        # carrier / source frames at the texel
        Tc, Bc, _ = frame(nrm_c, dpdu_c[tri], ok_c[tri])
        Ts, Bs, _ = src.frame_at(res["tri"], res["bary"])
        Ns = src.normal_at(res["tri"], res["bary"])
        chans = {}
        h = np.nonzero(hit)[0]
        img = lambda c: np.zeros((size * size, c), np.uint8)       # noqa: E731
        if mat.base is not None:
            raw = np.zeros((n, 4))
            raw[h] = mat.base.sample(uvs[h])
            im = img(4)
            im[pix, :3] = srgb_encode(raw[:, :3])
            im[pix, 3] = np.clip(np.floor(raw[:, 3] * 255.0 + 0.5), 0, 255).astype(np.uint8)
            chans["base"] = im
        if mat.mr is not None:
            raw = np.zeros((n, 4))
            raw[h] = mat.mr.sample(uvs[h])
            im = img(3)
            im[pix] = np.clip(np.floor(raw[:, :3] * 255.0 + 0.5), 0, 255).astype(np.uint8)
            chans["mr"] = im
        if mat.normal is not None:
            ts = np.zeros((n, 3))
            ts[h] = mat.normal.sample(uvs[h])[:, :3] * 2.0 - 1.0
            ts[h] = _unit(ts[h])
            w = ts[:, 0:1] * Ts + ts[:, 1:2] * Bs + ts[:, 2:3] * Ns                       # world normal from the source frame
            w = _unit(w)
            enc = np.stack([(w * Tc).sum(1), (w * Bc).sum(1), (w * nrm_c).sum(1)], 1)       # into the carrier frame
            enc[~hit] = [0.0, 0.0, 1.0]
            im = img(3)
            im[pix] = np.clip(np.floor((_unit(enc) * 0.5 + 0.5) * 255.0 + 0.5), 0, 255).astype(np.uint8)
            chans["normal"] = im
        if mat.emissive is not None:
            raw = np.zeros((n, 4))
            raw[h] = mat.emissive.sample(uvs[h])
            im = img(3)
            im[pix] = srgb_encode(raw[:, :3])
            chans["emissive"] = im
        # ---- gutter / miss fill
        cov_img = covered.reshape(size, size)
        hit_img = np.zeros(size * size, bool)
        hit_img[pix[hit]] = True
        hit_img = hit_img.reshape(size, size)
        gstats = {}
        out_maps = {}
        for c, im in chans.items():
            arr = im.reshape(size, size, -1)
            arr2, have = dilate(arr, hit_img, st.gutter_texels if st.strict else max(st.gutter_texels, st.miss_fill_texels))   # in-chart misses are refilled from hits only in a dry run
            out_maps[c] = arr2
            gstats[c] = {"texels_written": int(hit.sum()), "texels_after_dilation": int(have.sum()), "coverage_fraction": _num(have.mean())}
        n_miss = int(miss.sum())
        n_amb = int(res["amb"][hit].sum())
        miss_idx = np.sort(pix[miss])
        facing = res["facing"][hit]
        d = res["dist"][hit]
        chart_px = int(covered.sum())
        reasons_g = []
        if n_miss:
            reasons_g.append(f"group {gname!r}: {n_miss} in-chart texel(s) with no admissible source surface within {st.max_distance} m")
        if overlap:
            reasons_g.append(f"group {gname!r}: {overlap} texel(s) lie strictly inside two charts (non-unique atlas)")
        if reasons_g:
            any_refuse = True
            reasons += reasons_g
        per_group[gname] = {"size": size, "triangles": int(len(tris)), "chart_texels": chart_px, "chart_fraction": _num(chart_px / float(size * size)), "hit_texels": int(hit.sum()),
                            "miss_texels": n_miss, "hit_fraction": _num(hit.mean()) if n else 0.0, "ambiguous_texels": n_amb, "overlap_texels": int(overlap),
                            "distance_m": {"max": _num(d.max()) if d.size else None, "p95": _pct(d, 95), "mean": _num(d.mean()) if d.size else None},
                            "facing_dot": {"min": _num(facing.min()) if facing.size else None, "p05": _pct(facing, 5), "mean": _num(facing.mean()) if facing.size else None,
                                           "negative": int((facing < 0).sum())},
                            "miss_texels_sha256": _miss_hash(miss_idx), "miss_texels_first": [int(x) for x in miss_idx[:32]],
                            "gutter": {"passes": int(st.gutter_texels), "kind": "8-neighbour mean of filled texels, never overwrites a filled texel", "per_channel": gstats},
                            "uv_mirrored_triangles": int(mirrored[tris].sum()), "degenerate_uv_triangles": int((~ok_c[tris]).sum()),
                            "channels_baked": sorted(chans), "channels_absent_in_source": [c for c in ("base", "mr", "normal", "emissive") if c not in chans]}
        cover[gname] = hit_img
        maps[gname] = {c: np.ascontiguousarray(a[..., :3] if (c == "base" and (a[..., 3] == 255).all() and mat.alpha_mode == "OPAQUE") else a) for c, a in out_maps.items()}
    return maps, {"bake": per_group, "would_refuse": any_refuse, "would_refuse_reasons": reasons}, cover


# ================================================================== assets for a GLB writer
def carrier_assets(src_mat: MaterialDef, group_names, maps) -> dict:
    """glTF materials / textures / samplers / PNG image bytes for the baked maps.  One material per group, factors copied from the source material."""
    materials, textures, images, mimes = [], [], [], []
    samplers = [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}]

    cache = {}

    def add(arr):
        key = id(arr)
        if key not in cache:                                   # the same array shared by several slots is embedded once
            images.append(encode_png(arr))
            mimes.append("image/png")
            textures.append({"sampler": 0, "source": len(images) - 1})
            cache[key] = len(textures) - 1
        return cache[key]
    for g in group_names:
        m = maps.get(g, {})
        pbr = {"baseColorFactor": list(src_mat.base_factor), "metallicFactor": src_mat.metallic, "roughnessFactor": src_mat.roughness}
        js = {"name": g, "pbrMetallicRoughness": pbr, "doubleSided": src_mat.double_sided}
        if "base" in m:
            pbr["baseColorTexture"] = {"index": add(m["base"])}
        if "mr" in m:
            pbr["metallicRoughnessTexture"] = {"index": add(m["mr"])}
        if "normal" in m:
            js["normalTexture"] = {"index": add(m["normal"]), "scale": src_mat.normal_scale}
        if "emissive" in m:
            js["emissiveTexture"] = {"index": add(m["emissive"])}
        if any(src_mat.emissive_factor):
            js["emissiveFactor"] = list(src_mat.emissive_factor)
        if src_mat.emissive_strength != 1.0:
            js["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": src_mat.emissive_strength}}
        if src_mat.alpha_mode != "OPAQUE":
            js["alphaMode"] = src_mat.alpha_mode
            if src_mat.alpha_mode == "MASK":
                js["alphaCutoff"] = src_mat.alpha_cutoff
        materials.append(js)
    return {"materials": materials, "textures": textures, "samplers": samplers, "images": images, "mimes": mimes}


# ================================================================== verification AS WRITTEN: channel measurement
def _surface_samples(P, F, n, seed):
    """Deterministic area-weighted barycentric samples of a triangle soup: (tri (n,), bary (n,3))."""
    a = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    area = 0.5 * np.linalg.norm(a, axis=1)
    cdf = np.cumsum(area)
    rng = np.random.default_rng(int(seed))
    r = np.sort(rng.random(n)) * cdf[-1]
    tri = np.minimum(np.searchsorted(cdf, r, side="left"), len(F) - 1)
    u, v = rng.random(n), rng.random(n)
    f = u + v > 1.0
    u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v)
    return tri, np.stack([1.0 - u - v, u, v], 1)


def measure_channels(src: SourceSurface, glb_path, *, matrix=None, equivalence=None, n_samples=200_000, seed=7, st: Settings | None = None) -> dict:
    """Compare a carrier GLB (AS WRITTEN: decoded images, UVs, normals, materials) with the source at ``n_samples`` area-weighted surface points of the carrier.

    Every sample is classified HIT / MISS (no admissible source surface within ``st.max_distance``); misses are COUNTED, never dropped from the denominator of ``miss_fraction``.  Errors are over
    hits.  Returns per-metric numbers (larger is worse) plus counts.  The shading normal is the normal map applied in the glTF tangent frame (T from the UV, B = cross(N, T)) on the
    carrier's vertex normals; a carrier without a normal map uses its vertex normal."""
    st = st or Settings()
    carrier, js, binc = load_carrier_glb(glb_path, matrix)
    if carrier.UV is None:
        raise CarrierBakeRefused("BAD_INPUT", "the carrier has no TEXCOORD_0")
    mats = resolve_materials(js, binc, Path(glb_path).parent)
    prim_mat = []                                                   # slot -> material index
    nodes_mats = js.get("materials") or []
    names = [(m.get("name") or f"material_{i}") for i, m in enumerate(nodes_mats)]
    for gname in carrier.group_names:
        prim_mat.append(names.index(gname) if gname in names else -1)
    Nc = carrier.N if carrier.N is not None else welded_normals(carrier)
    tri, bary = _surface_samples(carrier.P, carrier.F, n_samples, seed)
    f3 = carrier.F[tri]
    pos = np.einsum("kj,kjc->kc", bary, carrier.P[f3])
    nrm = _unit(np.einsum("kj,kjc->kc", bary, Nc[f3]))
    uv = np.einsum("kj,kjc->kc", bary, carrier.UV[f3])
    dpdu_c, ok_c, _ = tri_frames(carrier.P, carrier.F, carrier.UV)
    Tc, Bc, _ = frame(nrm, dpdu_c[tri], ok_c[tri])
    res = src.query(pos, nrm, max_distance=st.max_distance, facing_min=(st.facing_min if st.facing_mode == "require" else -2.0), eps=st.ambiguity_eps, amb_cos=st.ambiguity_cos,
                    chunk=st.chunk)
    hit = ~res["miss"]
    smat = src.single_material()
    suv = src.uv_at(res["tri"], res["bary"])
    Ts, Bs, _ = src.frame_at(res["tri"], res["bary"])
    Ns = src.normal_at(res["tri"], res["bary"])
    grp = carrier.group[tri]
    n = n_samples
    out = {"samples": int(n), "hit": int(hit.sum()), "miss": int((~hit).sum()), "miss_fraction": _num((~hit).mean()), "facing_negative_fraction": _num(np.nanmean(res["facing"][hit] < 0)) if hit.any() else 0.0,
           "position_distance_p95_m": _pct(res["dist"][hit], 95), "position_distance_max_m": _num(res["dist"][hit].max()) if hit.any() else None}
    # source-side values
    s_alb = smat.albedo(suv[hit])
    s_mr = smat.mr_values(suv[hit])
    s_ts = smat.normal_ts(suv[hit])
    s_nrm = Ns[hit] if s_ts is None else _unit(s_ts[:, 0:1] * Ts[hit] + s_ts[:, 1:2] * Bs[hit] + s_ts[:, 2:3] * Ns[hit])
    s_emi = smat.emissive_values(suv[hit])
    # carrier-side values (per material slot)
    c_alb, c_mr, c_nrm, c_emi = np.zeros_like(s_alb), np.zeros_like(s_mr), np.zeros_like(s_nrm), np.zeros_like(s_emi)
    hi = np.nonzero(hit)[0]
    mat_ok = np.zeros(len(hi), bool)
    for slot in np.unique(grp[hi]):
        sel = grp[hi] == slot
        mi = prim_mat[int(slot)]
        if mi < 0:
            continue
        m = mats[mi]
        u = uv[hi[sel]]
        c_alb[sel] = m.albedo(u)
        c_mr[sel] = m.mr_values(u)
        ts = m.normal_ts(u)
        base_n = nrm[hi[sel]]
        c_nrm[sel] = base_n if ts is None else _unit(ts[:, 0:1] * Tc[hi[sel]] + ts[:, 1:2] * Bc[hi[sel]] + ts[:, 2:3] * base_n)
        c_emi[sel] = m.emissive_values(u)
        eq = (equivalence or {}).get(carrier.group_names[int(slot)], carrier.group_names[int(slot)])
        mat_ok[sel] = eq == smat.name
    if hit.any():
        err = APP._err(s_alb, c_alb)
        ang = np.degrees(np.arccos(np.clip((s_nrm * c_nrm).sum(1), -1.0, 1.0)))
        mre = np.abs(s_mr - c_mr).max(1)
        ls, lc = APP._lum(s_emi), APP._lum(c_emi)
        tot = float(ls.sum())
        out.update({"albedo_err_mean": _num(err.mean()), "albedo_err_p95": _pct(err, 95), "albedo_bad_fraction": _num((err > APP.BAD_ERR).mean()),
                    "alpha_err_p95": _pct(np.abs(s_alb[:, 3] - c_alb[:, 3]), 95), "metal_rough_err_p95": _pct(mre, 95), "metal_rough_err_mean": _num(mre.mean()),
                    "normal_angle_mean_deg": _num(ang.mean()), "normal_angle_p95_deg": _pct(ang, 95), "normal_angle_p99_deg": _pct(ang, 99),
                    "emissive_loss_fraction": _num(float(np.maximum(ls - lc, 0).sum()) / tot) if tot > 1e-9 else 0.0,
                    "emissive_spurious_mean": _num(float(np.maximum(lc - ls, 0).sum()) / max(1, len(ls))),
                    "material_mismatch_fraction": _num((~mat_ok).mean()), "black_excess_fraction": _num(max(0.0, (APP._lum(c_alb[:, :3] * c_alb[:, 3:4]) < APP.BLACK_LUM).mean()
                                                                                                           - (APP._lum(s_alb[:, :3] * s_alb[:, 3:4]) < APP.BLACK_LUM).mean()))})
    else:                                                           # no sample had an admissible source surface: every error is the worst case, never absent
        out.update({"albedo_err_mean": 2.0, "albedo_err_p95": 2.0, "albedo_bad_fraction": 1.0, "alpha_err_p95": 1.0, "metal_rough_err_p95": 1.0, "metal_rough_err_mean": 1.0,
                    "normal_angle_mean_deg": 180.0, "normal_angle_p95_deg": 180.0, "normal_angle_p99_deg": 180.0, "emissive_loss_fraction": 1.0, "emissive_spurious_mean": 1.0,
                    "material_mismatch_fraction": 1.0, "black_excess_fraction": 1.0, "position_distance_p95_m": float(st.max_distance), "position_distance_max_m": float(st.max_distance)})
    out["measurement_sha256"] = canon_sha(out)
    return out


CHANNEL_METRICS = ("miss_fraction", "position_distance_p95_m", "albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction", "alpha_err_p95", "metal_rough_err_p95", "normal_angle_p95_deg",
                   "normal_angle_p99_deg", "emissive_loss_fraction", "emissive_spurious_mean", "material_mismatch_fraction", "black_excess_fraction")
