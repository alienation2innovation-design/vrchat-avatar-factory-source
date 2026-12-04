"""Threshold CALIBRATION for the Relay source-fidelity measurement (GAP-5): declared positive / negative CONTROLS derived from the real approved Meshy GLB, measured through the real
capture / measure code path with the frozen cameras and masks, then thresholds PROPOSED by a documented rule.  Host only (numpy + PIL); no Blender, no Unity.

    python -m tools.relay_fidelity_calibrate --repo-root <repo> --source <approved model.glb> --interface <interface.glb> --topology <eye-topology.json> \
        --registration docs/afgen/relay-baseline/registration-record-proposal.json --contract docs/afgen/relay-baseline/operational-contract-proposal.json \
        --out-dir <scratch dir OUTSIDE builds/> [--ledger <calibration-ledger.json>] [--write-proposal] [--alpha 0.5] [--only id,id] [--skip-proof]

RULES (binding rulings, Codex / Lead 2026-10-08)
  * The approved Meshy GLB is the binding construction AND appearance authority.  Every control is DERIVED FROM IT (a byte copy, a re-authored copy of its arrays, or an edit of its
    arrays / texture).  The reviewed interface is used ONLY to derive the transition masks (face_masks) and, optionally, as a labelled REFERENCE LEVEL that is never a control and
    never enters calibration.
  * Thresholds are proposed ONLY from DECLARED controls.  Each control states in advance (``violates``) which metrics its defect is meant to break, and the declaration is made from
    the defect's footprint, not from the measured result.  A real candidate result is never an input (``face_appearance.calibrate`` refuses any other origin).
  * Rule (the same for geometry and appearance, see face_appearance.CALIBRATION_RULE): larger-is-worse metric, P = max over positives, N = min over the negatives that declare the
    metric violated; N > P -> limit = P + alpha * (N - P); otherwise the metric is INSEPARABLE and gets NO limit (None = UNMEASURED); a metric with no violating negative gets no limit.
    A negative is never loosened to make a limit exist.  alpha is the margin factor in (0, 1), default 0.5.
  * LOCAL DEFECTS (factory.qa.face_local_defects) are calibrated by the same rule from the same declared controls.  A control declares its local keys from the defect's LAYERS and
    its FOOTPRINT IN PIXELS on the COARSEST frozen camera that sees it (whole_head_front: the conservative, smallest footprint), computed from its construction, never from a result.
  * The result is ONE named threshold class, ``source_copy_integrity`` (judging a copy of the approved source); ``optimized_carrier`` is a separate, EMPTY slot that this tool never
    fills and never borrows into.
  * Status stays DRAFT_UNMEASURED: nothing here is frozen, ratified or an approval.  The proof step loads a SCRATCH copy of the proposal with ONLY the status flipped and judges every
    control with the reader's own logic (face_appearance.reader_problems for appearance; the geometry loop of face_records.fidelity_receipt_problems, mirrored).
  * Writes only under --out-dir (which may not be under a ``builds`` directory), the --ledger and, with --write-proposal, the --contract proposal file.  Never writes the source.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF
from factory.qa import face_local_defects as FLD

TOOL_NAME = "tools.relay_fidelity_calibrate"
TOOL_VERSION = "4"
CLASS = FF.CLASS_SOURCE_COPY                         # the only class this tool calibrates
LOCAL_SPEC = FLD.DEFAULT_SPEC                        # declared before any control was measured (physical pixel thresholds, tile table); hashed with the limits
FOOTPRINT_CAMERA = "whole_head_front"                # coarsest camera that sees the face and the head silhouette: the smallest (most conservative) declared footprint
LEDGER_SCHEMA = "relay-fidelity-calibration-ledger/1"
DEFAULT_ALPHA = 0.5
SEED = 20261008

GEO_METRICS = ("depth_p95_norm", "silhouette_mismatch", "normal_p99_deg", "material_mismatch") + FF.UNMASKED_METRICS
GEO_METRICS_CARRIER = GEO_METRICS + FF.RESIDUAL_METRICS      # optimized_carrier only: the Phase 4 detrended local residual keys.  source_copy_integrity keeps GEO_METRICS (its limits and hash are unchanged)
GEO_CONT = ("normal_continuity_p99_deg", "material_continuity_mismatch")              # -> thresholds.normal_p99_deg_max / material_mismatch_max
APP_MAX = tuple(k for k in APP.CORE_MAX if k != "detail_ratio") + APP.EYE_MAX
PLUMBING_THRESHOLDS_NOTE = "PLUMBING_ONLY_NOT_A_THRESHOLD: drives face_appearance.measure_entries so it returns numbers; the numbers do not depend on it"


# ================================================================== small helpers
def canon(o) -> str:
    return FF._canon_sha(o)


def sha_file(p) -> str:
    return FF._file_sha(p)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def peak_mb() -> float:
    """Peak working set of this process in MiB (Windows: GetProcessMemoryInfo; POSIX: ru_maxrss)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32, ps = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        if ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return round(c.PeakWorkingSetSize / 1048576.0, 1)
    except Exception:                                                                    # noqa: BLE001 - best effort measurement of the host
        pass
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:                                                                    # noqa: BLE001
        return -1.0


class Timer:
    def __init__(self):
        self.t = time.perf_counter()

    def lap(self) -> float:
        n = time.perf_counter()
        d, self.t = n - self.t, n
        return round(d, 3)


# ================================================================== the source arrays and a deterministic GLB writer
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


def decode_rgba(data: bytes) -> np.ndarray:
    return np.array(APP._decode_image(data, "control image"), np.uint8)


def encode_png(rgba: np.ndarray) -> bytes:
    from PIL import Image
    a = np.asarray(rgba, np.uint8)
    im = Image.fromarray(a[..., :3] if (a.shape[2] == 3 or (a[..., 3] == 255).all()) else a)
    b = io.BytesIO()
    im.save(b, "PNG", compress_level=6)
    return b.getvalue()


# ================================================================== position groups, normals, masks (pixel ops)
def position_groups(P: np.ndarray):
    """(inverse (N,), G): vertices at the same position share a group, so seam copies move together."""
    _, inv = np.unique(P, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    return inv, int(inv.max()) + 1


def group_mean_normals(Nn, inv, G):
    s = np.zeros((G, 3))
    np.add.at(s, inv, np.asarray(Nn, np.float64))
    n = np.linalg.norm(s, axis=1, keepdims=True)
    return s / np.where(n > 0, n, 1.0)


def delta_normals(model: Model, new_P: np.ndarray, only=None) -> np.ndarray:
    """Stored normals after a geometry edit: the source normals plus the CHANGE of the area-weighted smooth normals, so an unedited region keeps the source's own normals exactly."""
    f = model.F.astype(np.int64)
    d = FF.smooth_normals(new_P.astype(np.float64), f) - FF.smooth_normals(model.P.astype(np.float64), f)
    if only is not None:                                                         # restrict the change to the vertices that were moved (their ring keeps the source normals)
        d = np.where(np.asarray(only, bool)[:, None], d, 0.0)
    n = model.Nn.astype(np.float64) + d
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _window_sum(a, r):
    H, W = a.shape
    p = np.zeros((H + 2 * r + 1, W + 2 * r + 1), np.int64)
    p[r + 1:r + 1 + H, r + 1:r + 1 + W] = a
    c = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:k + H, k:k + W] - c[:H, k:k + W] - c[k:k + H, :W] + c[:H, :W]


def erode(m, r):
    return m.copy() if r <= 0 else _window_sum(np.asarray(m, np.int64), r) == (2 * r + 1) ** 2


def dilate(m, r):
    return m.copy() if r <= 0 else _window_sum(np.asarray(m, np.int64), r) > 0


def px_size(cam_norm) -> float:
    """World units per pixel (orthographic; perspective cameras are not used by the Relay set)."""
    if cam_norm["persp"]:
        raise FF.FidelityRefused("calibration controls support orthographic cameras only")
    return cam_norm["ortho_scale"] / cam_norm["H"]


# ================================================================== context shared by all controls
class Ctx:
    """Everything a control needs: the source model, the frozen cameras / masks, unit scale (world units per mm), registration, equivalence and eye geometry."""

    def __init__(self, source_path, cameras, masks, *, mm=0.001, equivalence=None, rename_to="BakedMaterial", registration=None, eye_views=None, cheek_xy=None, scale_pivot=None,
                 source_sha=None, main_material=None, continuity=None):
        self.source_path = Path(source_path)
        self.source_sha = source_sha or sha_file(source_path)
        self.cams = [dict(c) for c in cameras]
        self.norm = {c["name"]: FF.normalize_camera(c) for c in self.cams}
        self.masks = {k: np.asarray(v, bool) for k, v in masks.items()}
        if continuity is None:                    # synthetic / pixel-space calibration worlds: a labelled pixel-dilation v2 pair (real Relay runs pass face_masks.build_masks' mm-defined pair)
            from scipy import ndimage as ndi
            g = {n: ndi.binary_dilation(m, iterations=2) for n, m in self.masks.items()}
            continuity = {"version": FF.CONTINUITY_VERSION, "definition": {"synthetic": True, "guard_px": 2, "ring_px": 5}, "guard": g,
                          "ring": {n: ndi.binary_dilation(g[n], iterations=5) & ~g[n] for n in g}}
        self.continuity = continuity
        self.mm = float(mm)
        self.equivalence = dict(equivalence or {})
        self.rename_to = rename_to
        self.registration = registration            # {matrix, source_sha256, target_sha256, role, registration_id} or None
        self.eye_views = dict(eye_views or {})
        self.cheek_xy = cheek_xy
        self.scale_pivot = scale_pivot
        self.model = Model.load(source_path)
        self.main_mat = int(np.bincount(self.model.FM).argmax()) if main_material is None else int(main_material)
        self.inv, self.G = position_groups(self.model.P)
        self._vis = None

    def px(self, cam_name, mm) -> int:
        return int(math.ceil(mm * self.mm / px_size(self.norm[cam_name])))

    def footprint_camera(self) -> str:
        """FOOTPRINT_CAMERA when the set has it, else the orthographic camera with the LARGEST pixel (the coarsest view: the most conservative footprint)."""
        if FOOTPRINT_CAMERA in self.norm:
            return FOOTPRINT_CAMERA
        ortho = {n: c for n, c in self.norm.items() if not c["persp"]}
        if not ortho:
            raise FF.FidelityRefused("calibration controls support orthographic cameras only")
        return max(ortho, key=lambda n: px_size(ortho[n]))

    def px_mm(self, cam_name) -> float:
        """Millimetres per pixel of an orthographic frozen camera."""
        return px_size(self.norm[cam_name]) / self.mm

    def disc_px(self, radius_mm, cam_name=None) -> float:
        return math.pi * radius_mm ** 2 / self.px_mm(cam_name or self.footprint_camera()) ** 2

    def visible_px(self, cam_name=None) -> float:
        """Source-visible pixels outside the mask in that camera (the footprint of a defect covering the whole visible surface)."""
        n = cam_name or self.footprint_camera()
        t = self.tri_buffers()[n]
        return float(((t >= 0) & ~self.masks[n]).sum())

    def base_tile(self, cam_name=None) -> int:
        cam = self.norm[cam_name or self.footprint_camera()]
        return FLD.tile_px(LOCAL_SPEC, cam["W"], cam["H"])

    def dent_footprints(self, radius_mm, depth_mm, cam_name=None, view_cos=0.7):
        """(depth_px, normal_px): pixels of a cos^2 dent that exceed the layer's PIXEL threshold, from the construction (depth along the view reduced by view_cos)."""
        cam_name = cam_name or self.footprint_camera()
        L_mm = self.norm[cam_name]["length_scale"] / self.mm
        thr_d = LOCAL_SPEC["pixel_thresholds"]["depth_norm"] * L_mm
        d = depth_mm * view_cos
        fd = 0.0
        if d > thr_d:
            r_eff = (2 * radius_mm / math.pi) * math.acos(math.sqrt(thr_d / d))
            fd = self.disc_px(r_eff, cam_name)
        s_max = depth_mm * math.pi / (2 * radius_mm)
        q = math.tan(math.radians(LOCAL_SPEC["pixel_thresholds"]["normal_deg"])) / s_max
        fn = 0.0
        if q < 1.0:
            x0 = math.asin(q) / math.pi
            fn = self.disc_px(radius_mm, cam_name) * ((1 - x0) ** 2 - x0 ** 2)
        return fd, fn

    def tri_buffers(self):
        """{camera: (H, W) int32 triangle id of the SOURCE z-buffer, -1 = background}.  The triangles' PIXEL footprints are exactly what a confined change must respect."""
        if self._vis is None:
            mesh = FF.load_glb_mesh(self.source_path)
            self._vis = {n: FF.rasterize(mesh, cam)["tri"] for n, cam in self.norm.items()}
        return self._vis

    def main_image(self) -> int:
        """The image index of the base-colour texture of the main (most-used, or declared) material: the one the textured-defect controls edit."""
        i = self.model.base_image_index(self.main_mat)
        if i is None:
            raise FF.FidelityRefused("the source's main material has no base-colour texture")
        return i

    def safe_triangles(self, erosion_mm):
        """Triangles whose every drawn pixel, in EVERY camera, lies inside the mask eroded by erosion_mm, and that are drawn inside it in at least one camera.  The tri buffers are the
        exact pixel footprints (a triangle is always a whole number of pixel centres), so a change confined to these triangles cannot reach a pixel outside a frozen mask."""
        nf = len(self.model.F)
        unsafe, seen_in = np.zeros(nf, bool), np.zeros(nf, bool)
        for n, t in self.tri_buffers().items():
            em = erode(self.masks[n], self.px(n, erosion_mm))
            unsafe[np.unique(t[(t >= 0) & ~em])] = True
            seen_in[np.unique(t[(t >= 0) & em])] = True
        return seen_in & ~unsafe

    def interior_groups(self, safe):
        """Position groups all of whose incident triangles are safe: moving one alters only safe triangles."""
        f = self.model.F.astype(np.int64)
        bad, touched = np.zeros(self.G, bool), np.zeros(self.G, bool)
        bad[self.inv[f[~safe]].reshape(-1)] = True
        touched[self.inv[f[safe]].reshape(-1)] = True
        return touched & ~bad

    def band_triangles(self, band_mm):
        """Triangles drawn on a pixel within band_mm of the mask BOUNDARY (either side) in at least one camera."""
        sel = np.zeros(len(self.model.F), bool)
        for n, t in self.tri_buffers().items():
            r = self.px(n, band_mm)
            ring = dilate(self.masks[n], r) & ~erode(self.masks[n], r)
            sel[np.unique(t[ring & (t >= 0)])] = True
        return sel

    def groups_of(self, tri_sel):
        g = np.zeros(self.G, bool)
        g[self.inv[self.model.F.astype(np.int64)[tri_sel].reshape(-1)]] = True
        return g

    def surface_point(self, xy, radius_mm=4.0, k=12):
        """The front-most (max z) source vertex near an (x, y): a point on the face surface, for dents / patches.  "Near" = within radius_mm, or the k nearest vertices if fewer."""
        P = self.model.P.astype(np.float64)
        d = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1])
        lim = max(radius_mm * self.mm, float(np.partition(d, k)[k]))
        cand = np.nonzero(d <= lim)[0]
        return P[cand[np.argmax(P[cand, 2])]]

    @property
    def has_emission(self) -> bool:
        return any(any(float(x) != 0.0 for x in m.get("emissiveFactor", [0, 0, 0])) or "emissiveTexture" in m for m in self.model.materials)


# ================================================================== control builders (each returns (model, emit kwargs, info))
def _rng(tag):
    return np.random.default_rng(SEED + int(sha_bytes(tag.encode())[:6], 16))


def build_blur(ctx, radius):
    from PIL import Image, ImageFilter
    m = ctx.model.clone()
    i = ctx.main_image()
    im = Image.fromarray(decode_rgba(m.images[i])[..., :3]).filter(ImageFilter.GaussianBlur(radius))
    m.images[i], m.mimes[i] = encode_png(np.asarray(im)), "image/png"
    return m, {}, {"image": i, "gaussian_radius_texels": radius}


def build_noise_texture(ctx, sigma8):
    m = ctx.model.clone()
    i = ctx.main_image()
    a = decode_rgba(m.images[i]).astype(np.float32)
    n = _rng("noise_texture").normal(0.0, sigma8, a.shape[:2] + (3,)).astype(np.float32)
    a[..., :3] = np.clip(a[..., :3] + n, 0, 255)
    m.images[i], m.mimes[i] = encode_png(a.round().astype(np.uint8)), "image/png"
    return m, {}, {"image": i, "gaussian_noise_sigma_8bit": sigma8}


def build_uv_shift(ctx, texels):
    m = ctx.model.clone()
    i = ctx.main_image()
    w = decode_rgba(m.images[i]).shape[1]
    m.U = (m.U.astype(np.float64) + np.array([texels / w, 0.0])).astype(np.float32)
    return m, {}, {"shift_texels_u": texels, "texture_width": int(w)}


def build_missing_texture(ctx):
    m = ctx.model.clone()
    for mat in m.materials:
        (mat.get("pbrMetallicRoughness") or {}).pop("baseColorTexture", None)
    return m, {}, {"removed": "baseColorTexture of every material (white factor remains)"}


def build_black_texture(ctx):
    m = ctx.model.clone()
    i = ctx.main_image()
    a = decode_rgba(m.images[i])
    a[..., :3] = 0
    m.images[i], m.mimes[i] = encode_png(a), "image/png"
    return m, {}, {"image": i}


def build_same_name_other_bytes(ctx):
    m = ctx.model.clone()
    i = ctx.main_image()
    a = decode_rgba(m.images[i]).astype(np.float32)
    a[..., :3] = np.clip(a[..., :3] * np.array([0.85, 0.85, 0.85], np.float32), 0, 255)
    m.images[i], m.mimes[i] = encode_png(a.round().astype(np.uint8)), "image/png"
    return m, {}, {"image": i, "edit": "RGB x 0.85", "material_names_unchanged": True}


def build_reencode_png(ctx):
    m = ctx.model.clone()
    i = ctx.main_image()
    m.images[i], m.mimes[i] = encode_png(decode_rgba(m.images[i])), "image/png"
    return m, {}, {"image": i, "edit": "lossless PNG re-encode of the decoded pixels"}


def build_spurious_emission(ctx):
    m = ctx.model.clone()
    for mat in m.materials:
        mat["emissiveFactor"] = [0.5, 0.5, 0.5]
    return m, {}, {"edit": "emissiveFactor 0.5 on every material"}


def build_emission_lost(ctx):
    m = ctx.model.clone()
    for mat in m.materials:
        mat.pop("emissiveFactor", None)
        mat.pop("emissiveTexture", None)
        (mat.get("extensions") or {}).pop("KHR_materials_emissive_strength", None)
    return m, {}, {"edit": "emissiveFactor / emissiveTexture removed from every material"}


def build_renamed(ctx):
    m = ctx.model.clone()
    mat = ctx.main_mat
    src_name = m.material_name(mat)
    if ctx.equivalence.get(ctx.rename_to) != src_name:
        raise FF.FidelityRefused(f"material_equivalence does not map {ctx.rename_to!r} to {src_name!r}: the rename control cannot be judged")
    m.materials[mat]["name"] = ctx.rename_to
    return m, {}, {"material": mat, "from": src_name, "to": ctx.rename_to}


def build_resplit(ctx):
    m = ctx.model.clone()
    cx = m.P[m.F.astype(np.int64)][..., 0].mean(1)
    hi = np.nonzero(cx >= np.median(cx))[0]
    lo = np.nonzero(cx < np.median(cx))[0]
    return m, {"nodes": [("Relay_Body", hi), ("Relay_Part2", lo)]}, {"split": "face centroid x >= median / < median", "faces": [int(len(hi)), int(len(lo))]}


def build_registered(ctx):
    if ctx.registration is None:
        raise FF.FidelityRefused("no registration supplied")
    reg = ctx.registration
    M = np.asarray(reg["matrix"], float)
    A, t = M[:3, :3], M[:3, 3]
    m = ctx.model.clone()
    m.P = ((m.P.astype(np.float64) - t) @ np.linalg.inv(A).T).astype(np.float32)
    n = m.Nn.astype(np.float64) @ A
    m.Nn = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)
    rid = reg["registration_id"]
    t_ = {"role": reg["role"], "source_sha256": reg["source_sha256"], "target_sha256": reg["target_sha256"], "target_to_source_gltf": M.tolist()}
    meta = {"schema": "relay-face-metadata/1", "synthetic_control": False, "registration_id": rid,
            "registration": {"available": True, "registration_id": rid, "role": reg["role"], "transform": t_, "origin": "calibration control: inverse of the recorded registration applied to the source"}}
    return m, {"extras": {"relay_face_metadata": meta, "calibration_control": "registered_scaled_copy"}}, {"inverse_registration_applied": True, "registration_id": rid}


def build_functional(ctx, erosion_mm, move_mm=0.4):
    """A permitted functional change: the INTERIOR vertices of the safe-triangle set (every incident triangle drawn only inside the eroded masks) are moved along their normal, only
    their own stored normals follow, and the safe triangles are re-assigned to a NEW material with its own small texture (the original base-colour image bytes are untouched)."""
    m = ctx.model.clone()
    safe = ctx.safe_triangles(erosion_mm)
    core = ctx.interior_groups(safe)
    if not safe.any() or not core.any():
        raise FF.FidelityRefused(f"no triangle is drawn only inside every mask eroded by {erosion_mm} mm: the functional change is not constructible")
    gn = group_mean_normals(m.Nn, ctx.inv, ctx.G)
    disp = np.zeros((ctx.G, 3))
    disp[core] = gn[core] * move_mm * ctx.mm
    newP = (m.P.astype(np.float64) + disp[ctx.inv]).astype(np.float32)
    m.Nn = delta_normals(m, newP, only=core[ctx.inv])
    m.P = newP
    tri = safe
    patch = np.zeros((8, 8, 4), np.uint8)
    patch[...] = (190, 120, 80, 255)
    patch[::2, ::2] = (60, 140, 200, 255)
    tex = m.add_image(encode_png(patch))
    eq, made = {}, []
    for k, old_mat in enumerate(sorted(set(m.FM[tri].tolist()))):                  # one new material per original material under the region (the real source has exactly one)
        name = "eye_patch_original_chart" if k == 0 else f"eye_patch_original_chart_{old_mat}"
        m.materials.append({"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": tex}, "baseColorFactor": [1, 1, 1, 1]}})
        sel = tri & (ctx.model.FM == old_mat)
        m.FM[sel] = len(m.materials) - 1
        eq[name] = ctx.model.material_name(old_mat)
        made.append(name)
    return m, {"equivalence": eq}, {"erosion_mm": erosion_mm, "move_mm": move_mm, "moved_vertex_groups": int(core.sum()), "safe_triangles": int(tri.sum()), "new_materials": made, "maps_to": eq}


def build_band_seam(ctx, band_mm=0.5, move_mm=1.0):
    m = ctx.model.clone()
    tri = ctx.band_triangles(band_mm)
    sel = ctx.groups_of(tri)
    gn = group_mean_normals(m.Nn, ctx.inv, ctx.G)
    disp = np.zeros((ctx.G, 3))
    disp[sel] = gn[sel] * move_mm * ctx.mm
    newP = (m.P.astype(np.float64) + disp[ctx.inv]).astype(np.float32)
    m.Nn = delta_normals(m, newP)
    m.P = newP
    return m, {}, {"band_mm": band_mm, "move_mm": move_mm, "band_triangles": int(tri.sum()), "moved_vertex_groups": int(sel.sum())}


def build_band_material(ctx, band_mm=0.5):
    m = ctx.model.clone()
    tri = ctx.band_triangles(band_mm)
    m.materials.append({"name": "Foreign_unmapped_material", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.2, 0.2, 1.0]}})
    m.FM[tri] = len(m.materials) - 1
    return m, {}, {"band_mm": band_mm, "triangles": int(tri.sum()), "new_material": "Foreign_unmapped_material (not in material_equivalence)"}


def _cheek(ctx):
    if ctx.cheek_xy is None:
        raise FF.FidelityRefused("no cheek point supplied")
    return ctx.surface_point(ctx.cheek_xy)


def build_dent(ctx, radius_mm, depth_mm):
    m = ctx.model.clone()
    c = _cheek(ctx)
    P = m.P.astype(np.float64)
    r = np.linalg.norm(P - c, axis=1)
    R = radius_mm * ctx.mm
    w = np.where(r < R, np.cos(np.pi * r / (2 * R)) ** 2, 0.0)
    gn = group_mean_normals(m.Nn, ctx.inv, ctx.G)[ctx.inv]
    newP = (P - gn * (w * depth_mm * ctx.mm)[:, None]).astype(np.float32)
    m.Nn = delta_normals(m, newP)
    m.P = newP
    wg = np.zeros(ctx.G)
    wg[ctx.inv] = w
    under = np.zeros(ctx.G, bool)
    for n, t in ctx.tri_buffers().items():
        tris = np.unique(t[dilate(ctx.masks[n], 2) & (t >= 0)])
        under[ctx.inv[ctx.model.F.astype(np.int64)[tris].reshape(-1)]] = True
    return m, {}, {"centre": [round(float(x), 6) for x in c], "radius_mm": radius_mm, "depth_mm": depth_mm, "vertices_moved": int((w > 0).sum()), "touches_a_mask": bool((under & (wg > 0)).any())}


def build_noise(ctx, sigma_mm):
    m = ctx.model.clone()
    g = _rng(f"noise{sigma_mm}").normal(0.0, sigma_mm * ctx.mm, ctx.G)
    gn = group_mean_normals(m.Nn, ctx.inv, ctx.G)
    newP = (m.P.astype(np.float64) + (gn * g[:, None])[ctx.inv]).astype(np.float32)
    m.Nn = delta_normals(m, newP)
    m.P = newP
    return m, {}, {"sigma_mm": sigma_mm, "direction": "group mean normal, one draw per distinct position (seam copies move together)", "seed": SEED}


def build_scale(ctx, pct):
    m = ctx.model.clone()
    c = np.asarray(ctx.scale_pivot if ctx.scale_pivot is not None else m.P.astype(np.float64).mean(0), float)
    s = 1.0 + pct / 100.0
    m.P = (c + (m.P.astype(np.float64) - c) * s).astype(np.float32)
    return m, {}, {"scale": s, "pivot": [round(float(x), 6) for x in c]}


def build_unmapped_patch(ctx, radius_mm=12.0):
    m = ctx.model.clone()
    c = _cheek(ctx)
    P = m.P.astype(np.float64)
    near = (np.linalg.norm(P - c, axis=1) <= radius_mm * ctx.mm)[m.F.astype(np.int64)].all(axis=1)
    m.materials.append({"name": "Foreign_unmapped_material", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.2, 0.2, 1.0]}})
    m.FM[near] = len(m.materials) - 1
    return m, {}, {"centre": [round(float(x), 6) for x in c], "radius_mm": radius_mm, "triangles": int(near.sum())}


def build_ulp(ctx):
    """Rasterisation-noise POSITIVE: every vertex coordinate moved by ONE float32 ulp (the smallest representable change; normals untouched)."""
    m = ctx.model.clone()
    m.P = np.nextafter(m.P.astype(np.float32), np.float32(np.inf))
    return m, {}, {"edit": "every vertex coordinate + 1 ulp (float32)", "max_abs_shift_m": float(np.abs(m.P.astype(np.float64) - ctx.model.P.astype(np.float64)).max())}


def build_shift(ctx, mm):
    """Sub-pixel registration noise POSITIVE: the whole head translated rigidly by `mm` along (1,1,1)/sqrt(3); <= 0.3 px in every frozen camera."""
    m = ctx.model.clone()
    d = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0) * mm * ctx.mm
    m.P = (m.P.astype(np.float64) + d).astype(np.float32)
    return m, {}, {"translation_mm": mm, "direction": [1, 1, 1], "px_in_each_camera": {n: round(mm * ctx.mm * math.sqrt(2.0 / 3.0) / px_size(c), 3) for n, c in ctx.norm.items()}}


def build_silhouette_bump(ctx, radius_mm, height_mm):
    """LOCAL SILHOUETTE NEGATIVE: a bump of `height_mm` pushed outward (+x) on the head's side silhouette at eye height, cos^2 falloff over `radius_mm`, normals follow.  It lies far
    from every eye mask; only the coverage layer is DECLARED violated (a bump also disturbs neighbouring depth / normal pixels, which is not declared)."""
    m = ctx.model.clone()
    P = m.P.astype(np.float64)
    y0 = ctx.cheek_xy[1] if ctx.cheek_xy is not None else float(np.median(P[:, 1]))
    sel = np.nonzero(np.abs(P[:, 1] - y0) <= 0.01)[0]
    if not len(sel):
        raise FF.FidelityRefused("no vertex lies at the bump height")
    c = P[sel[np.argmax(P[sel, 0])]]
    r = np.linalg.norm(P - c, axis=1)
    R = radius_mm * ctx.mm
    w = np.where(r < R, np.cos(np.pi * r / (2 * R)) ** 2, 0.0)
    newP = P.copy()
    newP[:, 0] += w * height_mm * ctx.mm
    newP = newP.astype(np.float32)
    m.Nn = delta_normals(m, newP)
    m.P = newP
    near_mask = False
    for n, cam in ctx.norm.items():                                            # informational: does the bump centre project under any (dilated) transition mask?
        sx, sy, _ = FF._project(cam, c[None, :])
        px_, py_ = int(round(float(sx[0]) - 0.5)), int(round(float(sy[0]) - 0.5))
        if 0 <= px_ < cam["W"] and 0 <= py_ < cam["H"] and bool(dilate(ctx.masks[n], 2)[py_, px_]):
            near_mask = True
    return m, {}, {"centre": [round(float(x), 6) for x in c], "radius_mm": radius_mm, "height_mm": height_mm, "vertices_moved": int((w > 0).sum()), "centre_under_a_mask": bool(near_mask)}


def build_texture_patch_blur(ctx, radius_mm, texels):
    """LOCAL TEXTURE NEGATIVE: the base-colour texture blurred (Gaussian `texels`) ONLY inside the UV bounding box of the cheek triangles within `radius_mm` of the cheek point."""
    from PIL import Image, ImageFilter
    m = ctx.model.clone()
    c = _cheek(ctx)
    P = m.P.astype(np.float64)
    tri = (np.linalg.norm(P - c, axis=1) <= radius_mm * ctx.mm)[m.F.astype(np.int64)].all(axis=1)
    if not tri.any():
        raise FF.FidelityRefused("no triangle lies within the patch radius")
    i = ctx.main_image()
    a = decode_rgba(m.images[i])
    h, w = a.shape[:2]
    uv = m.U[m.F[tri].astype(np.int64)].astype(np.float64).reshape(-1, 2)
    x0, x1 = int(max(0, math.floor(uv[:, 0].min() * w) - 4)), int(min(w, math.ceil(uv[:, 0].max() * w) + 4))
    y0, y1 = int(max(0, math.floor(uv[:, 1].min() * h) - 4)), int(min(h, math.ceil(uv[:, 1].max() * h) + 4))
    blurred = np.asarray(Image.fromarray(a[..., :3]).filter(ImageFilter.GaussianBlur(texels)))
    out = a.copy()
    out[y0:y1, x0:x1, :3] = blurred[y0:y1, x0:x1]
    m.images[i], m.mimes[i] = encode_png(out), "image/png"
    return m, {}, {"image": i, "gaussian_radius_texels": texels, "uv_box_px": [x0, y0, x1, y1], "triangles": int(tri.sum()), "centre": [round(float(x), 6) for x in c]}


def hot_pixel_mask(valid, tag, n_single=None, n_cluster=None):
    """Seeded hot pixels: isolated pixels and 2x2 clusters among the valid pixels (rasterisation / compression speckle, NOT a defect).  The density is declared per 1024 x 1024 image
    (40 isolated + 8 clusters) and scaled by the image area, so a small synthetic test image is not flooded."""
    scale = valid.size / float(1024 * 1024)
    n_single = max(2, int(round(40 * scale))) if n_single is None else n_single
    n_cluster = max(1, int(round(8 * scale))) if n_cluster is None else n_cluster
    ys, xs = np.nonzero(valid)
    out = np.zeros(valid.shape, bool)
    if not len(ys):
        return out
    pick = _rng("hot_" + tag).choice(len(ys), size=min(n_single + n_cluster, len(ys)), replace=False)
    for k, j in enumerate(pick):
        y, x = int(ys[j]), int(xs[j])
        if k < n_single:
            out[y, x] = True
        else:
            out[y:y + 2, x:x + 2] = True
    return out & valid


def _footprint(ctx, cam_name):
    """The material, base image and texel rectangle (pixels) of the surface under the eye mask of one tight-eye camera."""
    t = ctx.tri_buffers()[cam_name]
    msk = dilate(ctx.masks[cam_name], 2)
    tris = np.unique(t[msk & (t >= 0)])
    if not len(tris):
        raise FF.FidelityRefused(f"camera {cam_name!r} shows no surface under its mask")
    m = ctx.model
    mat = int(np.bincount(m.FM[tris]).argmax())
    tris = tris[m.FM[tris] == mat]
    img = m.base_image_index(mat)
    if img is None:
        raise FF.FidelityRefused(f"the surface under {cam_name!r} has no base-colour texture")
    tuv = m.U[m.F[tris].astype(np.int64)].astype(np.float64)                  # (T, 3, 2)
    if (tuv.max(1) - tuv.min(1)).max() > 0.5:                                  # a single triangle spanning more than half the atlas straddles a wrap seam
        raise FF.FidelityRefused(f"the eye footprint of {cam_name!r} crosses a UV seam: swap not constructible")
    # the surface under a mask can touch several UV islands: keep the LARGEST island (8-connected 1/128-atlas cells of the triangle centroids)
    cen = tuv.mean(1)
    cell = np.floor(cen * 128).astype(np.int64)
    key = {tuple(c): [] for c in map(tuple, cell)}
    for i, c in enumerate(map(tuple, cell)):
        key[c].append(i)
    seen, best = set(), []
    for c0 in key:
        if c0 in seen:
            continue
        comp, stack = [], [c0]
        seen.add(c0)
        while stack:
            c = stack.pop()
            comp += key[c]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in key and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        if len(comp) > len(best):
            best = comp
    uv = tuv[best].reshape(-1, 2)
    h, w = decode_rgba(m.images[img]).shape[:2]
    return {"mat": mat, "img": img, "w": w, "h": h, "box": [uv[:, 0].min() * w, uv[:, 1].min() * h, uv[:, 0].max() * w, uv[:, 1].max() * h]}


def build_eye_swap(ctx, pad=24):
    pairs = sorted({tuple(sorted((a, b["opposite"]))) for a, b in ctx.eye_views.items()})
    if len(pairs) != 1:
        raise FF.FidelityRefused("the eye swap needs exactly one declared eye pair")
    la, lb = pairs[0]
    fa, fb = _footprint(ctx, la), _footprint(ctx, lb)
    m = ctx.model.clone()
    if fa["img"] != fb["img"]:                                                  # two eye textures: exchange which texture each eye material samples
        ia, ib = m.materials[fa["mat"]]["pbrMetallicRoughness"]["baseColorTexture"], m.materials[fb["mat"]]["pbrMetallicRoughness"]["baseColorTexture"]
        ia["index"], ib["index"] = ib["index"], ia["index"]
        return m, {}, {"mode": "exchange the textures sampled by the two eye materials", "materials": [fa["mat"], fb["mat"]], "cameras": [la, lb]}
    img = fa["img"]
    a = decode_rgba(m.images[img])
    wA, hA = fa["box"][2] - fa["box"][0], fa["box"][3] - fa["box"][1]
    wB, hB = fb["box"][2] - fb["box"][0], fb["box"][3] - fb["box"][1]
    bw, bh = int(math.ceil(max(wA, wB))) + 2 * pad, int(math.ceil(max(hA, hB))) + 2 * pad
    ca = [int(round((fa["box"][0] + fa["box"][2]) / 2)), int(round((fa["box"][1] + fa["box"][3]) / 2))]
    cb = [int(round((fb["box"][0] + fb["box"][2]) / 2)), int(round((fb["box"][1] + fb["box"][3]) / 2))]
    ra = (ca[0] - bw // 2, ca[1] - bh // 2, ca[0] - bw // 2 + bw, ca[1] - bh // 2 + bh)
    rb = (cb[0] - bw // 2, cb[1] - bh // 2, cb[0] - bw // 2 + bw, cb[1] - bh // 2 + bh)
    for r in (ra, rb):
        if r[0] < 0 or r[1] < 0 or r[2] > fa["w"] or r[3] > fa["h"]:
            raise FF.FidelityRefused("an eye texel block leaves the image: swap not constructible")
    if not (ra[2] <= rb[0] or rb[2] <= ra[0] or ra[3] <= rb[1] or rb[3] <= ra[1]):
        raise FF.FidelityRefused("the two eye texel blocks overlap: both eyes sample the same texels, a left/right swap is not constructible")
    blk_a, blk_b = a[ra[1]:ra[3], ra[0]:ra[2]].copy(), a[rb[1]:rb[3], rb[0]:rb[2]].copy()
    a[ra[1]:ra[3], ra[0]:ra[2]], a[rb[1]:rb[3], rb[0]:rb[2]] = blk_b, blk_a
    m.images[img], m.mimes[img] = encode_png(a), "image/png"
    return m, {}, {"mode": "swap two equal-sized texel blocks of the base image", "image": img, "block_px": [bw, bh], "block_a": list(ra), "block_b": list(rb), "cameras": [la, lb]}


# ================================================================== control table (declared BEFORE any measurement)
def control_table(ctx: Ctx) -> list:
    """The declared controls.  `violates` is the set of metrics the defect's footprint can in principle break (a percentile metric q needs a footprint of more than 1-q of the jointly
    covered pixels), declared here, never read off a result."""
    ART = ("albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction")
    T = []
    spec = LOCAL_SPEC
    tile = ctx.base_tile()
    allpx = ctx.visible_px()
    fcam = ctx.footprint_camera()

    def add(cid, pol, kind, build, desc, violates=(), local=(), **kw):
        """local: [(layers, footprint_px, detail|None, components_bool)] -- the LOCAL-DEFECT keys this defect is declared to break, from its construction (never from a result)."""
        lv = []
        for layers, fp, detail, comps in local:
            lv += FLD.declare_violates(layers, fp, tile, spec, detail=detail, components=comps)
        T.append({"id": cid, "polarity": pol, "kind": kind, "build": build, "description": desc, "violates": list(violates), "local_violates": sorted(set(lv)),
                  "local_declared": [{"layers": list(l), "footprint_px": round(float(f), 1), "detail": d, "components": c} for l, f, d, c in local], **kw})
    add("P01_byte_identical_copy", "positive", "copy", "copy", "byte-identical copy of the approved source")
    add("P02_material_renamed_same_content", "positive", "rename", lambda c: build_renamed(c), "material renamed; identical bound texture / UV content; name mapped by material_equivalence")
    add("P03_node_resplit_same_content", "positive", "resplit", lambda c: build_resplit(c), "single node re-split into two nodes (spatial split, triangle order changed); identical content")
    if ctx.registration is not None:
        add("P04_registered_scaled_copy", "positive", "registered_copy", lambda c: build_registered(c), "source expressed in the budget frame by the INVERSE of the recorded registration; measured with the registration",
            registered=True)
    add("P05_functional_change_in_mask", "positive", "functional", "functional", "permitted functional change confined to the exact transition mask (core vertices moved 0.4 mm along the normal; core triangles re-assigned to a new "
        "material with its own texture; the original base-colour image bytes untouched)", confined=True)
    add("P06_texture_reencoded_identical_pixels", "positive", "reencode", lambda c: build_reencode_png(c), "base-colour texture losslessly re-encoded (PNG) with identical decoded pixels")
    add("P07_vertex_one_ulp", "positive", "ulp", lambda c: build_ulp(c), "every vertex coordinate moved by ONE float32 ulp (rasterisation noise at the smallest representable scale)")
    add("P08_rigid_subpixel_shift", "positive", "subpixel_shift", lambda c: build_shift(c, 0.04), "whole head translated rigidly by 0.04 mm (<= 0.3 px in every frozen camera): registration / sampling noise")
    add("P09_hot_pixels", "positive", "hot_pixels", "hot", "byte-identical copy whose CAPTURES carry 40 isolated hot pixels and 8 2x2 clusters per 1024 x 1024 camera (depth +1 m, normal flipped, albedo magenta): "
        "speckle that is not a defect", hot=True)
    add("N01_blur_texture_r1p5", "negative", "blur", lambda c: build_blur(c, 1.5), "base-colour texture blurred, Gaussian radius 1.5 texels",
        ART + ("detail_ratio", "texture_pixel_mismatch_fraction"), local=[(["albedo"], allpx, "loss", False)])       # mild: most pixels stay under the pixel threshold, so no component is declared
    add("N02_blur_texture_r4", "negative", "blur", lambda c: build_blur(c, 4.0), "base-colour texture blurred, Gaussian radius 4 texels", ART + ("detail_ratio", "texture_pixel_mismatch_fraction"),
        local=[(["albedo"], allpx, "loss", True)])
    add("N03_uv_shift_half_texel", "negative", "uv_shift", lambda c: build_uv_shift(c, 0.5), "all UVs shifted by 0.5 texel (sub-texel)", ART + ("uv_displacement_p95",))
    add("N04_uv_shift_3_texels", "negative", "uv_shift", lambda c: build_uv_shift(c, 3.0), "all UVs shifted by 3 texels", ART + ("uv_displacement_p95",), local=[(["albedo"], allpx, None, True)])
    add("N05_texture_missing", "negative", "missing_texture", lambda c: build_missing_texture(c), "base-colour texture removed from the material",
        ART + ("missing_texture_fraction", "detail_ratio", "texture_pixel_mismatch_fraction"), local=[(["albedo"], allpx, "loss", True)])
    add("N06_texture_black", "negative", "black_texture", lambda c: build_black_texture(c), "base-colour texture replaced by a black image of the same size",
        ART + ("black_excess_fraction", "detail_ratio", "texture_pixel_mismatch_fraction"), local=[(["albedo"], allpx, "loss", True)])
    add("N07_emission_lost", "negative", "emission_lost", (lambda c: build_emission_lost(c)) if ctx.has_emission else None, "emission removed (only applicable if the source emits)", ("emissive_loss_fraction",))
    add("N08_spurious_emission_added", "negative", "emission_added", lambda c: build_spurious_emission(c), "emissiveFactor 0.5 added to every material", ("spurious_emissive_mean",))
    add("N09_eye_texture_wrong_side", "negative", "eye_swap", lambda c: build_eye_swap(c), "the left and right eye texture regions exchanged (eye texture on the wrong side)",
        ("eye_own_err_mean", "eye_side_margin", "albedo_err_p95", "albedo_bad_fraction", "texture_pixel_mismatch_fraction"))
    for sg in (0.25, 0.5, 1.0, 2.0):
        # sigma >= 0.5 mm exceeds the depth pixel threshold (0.34 mm) on most pixels and scrambles the normals: a whole-surface defect; 0.25 mm is below it, so no local key is declared
        add(f"N10_vertex_noise_{str(sg).replace('.', 'p')}mm", "negative", "vertex_noise", (lambda sg_: (lambda c: build_noise(c, sg_)))(sg), f"vertex noise sigma {sg} mm along the normal, normals follow",
            ("depth_p95_norm", "normal_p99_deg"), local=[(["depth", "normal"], allpx, None, True)] if sg >= 0.5 else [])

    def dent_local(radius_mm, depth_mm):
        fd, fn = ctx.dent_footprints(radius_mm, depth_mm)
        return [(["depth"], fd, None, True), (["normal"], fn, None, True)]
    add("N11_dent_small_outside_mask", "negative", "dent", lambda c: build_dent(c, 6.0, 1.0), "local dent, radius 6 mm depth 1.0 mm, on the cheek (outside every mask); footprint below 1 % of the view",
        (), local=dent_local(6.0, 1.0))
    add("N12_dent_large_outside_mask", "negative", "dent", lambda c: build_dent(c, 18.0, 2.0), "local dent, radius 18 mm depth 2.0 mm, on the cheek (outside every mask)", ("normal_p99_deg",),
        local=dent_local(18.0, 2.0))
    # a uniform scale error pct about the head centre: depth moves by pct * r (r up to ~130 mm) and exceeds 0.34 mm beyond r = 0.34/pct mm: declared over HALF the visible surface; the
    # silhouette ring is pct * (half head width ~136 mm) wide over a perimeter of ~ pi * 220 mm: declared from those
    ext = (ctx.model.P.astype(np.float64).max(0) - ctx.model.P.astype(np.float64).min(0)) / ctx.mm / 2.0          # half extents of THIS source in mm
    hw, hh = float(ext[0]), float(ext[1])
    perim = math.pi * (3 * (hw + hh) - math.sqrt((3 * hw + hh) * (hw + 3 * hh)))                                  # Ramanujan's ellipse perimeter of the head outline, mm
    for pct in (1.0, 2.0):
        ring_w = pct / 100.0 * hw / ctx.px_mm(fcam)                                                              # ring width in pixels
        ring = ring_w * (perim / ctx.px_mm(fcam))
        # a ring narrower than 3 px is removed by the declared despeckle (a LIMITATION of the gate, not a claim): the coverage layer is declared only when the ring is wide enough to survive
        add(f"N1{3 if pct == 1.0 else 4}_scale_error_{int(pct)}pct", "negative", "scale", (lambda pc: (lambda c: build_scale(c, pc)))(pct), f"uniform scale +{int(pct)} % about the head centre",
            ("depth_p95_norm", "silhouette_mismatch"), local=[(["depth"], 0.5 * allpx, None, True)] + ([(["coverage"], ring, None, True)] if ring_w >= 3.0 else []))
    add("N15_same_name_different_texture_bytes", "negative", "same_name_other_bytes", lambda c: build_same_name_other_bytes(c), "material name unchanged, base-colour texture pixels changed (RGB x 0.85)",
        ART + ("texture_pixel_mismatch_fraction",), local=[(["albedo"], allpx, "loss", True)])
    add("N16_oversized_transition_mask", "negative", "oversized_mask", "oversized", "the source lane's transition masks dilated by 3 mm (a mask that hides defects)", ("mask_area_fraction",))
    add("N17_unmapped_material_patch", "negative", "unmapped_patch", lambda c: build_unmapped_patch(c), "cheek patch (radius 12 mm) assigned to a material that material_equivalence does not map",
        ("material_mismatch",), local=[(["albedo"], ctx.disc_px(12.0 * 0.8), None, True)])
    add("N18_boundary_seam_displacement", "negative", "band_seam", lambda c: build_band_seam(c), "vertices within 0.5 mm of the mask boundary displaced 1.0 mm along the normal (a hard seam at the transition)",
        ("normal_continuity_p99_deg",))
    add("N19_boundary_unmapped_material", "negative", "band_material", lambda c: build_band_material(c), "triangles within 0.5 mm of the mask boundary assigned to an unmapped material",
        ("material_continuity_mismatch", "material_mismatch"))
    add("N20_texture_noise_spurious_detail", "negative", "noise_texture", lambda c: build_noise_texture(c, 12.0), "Gaussian noise (sigma 12/255) added to the base-colour texture", ART + ("detail_ratio", "texture_pixel_mismatch_fraction"),
        local=[(["albedo"], allpx, "gain", True)])
    # NEW local controls (the dent N11 / bump N21 / texture patch N22 are the ones a percentile can never see)
    bump_px = math.pi / 2.0 * 10.0 * 10.0 / ctx.px_mm(fcam) ** 2                      # half-ellipse of base 2 R and height h seen on the side silhouette: (pi/2) * R * h / px^2
    add("N21_silhouette_bump_outside_mask", "negative", "silhouette_bump", lambda c: build_silhouette_bump(c, 10.0, 10.0),
        "local silhouette bump: 10 mm high, 10 mm radius, pushed out on the head's side silhouette at eye height (far from every mask); only the coverage layer is declared",
        (), local=[(["coverage"], bump_px, None, True)])
    add("N22_texture_blur_cheek_patch", "negative", "texture_patch", lambda c: build_texture_patch_blur(c, 10.0, 4.0),
        "base-colour texture blurred (Gaussian 4 texels) only in the UV box of the cheek triangles within 10 mm of the cheek point", (), local=[(["albedo"], ctx.disc_px(10.0 * 0.8), "loss", True)])
    return T


# ================================================================== measurement (the real capture / measure code path)
def plumbing_thresholds(eye_views):
    big = 1.0e9
    thr = {"matched_view_max": {k: big for k in APP.CORE_MAX}, "matched_view_min": {"detail_ratio": 0.0}, "global_max": {k: big for k in APP.GLOBAL_MAX}, "max_mask_area_fraction": 1.0,
           "eye_views": eye_views}
    if eye_views:
        thr["matched_view_max"]["eye_own_err_mean"] = big
        thr["matched_view_min"]["eye_side_margin"] = -big
    return thr


class Source:
    """The frozen SOURCE captures (geometry via capture_source, appearance via capture_appearance) shared by every control."""

    def __init__(self, ctx: Ctx, repo_root, out_dir, contract_extra=None):
        self.ctx, self.root, self.dir = ctx, Path(repo_root), Path(out_dir) / "source"
        t = Timer()
        contract = {"schema": "af-visual-identity/1", "status": "DRAFT_UNMEASURED", "operational_use": "REFUSED", "source": {"path": str(ctx.source_path.resolve()), "sha256": ctx.source_sha},
                    "cameras": {"names": [c["name"] for c in ctx.cams], "definitions": ctx.cams}}
        contract.update(contract_extra or {})
        self.contract_path = self.dir / "calibration-contract.json"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.contract_path.write_text(json.dumps(contract, sort_keys=True, indent=1), encoding="utf-8")
        self.manifest_path = FF.capture_source(self.root, source_path=ctx.source_path, contract_path=self.contract_path, cameras=ctx.cams, out_dir=self.dir, thresholds=None,
                                               transition_masks=ctx.masks, material_equivalence=None, continuity=ctx.continuity)
        self.geo_s = t.lap()
        self.app = APP.capture_appearance(ctx.source_path, ctx.cams, ctx.masks, self.dir / "appearance", role="source", max_mask_area_fraction=None)
        for cap in self.app["captures"]:
            cap["file"] = f"appearance/{cap['file']}"
        self.app_s = t.lap()
        self.manifest = json.loads(self.manifest_path.read_text("utf-8"))
        self.entries = APP.entries_from_manifest(self.app, self.dir)
        self.geo_img = {i["camera"]: i for i in self.manifest["images"]}
        self.sha = ctx.source_sha


def _confine_leak(src: Source, ctx, cam_name, carr, sarr, smap, cmap, c_app, s_app):
    """Pixels OUTSIDE the mask where the control differs from the source in geometry, normals, material identity, coverage or albedo."""
    out = ~ctx.masks[cam_name]
    cs, cc = ~np.isnan(sarr["depth"]), ~np.isnan(carr["depth"])
    d = cs ^ cc
    both = cs & cc
    d |= both & (np.abs(np.nan_to_num(carr["depth"]) - np.nan_to_num(sarr["depth"])) > 1e-6)
    d |= both & (np.abs(carr["normal"].astype(np.float64) - sarr["normal"]).max(-1) > 1e-4)
    cm = np.where(carr["material"] >= 0, cmap[np.maximum(carr["material"], 0)], -1)
    d |= both & (cm != sarr["material"])
    d |= both & (np.abs(c_app["albedo"].astype(np.float64) - s_app["albedo"]).max(-1) > 1e-5)
    return int((d & out).sum()), int(cs.sum())


def _hot_albedo(cand_app, app_dir, hot_px):
    """Overwrite the albedo layer of every candidate appearance capture at the hot pixels (magenta) and re-bind the capture file hash."""
    for cap in cand_app["captures"]:
        f = Path(app_dir) / cap["file"]
        arrs, meta = FF.read_fcap(f)
        arrs = {k: np.array(v) for k, v in arrs.items()}
        arrs["albedo"][hot_px[cap["camera"]]] = np.array([1.0, 0.0, 1.0, 1.0], np.float32)
        cap["sha256"] = FF.write_fcap(f, arrs, meta)


def measure_control(src: Source, ctx: Ctx, path, out_dir, *, equivalence=None, registration=None, confined=False, repo_root=None, reg_override=None, hot=False) -> dict:
    """Capture the control from every frozen camera and measure it exactly as face_fidelity.measure / face_appearance / face_local_defects do.  Returns per-camera numbers + aggregates
    + timings.  hot=True injects the seeded hot pixels into the candidate CAPTURES (geometry and albedo) before anything is measured."""
    out = Path(out_dir)
    path = Path(path)
    t_all = Timer()
    cand_sha = sha_file(path)
    reg = reg_override
    if registration is not None and reg is None:
        reg = FF.resolve_registration(src.root, path, source_sha=src.sha, cand_sha=cand_sha)
    mesh = FF.load_glb_mesh(path)
    if reg is not None:
        mesh = FF.apply_registration(mesh, reg["matrix"])
    geo, geo_files, geo_t, boundary_pairs, leak = {}, {}, {}, 0, {}
    hot_px = {}
    eq = dict(ctx.equivalence)
    eq.update(equivalence or {})
    for c in src.ctx.cams:
        n = c["name"]
        cam = ctx.norm[n]
        t = Timer()
        r = FF.rasterize(mesh, cam)
        if r["clipped_triangles"]:
            raise FF.FidelityRefused(f"camera {n!r} clips triangles of the control")
        carr = {"depth": r["depth"], "normal": r["normal"], "material": r["material"]}
        sarr, smeta = FF.read_fcap(src.dir / src.geo_img[n]["file"])
        if hot:
            hot_px[n] = hot_pixel_mask(~np.isnan(sarr["depth"]) & ~np.isnan(carr["depth"]) & ~ctx.masks[n], n)
            carr["depth"] = np.where(hot_px[n], carr["depth"] + np.float32(1.0), carr["depth"]).astype(np.float32)
            carr["normal"] = np.where(hot_px[n][..., None], -carr["normal"], carr["normal"]).astype(np.float32)
        sha = FF.write_fcap(out / "geo" / f"{n}.cand.fcap", carr, {"role": "candidate", "camera": n, "camera_sha256": canon(c), "candidate_sha256": cand_sha, "material_names": mesh["material_names"],
                                                                 "resolution": [cam["W"], cam["H"]], "tool": FF.TOOL_NAME, "tool_version": FF.TOOL_VERSION})
        cmap = FF._material_keys(mesh["material_names"], smeta["material_names"], eq)
        m = FF.view_metrics(sarr, carr, cam["length_scale"], material_map=cmap, transition_mask=ctx.masks[n],
                            continuity={"guard": ctx.continuity["guard"][n], "ring": ctx.continuity["ring"][n]}, px_world=FF.pixel_world(cam, sarr["depth"]))
        geo[n] = m
        geo_files[n] = sha
        geo_t[n] = t.lap()
        boundary_pairs += int(m["boundary_pairs"])
        if confined:
            leak[n] = {"carr": carr, "sarr": sarr, "cmap": cmap}
    t = Timer()
    cand_app = APP.capture_appearance(path, ctx.cams, ctx.masks, out / "appearance", role="candidate", max_mask_area_fraction=None, registration=reg)
    if hot:
        _hot_albedo(cand_app, out / "appearance", hot_px)
    app_capture_s = t.lap()
    ent = APP.entries_from_manifest(cand_app, out / "appearance")
    thr = plumbing_thresholds(ctx.eye_views)
    t = Timer()
    nums = APP.measure_entries(src.entries, ent, thr, ctx.cams, src.app["bindings"], cand_app["bindings"])
    app_measure_s = t.lap()
    t = Timer()
    src_geo = {c["name"]: {"path": src.dir / src.geo_img[c["name"]]["file"], "sha256": src.geo_img[c["name"]]["sha256"]} for c in ctx.cams}
    cand_geo = {c["name"]: {"path": out / "geo" / f"{c['name']}.cand.fcap", "sha256": geo_files[c["name"]]} for c in ctx.cams}
    try:
        local = FLD.measure_entries(ctx.cams, src_geo, cand_geo, src.entries, ent, LOCAL_SPEC)
    except FF.FidelityRefused as exc:
        local = {"state": "UNMEASURED", "reason": str(exc)}
    local_s = t.lap()
    leak_px = None
    if confined:
        tot, cov = 0, 0
        per = {}
        for c in ctx.cams:
            n = c["name"]
            s_l = APP._load_entry(src.entries[n], c, "source")
            c_l = APP._load_entry(ent[n], c, "candidate")
            px, covered = _confine_leak(src, ctx, n, leak[n]["carr"], leak[n]["sarr"], None, leak[n]["cmap"], c_l, s_l)
            per[n] = px
            tot += px
            cov += covered
        leak_px = {"pixels_outside_mask_that_differ": tot, "per_camera": per, "covered_source_pixels": cov}
    ex = [m["boundary_normal_jump_excess_p99_deg"] for m in geo.values()]
    mi = [m["boundary_material_mismatch"] for m in geo.values()]
    res = {"geometry": {"cameras": geo, "normal_continuity_p99_deg": FF._num(max(ex)), "material_continuity_mismatch": FF._num(max(mi)), "boundary_pairs": boundary_pairs,
                        "candidate_capture_sha256": geo_files},
           "appearance": {"cameras": nums["cameras"], "global": nums["global"], "candidate_binding_sha256": cand_app["binding_sha256"],
                          "candidate_capture_sha256": {c["camera"]: c["sha256"] for c in cand_app["captures"]}},
           "local_defects": local, "hot_pixels": ({n: int(v.sum()) for n, v in hot_px.items()} if hot else None),
           "glb": {"sha256": cand_sha, "bytes": path.stat().st_size}, "registration_id": reg["registration_id"] if reg else None, "_material_equivalence": eq,
           "confinement": leak_px, "_timings": {"geometry_capture_s": geo_t, "appearance_capture_s": app_capture_s, "appearance_measure_s": app_measure_s, "local_defects_s": local_s,
                                                "total_s": t_all.lap()}}
    (out / "cand_manifest.json").write_text(json.dumps(cand_app, sort_keys=True, indent=1), encoding="utf-8")
    return res


def aggregate(res: dict, eye_views: dict) -> dict:
    """One number per metric for a control: the reader fails a candidate if ANY camera exceeds, so max over cameras for larger-is-worse metrics (min for smaller-is-worse)."""
    g, a = res["geometry"]["cameras"], res["appearance"]["cameras"]
    agg = {k: max(m[k] for m in g.values()) for k in GEO_METRICS}
    agg.update({k: max(m[k] for m in g.values()) for k in FF.RESIDUAL_METRICS if all(k in m for m in g.values())})
    agg["normal_continuity_p99_deg"] = res["geometry"]["normal_continuity_p99_deg"]
    agg["material_continuity_mismatch"] = res["geometry"]["material_continuity_mismatch"]
    for k in APP.CORE_MAX:
        if k != "detail_ratio":
            agg[k] = max(m[k] for m in a.values())
    agg["detail_ratio_min"] = min(m["detail_ratio"] for m in a.values())
    agg["detail_ratio_max"] = max(m["detail_ratio"] for m in a.values())
    eyes = [m for n, m in a.items() if n in eye_views]
    if eyes:
        agg["eye_own_err_mean"] = max(m["eye_own_err_mean"] for m in eyes)
        agg["eye_side_margin"] = min(m["eye_side_margin"] for m in eyes)
    agg["mask_area_fraction"] = max(m["mask_area_fraction"] for m in a.values())
    agg["texture_pixel_mismatch_fraction"] = res["appearance"]["global"]["texture_pixel_mismatch_fraction"]
    return agg


def local_aggregate(res: dict):
    """One value per required local-defect key for a control (max over cameras, min for the *_tile_min keys); None when the local measurement was UNMEASURED."""
    ld = res.get("local_defects")
    if not isinstance(ld, dict) or "cameras" not in ld:
        return None
    return FLD.worst_over_cameras(ld, LOCAL_SPEC)


# ================================================================== calibration (analogous rule for geometry)
GEO_DIRECTION = {k: "max" for k in GEO_METRICS_CARRIER + GEO_CONT}


def calibrate_geometry(rows, alpha, metrics=GEO_METRICS):
    """Same rule as face_appearance.calibrate for the geometry metrics.  rows: [{id, polarity, violates, agg}].  Returns ({metric: limit|None}, {metric: reason})."""
    prop, bad = {}, {}
    for k in tuple(metrics) + GEO_CONT:
        P = [r["agg"][k] for r in rows if r["polarity"] == "positive"]
        N = [r["agg"][k] for r in rows if r["polarity"] == "negative" and k in r["violates"]]
        if not N:
            prop[k], bad[k] = None, "no negative control declares it violated"
        elif max(P) < min(N):
            prop[k] = FF._num(max(P) + alpha * (min(N) - max(P)))
        else:
            prop[k], bad[k] = None, f"inseparable: worst positive {max(P)} >= best violating negative {min(N)}"
    return prop, bad


def appearance_controls_for_calibrate(rows):
    """face_appearance.calibrate input.  detail_ratio is two-sided, so each positive contributes its smallest and its largest per-camera ratio as two positive entries (the other
    metrics repeat, which changes no maximum / minimum); a negative contributes the ratio farthest from 1 (log distance)."""
    pos, neg = [], []
    keys = [k for k in APP.CORE_MAX if k != "detail_ratio"] + ["eye_own_err_mean", "eye_side_margin", "mask_area_fraction", "texture_pixel_mismatch_fraction"]
    for r in rows:
        base = {k: r["agg"][k] for k in keys if k in r["agg"]}
        if r["polarity"] == "positive":
            for tag, v in (("detail_min", r["agg"]["detail_ratio_min"]), ("detail_max", r["agg"]["detail_ratio_max"])):
                pos.append({"id": f"{r['id']}@{tag}", "origin": "declared_control", "measurements": {**base, "detail_ratio": v}})
        else:
            lo, hi = r["agg"]["detail_ratio_min"], r["agg"]["detail_ratio_max"]
            v = lo if abs(math.log(max(lo, 1e-12))) >= abs(math.log(max(hi, 1e-12))) else hi
            neg.append({"id": r["id"], "origin": "declared_control", "measurements": {**base, "detail_ratio": v}, "violates": [k for k in r["violates"] if k in base or k == "detail_ratio"]})
    return {"positive": pos, "negative": neg}


STRUCTURAL = {"emissive_loss_fraction": (0.0, "the approved source emits nothing, so the metric is identically 0 for every candidate (face_appearance.measure_layers returns 0.0 when the source "
                                              "emission total is 0): any limit >= 0 is equivalent and 0.0 is the strictest; this is a structural fill, NOT control-derived, and is listed apart")}


def local_controls_for_calibrate(rows):
    """FLD.calibrate input from the DECLARED controls only: every positive, and every negative with a local measurement (its `local_violates` is the declaration)."""
    pos = [{"id": r["id"], "origin": "declared_control", "measurements": r["local_agg"]} for r in rows if r["polarity"] == "positive" and r.get("local_agg")]
    neg = [{"id": r["id"], "origin": "declared_control", "measurements": r["local_agg"], "violates": list(r.get("local_violates") or [])}
           for r in rows if r["polarity"] == "negative" and r.get("local_agg")]
    return {"positive": pos, "negative": neg}


def propose_thresholds(rows, alpha, eye_views, structural_fill=True, geo_metrics=GEO_METRICS):
    cal = APP.calibrate(appearance_controls_for_calibrate(rows), alpha=alpha)
    loc = FLD.calibrate(local_controls_for_calibrate(rows), spec=LOCAL_SPEC, alpha=alpha)
    geo, geo_bad = calibrate_geometry(rows, alpha, geo_metrics)
    app = copy.deepcopy(cal["proposed"])
    fills = {}
    if structural_fill:
        for k, (v, why) in STRUCTURAL.items():
            if app["matched_view_max"].get(k) is None and k in cal["inseparable"] and "no negative control" in cal["inseparable"][k] \
                    and all(r["agg"][k] == 0.0 for r in rows):
                app["matched_view_max"][k] = v
                fills[k] = why
    app["eye_views"] = copy.deepcopy(eye_views)
    return {"geometry": {"matched_view_max": {k: geo[k] for k in geo_metrics}, "normal_p99_deg_max": geo["normal_continuity_p99_deg"], "material_mismatch_max": geo["material_continuity_mismatch"]},
            "geometry_inseparable": geo_bad, "appearance": app, "appearance_inseparable": cal["inseparable"], "structural_fills": fills, "appearance_controls_sha256": cal["controls_sha256"],
            "local": loc["proposed"], "local_inseparable": loc["inseparable"], "local_controls_sha256": loc["controls_sha256"], "local_rule": loc["rule"],
            "rule": cal["rule"], "alpha": alpha}


# ================================================================== the reader proof
def geometry_reader_problems(contract, cameras_ev, ev_cont, diagnostic=frozenset()):
    """MIRROR of the geometry part of face_records.fidelity_receipt_problems (lines 514-537): per-camera limits from thresholds.matched_view_max, then the two continuity limits.
    A None limit is what the reader would crash on (TypeError); it is reported as 'no frozen limit' (fail closed)."""
    th = contract.get("thresholds") or {}
    out = []
    for name, meas in cameras_ev.items():
        for metric, limit in (th.get("matched_view_max") or {}).items():
            v = meas.get(metric)
            if limit is None and metric in diagnostic:
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    out.append(f"camera {name!r} carries no numeric measurement {metric!r}")
            elif limit is None:
                out.append(f"camera {name!r} {metric} has no frozen limit (the reader would raise TypeError)")
            elif not isinstance(v, (int, float)) or isinstance(v, bool):
                out.append(f"camera {name!r} carries no numeric measurement {metric!r}")
            elif v > limit:
                out.append(f"camera {name!r} {metric} {v} exceeds the frozen limit {limit} (recomputed)")
    for key, v, limit_key in (("p99_deg", ev_cont["normal"], "normal_p99_deg_max"), ("mismatch_fraction", ev_cont["material"], "material_mismatch_max")):
        limit = th.get(limit_key)
        if limit is None:
            out.append(f"the frozen thresholds define no {limit_key}")
        elif v > limit:
            out.append(f"continuity {key} {v} exceeds the frozen limit {limit} (recomputed)")
    return out


def disabled_copy(thr_geo, thr_app, inseparable_geo, inseparable_app, metrics=GEO_METRICS_CARRIER):
    """Proof-mode copy: every INSEPARABLE metric's missing limit is replaced by 1e300 (the metric is disabled, not loosened) so the reader's logic can run on the remaining limits."""
    big = 1.0e300
    g = copy.deepcopy(thr_geo)
    for k in metrics:
        if k in g["matched_view_max"] and g["matched_view_max"][k] is None:
            g["matched_view_max"][k] = big
    for k, kk in (("normal_p99_deg_max", None), ("material_mismatch_max", None)):
        if g[k] is None:
            g[k] = big
    a = copy.deepcopy(thr_app)
    for sect in ("matched_view_max", "global_max"):
        for k, v in a[sect].items():
            if v is None:
                a[sect][k] = big
    for k, v in list(a["matched_view_min"].items()):
        if v is None:
            a["matched_view_min"][k] = -big
    if a["max_mask_area_fraction"] is None:
        a["max_mask_area_fraction"] = 1.0
    return g, a


def disabled_local(thr):
    """Proof-mode copy of the local block: a missing limit of an INSEPARABLE key is replaced by 1e300 (max) / -1e300 (min): the key is disabled, not loosened."""
    big = 1.0e300
    t = copy.deepcopy(thr)
    for k, v in list(t["max"].items()):
        if v is None:
            t["max"][k] = big
    for k, v in list(t["min"].items()):
        if v is None:
            t["min"][k] = -big
    return t


def local_reader_problems(ctx, src, repo_scratch_root, d, geo, ev_app, contract, md, base, thr_local):
    """FLD.reader_problems on this control: the doc carries the geometry candidate captures (repo-relative) and the appearance evidence the proof already built."""
    ld = geo.get("local_defects")
    if not isinstance(ld, dict) or "cameras" not in ld:
        return [f"local defects UNMEASURED at measurement: {(ld or {}).get('reason', 'no local measurement')}"]
    root = Path(repo_scratch_root).resolve()
    names = [c["name"] for c in ctx.cams]
    cam_ev = [{"name": n, "candidate_capture": {"path": (d / "geo" / f"{n}.cand.fcap").resolve().relative_to(root).as_posix(), "sha256": ld["bindings"][n]["candidate_geometry_sha256"]}}
              for n in names]
    try:
        ev_loc = FLD.build_evidence(thr_local, ctx.cams, ld)
    except (KeyError, TypeError) as exc:
        return [f"local-defect evidence cannot be built: {exc}"]
    doc = {"evidence": {"appearance": ev_app, "cameras": cam_ev, "local_defects": ev_loc}, "candidate": {"sha256": geo["glb"]["sha256"]}}
    md2 = copy.deepcopy(md)
    md2["frozen"] = {**md2.get("frozen", {}), "local_defect_thresholds_sha256": canon(thr_local)}
    if Path(base).resolve() != Path(src.dir).resolve():                      # the source lane itself was the control (oversized): the source GEOMETRY files stay in the real source dir
        for im in md2.get("images", []):
            im["file"] = str((Path(src.dir) / im["file"]).resolve())
    c2 = {**contract, "local_defect_thresholds": thr_local}
    return FLD.reader_problems(root, doc, c2, md2, base, src.sha)


def geometry_rederive_problems(src: Source, ctx: Ctx, repo_scratch_root, d, geo) -> list:
    """The PRODUCTION reader's geometry re-derivation (factory.qa.face_geometry_rederive.reader_problems) on this control: the doc carries the control's measured numbers and the
    bound source / candidate capture files; every number is recomputed from those files and any difference, swapped / foreign / stale capture is a problem."""
    from factory.qa import face_geometry_rederive as GR
    if "candidate_capture_sha256" not in geo["geometry"]:
        return []           # the oversized-mask control (run_oversized) measures NO geometry: its geometry block is the declared identity placeholder (src_geometry_zero), so there is nothing to re-derive
    root = Path(repo_scratch_root).resolve()
    names = [c["name"] for c in ctx.cams]
    gcams = geo["geometry"]["cameras"]
    cam_ev = []
    for n in names:
        cf = (Path(d) / "geo" / f"{n}.cand.fcap").resolve()
        cam_ev.append({"name": n, "source_capture": {"path": str((Path(src.dir) / src.geo_img[n]["file"]).resolve()), "sha256": src.geo_img[n]["sha256"]},
                       "candidate_capture": {"path": str(cf), "sha256": geo["geometry"]["candidate_capture_sha256"][n]}, "measurements": gcams[n]})
    doc = {"candidate": {"sha256": geo["glb"]["sha256"]},
           "evidence": {"cameras": cam_ev, "continuity": {"version": FF.CONTINUITY_VERSION, "definition_sha256": src.manifest["continuity"]["definition_sha256"],
                                                          "frozen_sha256": src.manifest["frozen"]["continuity_sha256"]}, "normal_continuity": {"p99_deg": geo["geometry"]["normal_continuity_p99_deg"]},
                        "material_continuity": {"mismatch_fraction": geo["geometry"]["material_continuity_mismatch"]}}}
    md = copy.deepcopy(src.manifest)
    md["material_equivalence"] = geo.get("_material_equivalence")
    return GR.reader_problems(root, doc, {}, md, src.dir, src.sha)


def reader_proof(src: Source, ctx: Ctx, repo_scratch_root, ctl_dirs: dict, rows, proposal: dict, base_contract: dict, *, out_dir, expect_flip_only=True, key_dispositions=None) -> dict:
    """Judge EVERY control with the reader's logic against a SCRATCH copy of the proposal with ONLY the status flipped.  Returns {control: {...}}."""
    out = Path(out_dir)
    thr_geo = {"matched_view_max": proposal["geometry"]["matched_view_max"], "normal_p99_deg_max": proposal["geometry"]["normal_p99_deg_max"],
               "material_mismatch_max": proposal["geometry"]["material_mismatch_max"]}
    thr_app = proposal["appearance"]
    open_geo = [k for k, v in proposal["geometry"]["matched_view_max"].items() if v is None] + [k for k in ("normal_p99_deg_max", "material_mismatch_max") if proposal["geometry"][k] is None]
    open_app = []
    for sect in ("matched_view_max", "matched_view_min", "global_max"):
        open_app += [f"{sect}.{k}" for k, v in thr_app[sect].items() if v is None]
    if thr_app["max_mask_area_fraction"] is None:
        open_app.append("max_mask_area_fraction")
    thr_loc = proposal["local"]
    open_loc = [f"max.{k}" for k, v in thr_loc["max"].items() if v is None] + [f"min.{k}" for k, v in thr_loc["min"].items() if v is None]
    modes = {"as_proposed": (thr_geo, thr_app, thr_loc)}
    if open_geo or open_app or open_loc:
        dg, da = disabled_copy(thr_geo, thr_app, open_geo, open_app)
        modes["inseparable_metrics_disabled"] = (dg, da, disabled_local(thr_loc))
    results = {}
    for mode, (tg, ta, tl) in modes.items():
        scratch = copy.deepcopy(base_contract)
        scratch["status"], scratch["operational_use"] = "PROOF_SCRATCH_STATUS_FLIPPED", "ALLOWED"           # the ONLY change to the proposal's meaning
        scratch["thresholds"], scratch["appearance_thresholds"], scratch["local_defect_thresholds"] = tg, ta, tl
        if key_dispositions and mode == "as_proposed":
            scratch["key_dispositions"] = key_dispositions                                                  # the class's hashed DIAGNOSTIC dispositions (Phase 4)
        cpath = out / f"scratch-contract-{mode}.json"
        cpath.write_text(json.dumps(scratch, sort_keys=True, indent=1), encoding="utf-8")
        contract = FF.load_contract(cpath, operational=True)                                                  # raises if the flip did not make it operational
        mdoc = copy.deepcopy(src.manifest)
        mdoc["appearance"] = copy.deepcopy(src.app)
        mdoc["frozen"] = {**mdoc.get("frozen", {}), "thresholds_sha256": canon(tg), "appearance_thresholds_sha256": canon(ta)}
        for row in rows:
            cid = row["id"]
            if row.get("status"):
                continue
            d = ctl_dirs[cid]
            geo = json.loads((d / "result.json").read_text("utf-8"))
            probs = geometry_reader_problems(contract, geo["geometry"]["cameras"], {"normal": geo["geometry"]["normal_continuity_p99_deg"], "material": geo["geometry"]["material_continuity_mismatch"]})
            probs += geometry_rederive_problems(src, ctx, repo_scratch_root, d, geo)                  # the production reader's geometry re-derivation, from the bound capture files
            probs_app, probs_loc = [], []
            cman = json.loads((d / "cand_manifest.json").read_text("utf-8"))
            cman2 = copy.deepcopy(cman)
            for cap in cman2["captures"]:
                cap["file"] = (d / "appearance" / cap["file"]).resolve().relative_to(Path(repo_scratch_root).resolve()).as_posix()
            md, base = mdoc, src.dir
            if (d / "src_manifest.json").is_file():                       # the source lane itself was defective (oversized mask): its own frozen capture
                md = copy.deepcopy(mdoc)
                md["appearance"] = json.loads((d / "src_manifest.json").read_text("utf-8"))
                base = d
            try:
                ev = APP.build_evidence(Path(repo_scratch_root), ta, ctx.cams, md["appearance"], base, cman2, Path(repo_scratch_root))
                doc = {"evidence": {"appearance": ev}, "candidate": {"sha256": geo["glb"]["sha256"]}}
                probs_app = APP.reader_problems(Path(repo_scratch_root), doc, contract, md, base, src.sha, src_path=src.ctx.source_path)
            except FF.FidelityRefused as exc:
                probs_app = [f"appearance UNMEASURED / REFUSED at measurement: {exc}"]
            try:                                                           # the local reader is judged on its own: its doc needs appearance BINDINGS only, so a disabled appearance copy serves
                ev_b = APP.build_evidence(Path(repo_scratch_root), disabled_copy(tg, ta, [], [])[1], ctx.cams, md["appearance"], base, cman2, Path(repo_scratch_root))
                probs_loc = local_reader_problems(ctx, src, repo_scratch_root, d, geo, ev_b, contract, md, base, tl)
            except FF.FidelityRefused as exc:
                probs_loc = [f"local defects UNMEASURED / REFUSED at measurement: {exc}"]
            results.setdefault(cid, {})[mode] = {"geometry_problems": probs, "appearance_problems": probs_app, "local_problems": probs_loc}
    return {"modes": {m: {"geometry_thresholds": canon(t[0]), "appearance_thresholds": canon(t[1]), "local_defect_thresholds": canon(t[2])} for m, t in modes.items()}, "per_control": results,
            "open_geometry": open_geo, "open_appearance": open_app, "open_local": open_loc}


def classify(problems: list) -> str:
    """'ok' (no problem), 'threshold' (only limit-type problems), 'structural' (anything else: the proof itself is broken)."""
    if not problems:
        return "ok"
    if all(("frozen limit" in p or "frozen minimum" in p or "REFUSED" in p or "UNMEASURED" in p or "no frozen limit" in p or "define no" in p) for p in problems):
        return "threshold"
    return "structural"


# ================================================================== the oversized-mask control (source-lane defect)
def run_oversized(src: Source, ctx: Ctx, out_dir, dilate_mm=3.0) -> dict:
    big = {n: dilate(m, ctx.px(n, dilate_mm)) for n, m in ctx.masks.items()}
    out = Path(out_dir)
    t = Timer()
    app_src = APP.capture_appearance(ctx.source_path, ctx.cams, big, out / "src_appearance", role="source", max_mask_area_fraction=None)
    app_c = APP.capture_appearance(ctx.source_path, ctx.cams, big, out / "appearance", role="candidate", max_mask_area_fraction=None)
    for cap in app_src["captures"]:
        cap["file"] = f"src_appearance/{cap['file']}"
    ent_s = APP.entries_from_manifest(app_src, out)
    ent_c = APP.entries_from_manifest(app_c, out / "appearance")
    nums = APP.measure_entries(ent_s, ent_c, plumbing_thresholds(ctx.eye_views), ctx.cams, app_src["bindings"], app_c["bindings"])
    src_geo, cand_geo = {}, {}
    for c in ctx.cams:                                                           # the candidate's geometry captures are the source's own, re-labelled (the control IS the source)
        n = c["name"]
        arrs, meta = FF.read_fcap(src.dir / src.geo_img[n]["file"])
        f = out / "geo" / f"{n}.cand.fcap"
        cand_geo[n] = {"path": f, "sha256": FF.write_fcap(f, {k: np.array(v) for k, v in arrs.items()}, {**meta, "role": "candidate", "candidate_sha256": ctx.source_sha})}
        src_geo[n] = {"path": src.dir / src.geo_img[n]["file"], "sha256": src.geo_img[n]["sha256"]}
    try:
        local = FLD.measure_entries(ctx.cams, src_geo, cand_geo, ent_s, ent_c, LOCAL_SPEC)
    except FF.FidelityRefused as exc:
        local = {"state": "UNMEASURED", "reason": str(exc)}
    res = {"appearance": {"cameras": nums["cameras"], "global": nums["global"]}, "glb": {"sha256": ctx.source_sha, "bytes": ctx.source_path.stat().st_size},
           "geometry": src_geometry_zero(src, ctx), "local_defects": local, "dilate_mm": dilate_mm, "mask_set_sha256": canon({n: APP._mask_sha(m) for n, m in sorted(big.items())}),
           "_timings": {"total_s": t.lap()}}
    (out / "cand_manifest.json").write_text(json.dumps(app_c, sort_keys=True, indent=1), encoding="utf-8")
    (out / "src_manifest.json").write_text(json.dumps(app_src, sort_keys=True, indent=1), encoding="utf-8")
    return res


def src_geometry_zero(src: Source, ctx: Ctx) -> dict:
    cams = {c["name"]: {"depth_p95_norm": 0.0, "silhouette_mismatch": 0.0, "normal_p99_deg": 0.0, "material_mismatch": 0.0, "boundary_normal_jump_excess_p99_deg": 0.0,
                        "boundary_material_mismatch": 0.0, "boundary_pairs": 0.0, **{k: 0.0 for k in FF.UNMASKED_METRICS + FF.RESIDUAL_METRICS}} for c in ctx.cams}
    return {"cameras": cams, "normal_continuity_p99_deg": 0.0, "material_continuity_mismatch": 0.0, "note": "identical geometry (the control is the source itself); only the mask is the defect"}


# ================================================================== orchestration
def run_controls(ctx: Ctx, src: Source, out_dir, *, only=None, log=print, erosions=(0.4, 0.8, 1.2, 2.0)) -> list:
    out = Path(out_dir)
    table = control_table(ctx)
    rows = []
    for spec in table:
        cid = spec["id"]
        if only and cid not in only:
            continue
        d = out / "controls" / cid
        d.mkdir(parents=True, exist_ok=True)
        rfile = d / "result.json"
        entry = {"id": cid, "polarity": spec["polarity"], "kind": spec["kind"], "description": spec["description"], "violates": spec["violates"], "local_violates": spec["local_violates"],
                 "local_declared": spec["local_declared"]}
        if spec["build"] is None:
            entry.update({"status": "NOT_APPLICABLE", "reason": "the approved source declares no emissive factor or emissive texture, so there is no emission to lose; emissive_loss_fraction is "
                                                                 "identically 0 and has no violating negative"})
            rows.append(entry)
            log(f"{cid}: NOT_APPLICABLE")
            continue
        t0 = Timer()
        if rfile.exists():
            stored = json.loads(rfile.read_text("utf-8"))
            if stored.get("_spec_key") == canon([TOOL_VERSION, cid, ctx.source_sha, spec["violates"]]) and stored.get("_complete"):
                log(f"{cid}: reused")
                entry.update({k: v for k, v in stored.items() if k not in ("_spec_key", "_complete")})
                entry["local_violates"], entry["local_declared"] = spec["local_violates"], spec["local_declared"]            # the declaration is the table's, never a stored one
                entry["agg"] = aggregate(entry, ctx.eye_views)
                entry["local_agg"] = local_aggregate(entry)
                rows.append(entry)
                continue
        attempts = []
        try:
            res, info, kw = _run_one(ctx, src, spec, d, erosions, log, attempts)
        except FF.FidelityRefused as exc:
            entry.update({"status": "NOT_CONSTRUCTIBLE", "reason": str(exc)})
            rows.append(entry)
            log(f"{cid}: NOT_CONSTRUCTIBLE ({exc})")
            continue
        res = {**entry, **res, "info": info, "equivalence_used": (kw or {}).get("equivalence", {}), "attempts": attempts, "_spec_key": canon([TOOL_VERSION, cid, ctx.source_sha, spec["violates"]]),
               "_complete": True}
        rfile.write_text(json.dumps(res, sort_keys=True, indent=1), encoding="utf-8")
        entry = {k: v for k, v in res.items() if k not in ("_spec_key", "_complete")}
        entry["agg"] = aggregate(entry, ctx.eye_views)
        entry["local_agg"] = local_aggregate(entry)
        rows.append(entry)
        log(f"{cid}: done in {t0.lap()} s, peak {peak_mb()} MiB")
    return rows


def _run_one(ctx, src, spec, d, erosions, log, attempts):
    cid = spec["id"]
    kw = {}
    if True:
        if spec["build"] in ("copy", "hot"):
            glb = d / "control.glb"
            shutil.copyfile(ctx.source_path, glb)
            info, kw, build_s = {"copy_of": "the approved source"}, {}, 0.0
            if spec["build"] == "hot":
                info["hot_pixels"] = "40 isolated + 8 2x2 clusters per camera, seeded"
            res = measure_control(src, ctx, glb, d, hot=spec["build"] == "hot")
        elif spec["build"] == "oversized":
            res = run_oversized(src, ctx, d)
            info, kw, build_s = {"dilate_mm": res["dilate_mm"], "mask_set_sha256": res["mask_set_sha256"]}, {}, 0.0
        else:
            ladder = erosions if spec["build"] == "functional" else (None,)
            res = None
            for e in ladder:
                tb = Timer()
                model, kw, info = build_functional(ctx, e) if spec["build"] == "functional" else spec["build"](ctx)
                glb = d / "control.glb"
                emit_kw = {k: v for k, v in kw.items() if k in ("nodes", "extras")}
                model.emit(glb, **emit_kw)
                build_s = tb.lap()
                res = measure_control(src, ctx, glb, d, equivalence=kw.get("equivalence"), registration=spec.get("registered"), confined=bool(spec.get("confined")))
                if not spec.get("confined"):
                    break
                lk = res["confinement"]["pixels_outside_mask_that_differ"]
                attempts.append({"erosion_mm": e, "pixels_outside_mask_that_differ": lk})
                log(f"{cid}: erosion {e} mm -> {lk} leaked pixels")
                if lk == 0:
                    break
            if spec.get("confined") and res["confinement"]["pixels_outside_mask_that_differ"] != 0:
                res["confinement"]["VALID_CONTROL"] = False
            elif spec.get("confined"):
                res["confinement"]["VALID_CONTROL"] = True
    return res, info, kw


def reference_level(src: Source, ctx: Ctx, interface_path, out_dir) -> dict:
    """REFERENCE LEVEL ONLY (never a control, never a candidate, never an input to calibration): the reviewed INTERFACE (the authorized derivative topology carrier) measured against
    the approved source through the same path, registered by the recorded budget->source transform.  It shows how far the carrier itself sits from the source so the Lead can judge
    the proposed limits (decision D6b); it is not an appearance pass and no limit is read from it."""
    reg = {"kind": "budget_to_source", "registration_id": ctx.registration["registration_id"], "matrix": np.asarray(ctx.registration["matrix"], float).tolist(),
           "matrix_sha256": FF._matrix_sha(ctx.registration["matrix"]), "role": ctx.registration["role"]}
    d = Path(out_dir) / "reference_level_interface"
    d.mkdir(parents=True, exist_ok=True)
    try:
        res = measure_control(src, ctx, interface_path, d, reg_override=reg)
    except FF.FidelityRefused as exc:
        return {"label": "REFERENCE_LEVEL_NOT_A_CONTROL", "state": "UNMEASURED", "reason": str(exc)}
    res["agg"] = aggregate(res, ctx.eye_views)
    ld = res.get("local_defects")
    return {"label": "REFERENCE_LEVEL_NOT_A_CONTROL", "state": "MEASURED", "interface_sha256": res["glb"]["sha256"], "registration_id": reg["registration_id"],
            "geometry_per_camera": res["geometry"]["cameras"], "appearance_per_camera": res["appearance"]["cameras"], "appearance_global": res["appearance"]["global"],
            "aggregate": res["agg"], "local_defects_per_camera": ld.get("cameras") if isinstance(ld, dict) else None,
            "local_defects_worst": local_aggregate(res), "local_defects_state": ("MEASURED" if isinstance(ld, dict) and "cameras" in ld else (ld or {}).get("reason", "UNMEASURED")),
            "_timings": res["_timings"]}


def profile_source(ctx: Ctx, repeats=1) -> dict:
    """Real per-camera timings of the three steps for the SOURCE (rasterise, appearance shading, appearance measure) - the controls repeat the same steps."""
    mesh = FF.load_glb_mesh(ctx.source_path)
    amesh = APP.load_appearance_mesh(ctx.source_path)
    per = {}
    layers = {}
    for c in ctx.cams:
        n = c["name"]
        cam = ctx.norm[n]
        t = Timer()
        r = FF.rasterize(mesh, cam)
        t_r = t.lap()
        L = APP.shade(amesh, r)
        t_s = t.lap()
        L["mask"] = ctx.masks[n].astype(np.uint8)
        layers[n] = L
        per[n] = {"rasterize_s": t_r, "appearance_shade_s": t_s, "drawn_triangles": int(r["drawn_triangles"])}
    for n, L in layers.items():
        t = Timer()
        APP.measure_layers(L, L)
        per[n]["appearance_measure_layers_s"] = t.lap()
    return per


def deterministic_ledger(ledger: dict) -> dict:
    return {k: v for k, v in ledger.items() if k not in ("timings", "environment", "ledger_sha256")}


def strip_row(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "_timings"}


# ================================================================== real-source driver
def real_context(repo_root, source, interface, topology, registration_record, contract_proposal, *, log=print, cache_dir=None):
    from factory.qa import face_masks as FM
    rec = json.loads(Path(registration_record).read_text("utf-8"))
    prop = json.loads(Path(contract_proposal).read_text("utf-8"))
    cams = prop["cameras"]["definitions"]
    reg_m = np.asarray(rec["target_to_source_gltf"], float)
    from factory.qa import face_producer as FP
    rid = FP.registration_identity(reg_m, source_sha256=rec["source_sha256"], target_sha256=rec["target_sha256"], role=rec["role"])
    if rid != rec["registration_id"]:
        raise FF.FidelityRefused("the recorded registration id does not recompute from its matrix")
    t = Timer()
    key = canon([sha_file(interface), sha_file(topology), canon(cams), canon(reg_m.tolist()), FM.TOOL_VERSION])[:24]
    cache = Path(cache_dir) / f"masks-{key}" if cache_dir else None
    if cache is not None and (cache / "definition.json").is_file():
        z = np.load(cache / "masks.npz")
        definition = json.loads((cache / "definition.json").read_text("utf-8"))
        built = {"masks": {n: z[n].astype(bool) for n in z.files if "::" not in n}, "definition": definition, "sha256": json.loads((cache / "set.json").read_text("utf-8"))["sha256"],
                 "continuity": {k: {n[3:]: z[n].astype(bool) for n in z.files if n.startswith(k[0].upper() + "::")} for k in ("guard", "ring")}}
        if FM.definition_problems(definition) or FM.continuity_problems(built["masks"], built["continuity"], definition) or any(FM.mask_sha256(built["masks"][n]) != definition["cameras"][n]["mask_sha256"] for n in built["masks"]):
            raise FM.MaskRefused("the cached masks do not match their frozen definition")
        log(f"masks loaded from the verified cache in {t.lap()} s")
    else:
        built = FM.build_masks(interface, topology, cams, to_source=reg_m)
        prob = FM.mask_problems(built["masks"], built["definition"], built["protected"]) + FM.continuity_problems(built["masks"], built["continuity"], built["definition"])
        if prob:
            raise FM.MaskRefused("; ".join(prob))
        log(f"masks built in {t.lap()} s")
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache / "masks.npz", **built["masks"], **{f"{k[0].upper()}::{n}": v for k in ("guard", "ring") for n, v in built["continuity"][k].items()})
            (cache / "definition.json").write_text(json.dumps(built["definition"], sort_keys=True), encoding="utf-8")
            (cache / "set.json").write_text(json.dumps({"sha256": built["sha256"]}), encoding="utf-8")
    sha = sha_file(source)
    if sha != prop["source"]["sha256"]:
        raise FF.FidelityRefused("the source bytes are not the contract's approved source")
    eye = {"eye_left_tight": {"opposite": "eye_right_tight", "mirror": "horizontal"}, "eye_right_tight": {"opposite": "eye_left_tight", "mirror": "horizontal"}}
    head = json.loads((Path(repo_root) / "docs/afgen/relay-baseline/derived-cameras-proposal.json").read_text("utf-8"))
    le = head["eyes"]["left"]["centre_source_m"]
    pivot = [-0.000463331, 0.836947994, head["head"]["centre_z"]]                       # the whole_head_front camera target = the head centre
    ctx = Ctx(source, cams, built["masks"], mm=0.001, equivalence=prop["material_equivalence"].get("map", prop["material_equivalence"]), rename_to="BakedMaterial",
              registration={"matrix": reg_m, "source_sha256": rec["source_sha256"], "target_sha256": rec["target_sha256"], "role": rec["role"], "registration_id": rid},
              eye_views=eye, cheek_xy=[le[0] + 0.004, le[1] - 0.034], scale_pivot=pivot, source_sha=sha,
              continuity={"version": FF.CONTINUITY_VERSION, "definition": built["definition"]["continuity"], **built["continuity"]})
    return ctx, built, prop


def build_ledger(ctx, src, rows, proposal, proof, profile, timings, inputs, alpha):
    keep = [strip_row(r) for r in rows]
    judg = {}
    has_open = bool((proof or {}).get("open_geometry") or (proof or {}).get("open_appearance") or (proof or {}).get("open_local"))
    for cid, modes in (proof or {}).get("per_control", {}).items():
        pol = next(r["polarity"] for r in rows if r["id"] == cid)
        judg[cid] = {}
        for mode, v in modes.items():
            allp = v["geometry_problems"] + v["appearance_problems"] + v.get("local_problems", [])
            kind = classify(allp)
            verdict = "PASS" if not allp else "FAIL"
            if mode == "as_proposed" and has_open:                              # the proposal has an open (None) limit: the reader must fail closed for EVERY control
                expected, correct = "FAIL (fail closed: open limits)", bool(allp) and kind != "structural"
            else:
                expected = "PASS" if pol == "positive" else "FAIL"
                correct = (pol == "positive" and not allp) or (pol == "negative" and bool(allp) and kind != "structural")
            judg[cid][mode] = {"verdict": verdict, "expected": expected, "correct": correct, "problem_class": kind, "geometry_problems": v["geometry_problems"],
                               "appearance_problems": v["appearance_problems"], "local_problems": v.get("local_problems", []),
                               "failing_families": [f for f, ps in (("geometry", v["geometry_problems"]), ("appearance", v["appearance_problems"]), ("local_defects", v.get("local_problems", []))) if ps]}
    ledger = {"schema": LEDGER_SCHEMA, "status": "PROPOSED_NOT_FROZEN", "tool": {"name": TOOL_NAME, "version": TOOL_VERSION, "face_fidelity": FF.TOOL_VERSION, "face_appearance": APP.TOOL_VERSION,
                                                                       "numpy": np.__version__, "pillow": _pil_version()},
              "inputs": inputs, "alpha": alpha, "controls": keep,
              "threshold_class": CLASS,
              "proposal": {"geometry": proposal["geometry"], "geometry_inseparable": proposal["geometry_inseparable"], "appearance": proposal["appearance"],
                           "appearance_inseparable": proposal["appearance_inseparable"], "structural_fills": proposal["structural_fills"], "rule": proposal["rule"],
                           "appearance_controls_sha256": proposal["appearance_controls_sha256"], "local_defects": proposal["local"], "local_defects_inseparable": proposal["local_inseparable"],
                           "local_controls_sha256": proposal["local_controls_sha256"], "local_defects_rule": proposal["local_rule"]},
              "reader_proof": {"modes": (proof or {}).get("modes"), "open_geometry": (proof or {}).get("open_geometry"), "open_appearance": (proof or {}).get("open_appearance"),
                               "open_local": (proof or {}).get("open_local"), "judgments": judg},
              "timings": {"profile_source_per_camera": profile, **timings}, "environment": {"peak_working_set_mib": peak_mb(), "python": sys.version.split()[0], "platform": sys.platform}}
    ledger["ledger_sha256"] = canon(deterministic_ledger(ledger))
    return ledger


def _pil_version():
    try:
        import PIL
        return PIL.__version__
    except Exception:                                                                    # noqa: BLE001
        return "unavailable"


def update_proposal_file(path, proposal, ledger_sha, ledger_path, alpha, base_before_sha, thr_open):
    """Fill the PROPOSED values into the operational-contract proposal as the NAMED class `source_copy_integrity` (thresholds, appearance_thresholds, local_defect_thresholds).
    `optimized_carrier` stays an EMPTY slot (null): this tool never fills it and never borrows from the other class.  status stays DRAFT_UNMEASURED, operational_use REFUSED."""
    d = json.loads(Path(path).read_text("utf-8"))
    assert d["status"] == "DRAFT_UNMEASURED" and d["operational_use"] == "REFUSED"
    g = proposal["geometry"]
    blocks = {"thresholds": {"matched_view_max": g["matched_view_max"], "normal_p99_deg_max": g["normal_p99_deg_max"], "material_mismatch_max": g["material_mismatch_max"]},
              "appearance_thresholds": proposal["appearance"], "local_defect_thresholds": proposal["local"]}
    old = (d.get("threshold_classes") or {}).get(CLASS) or {}
    d["threshold_classes"] = {
        CLASS: {"purpose": ("limits for a COPY of the approved Meshy source (byte copy, material rename, node re-split, re-registered copy, 1-ulp and sub-pixel noise, hot pixels, a permitted "
                            "change confined to the transition mask).  Calibrated from DECLARED controls only; the reviewed interface is a labelled reference level and is NOT judged by this class."),
                **blocks},
        FF.CLASS_OPTIMIZED_CARRIER: None}
    for k in ("thresholds", "appearance_thresholds", "local_defect_thresholds"):             # the blocks live ONLY under the class: a consumer must name its class
        d.pop(k, None)
    d["threshold_classes_note"] = {
        "authority": "Approved Meshy source = binding construction and appearance authority. Reviewed interface = authorized derivative topology carrier.",
        "source_copy_integrity": "PROPOSED_NOT_FROZEN. Calibrated by tools/relay_fidelity_calibrate.py from declared controls only.",
        "optimized_carrier": "EMPTY SLOT. The thresholds for the retopologised, re-baked carrier belong to the carrier worker (face_carrier_bake); they are NOT derived from the carrier itself, "
                             "NOT borrowed from source_copy_integrity, and select_threshold_class() REFUSES this class until they are frozen.",
        "selection": "face_fidelity.measure(threshold_class=...) / the launcher's --threshold-class name the class; the receipt records {name, sha256}; a missing, unknown, empty or "
                     "mismatched class refuses."}
    me = d.get("material_equivalence")
    if isinstance(me, dict) and "map" in me:
        d.setdefault("PROPOSAL", {})["material_equivalence_notes"] = {k: v for k, v in me.items() if k != "map"}
        d["material_equivalence"] = dict(me["map"])                  # the flat {candidate material name: source material name} the code consumes (face_fidelity._material_keys)
    td = d["thresholds_derivation"]
    td["status"] = ("PROPOSED from declared controls (docs/afgen/relay-baseline/calibration-ledger.json). NOT FROZEN: status stays DRAFT_UNMEASURED; a null is a metric the controls could not "
                    "separate (INSEPARABLE / UNMEASURED); nothing here was tuned against a candidate.")
    cls = d["threshold_classes"][CLASS]
    d["PROPOSAL"]["calibration"] = {"ledger": "docs/afgen/relay-baseline/calibration-ledger.json", "ledger_sha256": ledger_sha, "alpha": alpha, "tool": f"{TOOL_NAME}/{TOOL_VERSION}",
                                    "threshold_class": CLASS, "threshold_class_sha256": FF.threshold_class_sha(CLASS, cls),
                                    "rule": proposal["rule"], "local_defects_rule": proposal["local_rule"], "structural_fills": proposal["structural_fills"], "open_metrics": thr_open,
                                    "thresholds_sha256": canon(cls["thresholds"]), "appearance_thresholds_sha256": canon(cls["appearance_thresholds"]),
                                    "local_defect_thresholds_sha256": canon(cls["local_defect_thresholds"]), "status": "PROPOSED_NOT_FROZEN"}
    Path(path).write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Relay fidelity threshold calibration from declared controls (host only).")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--interface", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--registration", required=True)
    ap.add_argument("--contract", required=True, help="the operational-contract proposal (cameras, material_equivalence, base for the proof)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--write-proposal", action="store_true")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-proof", action="store_true")
    ap.add_argument("--reference-level", action="store_true", help="also record the interface's level against the source (REFERENCE ONLY, excluded from calibration)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir).resolve()
    if any(p.lower() == "builds" for p in out.parts):
        print("REFUSED: scratch output may not be written under a builds directory", file=sys.stderr)
        return 2
    only = set(a.only.split(",")) if a.only else None
    T = Timer()
    try:
        ctx, built, prop = real_context(a.repo_root, a.source, a.interface, a.topology, a.registration, a.contract, cache_dir=out)
        src = Source(ctx, a.repo_root, out)
        print(f"source captured: geometry {src.geo_s} s, appearance {src.app_s} s")
        rows = run_controls(ctx, src, out, only=only)
        if only:
            print(json.dumps({r["id"]: r.get("agg") for r in rows}, indent=1))
            return 0
        proposal = propose_thresholds([r for r in rows if not r.get("status")], a.alpha, ctx.eye_views)
        ctl_dirs = {r["id"]: out / "controls" / r["id"] for r in rows}
        proof = None if a.skip_proof else reader_proof(src, ctx, out, ctl_dirs, rows, proposal, prop, out_dir=out)
        profile = profile_source(ctx)
        ref = reference_level(src, ctx, a.interface, out) if a.reference_level else None
        inputs = {"source": {"sha256": ctx.source_sha, "bytes": ctx.source_path.stat().st_size}, "camera_set_sha256": canon(ctx.cams), "mask_definition_sha256": built["definition"]["definition_sha256"],
                  "mask_set_sha256": built["sha256"], "mask_sha256": {n: APP._mask_sha(m) for n, m in sorted(ctx.masks.items())},
                  "interface_sha256": sha_file(a.interface), "topology_sha256": sha_file(a.topology), "registration_record_sha256": sha_file(a.registration),
                  "registration_id": ctx.registration["registration_id"],
                  "material_equivalence": ctx.equivalence, "eye_views": ctx.eye_views,
                  "source_geometry_capture_sha256": {n: i["sha256"] for n, i in src.geo_img.items()},
                  "source_appearance_binding_sha256": src.app["binding_sha256"], "source_has_emissive": False}
        timings = {"source_capture": {"geometry_s": src.geo_s, "appearance_s": src.app_s}, "controls": {r["id"]: r.get("_timings") for r in rows if r.get("_timings")}, "wall_s": T.lap()}
        ledger = build_ledger(ctx, src, rows, proposal, proof, profile, timings, inputs, a.alpha)
        if ref is not None:
            ledger["reference_level"] = {k: v for k, v in ref.items() if k != "_timings"}
            ledger["timings"]["reference_level"] = ref.get("_timings")
            ledger["ledger_sha256"] = canon(deterministic_ledger(ledger))
        if a.ledger:
            Path(a.ledger).write_text(json.dumps(ledger, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        if a.write_proposal:
            open_ = {"geometry": proposal["geometry_inseparable"], "appearance": proposal["appearance_inseparable"], "local_defects": proposal["local_inseparable"]}
            written = update_proposal_file(a.contract, proposal, ledger["ledger_sha256"], a.ledger, a.alpha, None, open_)
            if proof is not None:                                                   # the file on disk, status flipped in a scratch copy, is exactly what the proof judged
                flipped = copy.deepcopy(written)
                flipped["status"], flipped["operational_use"] = "PROOF_SCRATCH_STATUS_FLIPPED", "ALLOWED"
                fp = out / "scratch-contract-from-written-proposal.json"
                fp.write_text(json.dumps(flipped, sort_keys=True, indent=1), encoding="utf-8")
                c2 = FF.select_threshold_class(FF.load_contract(fp, operational=True), CLASS)
                same = [canon(c2["thresholds"]), canon(c2["appearance_thresholds"]), canon(c2["local_defect_thresholds"])] == [
                    proof["modes"]["as_proposed"]["geometry_thresholds"], proof["modes"]["as_proposed"]["appearance_thresholds"], proof["modes"]["as_proposed"]["local_defect_thresholds"]]
                print(f"proposal file == the thresholds the reader proof judged (status flip only): {same}")
                if not same:
                    return 3
        print(json.dumps({"ledger_sha256": ledger["ledger_sha256"], "geometry": proposal["geometry"], "appearance": proposal["appearance"], "local_defects": proposal["local"],
                          "inseparable": {"geometry": proposal["geometry_inseparable"], "appearance": proposal["appearance_inseparable"], "local_defects": proposal["local_inseparable"]}}, indent=1))
    except FF.FidelityRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
