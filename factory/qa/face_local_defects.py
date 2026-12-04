"""LOCAL-DEFECT gate for the Relay source-fidelity measurement (GAP-5 extension).  Host only: numpy, no Blender, no Unity.

WHY.  Every limit in face_fidelity / face_appearance is a GLOBAL percentile (p95 / p99) or a global mean.  A defect whose footprint is below the percentile's tail (1 % of the jointly
covered pixels for p99) is invisible to all of them, and a bake miss that blackens a few percent of the face hides inside a mean.  Calibration control N11 (6 mm radius, 1 mm deep
cheek dent, outside every transition mask) passed every gate for exactly that reason.  This module adds SPATIAL evidence that percentiles cannot hide:

  per matched camera, per layer (depth, normal angle, albedo error, coverage) over the pixels that are VISIBLE IN BOTH captures and OUTSIDE the frozen transition mask:
    * the maximum local mean error over fixed screen-space tiles (a tile size declared per camera resolution, three scales, two grids offset by half a tile);
    * connected components of pixels over a per-layer pixel threshold: the largest component and the total area of components of at least a declared minimum size,
      both as a fraction of the visible mask-complement area;
    * for albedo, the worst local loss / gain of detail (gradient energy ratio) over tiles that carry real source detail.
  Isolated noise is removed BEFORE any statistic by a declared 3x3 median (a feature must exceed four pixels in every 3x3 window to survive) and each pixel error is capped at a
  declared multiple of its pixel threshold (so one enormous pixel cannot lift a tile mean).  Components smaller than the declared minimum are ignored.

OUTPUT IS NUMERIC EVIDENCE ONLY (no verdict booleans).  `threshold_failures` recomputes pass/fail from the frozen `local_defect_thresholds` contract block, and `reader_problems`
re-derives every number from the hash-bound capture files, exactly as face_appearance.reader_problems does.  `calibrate` proposes limits from DECLARED controls only, by the same
midpoint rule as face_appearance.calibrate.  Nothing here is frozen, wired or an approval; see docs/afgen/relay-baseline/LOCAL-DEFECT-GATE.md for the integration surface."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF
from factory.qa.face_fidelity import FidelityRefused

TOOL_NAME = "face_local_defect_measure"
TOOL_VERSION = "1"
EVIDENCE_SCHEMA = "face-local-defects/1"
THRESHOLD_SCHEMA = "face-local-defect-thresholds/1"
LAYERS = ("depth", "normal", "albedo", "coverage")
LAYER_THRESHOLD = {"depth": "depth_norm", "normal": "normal_deg", "albedo": "albedo_oklab", "coverage": "coverage"}

# The measurement spec is DECLARED before any control or candidate is measured; it is part of the frozen contract block and is hashed with it.  The pixel thresholds are physical
# choices (0.0015 of the head height is 0.34 mm; 3 degrees of normal; 0.03 OKLab+alpha is about 1.5 just-noticeable differences), not tuned to a control.
DEFAULT_SPEC = {
    "tile_px_table": [[0, 4], [256, 8], [512, 12], [1024, 16], [2048, 32]],      # [min(W,H) at least this, base tile edge in pixels]; the LARGEST matching row applies
    "tile_scales": [1, 2, 4],                                                    # tiles of base * scale pixels; keys x1 x2 x4
    "tile_grid_offsets": [0.0, 0.5],                                             # grid origins as fractions of the tile edge (0 = anchored at pixel (0,0))
    "tile_min_valid_fraction": 0.25,                                             # a tile counts only when this fraction of its full area is valid (visible in both, outside the mask)
    "despeckle": "median3",                                                      # "median3" | "none" (none is for boundary tests only)
    "pixel_cap_factor": 4.0,                                                     # per-pixel error is clipped at factor * the layer's pixel threshold
    "pixel_thresholds": {"depth_norm": 0.0015, "normal_deg": 3.0, "albedo_oklab": 0.03, "coverage": 0.5},
    "min_component_tile_fraction": 0.125,                                        # minimum defect component = ceil(fraction * base_tile^2) pixels
    "connectivity": 4,
    "detail": {"energy_floor": 1.0e-5, "min_pair_fraction": 0.25, "eps": 1.0e-6},   # OKLab^2 per neighbour pair a source tile must carry; pairs needed as a fraction of 2*T^2
}


def _canon(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _isnum(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ================================================================== spec and metric names
def spec_problems(spec) -> list:
    out = []
    if not isinstance(spec, dict):
        return ["local_defect_thresholds.spec is missing"]
    tab = spec.get("tile_px_table")
    if not (isinstance(tab, list) and tab and all(isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in r) for r in tab)
            and any(r[0] == 0 for r in tab) and all(r[1] >= 2 for r in tab)):
        out.append("spec.tile_px_table must be [[min_side, tile_px >= 2], ...] with a row for min_side 0")
    sc = spec.get("tile_scales")
    if not (isinstance(sc, list) and sc and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in sc) and len(set(sc)) == len(sc)):
        out.append("spec.tile_scales must be distinct integers >= 1")
    off = spec.get("tile_grid_offsets")
    if not (isinstance(off, list) and off and all(_isnum(x) and 0 <= x < 1 for x in off)):
        out.append("spec.tile_grid_offsets must be numbers in [0, 1)")
    for k in ("tile_min_valid_fraction", "min_component_tile_fraction"):
        if not (_isnum(spec.get(k)) and 0 < spec[k] <= 1):
            out.append(f"spec.{k} must be a number in (0, 1]")
    if spec.get("despeckle") not in ("median3", "none"):
        out.append("spec.despeckle must be 'median3' or 'none'")
    if not (_isnum(spec.get("pixel_cap_factor")) and spec["pixel_cap_factor"] >= 1):
        out.append("spec.pixel_cap_factor must be a number >= 1")
    pt = spec.get("pixel_thresholds")
    if not (isinstance(pt, dict) and all(_isnum(pt.get(v)) and pt[v] > 0 for v in LAYER_THRESHOLD.values())):
        out.append(f"spec.pixel_thresholds must give a positive number for {sorted(LAYER_THRESHOLD.values())}")
    if spec.get("connectivity") != 4:
        out.append("spec.connectivity must be 4")
    d = spec.get("detail")
    if not (isinstance(d, dict) and all(_isnum(d.get(k)) and d[k] > 0 for k in ("energy_floor", "min_pair_fraction", "eps"))):
        out.append("spec.detail must give positive energy_floor, min_pair_fraction, eps")
    return out


def tile_px(spec, W: int, H: int) -> int:
    """The declared base tile edge for a camera resolution: the row of the largest key not above min(W, H)."""
    m = min(W, H)
    return int([r for r in sorted(spec["tile_px_table"]) if m >= r[0]][-1][1])


def min_component_px(spec, W: int, H: int) -> int:
    return int(math.ceil(spec["min_component_tile_fraction"] * tile_px(spec, W, H) ** 2))


def required_keys(spec) -> tuple:
    """(keys that must stay at or below a limit, keys that must stay at or above one) for every layer: the metrics a frozen contract has to carry."""
    mx, mn = [], []
    for L in LAYERS:
        mx += [f"{L}_tile_mean_x{m}" for m in spec["tile_scales"]] + [f"{L}_largest_component_fraction", f"{L}_defect_area_fraction"]
    for m in spec["tile_scales"]:
        mx.append(f"albedo_detail_ratio_tile_max_x{m}")
        mn.append(f"albedo_detail_ratio_tile_min_x{m}")
    return tuple(mx), tuple(mn)


# ================================================================== pixel-level helpers
def _median3(a: np.ndarray) -> np.ndarray:
    """3x3 median with zero padding (the invalid / masked surround counts as zero error, so a feature must exceed four of nine pixels to survive)."""
    H, W = a.shape
    p = np.pad(a, 1)
    st = np.stack([p[i:i + H, j:j + W] for i in range(3) for j in range(3)])
    return np.partition(st, 4, axis=0)[4]


def _blocks(a: np.ndarray, T: int, off: int) -> np.ndarray:
    """Sum of `a` over the tiles of a T x T grid whose origin lies `off` pixels before pixel (0, 0).  Partial edge tiles are zero padded."""
    H, W = a.shape
    Hp, Wp = -(-(H + off) // T) * T, -(-(W + off) // T) * T
    p = np.zeros((Hp, Wp), np.float64)
    p[off:off + H, off:off + W] = a
    return p.reshape(Hp // T, T, Wp // T, T).sum(axis=(1, 3))


def tile_mean_max(err: np.ndarray, dom: np.ndarray, T: int, offsets, min_valid_fraction: float) -> float:
    """Maximum over tiles (all grids) of the mean of `err` over the tile's valid pixels; tiles with fewer than min_valid_fraction * T^2 valid pixels are ignored.  0.0 when none qualify."""
    need = int(math.ceil(min_valid_fraction * T * T))
    best = 0.0
    e64, d64 = err.astype(np.float64) * dom, dom.astype(np.float64)
    for f in offsets:
        off = int(round(f * T))
        s, n = _blocks(e64, T, off), _blocks(d64, T, off)
        ok = n >= need
        if ok.any():
            best = max(best, float((s[ok] / n[ok]).max()))
    return best


def components(B: np.ndarray, E: np.ndarray | None = None):
    """4-connected components of a boolean image.  Returns (areas int64 array, summed E per component or None), in a deterministic order (first run, row-major)."""
    B = np.asarray(B, bool)
    H, W = B.shape
    pad = np.zeros((H, W + 2), np.int8)
    pad[:, 1:-1] = B
    d = np.diff(pad, axis=1)
    sy, sx = np.nonzero(d == 1)
    _, ex = np.nonzero(d == -1)
    n = len(sy)
    if n == 0:
        return np.zeros(0, np.int64), (np.zeros(0) if E is not None else None)
    parent = list(range(n))

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r
    row = np.searchsorted(sy, np.arange(H + 1))
    sxl, exl = sx.tolist(), ex.tolist()
    for r in range(H - 1):
        i, i1, j, j1 = int(row[r]), int(row[r + 1]), int(row[r + 1]), int(row[r + 2])
        while i < i1 and j < j1:
            if sxl[i] < exl[j] and sxl[j] < exl[i]:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            if exl[i] < exl[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(n)])
    uniq, inv = np.unique(roots, return_inverse=True)
    areas = np.bincount(inv, weights=(ex - sx).astype(np.float64)).astype(np.int64)
    sums = None
    if E is not None:
        cs = np.zeros((H, W + 1), np.float64)
        cs[:, 1:] = np.cumsum(E.astype(np.float64), axis=1)
        sums = np.bincount(inv, weights=cs[sy, ex] - cs[sy, sx])
    return areas, sums


def _layer_stats(name: str, E: np.ndarray, dom: np.ndarray, visible_px: int, W: int, H: int, spec: dict) -> dict:
    """The tile and component numbers of ONE layer.  E: per-pixel error (zero where not valid), dom: the layer's valid-pixel mask."""
    thr = spec["pixel_thresholds"][LAYER_THRESHOLD[name]]
    Ec = np.minimum(E, spec["pixel_cap_factor"] * thr).astype(np.float32)
    Ec = Ec * dom
    if spec["despeckle"] == "median3":
        Ec = _median3(Ec) * dom                                                    # never let the filter push error onto a masked / invisible pixel
    out = {}
    T0 = tile_px(spec, W, H)
    for m in spec["tile_scales"]:
        out[f"{name}_tile_mean_x{m}"] = FF._num(tile_mean_max(Ec, dom, T0 * m, spec["tile_grid_offsets"], spec["tile_min_valid_fraction"]))
    areas, _ = components(Ec > thr)
    big = areas[areas >= min_component_px(spec, W, H)]
    out[f"{name}_largest_component_fraction"] = FF._num(big.max() / visible_px) if len(big) else 0.0
    out[f"{name}_defect_area_fraction"] = FF._num(big.sum() / visible_px) if len(big) else 0.0
    out[f"{name}_largest_component_px"] = float(big.max()) if len(big) else 0.0           # informational (not thresholded)
    out[f"{name}_component_count"] = float(len(big))                                      # informational
    return out


def _detail_stats(lab_s: np.ndarray, lab_c: np.ndarray, valid: np.ndarray, W: int, H: int, spec: dict) -> dict:
    """Worst local detail loss (min) and gain (max) of the candidate's OKLab gradient energy against the source's, over tiles that carry real source detail."""
    dp = spec["detail"]
    if spec["despeckle"] == "median3":                                              # the same declared noise floor as the error layers: an isolated bright pixel is not detail
        lab_s = np.stack([_median3(lab_s[..., i].astype(np.float32)) for i in range(3)], -1).astype(np.float64) * valid[..., None]
        lab_c = np.stack([_median3(lab_c[..., i].astype(np.float32)) for i in range(3)], -1).astype(np.float64) * valid[..., None]
    ES, EC, PN = (np.zeros(valid.shape, np.float64) for _ in range(3))
    for sa, sb in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        v = valid[sa] & valid[sb]
        es = ((lab_s[sa] - lab_s[sb]) ** 2).sum(-1) * v
        ec = ((lab_c[sa] - lab_c[sb]) ** 2).sum(-1) * v
        ES[sa] += es
        EC[sa] += ec
        PN[sa] += v
    out = {}
    T0 = tile_px(spec, W, H)
    for m in spec["tile_scales"]:
        T = T0 * m
        lo, hi = 1.0, 1.0
        need = dp["min_pair_fraction"] * 2 * T * T
        for f in spec["tile_grid_offsets"]:
            off = int(round(f * T))
            s, c, n = _blocks(ES, T, off), _blocks(EC, T, off), _blocks(PN, T, off)
            ok = (n >= need) & (s / np.maximum(n, 1) >= dp["energy_floor"])
            if ok.any():
                r = ((c[ok] / n[ok]) + dp["eps"]) / ((s[ok] / n[ok]) + dp["eps"])
                lo, hi = min(lo, float(r.min())), max(hi, float(r.max()))
        out[f"albedo_detail_ratio_tile_min_x{m}"] = FF._num(lo)
        out[f"albedo_detail_ratio_tile_max_x{m}"] = FF._num(hi)
    return out


def measure_camera(L: dict, spec: dict, length_scale: float) -> dict:
    """Numbers for ONE matched camera.  L: cov_s, cov_c (bool H x W), mask (bool), depth_s, depth_c (H x W), normal_s, normal_c (H x W x 3), albedo_s, albedo_c (H x W x 4).
    Only pixels visible in BOTH captures and outside the transition mask are compared (the coverage layer compares visibility itself, still outside the mask)."""
    bad = spec_problems(spec)
    if bad:
        raise FidelityRefused("; ".join(bad))
    cov_s, cov_c, mask = (np.asarray(L[k], bool) for k in ("cov_s", "cov_c", "mask"))
    H, W = cov_s.shape
    for k in ("cov_c", "mask", "depth_s", "depth_c", "normal_s", "normal_c", "albedo_s", "albedo_c"):
        if np.asarray(L[k]).shape[:2] != (H, W):
            raise FidelityRefused(f"local-defect layer {k!r} does not have the camera's shape {(H, W)}: UNMEASURED")
    visible = cov_s & ~mask
    if not visible.any():
        raise FidelityRefused("no source pixel lies outside the transition mask: local defects UNMEASURED")
    valid = cov_s & cov_c & ~mask
    if not valid.any():
        raise FidelityRefused("no pixel is visible in both captures outside the transition mask: local defects UNMEASURED")
    vis_n = int(visible.sum())
    out = {"visible_px": float(vis_n), "valid_px": float(valid.sum()), "tile_px": float(tile_px(spec, W, H)), "min_component_px": float(min_component_px(spec, W, H))}
    E = {}
    E["depth"] = np.where(valid, np.abs(np.nan_to_num(np.asarray(L["depth_c"], np.float64)) - np.nan_to_num(np.asarray(L["depth_s"], np.float64))) / length_scale, 0.0)
    a = np.zeros((H, W))
    a[valid] = FF._angle_deg(np.asarray(L["normal_c"], np.float64)[valid], np.asarray(L["normal_s"], np.float64)[valid])
    E["normal"] = a
    al_s, al_c = np.asarray(L["albedo_s"]), np.asarray(L["albedo_c"])
    e = np.zeros((H, W))
    e[valid] = APP._err(al_s[valid], al_c[valid])
    E["albedo"] = e
    cdom = (cov_s | cov_c) & ~mask
    E["coverage"] = ((cov_s ^ cov_c) & ~mask).astype(np.float64)
    dom = {"depth": valid, "normal": valid, "albedo": valid, "coverage": cdom}
    for name in LAYERS:
        out.update(_layer_stats(name, E[name], dom[name], vis_n, W, H, spec))
    lab_s, lab_c = np.zeros((H, W, 3)), np.zeros((H, W, 3))
    lab_s[valid], lab_c[valid] = APP._lab_a(al_s[valid]), APP._lab_a(al_c[valid])
    out.update(_detail_stats(lab_s, lab_c, valid, W, H, spec))
    return out


# ================================================================== capture files (the same bound files face_fidelity / face_appearance wrote)
def _load_geometry(entry, camera, role):
    f = Path(entry["path"])
    if not f.is_file():
        raise FidelityRefused(f"the {role} geometry capture for camera {camera['name']!r} is missing: local defects UNMEASURED")
    if FF._file_sha(f) != entry["sha256"]:
        raise FidelityRefused(f"the {role} geometry capture for camera {camera['name']!r} changed since it was recorded")
    arrs, meta = FF.read_fcap(f)
    cam = FF.normalize_camera(camera)
    if meta.get("role") != role or meta.get("camera") != camera["name"] or meta.get("camera_sha256") != FF._canon_sha(camera) or meta.get("tool_version") != FF.TOOL_VERSION:
        raise FidelityRefused(f"the {role} geometry capture for camera {camera['name']!r} is not bound to this role, camera and tool version")
    for k in ("depth", "normal"):
        if k not in arrs or arrs[k].shape[:2] != (cam["H"], cam["W"]):
            raise FidelityRefused(f"the {role} geometry layer {k!r} of camera {camera['name']!r} is missing or has the wrong shape: UNMEASURED")
    return arrs


def measure_entries(cameras, src_geo, cand_geo, src_app, cand_app, spec) -> dict:
    """{'cameras': {name: {metric: float}}, 'bindings': {name: {...sha256s}}} from the bound files.  src_geo / cand_geo: {camera: {path, sha256}};  src_app / cand_app: the
    {camera: {path, sha256, layers, mask_sha256}} dicts of face_appearance.entries_from_manifest.  The candidate mask must equal the source mask and the geometry visibility must equal the
    appearance coverage (one rasterisation), otherwise FidelityRefused."""
    names = [c["name"] for c in cameras]
    for role, ent in (("source geometry", src_geo), ("candidate geometry", cand_geo), ("source appearance", src_app), ("candidate appearance", cand_app)):
        gone = [n for n in names if n not in ent]
        if gone:
            raise FidelityRefused(f"the {role} captures do not cover camera(s) {gone}: local defects UNMEASURED")
    per, bind = {}, {}
    for c in cameras:
        n = c["name"]
        gs, gc = _load_geometry(src_geo[n], c, "source"), _load_geometry(cand_geo[n], c, "candidate")
        as_, ac = APP._load_entry(src_app[n], c, "source"), APP._load_entry(cand_app[n], c, "candidate")
        if src_app[n].get("mask_sha256") != cand_app[n].get("mask_sha256") or not np.array_equal(as_["mask"], ac["mask"]):
            raise FidelityRefused(f"camera {n!r}: the candidate's transition mask is not the frozen source mask: REFUSED")
        cs, cc = as_["coverage"].astype(bool), ac["coverage"].astype(bool)
        if not (np.array_equal(~np.isnan(gs["depth"]), cs) and np.array_equal(~np.isnan(gc["depth"]), cc)):
            raise FidelityRefused(f"camera {n!r}: the geometry visibility is not the appearance coverage (two different rasterisations): REFUSED")
        L = {"cov_s": cs, "cov_c": cc, "mask": as_["mask"].astype(bool), "depth_s": gs["depth"], "depth_c": gc["depth"], "normal_s": gs["normal"], "normal_c": gc["normal"],
             "albedo_s": as_["albedo"], "albedo_c": ac["albedo"]}
        per[n] = measure_camera(L, spec, FF.normalize_camera(c)["length_scale"])
        bind[n] = {"source_geometry_sha256": src_geo[n]["sha256"], "candidate_geometry_sha256": cand_geo[n]["sha256"], "source_layers_sha256": src_app[n]["sha256"],
                   "candidate_layers_sha256": cand_app[n]["sha256"], "mask_sha256": src_app[n].get("mask_sha256")}
    return {"cameras": per, "bindings": bind}


# ================================================================== thresholds (the contract block `local_defect_thresholds`)
def threshold_problems(thr, camera_names=(), diagnostic=frozenset()) -> list:
    """Problems that make the frozen local-defect thresholds UNUSABLE (fail closed: null / missing / non-numeric / unknown names).  A key in `diagnostic` (the class's hashed
    DIAGNOSTIC dispositions) may carry a null limit; threshold_failures still requires its measurement."""
    if not isinstance(thr, dict) or not thr:
        return ["the contract carries no frozen local_defect_thresholds: local defects UNMEASURED"]
    out = []
    if thr.get("schema") != THRESHOLD_SCHEMA:
        out.append(f"local_defect_thresholds.schema must be {THRESHOLD_SCHEMA!r}")
    sp = spec_problems(thr.get("spec"))
    if sp:
        return out + [f"local_defect_thresholds.{p}" for p in sp]
    need_max, need_min = required_keys(thr["spec"])
    for sect, need in (("max", need_max), ("min", need_min)):
        d = thr.get(sect)
        if not isinstance(d, dict):
            out.append(f"local_defect_thresholds.{sect} is missing: UNMEASURED")
            continue
        out += [f"local_defect_thresholds.{sect}.{k} is missing or null: UNMEASURED" for k in need if not _isnum(d.get(k)) and not (k in diagnostic and k in d and d[k] is None)]
        out += [f"local_defect_thresholds.{sect} names unknown metric {k!r}" for k in d if k not in need]
    return out


def threshold_failures(numbers: dict, thr: dict, diagnostic=frozenset()) -> list:
    """Pass/fail RECOMPUTED from numbers against the frozen limits.  Empty list = within every limit.  A missing / non-numeric measurement or limit is a failure (fail closed).
    A key in `diagnostic` with a null limit must still be a measured number; its limited replacement keys judge it."""
    cams = (numbers or {}).get("cameras") or {}
    if not cams:
        return ["no camera was measured for local defects"]
    if threshold_problems(thr, (), diagnostic):
        return threshold_problems(thr, (), diagnostic)
    need_max, need_min = required_keys(thr["spec"])
    out = []
    for n, m in cams.items():
        for k in need_max:
            lim, v = thr["max"].get(k), m.get(k)
            if k in diagnostic and lim is None:
                if not _isnum(v):
                    out.append(f"camera {n!r} local defect {k} is unmeasured")
                continue
            if not _isnum(lim) or not _isnum(v):
                out.append(f"camera {n!r} local defect {k} is unmeasured or has no frozen limit")
            elif v > lim:
                out.append(f"camera {n!r} local defect {k} {v} exceeds the frozen limit {lim} (recomputed)")
        for k in need_min:
            lim, v = thr["min"].get(k), m.get(k)
            if k in diagnostic and lim is None:
                if not _isnum(v):
                    out.append(f"camera {n!r} local defect {k} is unmeasured")
                continue
            if not _isnum(lim) or not _isnum(v):
                out.append(f"camera {n!r} local defect {k} is unmeasured or has no frozen minimum")
            elif v < lim:
                out.append(f"camera {n!r} local defect {k} {v} is below the frozen minimum {lim} (recomputed)")
    return out


# ================================================================== the evidence block (writer side) and the reader
def build_evidence(thr: dict, cameras, measured: dict) -> dict:
    """evidence['local_defects']: numbers + hash bindings only (no booleans).  measured = measure_entries(...) output."""
    cams = [{"name": c["name"], "bindings": measured["bindings"][c["name"]], "measurements": measured["cameras"][c["name"]]} for c in cameras]
    return {"schema": EVIDENCE_SCHEMA, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION}, "thresholds": thr, "thresholds_sha256": _canon(thr), "spec_sha256": _canon(thr["spec"]),
            "cameras": cams}


def evidence_shape_problems(ev) -> list:
    sha = lambda v: isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)       # noqa: E731
    if not isinstance(ev, dict):
        return ["evidence.local_defects is missing: local defects UNMEASURED"]
    out = [f"evidence.local_defects lacks {k!r}" for k in ("schema", "tool", "thresholds", "thresholds_sha256", "spec_sha256", "cameras") if k not in ev]
    if out:
        return out
    for k in ("thresholds_sha256", "spec_sha256"):
        if not sha(ev[k]):
            out.append(f"evidence.local_defects.{k} is not a sha256")
    if not (isinstance(ev["cameras"], list) and ev["cameras"]):
        return out + ["evidence.local_defects carries no camera"]
    for c in ev["cameras"]:
        m = c.get("measurements") if isinstance(c, dict) else None
        nm = c.get("name") if isinstance(c, dict) else c
        if not (isinstance(m, dict) and m and all(_isnum(v) for v in m.values())):
            out.append(f"local-defect camera {nm!r} measurements are not all finite numbers")
        b = c.get("bindings") if isinstance(c, dict) else None
        if not (isinstance(b, dict) and all(sha(b.get(k)) for k in ("source_geometry_sha256", "candidate_geometry_sha256", "source_layers_sha256", "candidate_layers_sha256", "mask_sha256"))):
            out.append(f"local-defect camera {nm!r} carries incomplete hash bindings")
    return out


def reader_problems(repo_root, doc, contract, mdoc, man_dir, src_sha) -> list:
    """Everything the reader re-derives for the local-defect section of a fidelity receipt.  Empty = the local-defect evidence holds NOW.  Mirrors face_appearance.reader_problems:
    it re-hashes the four bound capture files per camera, recomputes every number and re-evaluates threshold_failures.  `doc` is the fidelity receipt (its evidence.cameras carry the
    candidate geometry captures and its evidence.appearance.cameras the candidate layers); `mdoc` the source-capture manifest; `contract` the loaded operational contract."""
    root = Path(repo_root)
    ev = (doc.get("evidence") or {}).get("local_defects")
    shape = evidence_shape_problems(ev)
    if shape:
        return shape
    thr = contract.get("local_defect_thresholds")
    cams = (mdoc or {}).get("cameras") or []
    names = [c.get("name") for c in cams]
    from factory.qa import face_key_dispositions as KD
    diag = KD.diagnostic_keys(contract)
    out = threshold_problems(thr, names, diag)
    if out:
        return out
    if _canon(thr) != ev["thresholds_sha256"] or ev["thresholds"] != thr or _canon(thr["spec"]) != ev["spec_sha256"]:
        out.append("the frozen local-defect thresholds changed since the measurement")
    if ev["tool"] != {"name": TOOL_NAME, "version": TOOL_VERSION} or ev["schema"] != EVIDENCE_SCHEMA:
        out.append("the local-defect evidence was produced by a different tool version than this reader recomputes")
    if (mdoc.get("frozen") or {}).get("local_defect_thresholds_sha256") != ev["thresholds_sha256"]:
        out.append("the local-defect thresholds are not the ones frozen with the source captures")
    got = {c["name"]: c for c in ev["cameras"]}
    if sorted(set(names) - set(got)):
        out.append(f"the local-defect evidence does not cover the camera set (missing {sorted(set(names) - set(got))})")
    app = (mdoc or {}).get("appearance")
    if not isinstance(app, dict):
        return out + ["the source-capture manifest carries no appearance section: local defects UNMEASURED"]
    geo_s = {i.get("camera"): i for i in mdoc.get("images", []) if i.get("mode") == FF.CAPTURE_MODE}
    app_s = {c.get("camera"): c for c in app.get("captures") or []}
    geo_c = {c.get("name"): c for c in (doc.get("evidence") or {}).get("cameras") or []}
    app_c = {c.get("name"): c for c in ((doc.get("evidence") or {}).get("appearance") or {}).get("cameras") or []}
    for n in names:
        if n not in got:
            continue
        if n not in geo_s or n not in app_s or n not in geo_c or n not in app_c:
            out.append(f"camera {n!r}: the source or candidate captures needed to recompute local defects are not recorded")
            continue
        b = got[n]["bindings"]
        want = {"source_geometry_sha256": geo_s[n].get("sha256"), "candidate_geometry_sha256": geo_c[n]["candidate_capture"]["sha256"], "source_layers_sha256": app_s[n].get("sha256"),
                "candidate_layers_sha256": app_c[n]["candidate_layers"]["sha256"], "mask_sha256": app_c[n]["mask_sha256"]}
        if any(b.get(k) != v for k, v in want.items()):
            out.append(f"camera {n!r}: the local-defect bindings are not the captures the geometry and appearance evidence recorded")
    if out:
        return out
    src_geo = {n: {"path": Path(man_dir) / geo_s[n]["file"], "sha256": geo_s[n]["sha256"]} for n in names}
    cand_geo = {n: {"path": root / geo_c[n]["candidate_capture"]["path"], "sha256": geo_c[n]["candidate_capture"]["sha256"]} for n in names}
    src_app = {n: {"path": Path(man_dir) / app_s[n]["file"], "sha256": app_s[n]["sha256"], "layers": app_s[n].get("layers") or [], "mask_sha256": app_s[n].get("mask_sha256")} for n in names}
    cand_app = {n: {"path": root / app_c[n]["candidate_layers"]["path"], "sha256": app_c[n]["candidate_layers"]["sha256"], "layers": app_c[n]["layers"],
                    "mask_sha256": app_c[n]["mask_sha256"]} for n in names}
    try:
        measured = measure_entries(cams, src_geo, cand_geo, src_app, cand_app, thr["spec"])
    except FidelityRefused as exc:
        return [f"local defects UNMEASURED: {exc}"]
    for n in names:
        rec, claimed = measured["cameras"][n], got[n]["measurements"]
        if set(rec) != set(claimed) or any(abs(rec[k] - claimed[k]) > 1e-9 for k in rec):
            out.append(f"the local-defect numbers for camera {n!r} are not what the bound layers measure (recomputed)")
    out += threshold_failures(measured, thr, diag)
    return out


# ================================================================== calibration (from declared controls ONLY)
CALIBRATION_RULE = ("Same midpoint rule as face_appearance.CALIBRATION_RULE.  Control measurements are the WORST camera (max for larger-is-worse keys, min for the *_tile_min keys).  "
                    "Larger-is-worse key: P = max over POSITIVE controls, N = min over the NEGATIVE controls that declare the key in `violates`; if N > P the proposed limit is "
                    "P + alpha*(N - P), otherwise the key is INSEPARABLE and gets NO limit (None -> the reader treats it as UNMEASURED).  Smaller-is-worse keys mirror it.  A key no "
                    "negative declares gets no limit.  Declarations come from `declare_violates` (the defect's layers and footprint), never from a measured result.")


def worst_over_cameras(numbers: dict, spec: dict) -> dict:
    """One value per required key for a control: max over cameras (min for the *_tile_min keys), because the reader fails a candidate when ANY camera exceeds."""
    need_max, need_min = required_keys(spec)
    cams = list((numbers.get("cameras") or {}).values())
    out = {k: max(c[k] for c in cams) for k in need_max if all(k in c for c in cams)}
    out.update({k: min(c[k] for c in cams) for k in need_min if all(k in c for c in cams)})
    return out


def declare_violates(layers, footprint_px: float, base_tile_px: int, spec: dict, *, detail: str | None = None, components: bool = True) -> list:
    """The keys a defect is DECLARED to break, from its layers and its footprint in pixels on the finest camera it appears in (never from a measurement).  Component keys are declared
    for a defect large enough to survive the minimum component size; a tile-mean key at scale m is declared when the defect fills at least half such a tile.  detail='loss' (blur,
    missing texture) declares the *_tile_min keys, detail='gain' (spurious detail) the *_tile_max keys, under the same footprint rule.  components=False declares only the tile / detail keys, for a defect whose per-pixel error is known (from its construction) to
    stay below the layer's pixel threshold, such as a mild blur: its footprint is large but no pixel is over the threshold."""
    if detail not in (None, "loss", "gain"):
        raise FidelityRefused("detail must be None, 'loss' or 'gain'")
    out = []
    for L in layers:
        if L not in LAYERS:
            raise FidelityRefused(f"unknown layer {L!r}")
        if components and footprint_px >= math.ceil(spec["min_component_tile_fraction"] * base_tile_px ** 2):
            out += [f"{L}_largest_component_fraction", f"{L}_defect_area_fraction"]
        out += [f"{L}_tile_mean_x{m}" for m in spec["tile_scales"] if footprint_px >= 0.5 * (base_tile_px * m) ** 2]
    if detail:
        side = "min" if detail == "loss" else "max"
        out += [f"albedo_detail_ratio_tile_{side}_x{m}" for m in spec["tile_scales"] if footprint_px >= 0.5 * (base_tile_px * m) ** 2]
    return sorted(set(out))


def calibrate(controls: dict, *, spec: dict | None = None, alpha: float = 0.5) -> dict:
    """Propose frozen local-defect limits from DECLARED controls only.

    controls = {"positive": [{"id", "origin": "declared_control", "measurements": worst_over_cameras(...)}...],
                "negative": [{"id", "origin": "declared_control", "measurements": {...}, "violates": [key, ...]}...]}.
    A control whose origin is not 'declared_control' is REFUSED, so a limit can never be derived from the thing it judges.  Returns {'proposed': {schema, spec, max, min},
    'inseparable': {key: reason}, 'rule', 'alpha', 'controls_sha256'}.  Pure and deterministic."""
    spec = copy.deepcopy(DEFAULT_SPEC if spec is None else spec)
    bad = spec_problems(spec)
    if bad:
        raise FidelityRefused("; ".join(bad))
    if not (0 < alpha < 1):
        raise FidelityRefused("alpha must lie strictly between 0 and 1")
    pos, neg = list(controls.get("positive") or []), list(controls.get("negative") or [])
    if not pos or not neg:
        raise FidelityRefused("calibration needs at least one positive and one negative control")
    for c in pos + neg:
        if c.get("origin") != "declared_control" or not c.get("id") or not isinstance(c.get("measurements"), dict):
            raise FidelityRefused(f"control {c.get('id')!r} is not a declared control (origin must be 'declared_control'): limits are never derived from a candidate")
    need_max, need_min = required_keys(spec)
    mx, mn, inseparable = {}, {}, {}
    for keys, sect, larger_worse in ((need_max, mx, True), (need_min, mn, False)):
        for k in keys:
            p = [c["measurements"][k] for c in pos if k in c["measurements"]]
            n = [c["measurements"][k] for c in neg if k in c["measurements"] and k in (c.get("violates") or [])]
            sect[k] = None
            if not p or not n:
                inseparable[k] = "no positive control" if not p else "no negative control declares it violated"
                continue
            if larger_worse:
                P, N = max(p), min(n)
                if not N > P:
                    inseparable[k] = f"inseparable: worst positive {P} >= best violating negative {N}"
                    continue
                sect[k] = FF._num(P + alpha * (N - P))
            else:
                P, N = min(p), max(n)
                if not P > N:
                    inseparable[k] = f"inseparable: worst positive {P} <= best violating negative {N}"
                    continue
                sect[k] = FF._num(P - alpha * (P - N))
    rounded = json.loads(json.dumps(controls, sort_keys=True))
    return {"proposed": {"schema": THRESHOLD_SCHEMA, "spec": spec, "max": mx, "min": mn}, "inseparable": inseparable, "rule": CALIBRATION_RULE, "alpha": alpha,
            "controls_sha256": _canon(rounded)}
