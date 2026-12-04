"""PRODUCTION-REPRESENTATIVE carrier controls and the PREDECLARED ``optimized_carrier`` outcome class (host only: numpy + PIL; no Blender, no Unity, no spending, no publishing).

    python -m tools.relay_fidelity_carrier_control --repo-root <repo> --source <approved model.glb> --interface <interface.glb> --topology <eye-topology.json> \
        --registration docs/afgen/relay-baseline/registration-record-proposal.json --contract docs/afgen/relay-baseline/operational-contract-proposal.json \
        --out-dir <scratch dir OUTSIDE builds/> --ledger docs/afgen/relay-baseline/carrier-control-ledger.json [--only id,id] [--alpha 0.5] [--skip-interface] [--keep-layers]

WHY.  ``tools.relay_fidelity_calibrate`` derives the ``source_copy_integrity`` limits from controls that are (nearly) the source itself, so its limits are tiny and a legitimately
reconstructed, materially different carrier fails them widely.  Codex ruling: build a production-representative positive control BEFORE any real Relay successor is measured.
This tool does that: it decimates the approved source into a target-like-density carrier (quadric vertex clustering, seeded, declared), RECONSTRUCTS it from the source with
``factory.qa.face_carrier_bake`` (projected positions, transferred normals, a new triangle-pair UV atlas, baked base colour / metallic-roughness / normal map with hit evidence),
writes it as GLB under a ``calibration/synthetic-control`` path, and measures it with the EXISTING fidelity + appearance code through ``relay_fidelity_calibrate.measure_control``
(same frozen cameras and masks) PLUS ``face_carrier_bake.measure_channels`` (the channels the unlit views cannot see).  It also builds a declared set of DEGRADED carriers.

RULES
  * Positives are GOOD carriers made by the intended method (two densities / seeds).  A third good carrier is HELD OUT: it takes no part in the derivation and is judged afterwards.
  * ``violates`` is DECLARED in the control table from the defect's mechanism before any measurement.  Limits use the same midpoint rule as the source-copy calibration: P = worst
    positive, N = best violating negative, N > P -> limit = P + alpha (N - P); otherwise the metric is INSEPARABLE and gets NO limit (reported, never forced).  A metric no negative
    declares gets no limit.
  * ``optimized_carrier`` is a SEPARATE class from ``source_copy_integrity``; nothing here changes the latter.  ``uv_displacement_p95`` and ``texture_pixel_mismatch_fraction`` are
    NOT_APPLICABLE to a carrier with a new atlas and baked textures (declared with a hashed reason in appearance_thresholds.not_applicable, never a numeric fill); their content is judged by albedo / detail / channel sampling instead.
    ``emissive_loss_fraction`` is a zero-emission SOURCE FACT derived from the source bytes (re-derived by the reader), not a calibrated 0.0.  Channel limits are inside the hashed class.
  * Limits are PROPOSED_NOT_FROZEN.  Never tuned on the real Relay interface.  The interface is reconstructed and measured as a labelled REFERENCE only AFTER the limits are fixed.
  * Writes only under --out-dir (not under a ``builds`` directory) and the --ledger.  Never writes the source.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np

from factory.qa import face_appearance as APP
from factory.qa import face_carrier_bake as CB
from factory.qa import face_fidelity as FF
from factory.qa import face_key_dispositions as KD
from factory.qa import face_local_defects as FLD
from factory.qa import face_local_residual as LR
from tools import relay_fidelity_calibrate as C
from tools import relay_fidelity_featureweighted as FWB
from tools import relay_fidelity_guard as G
from tools import relay_fidelity_phase4 as P4

TOOL_NAME = "tools.relay_fidelity_carrier_control"
TOOL_VERSION = "2"
LEDGER_SCHEMA = "relay-fidelity-carrier-control-ledger/2"
DEFAULT_ALPHA = 0.5
LABEL = "synthetic-control"
CAL = "calibration"

# the control carrier's declared decimation: head-biased so the head has target-like density, 50k vertices overall
FOCUS_CENTRE = (-0.000463331, 0.80, -0.034926996)   # metres; the box covers head, neck and collar (the frozen cameras see all three)
FOCUS_HALF = (0.17, 0.21, 0.17)
FOCUS_RATIO = 4.0
HEAD_CENTRE = (-0.000463331, 0.836947994, -0.034926996)
SAMPLES = FF.CHANNEL_SAMPLES
MAX_DISTANCE = 0.02
SEED_CHANNEL = FF.CHANNEL_SEED

# ---- DECLARED QUALITY FLOOR for a "GOOD" control carrier: Codex ruling (Item 1) via the Lead, made BEFORE any carrier of the new family was built; hashed into the control set.
# >= 35,000 triangles in the DECLARED head box and >= 3 resolved cells across the NARROWEST eye opening; the definitions, the head box and the feature-weighted builder live in
# tools.relay_fidelity_featureweighted.  The earlier 2.5-cell floor on a uniform clustering (relay-carrier-quality-floor/1) is SUPERSEDED.
QUALITY_FLOOR = FWB.floor_declaration()
LEGACY_IDS = ("G01_good_50k_seed1", "G02_good_65k_seed2", "P1_good_90k_seed1", "P4_good_58k_seed4", "X01_probe_40k_seed3_out_of_range")     # uniform clustering: recorded history, not in the new derivation
GOOD_BASE_ID = FWB.FW_BASE_ID                                                                                                                  # the floor-meeting positive the negatives are rebuilt from


def quality_floor_sha256() -> str:
    return C.canon(QUALITY_FLOOR)


def floor_status(row) -> dict:
    """The declared floor applied to one good-kind row from the facts recorded at BUILD time (construction.floor), never from a result."""
    fl = ((row.get("construction") or {}).get("floor")) or (row.get("floor"))
    if not fl:
        return {"meets_floor": None, "reason": "no build-time floor report"}
    return {k: fl.get(k) for k in ("head_box_triangles", "legacy_cube_triangles", "eye_cells", "meets_head_box_floor", "meets_eye_floor", "meets_floor")}


def enforce_floor(rows) -> None:
    """Every derivation positive and the held-out positive must meet BOTH terms of the floor; refuse before deriving or judging anything."""
    bad = []
    for r in rows:
        if r.get("polarity") in ("positive", "heldout") and r.get("kind") == "good":
            st = floor_status(r)
            if st["meets_floor"] is not True:
                bad.append(f"{r['id']}: {st}")
    if bad:
        raise FF.FidelityRefused(f"declared quality floor (>= {FWB.FLOOR_HEAD_BOX_TRIANGLES} head-box triangles and >= {FWB.FLOOR_EYE_CELLS} cells across the narrowest eye opening) not met: " + "; ".join(bad))


# ---- metric namespace.  View metrics are the aggregated worst-camera numbers of relay_fidelity_calibrate.aggregate; channel metrics are prefixed "ch.".
VIEW_MAX = ("depth_p95_norm", "silhouette_mismatch", "normal_p99_deg", "material_mismatch") + FF.UNMASKED_METRICS + FF.RESIDUAL_METRICS + (
    "normal_continuity_p99_deg", "material_continuity_mismatch", "albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction", "missing_texture_fraction", "black_excess_fraction",
    "emissive_loss_fraction", "spurious_emissive_mean", "eye_own_err_mean")
VIEW_MIN = ("detail_ratio_min", "eye_side_margin")
CH_MAX = tuple("ch." + k for k in ("miss_fraction", "position_distance_p95_m", "albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction", "alpha_err_p95", "metal_rough_err_p95",
                                   "normal_angle_p95_deg", "normal_angle_p99_deg", "emissive_loss_fraction", "emissive_spurious_mean", "material_mismatch_fraction", "black_excess_fraction"))
INAPPLICABLE = {"uv_displacement_p95": CB.OUTCOME_CLASSES["optimized_carrier"]["inapplicable_metrics"]["uv_displacement_p95"],
                "texture_pixel_mismatch_fraction": CB.OUTCOME_CLASSES["optimized_carrier"]["inapplicable_metrics"]["texture_pixel_mismatch_fraction"]}


def _num(x):
    return FF._num(float(x))


# ================================================================== a carrier "pack": everything needed to emit and degrade one
class Pack:
    def __init__(self, rec: CB.Reconstruction, mat: CB.MaterialDef):
        self.mesh, self.maps, self.cover, self.evidence, self.mat = rec.mesh, rec.maps, rec.cover, rec.evidence, mat
        self.group_names = list(rec.mesh.group_names)
        self.material_patch = {}                                  # {group name: {json key: value}} applied to the emitted material
        self.size = int(rec.evidence["atlas"].get("size", 0))
        self.note = None

    def clone(self):
        c = Pack.__new__(Pack)
        c.mesh = CB.CarrierMesh(self.mesh.P.copy(), self.mesh.F.copy(), None if self.mesh.N is None else self.mesh.N.copy(), None if self.mesh.UV is None else self.mesh.UV.copy(),
                                self.mesh.group.copy(), list(self.mesh.group_names), dict(self.mesh.info))
        c.maps = {g: dict(m) for g, m in self.maps.items()}                  # arrays are replaced, never edited in place
        c.cover, c.evidence, c.mat = self.cover, self.evidence, self.mat
        c.group_names, c.material_patch, c.size, c.note = list(self.group_names), copy.deepcopy(self.material_patch), self.size, None
        return c

    def emit(self, path, extras) -> str:
        a = CB.carrier_assets(self.mat, self.mesh.group_names, self.maps)
        for g, patch in self.material_patch.items():
            js = a["materials"][self.mesh.group_names.index(g)]
            for k, v in patch.items():
                if k == "baseColorFactor":
                    js["pbrMetallicRoughness"]["baseColorFactor"] = v
                else:
                    js[k] = v
        m = C.Model()
        m.P, m.Nn, m.U = self.mesh.P.astype(np.float32), self.mesh.N.astype(np.float32), self.mesh.UV.astype(np.float32)
        m.F, m.FM = self.mesh.F.astype(np.uint32), self.mesh.group.astype(np.int32)
        m.materials, m.textures, m.samplers, m.images, m.mimes = a["materials"], a["textures"], a["samplers"], a["images"], a["mimes"]
        m.node_name = "Relay_CarrierControl"
        return m.emit(path, extras=extras)


# ================================================================== degradations (each takes a clone of the GOOD pack and returns it changed)
def d_positions(mm):
    def f(p: Pack):
        p.mesh.P = p.mesh.P + p.mesh.N * (mm * 1e-3)
        return p
    return f


def d_normals_own(p: Pack):
    """The carrier keeps normals computed from its own topology (area-weighted on the welded surface) instead of the transferred source normals."""
    p.mesh.N = CB.welded_normals(p.mesh)
    return p


def d_normals_inverted(p: Pack):
    p.mesh.N = -p.mesh.N
    return p


def d_uv_shift(texels):
    def f(p: Pack):
        p.mesh.UV = p.mesh.UV + np.array([texels / float(p.size), 0.0])
        return p
    return f


def d_green_flip(p: Pack):
    for g, m in p.maps.items():
        if "normal" in m:
            a = m["normal"].copy()
            a[..., 1] = 255 - a[..., 1]
            m["normal"] = a
    return p


def d_normal_missing(p: Pack):
    for m in p.maps.values():
        m.pop("normal", None)
    return p


def d_blur(radius):
    def f(p: Pack):
        from PIL import Image, ImageFilter
        for g, m in p.maps.items():
            if "base" in m:
                im = Image.fromarray(m["base"]).filter(ImageFilter.GaussianBlur(radius))
                m["base"] = np.array(im)
        return p
    return f


def d_gutter_off(p: Pack):
    """Bake misses / gutters left unfilled: only texels that carried a real hit keep their value; everything else (gutter, bleed) is black."""
    for g, m in p.maps.items():
        cov = p.cover[g][..., None]
        for c in list(m):
            m[c] = np.where(cov, m[c], 0).astype(np.uint8)
    return p


def _cells(p: Pack, every):
    size, k = p.size, p.evidence["atlas"]["cell_texels"]
    cols = p.evidence["atlas"]["cols"]
    idx = np.arange(cols * cols)
    sel = idx[(idx * 2654435761 % 4294967296) % every == 0]
    return size, k, cols, sel


def d_cells_unfilled(every):
    def f(p: Pack):
        size, k, cols, sel = _cells(p, every)
        for g, m in p.maps.items():
            for c in list(m):
                a = m[c].copy()
                for cell in sel:
                    y, x = (cell // cols) * k, (cell % cols) * k
                    a[y:y + k, x:x + k] = 0
                m[c] = a
        return p
    return f


def d_emission_added(p: Pack):
    for g in p.group_names:
        p.material_patch.setdefault(g, {})["emissiveFactor"] = [0.5, 0.5, 0.5]
    return p


def d_alpha_blend(p: Pack):
    for g in p.group_names:
        p.material_patch.setdefault(g, {}).update({"alphaMode": "BLEND", "baseColorFactor": [1.0, 1.0, 1.0, 0.5]})
    return p


def d_wrong_material(every):
    def f(p: Pack):
        """Faces of the selected atlas cells are assigned to a second material 'WrongMaterial' that material_equivalence does not map."""
        size, k, cols, sel = _cells(p, every)
        sel_set = np.zeros(cols * cols, bool)
        sel_set[sel] = True
        cell_of_tri = np.arange(len(p.mesh.F)) // 2
        wrong = sel_set[cell_of_tri]
        p.mesh.group = np.where(wrong, 1, 0).astype(np.int32)
        p.mesh.group_names = list(p.mesh.group_names) + ["WrongMaterial"]
        p.maps["WrongMaterial"] = dict(p.maps[p.group_names[0]])
        p.group_names = list(p.mesh.group_names)
        return p
    return f


def d_texture_missing(p: Pack):
    for m in p.maps.values():
        m.pop("base", None)
    return p


def d_mr_swapped(p: Pack):
    for m in p.maps.values():
        if "mr" in m:
            m["mr"] = np.ascontiguousarray(m["mr"][..., [0, 2, 1]])
    return p


class Env:
    """Source-frame context the LOCAL degradations need (cheek point, the mask band); built once from the Ctx and the good carrier's GLB."""

    def __init__(self, ctx, good_glb=None):
        self.ctx, self.good_glb, self._band = ctx, good_glb, {}

    def cheek(self):
        return np.asarray(self.ctx.surface_point(self.ctx.cheek_xy), np.float64)

    def band_triangles(self, mesh: CB.CarrierMesh, band_mm):
        """Triangles of the CARRIER drawn on a pixel within band_mm of a mask boundary (either side) in at least one frozen camera (rasterised from the carrier itself)."""
        key = (band_mm, len(mesh.F))
        if key not in self._band:
            m = FF.load_glb_mesh(self.good_glb)
            if len(m["faces"]) != len(mesh.F):
                raise FF.FidelityRefused("the rasterised carrier does not have the pack's triangle count: band selection not constructible")
            sel = np.zeros(len(mesh.F), bool)
            for n, cam in self.ctx.norm.items():
                t = FF.rasterize(m, cam)["tri"]
                r = self.ctx.px(n, band_mm)
                ring = C.dilate(self.ctx.masks[n], r) & ~C.erode(self.ctx.masks[n], r)
                sel[np.unique(t[ring & (t >= 0)])] = True
            self._band[key] = sel
        return self._band[key]


ANATOMY = {"forehead": (0.0, 0.70), "jaw": (0.0, -1.55), "mouth_corner": (0.35, -1.10), "cheek_low": (0.75, -0.45)}      # (x, y) in d_io units from the eye midpoint / eye line (declared)


def anatomy_point(mesh_P, where):
    """Front surface point of the CARRIER at a declared anatomical place: the highest-z vertex within 3 mm of the declared (x, y)."""
    g = FWB.load_geometry(FWB.repo_root_of(__file__))
    fx, fy = ANATOMY[where]
    x0, y0 = g["eye_mid_x"] + fx * g["d_io"], g["eye_y"] + fy * g["d_io"]
    m = (np.hypot(mesh_P[:, 0] - x0, mesh_P[:, 1] - y0) < 0.003) & (mesh_P[:, 2] >= g["centre_z"])
    if not m.any():
        raise FF.FidelityRefused(f"no carrier vertex near the declared {where} point")
    idx = np.nonzero(m)[0]
    return mesh_P[idx[np.argmax(mesh_P[idx, 2])]].astype(np.float64)


def d_dent(env, radius_mm, depth_mm, where="cheek"):
    def f(p: Pack):
        """LOCAL geometry negative: a cos^2 dent at a declared place (cheek by default: outside every mask); the stored normals follow the displacement (delta of the welded geometric normals)."""
        c, R = (env.cheek() if where == "cheek" else anatomy_point(p.mesh.P.astype(np.float64), where)), radius_mm * 1e-3
        P0 = p.mesh.P.astype(np.float64)
        r = np.linalg.norm(P0 - c, axis=1)
        w = np.where(r < R, np.cos(np.pi * r / (2 * R)) ** 2, 0.0)
        P1 = P0 - p.mesh.N * (w * depth_mm * 1e-3)[:, None]
        n0, n1 = CB.welded_normals(p.mesh, P0), CB.welded_normals(p.mesh, P1)
        N = p.mesh.N + (n1 - n0)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        p.mesh.P, p.mesh.N = P1, N
        p.note = {"centre_m": [round(float(x), 6) for x in c], "radius_mm": radius_mm, "depth_mm": depth_mm, "where": where, "vertices_moved": int((w > 0).sum())}
        return p
    return f


def d_normal_flip(env, radius_mm):
    def f(p: Pack):
        """LOCAL shading negative: the stored normals are negated inside radius_mm of the cheek point (geometry untouched)."""
        c, R = env.cheek(), radius_mm * 1e-3
        m = np.linalg.norm(p.mesh.P.astype(np.float64) - c, axis=1) < R
        N = p.mesh.N.copy()
        N[m] = -N[m]
        p.mesh.N = N
        p.note = {"centre_m": [round(float(x), 6) for x in c], "radius_mm": radius_mm, "vertices_flipped": int(m.sum())}
        return p
    return f


def d_patch_blur(env, radius_mm, texels):
    def f(p: Pack):
        """LOCAL texture negative: the baked base colour blurred (Gaussian `texels`) only in the atlas cells of the triangles within radius_mm of the cheek point."""
        from PIL import Image, ImageFilter
        c, R = env.cheek(), radius_mm * 1e-3
        inside = (np.linalg.norm(p.mesh.P.astype(np.float64) - c, axis=1) <= R)[p.mesh.F].all(axis=1)
        if not inside.any():
            raise FF.FidelityRefused("no carrier triangle lies within the patch radius")
        size, k, cols, _ = _cells(p, 1)
        cells = np.unique(np.nonzero(inside)[0] // 2)
        for g, m in p.maps.items():
            if "base" in m:
                full = np.array(Image.fromarray(m["base"]).filter(ImageFilter.GaussianBlur(texels)))
                a = m["base"].copy()
                for cell in cells:
                    y, x = (cell // cols) * k, (cell % cols) * k
                    a[y:y + k, x:x + k] = full[y:y + k, x:x + k]
                m["base"] = a
        p.note = {"radius_mm": radius_mm, "gaussian_texels": texels, "triangles": int(inside.sum()), "cells": int(len(cells))}
        return p
    return f


def d_band_seam(env, band_mm, move_mm):
    def f(p: Pack):
        """BOUNDARY geometry negative: carrier vertices of the triangles within band_mm of the mask boundary displaced move_mm along their normal (a hard seam at the transition)."""
        tri = env.band_triangles(p.mesh, band_mm)
        v = np.unique(p.mesh.F[tri].reshape(-1))
        P = p.mesh.P.copy()
        P[v] = P[v] + p.mesh.N[v] * (move_mm * 1e-3)
        p.mesh.P = P
        p.note = {"band_mm": band_mm, "move_mm": move_mm, "band_triangles": int(tri.sum()), "moved_vertices": int(len(v))}
        return p
    return f


def d_band_material(env, band_mm):
    def f(p: Pack):
        """BOUNDARY material negative: the band triangles are assigned to a material that material_equivalence does not map."""
        tri = env.band_triangles(p.mesh, band_mm)
        p.mesh.group = np.where(tri, 1, 0).astype(np.int32)
        p.mesh.group_names = list(p.mesh.group_names) + ["WrongMaterial"]
        p.maps["WrongMaterial"] = dict(p.maps[p.group_names[0]])
        p.group_names = list(p.mesh.group_names)
        p.note = {"band_mm": band_mm, "triangles": int(tri.sum())}
        return p
    return f


def ring_px(ctx, mm):
    """Coverage-ring size in pixels of a silhouette shift of `mm` (the declared footprint rule of the source calibration): (width_px, area_px)."""
    ext = (ctx.model.P.astype(np.float64).max(0) - ctx.model.P.astype(np.float64).min(0)) / ctx.mm / 2.0
    hw, hh = float(ext[0]), float(ext[1])
    perim = math.pi * (3 * (hw + hh) - math.sqrt((3 * hw + hh) * (hw + 3 * hh)))
    px = ctx.px_mm(ctx.footprint_camera())
    w = mm / px
    return w, w * perim / px


# ================================================================== the control table (declared BEFORE any measurement)
def control_table(ctx=None, env=None):
    """ctx None -> no local-defect declarations (unit tests of the table's shape).  With a ctx the LOCAL keys each defect is declared to break are computed from its construction
    (footprint in pixels on the coarsest camera), never from a result."""
    T = []
    spec = C.LOCAL_SPEC
    allpx = ctx.visible_px() if ctx is not None else 0.0
    tile = ctx.base_tile() if ctx is not None else 0

    def add(cid, pol, kind, desc, violates=(), local=(), **kw):
        lv = []
        if ctx is not None:
            for layers, fp, detail, comps in local:
                lv += FLD.declare_violates(layers, fp, tile, spec, detail=detail, components=comps)
        T.append({"id": cid, "polarity": pol, "kind": kind, "description": desc, "violates": list(violates), "local_violates": sorted(set(lv)),
                  "local_declared": [{"layers": list(l), "footprint_px": round(float(f), 1), "detail": d, "components": c} for l, f, d, c in local] if ctx is not None else [], **kw})
    WHOLE = [(["depth", "normal"], 0.5 * allpx, None, True)]
    for cs in FWB.control_specs():                                                                       # the declared feature-weighted family (FW1, FW2 derivation; FW3 held out)
        add(cs["id"], cs["polarity"], "good", cs["description"], target=cs["target"], seed=cs["seed"], profile=cs["profile"])
    add("G01_good_50k_seed1", "legacy", "good", "LEGACY uniform clustering 50k seed 1 (head fine cell 4.82 mm; 30.9k head triangles, below the new floor): recorded history, not in the derivation", target=50_000, seed=1)
    add("G02_good_65k_seed2", "legacy", "good", "LEGACY uniform clustering 65k seed 2: recorded history, not in the derivation (uniform, not feature-weighted)", target=65_000, seed=2)
    add("P1_good_90k_seed1", "legacy", "good", "LEGACY uniform clustering 90k seed 1: recorded history, not in the derivation (uniform, not feature-weighted)", target=90_000, seed=1)
    add("P4_good_58k_seed4", "legacy", "good", "LEGACY uniform clustering 58k seed 4 (2.94 cells, below the new floor): recorded history, not in the derivation", target=58_000, seed=4)
    add("X01_probe_40k_seed3_out_of_range", "probe", "good", "RECORDED OUT-OF-RANGE PROBE (formerly V01): uniform clustering 40k seed 3 (25.2k head triangles, 2.3 cells): takes no part in the derivation", target=40_000, seed=3)
    GEO = ("depth_p95_norm", "silhouette_mismatch", "normal_p99_deg", "ch.position_distance_p95_m", "ch.normal_angle_p95_deg") + FF.UNMASKED_METRICS
    ART = ("albedo_err_mean", "albedo_err_p95", "albedo_bad_fraction")
    add("N01_coarser_fw_13k", "negative", "coarser", "feature-weighted carrier (profile fw-a) decimated to 13,000 vertices (4x fewer than FW1; about 14.7k head-box triangles: the head budget of the reviewed interface), same method", GEO, local=WHOLE, target=13_000, seed=1, profile="fw-a")
    add("N02_coarser_fw_6500", "negative", "coarser", "feature-weighted carrier (profile fw-a) decimated to 6,500 vertices (8x fewer than FW1)", GEO, local=WHOLE, target=6_500, seed=1, profile="fw-a")

    def shift(mm):
        local = [(["depth"], 0.5 * allpx, None, True)]
        if ctx is not None:
            w, area = ring_px(ctx, mm)
            if w >= 3.0:                                   # a ring narrower than 3 px is removed by the declared despeckle (a limit of the gate, not a claim)
                local.append((["coverage"], area, None, True))
        return local
    add("N03_positions_off_0p5mm", "negative", "positions", "every vertex displaced 0.5 mm along its normal after reconstruction", ("depth_p95_norm", "ch.position_distance_p95_m"), local=shift(0.5), mm=0.5)
    add("N04_positions_off_1mm", "negative", "positions", "every vertex displaced 1.0 mm along its normal", ("depth_p95_norm", "silhouette_mismatch", "ch.position_distance_p95_m"), local=shift(1.0), mm=1.0)
    add("N05_positions_off_2mm", "negative", "positions", "every vertex displaced 2.0 mm along its normal", ("depth_p95_norm", "silhouette_mismatch", "ch.position_distance_p95_m"), local=shift(2.0), mm=2.0)
    add("N06_normals_not_transferred", "negative", "normals_own", "the carrier keeps normals computed from its own topology instead of the transferred source normals",
        ("normal_p99_deg", "ch.normal_angle_p95_deg"), local=[(["normal"], 0.5 * allpx, None, True)])
    add("N07_normals_inverted", "negative", "normals_inverted", "stored vertex normals negated (the failure the reviewed interface showed at 167 degrees)", ("normal_p99_deg", "ch.normal_angle_p95_deg", "ch.normal_angle_p99_deg"),
        local=[(["normal"], 0.5 * allpx, None, True)])
    add("N08_uv_chart_shifted_3texel", "negative", "uv_shift", "all carrier UVs shifted by 3 texels (chart no longer matches the baked textures)",
        ART + ("eye_own_err_mean", "ch.albedo_err_p95", "ch.albedo_bad_fraction"), local=[(["albedo"], allpx, None, True)], texels=3.0)
    add("N09_normal_map_green_flipped", "negative", "green_flip", "baked normal map green channel inverted (DirectX vs OpenGL convention error)", ("ch.normal_angle_p95_deg",))
    add("N10_normal_map_missing", "negative", "normal_missing", "the carrier has no normal map although the source has one", ("ch.normal_angle_p95_deg",))
    add("N11_bake_blurred_r3", "negative", "blur", "baked base-colour texture blurred, Gaussian radius 3 texels", ("detail_ratio", "albedo_err_p95", "ch.albedo_err_p95"), local=[(["albedo"], allpx, "loss", True)], radius=3.0)
    add("N12_bake_blurred_r8", "negative", "blur", "baked base-colour texture blurred, Gaussian radius 8 texels", ("detail_ratio", "albedo_err_p95", "albedo_bad_fraction", "ch.albedo_err_p95", "ch.albedo_bad_fraction"),
        local=[(["albedo"], allpx, "loss", True)], radius=8.0)
    add("N13_gutter_not_dilated", "negative", "gutter_off", "bake gutter dilation off: texels outside the charts stay black and bleed into bilinear sampling",
        ("albedo_bad_fraction", "black_excess_fraction", "ch.albedo_bad_fraction", "ch.black_excess_fraction"))
    add("N14_bake_misses_unfilled_3pct", "negative", "cells_unfilled", "about 3 % of atlas cells (both triangles, all channels) left unfilled (black)",
        ("albedo_bad_fraction", "black_excess_fraction", "ch.albedo_bad_fraction", "ch.black_excess_fraction"), every=30)
    add("N15_emission_spurious", "negative", "emission_added", "emissiveFactor 0.5 added (the source emits nothing)", ("spurious_emissive_mean", "ch.emissive_spurious_mean"))
    add("N16_alpha_blend_0p5", "negative", "alpha_blend", "alphaMode BLEND with base alpha 0.5 (the source is opaque)", ART + ("ch.alpha_err_p95", "ch.albedo_err_p95"), local=[(["albedo"], allpx, None, True)])
    add("N17_wrong_material_assignment", "negative", "wrong_material", "about 3 % of atlas cells assigned to a material that material_equivalence does not map", ("material_mismatch", "ch.material_mismatch_fraction"), every=30)
    add("N18_base_texture_missing", "negative", "texture_missing", "baked base-colour texture removed", ART + ("missing_texture_fraction", "detail_ratio", "ch.albedo_err_p95"), local=[(["albedo"], allpx, "loss", True)])
    add("N19_metal_rough_channels_swapped", "negative", "mr_swapped", "metallic and roughness channels of the baked texture swapped", ("ch.metal_rough_err_p95",))
    T.append({"id": "N20_emission_dropped", "polarity": "negative", "kind": "not_applicable", "description": "emission dropped from the carrier", "violates": ["emissive_loss_fraction", "ch.emissive_loss_fraction"],
              "local_violates": [], "local_declared": [], "status": "NOT_APPLICABLE", "reason": "the approved source declares no emissive factor or texture, so there is nothing to drop; the detector (emissive_loss_fraction) is covered by the synthetic unit test"})
    T.append({"id": "N21_alpha_dropped", "polarity": "negative", "kind": "not_applicable", "description": "alpha dropped from the carrier", "violates": ["ch.alpha_err_p95"], "local_violates": [], "local_declared": [],
              "status": "NOT_APPLICABLE", "reason": "the approved source is OPAQUE with no alpha channel, so there is no alpha to drop; the opposite error (N16 alpha added) and the synthetic unit test cover the detector"})
    # LOCAL / BOUNDARY negatives added with the local-defect gate: a percentile can never see them
    UNM_DENT = ("unmasked_depth_dev_max_norm", "unmasked_depth_defect_area_fraction")          # a dent of >= 1 mm deviates depth by > 0.0015 of the length scale: declared from the mechanism, before the new keys were measured

    def dent_local_for(r, d):
        if ctx is None:
            return []
        a, b = ctx.dent_footprints(r, d)
        return [(["depth"], a, None, True), (["normal"], b, None, True)]
    dent_local = []
    if ctx is not None:
        fd, fn = ctx.dent_footprints(6.0, 1.0)
        dent_local = [(["depth"], fd, None, True), (["normal"], fn, None, True)]
    add("N22_dent_small_outside_mask", "negative", "dent", "LOCAL: cheek dent, radius 6 mm depth 1.0 mm, outside every mask (stored normals follow)", UNM_DENT + tuple(P4.dent_residual_keys(6.0, 1.0)), local=dent_local, radius_mm=6.0, depth_mm=1.0)
    add("N23_texture_blur_cheek_patch", "negative", "patch_blur", "LOCAL: baked base colour blurred (Gaussian 4 texels) only in the atlas cells of the cheek triangles within 10 mm of the cheek point", (),
        local=[(["albedo"], ctx.disc_px(10.0 * 0.8), "loss", True)] if ctx is not None else [], radius_mm=10.0, texels=4.0)
    add("N24_boundary_seam_displacement", "negative", "band_seam", "BOUNDARY: carrier vertices within 0.5 mm of the mask boundary displaced 1.0 mm along the normal (a hard seam at the transition)",
        ("normal_continuity_p99_deg",), band_mm=0.5, move_mm=1.0)
    add("N25_boundary_unmapped_material", "negative", "band_material", "BOUNDARY: triangles within 0.5 mm of the mask boundary assigned to an unmapped material", ("material_continuity_mismatch", "material_mismatch"), band_mm=0.5)
    for nid, where, r, d in (("N26_dent_cheek_low_10mm_3mm", "cheek_low", 10.0, 3.0), ("N27_dent_forehead_8mm_2mm", "forehead", 8.0, 2.0), ("N28_dent_jaw_12mm_4mm", "jaw", 12.0, 4.0),
                             ("N29_dent_mouth_corner_6mm_2mm", "mouth_corner", 6.0, 2.0), ("N30_dent_cheek_16mm_5mm", "cheek", 16.0, 5.0)):
        add(nid, "negative", "dent", f"LOCAL (Phase 3, declared before measuring): dent at the declared {where} point, radius {r:g} mm, depth {d:g} mm (stored normals follow)",
            UNM_DENT + tuple(P4.dent_residual_keys(r, d)), local=dent_local_for(r, d), radius_mm=r, depth_mm=d, where=where)
    add("N31_normals_flipped_cheek_10mm", "negative", "normal_flip", "LOCAL (Phase 3, declared before measuring): stored normals negated within 10 mm of the cheek point (geometry untouched). Declared violates=() on the channel keys: CORRECTED after the first Phase 3 derivation (a 10 mm patch is about 1 percent of the 200,000 channel samples, below the p95 the original declaration named; the original derivation ledger p3-derivation-ledger.json is kept). Phase 4 adds the declared flipped-normal component key", tuple(P4.flip_residual_keys(P4.FLIP_RADIUS_MM)),
        local=[(["normal"], ctx.disc_px(10.0 * 0.8), None, True)] if ctx is not None else [], radius_mm=10.0)
    # ---- PHASE 4 (Codex ruling on eef38ef9): shallower positive dents and the three added negatives, all declared (tools.relay_fidelity_phase4) before any Phase 4 measurement
    for sp in P4.SHALLOW_POSITIVES:
        add(sp["id"], "positive", "dent", f"POSITIVE (Phase 4, declared before measuring): a SHALLOW dent at the declared {sp['where']} point, radius {sp['radius_mm']:g} mm, depth {sp['depth_mm']:g} mm (below the 0.343 mm depth pixel "
            f"threshold), near {sp['near']}: ordinary carrier approximation noise that the local residual keys must NOT reject", (), radius_mm=sp["radius_mm"], depth_mm=sp["depth_mm"], where=sp["where"])
    add(P4.N32["id"], "negative", "dent", P4.N32["description"], UNM_DENT + tuple(P4.dent_residual_keys(P4.N32["radius_mm"], P4.N32["depth_mm"])) + tuple(P4.N32["channel_violates"]),
        local=dent_local_for(P4.N32["radius_mm"], P4.N32["depth_mm"]), radius_mm=P4.N32["radius_mm"], depth_mm=P4.N32["depth_mm"], where=P4.N32["where"])
    add(P4.N33["id"], "negative", "eye_swap", P4.N33["description"], tuple(P4.N33["violates"]), local=[(["albedo"], ctx.disc_px(9.0), None, True)] if ctx is not None else [])
    add(P4.N34["id"], "negative", "patch_noise", P4.N34["description"], (), local=[(["albedo"], ctx.disc_px(P4.N34["radius_mm"] * 0.8), "gain", True)] if ctx is not None else [],
        radius_mm=P4.N34["radius_mm"], sigma=P4.N34["sigma"])
    return T


DEGRADE = {"positions": lambda s: d_positions(s["mm"]), "normals_own": lambda s: d_normals_own, "normals_inverted": lambda s: d_normals_inverted, "uv_shift": lambda s: d_uv_shift(s["texels"]),
           "green_flip": lambda s: d_green_flip, "normal_missing": lambda s: d_normal_missing, "blur": lambda s: d_blur(s["radius"]), "gutter_off": lambda s: d_gutter_off,
           "cells_unfilled": lambda s: d_cells_unfilled(s["every"]), "emission_added": lambda s: d_emission_added, "alpha_blend": lambda s: d_alpha_blend,
           "wrong_material": lambda s: d_wrong_material(s["every"]), "texture_missing": lambda s: d_texture_missing, "mr_swapped": lambda s: d_mr_swapped}
DEGRADE_ENV = {"dent": lambda s, env: d_dent(env, s["radius_mm"], s["depth_mm"], s.get("where", "cheek")), "normal_flip": lambda s, env: d_normal_flip(env, s["radius_mm"]), "patch_blur": lambda s, env: d_patch_blur(env, s["radius_mm"], s["texels"]),
               "band_seam": lambda s, env: d_band_seam(env, s["band_mm"], s["move_mm"]), "band_material": lambda s, env: d_band_material(env, s["band_mm"])}


def _extra():
    from tools import relay_fidelity_carrier_extra as X                  # the Phase 4 atlas-cell degraders (eye-side swap, texture-noise patch)
    return X


DEGRADE_ENV["eye_swap"] = lambda s, env: _extra().d_eye_swap(env)
DEGRADE_ENV["patch_noise"] = lambda s, env: _extra().d_patch_noise(env, s["radius_mm"], s["sigma"])


# ================================================================== building and measuring
def build_good(S: CB.SourceSurface, spec, st: CB.Settings, log=print) -> Pack:
    t = C.Timer()
    if spec.get("profile"):                                                      # the feature-weighted family: build, record the floor facts, refuse a positive that fails the floor BEFORE the expensive bake
        car, floor = FWB.build_mesh(S, spec, FWB.load_geometry(FWB.repo_root_of(__file__)))
        if spec.get("polarity") in ("positive", "heldout"):
            FWB.enforce_floor(floor, spec["id"])
    else:
        car = CB.decimate_cluster(S, target_vertices=spec["target"], focus_center=FOCUS_CENTRE, focus_half=FOCUS_HALF, focus_ratio=FOCUS_RATIO, seed=spec["seed"])
    t_dec = t.lap()
    rec = CB.reconstruct(S, car, st)
    p = Pack(rec, S.single_material())
    p.timings = {"decimate_s": t_dec, "reconstruct_s": t.lap()}
    log(f"  {spec['id']}: {car.info['vertices']} vertices {car.info['triangles']} triangles; decimate {t_dec} s, reconstruct {p.timings['reconstruct_s']} s")
    return p


def head_density(mesh: CB.CarrierMesh, half=0.1) -> dict:
    wid, W = mesh.weld()
    m = (np.abs(mesh.P - np.asarray(HEAD_CENTRE)) < half).all(1)
    f = mesh.F[m[mesh.F].all(1)]
    e = np.linalg.norm(mesh.P[f[:, 1]] - mesh.P[f[:, 0]], axis=1)
    return {"unique_vertices": int(W), "triangles": int(len(mesh.F)), "head_box_half_m": half, "head_triangles": int(len(f)), "head_median_edge_m": _num(np.median(e)) if len(e) else None}


def measure_pack(src, ctx, S, path, workdir, *, equivalence):
    """Capture the carrier from every frozen camera and measure it with the CURRENT stack: masked geometry, appearance, the LOCAL-defect keys, then the channels the unlit views cannot see.
    The capture layers and result.json stay in `workdir` (the reader proof re-reads them); run() deletes the layers at the end."""
    t = C.Timer()
    res = C.measure_control(src, ctx, path, workdir)
    agg = C.aggregate(res, ctx.eye_views)
    t_view = t.lap()
    ch = CB.measure_channels(S, path, equivalence=equivalence, n_samples=SAMPLES, seed=SEED_CHANNEL)
    t_ch = t.lap()
    (Path(workdir) / "result.json").write_text(json.dumps(res, sort_keys=True, default=_json_default), encoding="utf-8")
    chm = {"ch." + k: v for k, v in ch.items() if "ch." + k in CH_MAX}
    return {"geometry": res["geometry"], "appearance": res["appearance"], "local_defects": res["local_defects"], "local_agg": C.local_aggregate(res), "glb": res["glb"],
            "agg": {**agg, **chm}, "channels": ch, "_timings": {**res["_timings"], "view_total_s": t_view, "channels_s": t_ch}}


def evidence_digest(ev: dict) -> dict:
    keep = {k: ev[k] for k in ("schema", "evidence_sha256", "would_refuse", "would_refuse_reasons", "strict", "settings", "atlas", "vertex_correspondence", "source", "carrier")}
    keep["bake"] = {g: {k: v for k, v in b.items() if k not in ("gutter",)} | {"gutter_passes": b["gutter"]["passes"], "gutter_coverage": {c: x["coverage_fraction"] for c, x in b["gutter"]["per_channel"].items()}}
                    for g, b in ev["bake"].items()}
    keep["outputs"] = ev["outputs"]
    return keep


# ================================================================== limits: the midpoint rule, generic over both namespaces
def derive_limits(rows, alpha):
    """rows: [{id, polarity, violates, agg}].  Positives only from polarity 'positive' (validation rows take no part).  Returns (limits, inseparable, evidence)."""
    pos = [r for r in rows if r["polarity"] == "positive"]
    neg = [r for r in rows if r["polarity"] == "negative" and not r.get("status")]
    limits, bad, ev = {}, {}, {}
    for k in VIEW_MAX + CH_MAX:
        P = [r["agg"][k] for r in pos if k in r["agg"]]
        N = {r["id"]: r["agg"][k] for r in neg if k in r["violates"] and k in r["agg"]}
        ev[k] = {"worst_positive": max(P) if P else None, "violating_negatives": N}
        if not P:
            limits[k], bad[k] = None, "no positive control measured it"
        elif not N:
            limits[k], bad[k] = None, "no negative control declares it violated"
        elif max(P) < min(N.values()):
            limits[k] = FF._num(max(P) + alpha * (min(N.values()) - max(P)))
        else:
            worst = [i for i, v in N.items() if v <= max(P)]
            limits[k], bad[k] = None, f"inseparable: worst positive {max(P)} >= best violating negative {min(N.values())} ({', '.join(worst)})"
    for k in VIEW_MIN:
        P = [r["agg"][k] for r in pos if k in r["agg"]]
        N = {r["id"]: r["agg"][k] for r in neg if k in r["violates"] and k in r["agg"]}
        ev[k] = {"worst_positive": min(P) if P else None, "violating_negatives": N}
        if not P:
            limits[k], bad[k] = None, "no positive control measured it"
        elif not N:
            limits[k], bad[k] = None, "no negative control declares it violated"
        elif min(P) > max(N.values()):
            limits[k] = FF._num(min(P) - alpha * (min(P) - max(N.values())))
        else:
            worst = [i for i, v in N.items() if v >= min(P)]
            limits[k], bad[k] = None, f"inseparable: worst positive {min(P)} <= best violating negative {max(N.values())} ({', '.join(worst)})"
    return limits, bad, ev


def judge(agg, limits):
    """Metrics that exceed their proposed limit (a None limit judges nothing: UNMEASURED)."""
    fails = []
    for k in VIEW_MAX + CH_MAX:
        lim = limits.get(k)
        if lim is not None and k in agg and agg[k] > lim:
            fails.append({"metric": k, "value": agg[k], "limit": lim})
    for k in VIEW_MIN:
        lim = limits.get(k)
        if lim is not None and k in agg and agg[k] < lim:
            fails.append({"metric": k, "value": agg[k], "limit": lim})
    return fails


def source_copy_blocks(contract: dict) -> dict:
    """The three blocks of the contract's source_copy_integrity class (the class-aware contract keeps them under threshold_classes; an old flat contract keeps them at the top)."""
    cls = (contract.get("threshold_classes") or {}).get(FF.CLASS_SOURCE_COPY) or contract
    return {k: cls[k] for k in FF.CLASS_BLOCKS}


def judge_source_copy(agg, contract):
    """The EXISTING source_copy_integrity limits (the operational-contract proposal), applied unchanged to a control's worst-camera aggregate numbers (a null limit judges nothing here;
    the reader-proof below is the strict, fail-closed judgement)."""
    b = source_copy_blocks(contract)
    th, at = b["thresholds"], b["appearance_thresholds"]
    fails = []
    for k, lim in th["matched_view_max"].items():
        if lim is not None and agg[k] > lim:
            fails.append({"metric": k, "value": agg[k], "limit": lim})
    for src_k, lim_k in (("normal_continuity_p99_deg", "normal_p99_deg_max"), ("material_continuity_mismatch", "material_mismatch_max")):
        if th.get(lim_k) is not None and agg[src_k] > th[lim_k]:
            fails.append({"metric": src_k, "value": agg[src_k], "limit": th[lim_k]})
    for k, lim in at["matched_view_max"].items():
        if lim is not None and k in agg and agg[k] > lim:
            fails.append({"metric": k, "value": agg[k], "limit": lim})
    for k, lim in at["matched_view_min"].items():
        key = "detail_ratio_min" if k == "detail_ratio" else k
        if lim is not None and key in agg and agg[key] < lim:
            fails.append({"metric": key, "value": agg[key], "limit": lim})
    for k, lim in at["global_max"].items():
        if lim is not None and agg[k] > lim:
            fails.append({"metric": k, "value": agg[k], "limit": lim})
    return fails


# ================================================================== the class block: view + local limits from the calibrate rule, channel limits from derive_limits
def phase4_classify(prop, app, ch, rows):
    """PHASE 4: every key still without a numeric limit is classified exactly once (REQUIRED / STRUCTURAL / DIAGNOSTIC with a per-negative coverage proof / OPEN); nothing is deleted or
    given a number.  prop = C.propose_thresholds(...) output, app = the appearance block, ch = {channel key: limit}, rows = measured calibration rows.  Returns (ch with any STRUCTURAL limit
    installed, classification, key_dispositions, structural_check)."""
    # ---- PHASE 4: a STRUCTURAL channel key is judged by its exact rule, never by a calibrated number: the derived midpoint is discarded for it (the evidence of the derivation stays in channel_evidence)
    structural_check = {}
    for skey, sdecl in P4.STRUCTURAL_KEYS.items():
        short = skey[3:] if skey.startswith("ch.") else skey
        if short in ch:
            pos_vals = [r["agg"][skey] for r in rows if r["polarity"] == "positive" and skey in r["agg"]]
            structural_check[skey] = {"positives_all_exactly_zero": bool(pos_vals) and all(v == 0.0 for v in pos_vals), "positives": len(pos_vals), "derived_midpoint_discarded": ch[short]}
            ch[short] = None if structural_check[skey]["positives_all_exactly_zero"] else ch[short]
    # ---- PHASE 4: every key still without a numeric limit is classified exactly once (REQUIRED / STRUCTURAL / DIAGNOSTIC with a per-negative coverage proof / OPEN); nothing is deleted or given a number
    limits_by_key, directions = {}, {}
    for k, v in prop["geometry"]["matched_view_max"].items():
        limits_by_key[k] = v
    limits_by_key["normal_continuity_p99_deg"], limits_by_key["material_continuity_mismatch"] = prop["geometry"]["normal_p99_deg_max"], prop["geometry"]["material_mismatch_max"]
    for sect in ("matched_view_max", "matched_view_min", "global_max"):
        for k, v in app[sect].items():
            limits_by_key[k] = v
            if sect == "matched_view_min":
                directions[k] = "min"
    for sect in ("max", "min"):
        for k, v in prop["local"][sect].items():
            limits_by_key[k] = v
            if sect == "min":
                directions[k] = "min"
    for k, v in ch.items():
        limits_by_key["ch." + k] = v
    declaring = {}
    for r in rows:
        if r["polarity"] == "negative":
            for k in list(r.get("violates") or []) + list(r.get("local_violates") or []):
                declaring.setdefault(k, []).append(r["id"])
    measured = {r["id"]: {**r["agg"], **(r.get("local_agg") or {})} for r in rows}
    classification = KD.classify_open_keys({k: v for k, v in limits_by_key.items() if v != FF.CHANNEL_FACT_LIMIT}, declaring, measured, P4.declaration(), directions)
    key_dispositions = {k: c["disposition"] for k, c in classification.items() if c["class"] == "DIAGNOSTIC"}
    for k, c in classification.items():
        if c["class"] == "STRUCTURAL" and k.startswith("ch.") and structural_check.get(k, {}).get("positives_all_exactly_zero"):
            ch[k[3:]] = KD.STRUCTURAL_ZERO_MISSING
        elif c["class"] == "STRUCTURAL":
            classification[k] = {**c, "class": "OPEN", "reason": "structural rule not proven: a positive control measures a missing sample (or no positive measured it)"}
    return ch, classification, key_dispositions, structural_check


def derive_class(rows, alpha, eye_views, contract, source_glb=None):
    """Everything the class needs.  rows: measured rows with polarity positive|negative (validation rows MUST be removed by the caller).  View + geometry + appearance + LOCAL limits come from
    relay_fidelity_calibrate.propose_thresholds (the same midpoint rule, the same declared-violates logic as source_copy_integrity); channel limits from derive_limits."""
    prop = C.propose_thresholds(rows, alpha, eye_views, geo_metrics=C.GEO_METRICS_CARRIER)
    app = copy.deepcopy(prop["appearance"])
    fills = dict(prop["structural_fills"])
    # the two metrics a new atlas makes structurally INAPPLICABLE are declared NOT_APPLICABLE with a HASHED reason (no permissive numeric fill); both stay REQUIRED numeric limits for
    # source_copy_integrity.  Whatever the control rows produced for them is discarded.
    na = {}
    for k, sect in APP.NA_SECTION.items():
        app[sect].pop(k, None)
        fills.pop(k, None)
        na[k] = APP.na_entry(INAPPLICABLE[k])
    app["not_applicable"] = na
    # emissive_loss_fraction: a source that emits nothing makes the metric identically zero; that is a SOURCE FACT derived from the source bytes (re-derived by the reader), not a calibrated 0.0
    emissive_fact = None
    if source_glb is not None:
        fact = APP.derive_zero_emission_fact(source_glb)
        if APP.fact_holds(fact):
            emissive_fact = fact
            app["source_facts"] = {APP.FACT_ZERO_EMISSION: fact}
            app["matched_view_max"].pop("emissive_loss_fraction", None)
            fills.pop("emissive_loss_fraction", None)
    if app.get("max_mask_area_fraction") is None:
        app["max_mask_area_fraction"] = ((contract.get("threshold_classes") or {}).get(FF.CLASS_SOURCE_COPY) or contract)["appearance_thresholds"].get("max_mask_area_fraction")
    ch_lim, ch_bad, ch_ev = derive_limits(rows, alpha)
    ch = {k[3:]: v for k, v in ch_lim.items() if k.startswith("ch.")}
    if emissive_fact is not None:
        ch["emissive_loss_fraction"] = FF.CHANNEL_FACT_LIMIT              # judged by the bound source fact, never by a number
    inseparable = {"geometry": prop["geometry_inseparable"], "appearance": {k: v for k, v in prop["appearance_inseparable"].items() if k not in fills},
                   "local_defects": prop["local_inseparable"], "channels": {k[3:]: v for k, v in ch_bad.items() if k.startswith("ch.")}}
    ch, classification, key_dispositions, structural_check = phase4_classify(prop, app, ch, rows)
    proposal = {"geometry": prop["geometry"], "appearance": app, "local": prop["local"], KD.BLOCK: key_dispositions}
    blocks = {"thresholds": {"matched_view_max": prop["geometry"]["matched_view_max"], "normal_p99_deg_max": prop["geometry"]["normal_p99_deg_max"],
                             "material_mismatch_max": prop["geometry"]["material_mismatch_max"]},
              "appearance_thresholds": app, "local_defect_thresholds": prop["local"]}
    if key_dispositions:
        blocks[KD.BLOCK] = key_dispositions
    return {"proposal": proposal, "blocks": blocks, "channel_limits": ch, "channel_evidence": {k[3:]: v for k, v in ch_ev.items() if k.startswith("ch.")}, "inseparable": inseparable,
            "structural_fills": fills, "rule": prop["rule"], "local_rule": prop["local_rule"], "appearance_controls_sha256": prop["appearance_controls_sha256"],
            "local_controls_sha256": prop["local_controls_sha256"], "classification": classification, "key_dispositions": key_dispositions, "structural_check": structural_check,
            "open_keys": sorted(k for k, c in classification.items() if c["class"] == "OPEN")}


def channel_fails(agg, ch_limits):
    """Channel metrics (measure_channels) above their proposed limit; a null limit judges nothing (the reader does not see channels: they are outside the three hashed blocks)."""
    fails = [{"metric": "ch." + k, "value": agg["ch." + k], "limit": v} for k, v in ch_limits.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and ("ch." + k) in agg and agg["ch." + k] > v]
    fails += [{"metric": "ch." + k, "value": agg["ch." + k], "limit": v} for k, v in ch_limits.items() if v == KD.STRUCTURAL_ZERO_MISSING and ("ch." + k) in agg and agg["ch." + k] > 0.0]       # exact zero rule
    return fails


def threshold_class_block(derived, alpha, contract) -> dict:
    """The class in the contract: the three hashed blocks the reader consumes, plus (outside the hash) the channel limits and the evidence of what is open."""
    return {"purpose": ("limits for a RETOPOLOGISED, RE-BAKED CARRIER of the approved Meshy source (new topology, new UV atlas, baked textures, transferred normals).  Derived from DECLARED GOOD carriers "
                        "(positive) vs DECLARED DEGRADED carriers (negative) by the midpoint rule; a held-out good carrier takes no part.  NOT a source copy: source_copy_integrity is a separate class "
                        "and is untouched.  A null limit is an INSEPARABLE / undeclared metric and fails closed."),
            **derived["blocks"],
            "channel_thresholds": {"max": derived["channel_limits"]},
            "channel_measured_by": "factory.qa.face_carrier_bake.measure_channels (200,000 area-weighted carrier samples, seed 7); the limits are IN the hashed class and the receipt reader "
                                   "recomputes the channel verdict from evidence.channels (face_fidelity.channel_evidence_problems); a null limit is OPEN and the reader reports UNMEASURED",
            "alpha": alpha, "status": "PROPOSED_NOT_FROZEN", "derived_from": "declared GOOD carriers (positive) vs declared DEGRADED carriers (negative), midpoint rule; held-out good carrier excluded",
            "inapplicable_metrics": INAPPLICABLE, "structural_fills": derived["structural_fills"], "inseparable_or_undeclared": derived["inseparable"],
            "source_copy_integrity": "UNCHANGED (docs/afgen/relay-baseline/operational-contract-proposal.json)"}


# ================================================================== the run
def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def families(problems: dict) -> list:
    return [f for f, k in (("geometry", "geometry_problems"), ("appearance", "appearance_problems"), ("local_defects", "local_problems")) if problems.get(k)]


def verdict_row(per_mode: dict, ch_fails: list) -> dict:
    """as_proposed: the reader with the limits exactly as proposed (a null limit fails closed).  open_keys_disabled: the same with each null replaced by an unreachable value so the limits that
    DO exist are judged on their own.  The channel verdict (measure_channels) is judged separately: the reader cannot see channels."""
    out = {}
    for mode, pr in per_mode.items():
        fam = families(pr)
        if mode == "inseparable_metrics_disabled":
            fam = fam + (["channels"] if ch_fails else [])
        out[mode] = {"verdict": "FAIL" if fam else "PASS", "failing_families": fam,
                     "problems": {"geometry": pr["geometry_problems"][:6], "appearance": pr["appearance_problems"][:6], "local_defects": pr["local_problems"][:6]}}
    return out


class Heartbeat:
    """A line to the log every `every_s` seconds with the current phase and n/N, so a silent minute is never a hung process."""

    def __init__(self, log, every_s):
        import threading
        self.log, self.every, self.state, self._stop = log, every_s, {"phase": "start", "n": 0, "N": 0}, threading.Event()
        self.t0 = time.time()
        self.budget = None
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def set(self, **kw):
        self.state.update(kw)

    def _run(self):
        while not self._stop.wait(self.every):
            s = self.state
            self.log(f"[heartbeat] {int(time.time() - self.t0)} s elapsed; phase={s['phase']}; {s['n']}/{s['N']} controls ({100.0 * s['n'] / max(s['N'], 1):.0f} %)" + (f"; {self.budget.heartbeat_line()}" if self.budget is not None else ""))

    def stop(self):
        self._stop.set()


def numeric_proof(rows, proposal) -> dict:
    """Judge every row from its CHECKPOINTED NUMBERS with the same recomputation functions the reader uses (geometry loop of face_records.fidelity_receipt_problems, face_appearance.threshold_failures,
    face_local_defects.threshold_failures).  No layer file is needed; the layer-re-hashing reader proof (relay_fidelity_calibrate.reader_proof) is run only for a named subset (--proof-ids).
    Two modes as in the calibration: as_proposed (a null limit fails closed) and inseparable_metrics_disabled."""
    g = proposal["geometry"]
    tg = {"matched_view_max": g["matched_view_max"], "normal_p99_deg_max": g["normal_p99_deg_max"], "material_mismatch_max": g["material_mismatch_max"]}
    ta, tl = proposal["appearance"], proposal["local"]
    diag = KD.diagnostic_keys({KD.BLOCK: proposal.get(KD.BLOCK) or {}, **({"thresholds": tg, "appearance_thresholds": ta, "local_defect_thresholds": tl})}) if proposal.get(KD.BLOCK) else frozenset()
    modes = {"as_proposed": (tg, ta, tl)}
    dg, da = C.disabled_copy(tg, ta, [], [])
    modes["inseparable_metrics_disabled"] = (dg, da, C.disabled_local(tl))
    per = {}
    for r in rows:
        for mode, (mg, ma, ml) in modes.items():
            dk = diag if mode == "as_proposed" else frozenset()
            gp = C.geometry_reader_problems({"thresholds": mg}, r["geometry"]["cameras"], {"normal": r["geometry"]["normal_continuity_p99_deg"], "material": r["geometry"]["material_continuity_mismatch"]}, dk)
            ap = APP.threshold_failures({"cameras": r["appearance"]["cameras"], "global": r["appearance"]["global"]}, ma, dk)
            ld = r.get("local_defects")
            lp = FLD.threshold_failures(ld, ml, dk) if isinstance(ld, dict) and "cameras" in ld else ["local defects UNMEASURED at measurement"]
            per.setdefault(r["id"], {})[mode] = {"geometry_problems": gp, "appearance_problems": ap, "local_problems": lp}
    return {"per_control": per, "modes": {m: {"geometry_thresholds": C.canon(t[0]), "appearance_thresholds": C.canon(t[1]), "local_defect_thresholds": C.canon(t[2])} for m, t in modes.items()},
            "open_geometry": [k for k, v in tg["matched_view_max"].items() if v is None], "open_appearance": [f"{s}.{k}" for s in ("matched_view_max", "matched_view_min", "global_max") for k, v in ta[s].items() if v is None],
            "open_local": [f"max.{k}" for k, v in tl["max"].items() if v is None] + [f"min.{k}" for k, v in tl["min"].items() if v is None], "kind": "numeric (checkpointed numbers)"}


def cache_key(*parts) -> str:
    return C.canon([list(parts), {"face_fidelity": FF.TOOL_VERSION, "face_appearance": APP.TOOL_VERSION, "face_local_defects": FLD.TOOL_VERSION, "calibrate": C.TOOL_VERSION, "carrier_control": TOOL_VERSION}])[:32]


SPEC_META = ("id", "polarity", "kind", "description", "violates", "local_violates", "local_declared")


def spec_params(spec) -> dict:
    return {k: v for k, v in spec.items() if k not in SPEC_META}


def built_key(cid, spec, good_sha, ctx) -> str:
    """Content key of a BUILT carrier.  A degraded carrier is a copy of the good base, so the base's sha256 is part of its key: a carrier built from an earlier base can never satisfy a later one."""
    params = spec_params(spec)
    if spec["kind"] in DEGRADE or spec["kind"] in DEGRADE_ENV:
        params["_base_sha"] = good_sha
    return cache_key("built", cid, params, C.canon(ctx.cams))


def reuse_ok(pr, spec, good_sha) -> bool:
    """A carrier of a previous run is reusable only if it was built from the SAME declared parameters (and, if degraded, from the SAME base bytes)."""
    con = (pr or {}).get("construction") or {}
    if con.get("spec") != spec_params(spec):
        return False
    if spec["kind"] in DEGRADE or spec["kind"] in DEGRADE_ENV:
        return con.get("base_sha") == good_sha and good_sha is not None
    return True


CHECKPOINT_FIELDS = ("glb_sha256", "glb_bytes", "glb", "geometry", "appearance", "local_defects", "agg", "local_agg", "channels", "density", "construction", "evidence", "_timings", "glb_reused_from_previous_run")


def import_checkpoints(src_dir, cache_dir, ctx, prev, log):
    """Copy the numeric evidence of every finished control of an earlier (killed) run into the content-addressed cache: nothing is re-measured, no layer file is read or moved."""
    n = 0
    base = Path(src_dir) / CAL / LABEL
    for rf in sorted(base.glob("*/row.json")):
        r = json.loads(rf.read_text("utf-8"))
        if r.get("_source_sha") != ctx.source_sha or not r.get("glb_sha256"):
            continue
        row = {k: r[k] for k in CHECKPOINT_FIELDS if k in r}
        key = cache_key("measured", r["glb_sha256"], C.canon(ctx.cams))
        (cache_dir / f"{key}.json").write_text(json.dumps(row, sort_keys=True, default=_json_default), encoding="utf-8")
        if r["id"] not in ("G01_good_50k_seed1",):
            built_key = cache_key("built", r["id"], r.get("construction", {}).get("spec"), C.canon(ctx.cams))
            (cache_dir / f"b-{built_key}.json").write_text(json.dumps({"glb_sha256": r["glb_sha256"]}), encoding="utf-8")
        n += 1
    log(f"imported {n} checkpointed controls into the cache {cache_dir}")
    return n


# (estimate_s, hard_max_s) per unit.  build_carrier: MEASURED 431 s for one 50k reconstruction (CARRIER-CONTROL.md, operations); measure_carrier: 60-90 s measured; the hard maxima are declared, not measured.
UNIT_DEFAULTS = {"source_capture": (240.0, 600.0), "build_carrier": (430.0, 900.0), "measure_carrier": (90.0, 300.0), "interface_reference": (600.0, 1500.0), "finalize": (60.0, 300.0)}
ID_ALIASES = {"X01_probe_40k_seed3_out_of_range": "V01_good_40k_seed3_heldout"}      # the same carrier bytes under its earlier name (cached rows are found by this)
CIRCUIT_CLASS = "optimized_carrier"
DEFAULT_MISSION = "relay-v1"


def tool_versions() -> dict:
    return {"tool": f"{TOOL_NAME}/{TOOL_VERSION}", "carrier_bake": f"{CB.TOOL_NAME}/{CB.TOOL_VERSION}", "face_fidelity": FF.TOOL_VERSION, "face_appearance": APP.TOOL_VERSION,
            "face_local_defects": FLD.TOOL_VERSION, "face_local_residual": f"{LR.TOOL_NAME}/{LR.TOOL_VERSION}", "calibrate": C.TOOL_VERSION, "guard": G.GUARD_VERSION}


def control_set_sha256() -> str:
    """The declared control table (ids, polarities, kinds, parameters, declared `violates`) without a context: a change to any control starts a separate circuit history."""
    return C.canon({"controls": control_table(None, None), "quality_floor_sha256": quality_floor_sha256(),
                    "featureweighted_declaration_sha256": FWB.declaration(FWB.repo_root_of(__file__))["declaration_sha256"]})


COARSE_BUILD = (900.0, 2400.0)           # (estimate_s, hard_max_s) of a COARSER negative's reconstruction: huge chords sit far from the source, so the bake's ring search is slow (a 13k-vertex carrier exceeded the 900 s unit: measured, then declared)


def build_hard_max(spec) -> float:
    return COARSE_BUILD[1] if spec.get("kind") == "coarser" else UNIT_DEFAULTS["build_carrier"][1]


def build_est_floor(spec) -> float:
    return COARSE_BUILD[0] if spec.get("kind") == "coarser" else 0.0


def locate_good_glb(row, out, good_sha):
    """The base positive's GLB for the band / cheek selections when the base itself was a cache hit: the file its row names under --out-dir, accepted only if its bytes are the cached sha256."""
    p = Path(out) / str(row.get("glb") or "")
    return p if p.is_file() and C.sha_file(p) == good_sha else None


def heldout_guard(rows, a, ctx, contract, log=print) -> str:
    """Refuse to build or measure a held-out carrier unless the limits re-derived NOW from the measured positives and negatives hash to --expect-limits-sha256 (the frozen hash)."""
    exp = getattr(a, "expect_limits_sha256", None)
    if not exp:
        raise FF.FidelityRefused("the held-out positive is measured only against FROZEN limits: pass --expect-limits-sha256 <frozen hash> (nothing is built or measured without it)")
    calib = [r for r in rows if "agg" in r and r.get("polarity") in ("positive", "negative")]
    if not any(r["polarity"] == "positive" for r in calib) or not any(r["polarity"] == "negative" for r in calib):
        raise FF.FidelityRefused("the held-out positive needs the derivation positives and negatives measured (cached) first")
    enforce_floor(calib)
    derived = derive_class(calib, a.alpha, ctx.eye_views, contract, source_glb=a.source)
    got = C.canon([derived["blocks"], derived["channel_limits"]])
    if got != exp:
        raise FF.FidelityRefused(f"the limits derived now ({got}) are not the frozen limits ({exp}): the held-out positive is not measured")
    log(f"[held-out] frozen limits re-derived identically ({got[:12]}); measuring the held-out positive")
    return got


def circuit_for(a, clock=time.time):
    mission = getattr(a, "mission", None) or DEFAULT_MISSION
    cdir = getattr(a, "circuit_dir", None) or (Path(a.repo_root) / "builds" / "_work" / mission / "fidelity-circuit")
    return G.Circuit(cdir, G.history_key(mission, CIRCUIT_CLASS, control_set_sha256(), tool_versions()), clock=clock)


def circuit_dependency_hash(a) -> str:
    qa = Path(a.repo_root) / "tests" / "unit" / "qa"
    tests = sorted(qa.glob("test_relay_fidelity_*.py")) + sorted(qa.glob("test_face_carrier_bake.py"))
    return G.dependency_hash(tests, control_set_sha256(), C.sha_file(a.registration), C.sha_file(a.source))


# ================================================================== bounded units (child processes with a real timeout; see tools.relay_fidelity_guard.run_bounded)
CLEANUP_S = 20.0                                                          # declared allowance for the parent to see the kill and tidy up, added to the remaining budget
_UNITS_MOD = "tools.relay_fidelity_carrier_control"
UNIT_FNS = {"source": f"{_UNITS_MOD}:unit_source_capture", "build": f"{_UNITS_MOD}:unit_build", "measure": f"{_UNITS_MOD}:unit_measure", "interface": f"{_UNITS_MOD}:unit_interface"}
ISOLATION_PYTHONPATH: list = []                                           # extra import roots for the child (tests)


def _plain(o):
    """JSON round-trip with numpy support: what a child returns is exactly what a cache hit reads back."""
    return json.loads(json.dumps(o, sort_keys=True, default=_json_default))


def _pickle_atomic(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _pickle_load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _dump_pack(pack: "Pack", path) -> None:
    _pickle_atomic(path, {"mesh": pack.mesh, "maps": pack.maps, "cover": pack.cover, "evidence": pack.evidence, "mat": pack.mat, "material_patch": pack.material_patch,
                          "size": pack.size, "group_names": pack.group_names, "timings": getattr(pack, "timings", {})})


def _load_pack(path) -> "Pack":
    d = _pickle_load(path)
    p = Pack.__new__(Pack)
    p.mesh, p.maps, p.cover, p.evidence, p.mat = d["mesh"], d["maps"], d["cover"], d["evidence"], d["mat"]
    p.material_patch, p.size, p.group_names, p.timings, p.note = d["material_patch"], d["size"], d["group_names"], d["timings"], None
    return p


def unit_source_capture(args, ck):
    """CHILD: masks + the frozen source captures.  The Source object is handed back by an atomic pickle (the plain data of the Ctx and the capture manifest)."""
    ctx, built, prop = C.real_context(args["repo_root"], args["source"], args["interface"], args["topology"], args["registration"], args["contract"], cache_dir=args["out"],
                                      log=lambda m: print(m, flush=True))
    ck("context_ready", {"source_sha256": ctx.source_sha})
    src = C.Source(ctx, args["repo_root"], args["out"])
    ck("source_captured", {"geo_s": src.geo_s, "app_s": src.app_s})
    _pickle_atomic(args["src_pickle"], src)
    ck("source_pickled")
    return _plain({"built": {"definition": {"definition_sha256": built["definition"]["definition_sha256"]}, "sha256": built["sha256"]}, "prop": prop, "geo_s": src.geo_s, "app_s": src.app_s})


def unit_build(args, ck):
    """CHILD: build (good / coarser: reconstruct from the source; any degradation: apply it to the pickled GOOD pack), emit the GLB, optionally pickle the pack.  A declared refusal is a RESULT."""
    kind, spec = args["kind"], args["spec"]
    log = lambda m: print(m, flush=True)                      # noqa: E731
    try:
        if kind in ("good", "coarser"):
            S = CB.SourceSurface.from_glb(args["source"])
            ck("surface_loaded")
            st = CB.Settings(max_distance=MAX_DISTANCE, atlas_size=4096, normal_mode="stored")
            if kind == "coarser":
                st = CB.Settings(**{**st.__dict__, "strict": False})
            pack = build_good(S, spec, st, log)
        else:
            good = _load_pack(args["good_pack_path"])
            ck("good_pack_loaded")
            if kind in DEGRADE_ENV:
                if not args.get("good_glb"):
                    raise FF.FidelityRefused("the good carrier's GLB is not available for the band / cheek selection: run the base positive first")
                env = Env(_pickle_load(args["src_pickle"]).ctx, args["good_glb"])
                pack = DEGRADE_ENV[kind](spec, env)(good.clone())
            else:
                pack = DEGRADE[kind](spec)(good.clone())
        ck("built")
        sha = pack.emit(args["glb_path"], {"synthetic_control": True, "calibration": True, "control_id": args["cid"], "label": f"{LABEL}/{CAL}", "not_a_relay_candidate": True})
        ck("emitted", {"glb_sha256": sha})
        if args.get("pack_path"):
            _dump_pack(pack, args["pack_path"])
            ck("pack_pickled")
        info = pack.mesh.info
        return _plain({"refused": None, "glb_sha256": sha, "density": head_density(pack.mesh), "note": pack.note, "evidence": evidence_digest(pack.evidence),
                       "construction_method": info.get("method") or (info.get("reconstruct") and "degraded copy of "+GOOD_BASE_ID), "floor": info.get("floor")})
    except (CB.CarrierBakeRefused, FF.FidelityRefused) as exc:
        return {"refused": str(exc)}


def unit_measure(args, ck):
    """CHILD: capture the carrier from every frozen camera and measure it (the pickled Source supplies the frozen source captures and the Ctx)."""
    src = _pickle_load(args["src_pickle"])
    ck("source_loaded")
    S = CB.SourceSurface.from_glb(args["source"])
    ck("surface_loaded")
    meas = measure_pack(src, src.ctx, S, args["glb_path"], args["workdir"], equivalence=args["equivalence"])
    return _plain(meas)


def unit_interface(args, ck):
    """CHILD: the labelled REFERENCE reconstruction + measurement of the real interface (inputs by pickle: derived limits, contract, source-copy blocks)."""
    src = _pickle_load(args["src_pickle"])
    inp = _pickle_load(args["inputs_pickle"])
    S = CB.SourceSurface.from_glb(args["source"])
    ck("inputs_loaded")
    a = types.SimpleNamespace(registration=args["registration"], interface=args["interface"])
    st = CB.Settings(max_distance=MAX_DISTANCE, atlas_size=4096, normal_mode="stored")
    ref = interface_reference(a, src.ctx, src, S, st, Path(args["out"]), inp["derived"], inp["contract"], inp["equivalence"], src_blocks=inp["src_blocks"], log=lambda m: print(m, flush=True))
    return _plain(ref)


class RemotePack:
    """What a bounded build hands back: the digest fields the row needs.  The pack itself stays in the child (or in its pickle)."""

    def __init__(self, res: dict, glb_path):
        self.sha, self.glb = res["glb_sha256"], glb_path
        self.density, self.evidence_digest, self.note = res["density"], res["evidence"], res["note"]
        self.mesh = types.SimpleNamespace(info={"method": res["construction_method"], "floor": res.get("floor")})

    def emit(self, path, extras) -> str:                            # already emitted by the child
        return self.sha


def pack_density(pack) -> dict:
    return pack.density if isinstance(pack, RemotePack) else head_density(pack.mesh)


def pack_evidence(pack) -> dict:
    return pack.evidence_digest if isinstance(pack, RemotePack) else evidence_digest(pack.evidence)


class UnitRunner:
    """Runs the expensive non-interruptible units in bounded child processes (a hung numpy / PIL call is killed at min(hard max, remaining + cleanup)).  Disabled -> callers run in-process."""

    def __init__(self, a, out, budget, log):
        self.enabled = bool(getattr(a, "isolate_units", False))
        self.a, self.out, self.budget, self.log = a, Path(out), budget, log
        self.dir = self.out / "_units"
        self.cleanup_s = float(getattr(a, "unit_cleanup_s", None) or CLEANUP_S)
        self.src_pickle = self.dir / "source.pkl"
        self.good_pack_path = self.dir / "good-pack.pkl"

    def set_good(self, g01_spec, source_sha):
        """The pickled GOOD pack is content-addressed (the base positive's parameters + source + tool versions): a stale or foreign pack can never be applied."""
        params = {k: v for k, v in g01_spec.items() if k in ("id", "kind", "target", "seed", "profile")}
        self.g01 = g01_spec
        self.good_pack_path = self.dir / f"good-pack-{cache_key('goodpack', params, source_sha)}.pkl"

    def ensure_good(self, env, hard_max_s, est_s):
        """A degradation needs the pickled base pack; when the base itself was a cache hit, rebuild it in a bounded child (a budgeted unit of its own)."""
        if self.good_pack_path.is_file():
            return
        self.budget.begin("rebuild_good_pack", est_s, hard_max_s)
        self.build(self.g01["id"], self.g01, self.dir / "good-base-rebuild.glb", env, hard_max_s)
        self.budget.end()
        if getattr(env, "good_glb", None) is None and (self.dir / "good-base-rebuild.glb").is_file():
            env.good_glb = self.dir / "good-base-rebuild.glb"                      # the band / cheek selections read the base GLB

    def run(self, unit, key, args, hard_max_s):
        allowance = self.budget.unit_allowance(hard_max_s, self.cleanup_s)
        self.log(f"[unit] {unit}: child process, real timeout {allowance} s (min(hard max {hard_max_s} s, remaining + cleanup {self.cleanup_s} s))")
        try:
            r = G.run_bounded(unit, UNIT_FNS[key], args, allowance, self.dir / f"{unit.replace(':', '_')}.ckpt.json", cleanup_s=self.cleanup_s, pythonpath=ISOLATION_PYTHONPATH)
        except G.TimeBudgetExceeded as exc:
            self.budget.record_exceeded({**exc.record, "hard_max_s": hard_max_s})
            self.log(f"[unit] TIME_BUDGET_EXCEEDED: {unit} killed after {exc.record['elapsed_s']} s (allowance {exc.record['allowance_s']} s); completed checkpoints retained: {exc.record['completed_phases']}")
            raise
        except G.UnitFailed as exc:
            self.log(f"[unit] {unit} FAILED in its child process: {exc.record.get('error')} (log {exc.record['log_path']})")
            raise                                                      # a crashed unit is never a declared BUILD_REFUSED
        return r["result"]

    def source_capture(self, a, hard_max_s):
        r = self.run("source_capture", "source", {"repo_root": str(a.repo_root), "source": str(a.source), "interface": str(a.interface), "topology": str(a.topology),
                                                 "registration": str(a.registration), "contract": str(a.contract), "out": str(self.out), "src_pickle": str(self.src_pickle)}, hard_max_s)
        return _pickle_load(self.src_pickle), r

    def build(self, cid, spec, glb_path, env, hard_max_s, *, ensure_good=None):
        args = {"cid": cid, "kind": spec["kind"], "spec": _plain(spec), "source": str(self.a.source), "glb_path": str(glb_path), "src_pickle": str(self.src_pickle),
                "good_pack_path": str(self.good_pack_path), "good_glb": str(env.good_glb) if getattr(env, "good_glb", None) else None,
                "pack_path": str(self.good_pack_path) if cid == GOOD_BASE_ID else None}
        res = self.run(f"build:{cid}", "build", args, hard_max_s)
        if res.get("refused"):
            raise FF.FidelityRefused(res["refused"])
        return RemotePack(res, glb_path)

    def measure(self, cid, glb_path, workdir, equivalence, hard_max_s):
        return self.run(f"measure:{cid}", "measure", {"cid": cid, "source": str(self.a.source), "glb_path": str(glb_path), "workdir": str(workdir), "src_pickle": str(self.src_pickle),
                                                      "equivalence": _plain(equivalence)}, hard_max_s)

    def interface(self, derived, contract, equivalence, src_blocks, hard_max_s):
        inputs = self.dir / "interface-inputs.pkl"
        _pickle_atomic(inputs, {"derived": derived, "contract": contract, "equivalence": equivalence, "src_blocks": src_blocks})
        return self.run("interface_reference", "interface", {"source": str(self.a.source), "src_pickle": str(self.src_pickle), "inputs_pickle": str(inputs), "registration": str(self.a.registration),
                                                             "interface": str(self.a.interface), "out": str(self.out)}, hard_max_s)


def _timeout_ledger(a, exc, out, cdir, cache_dir, budget, circuit, dep_hash, log) -> dict:
    """TIME_BUDGET_EXCEEDED: a PARTIAL ledger flagged INCOMPLETE_DIAGNOSTIC.  Completed controls stay as their durable checkpoints; nothing is derived and the contract is never written."""
    rec = exc.record
    completed = sorted(p.parent.name for p in Path(cdir).glob("*/row.json"))
    cstate = circuit.record_run(complete=False, sig=None, dep_hash=dep_hash, out_dir=str(out), ledger_sha256=None, measured=len(completed))
    ledger = {"schema": LEDGER_SCHEMA, "status": "INCOMPLETE_DIAGNOSTIC", "reason": "TIME_BUDGET_EXCEEDED", "missing_controls": [], "contract_written": False,
              "time_budget_exceeded": {k: rec.get(k) for k in ("unit", "allowance_s", "hard_max_s", "cleanup_allowance_s", "elapsed_s", "kill_method", "completed_phases", "checkpoints", "checkpoint_path", "log_path")},
              "completed_controls_retained": completed, "cache_checkpoint_files_retained": len(list(Path(cache_dir).glob("*.json"))),
              "circuit_breaker": {"tripped": cstate["tripped"], "runs": cstate["runs"], "history": str(circuit.path), "key": circuit.key, "dependency_hash": dep_hash,
                                  "note": "an incomplete run is recorded but carries no signature and never counts toward the trip"},
              "tool": {"name": TOOL_NAME, "version": TOOL_VERSION, "guard": G.GUARD_VERSION}, "labels": [LABEL, CAL, "not a Relay candidate", "not an approval", "INCOMPLETE_DIAGNOSTIC"],
              "timings": {"wall_s": round(budget.elapsed(), 1), "budget": budget.declaration()}}
    ledger["ledger_sha256"] = C.canon({k: v for k, v in ledger.items() if k not in ("timings",)})
    if getattr(a, "ledger", None):
        Path(a.ledger).write_text(json.dumps(ledger, sort_keys=True, indent=1, default=_json_default) + "\n", encoding="utf-8")
    log("INCOMPLETE: TIME_BUDGET_EXCEEDED; partial ledger flagged INCOMPLETE_DIAGNOSTIC (exit 3); the contract proposal was NOT written")
    return ledger


def run(a, log=print, clock=time.time) -> dict:
    T = C.Timer()
    t_start = clock()
    out = Path(a.out_dir).resolve()
    if any(p.lower() == "builds" for p in out.parts):
        raise FF.FidelityRefused("scratch output may not be written under a builds directory")
    cdir = out / CAL / LABEL
    cdir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(a.cache_dir).resolve() if a.cache_dir else out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    # the persistent circuit breaker (history OUTSIDE --out-dir); a bare --override-circuit refuses
    circuit = circuit_for(a, clock)
    dep_hash = circuit_dependency_hash(a)
    try:
        circuit.precheck(override=bool(a.override_circuit), diagnosis_path=getattr(a, "lead_diagnosis", None), dep_hash=dep_hash)
    except G.GuardRefused as exc:
        raise FF.FidelityRefused(str(exc))
    budget = G.WallBudget(a.budget_s, clock=clock)
    hb = Heartbeat(log, a.heartbeat_s)
    hb.budget = budget
    try:
        return _run(a, log, T, t_start, out, cdir, cache_dir, only, hb, budget=budget, circuit=circuit, dep_hash=dep_hash)
    except G.TimeBudgetExceeded as exc:
        return _timeout_ledger(a, exc, out, cdir, cache_dir, budget, circuit, dep_hash, log)
    finally:
        hb.stop()


def _run(a, log, T, t_start, out, cdir, cache_dir, only, hb, *, budget, circuit, dep_hash) -> dict:
    hb.set(phase="source capture + masks")
    try:
        budget.begin("source_capture", *UNIT_DEFAULTS["source_capture"])
    except G.BudgetExhausted as exc:
        raise FF.FidelityRefused(f"wall budget exhausted before the first unit: {exc}")
    log(f"[budget] {budget.heartbeat_line()}")
    runner = UnitRunner(a, out, budget, log)
    if runner.enabled:
        src, sres = runner.source_capture(a, UNIT_DEFAULTS["source_capture"][1])
        ctx, built, prop = src.ctx, sres["built"], sres["prop"]
    else:
        ctx, built, prop = C.real_context(a.repo_root, a.source, a.interface, a.topology, a.registration, a.contract, cache_dir=out)
        src = C.Source(ctx, a.repo_root, out)
    budget.end()
    log(f"source captured: geometry {src.geo_s} s, appearance {src.app_s} s")
    contract = prop
    st = CB.Settings(max_distance=MAX_DISTANCE, atlas_size=4096, normal_mode="stored")
    env = Env(ctx)
    table = control_table(ctx, env)
    if runner.enabled:
        runner.set_good(next(sp for sp in table if sp["id"] == GOOD_BASE_ID), ctx.source_sha)
    equivalence = ctx.equivalence
    prev = {}
    if a.prev_ledger and Path(a.prev_ledger).is_file():
        prev = {r["id"]: r for r in json.loads(Path(a.prev_ledger).read_text("utf-8")).get("controls", [])}
    reuse = Path(a.reuse_dir) if a.reuse_dir else None
    for d in (a.import_checkpoints or []):
        import_checkpoints(d, cache_dir, ctx, prev, log)
    keep_ids = set((a.keep_layers_ids or "").split(",")) - {""}
    S, good_pack, good_sha = None, None, None

    def surface():
        nonlocal S
        if S is None:
            t = C.Timer()
            S = CB.SourceSurface.from_glb(a.source)
            log(f"source surface + grid: {t.lap()} s")
        return S

    def get_good_pack():
        nonlocal good_pack
        if good_pack is None:
            hb.set(phase="rebuilding the good carrier (needed by a degradation not in the cache)")
            good_pack = build_good(surface(), next(s for s in table if s["id"] == GOOD_BASE_ID), st, log)
        return good_pack

    runnable = [s for s in table if not s.get("status") and (not only or s["id"] in only)]
    hb.set(N=len(runnable), n=0)
    rows, missing, n_done = [], [], 0
    est = {"build_carrier": UNIT_DEFAULTS["build_carrier"][0], "measure_carrier": UNIT_DEFAULTS["measure_carrier"][0]}
    for spec in sorted(table, key=lambda sp: sp.get("polarity") == "heldout"):             # the held-out positive is always processed LAST (stable sort)
        cid = spec["id"]
        if only and cid not in only:
            continue
        row = {k: spec[k] for k in ("id", "polarity", "kind", "description", "violates", "local_violates", "local_declared")}
        if spec.get("status"):
            row.update(status=spec["status"], reason=spec["reason"])
            rows.append(row)
            continue
        d = cdir / cid
        pr = prev.get(cid) or prev.get(ID_ALIASES.get(cid, "")) or {}
        glb_path, sha, hit = None, None, None
        # 1. the content-addressed cache: a carrier whose sha256 is known and whose camera set / tool versions match is NOT re-measured
        if reuse is not None and pr.get("glb") and (reuse / pr["glb"]).is_file() and spec["kind"] not in tuple(DEGRADE_ENV) and reuse_ok(pr, spec, good_sha):
            if C.sha_file(reuse / pr["glb"]) == pr.get("glb_sha256"):
                glb_path, sha = reuse / pr["glb"], pr["glb_sha256"]
        if sha is None and (spec["kind"] not in DEGRADE_ENV or good_sha):
            bk = cache_dir / f"b-{built_key(cid, spec, good_sha, ctx)}.json"
            if bk.is_file():
                sha = json.loads(bk.read_text("utf-8"))["glb_sha256"]
        if sha is not None:
            ck = cache_dir / f"{cache_key('measured', sha, C.canon(ctx.cams))}.json"
            if ck.is_file():
                hit = json.loads(ck.read_text("utf-8"))
        if hit is not None:
            row.update(hit)
            row["cache_hit"] = True
            if cid == GOOD_BASE_ID:
                good_sha = row["glb_sha256"]
                env.good_glb = glb_path if glb_path is not None else locate_good_glb(row, out, good_sha)
            rows.append(row)
            n_done += 1
            hb.set(n=n_done, phase=f"cache hit {cid}")
            log(f"[{cid}] cache hit (no measurement)")
            continue
        if spec.get("polarity") == "heldout":                  # NEVER build or measure the held-out positive unless the derivation it is judged by is frozen, hashed and re-derived identically
            heldout_guard(rows, a, ctx, contract, log)
        # wall budget: a control is two units (build, measure); refuse to START it unless both estimates fit, so no carrier is built that cannot be measured
        need = (0.0 if glb_path is not None else est["build_carrier"]) + est["measure_carrier"]
        if not budget.fits(need):
            budget.refuse(cid, need, (0.0 if glb_path is not None else UNIT_DEFAULTS["build_carrier"][1]) + UNIT_DEFAULTS["measure_carrier"][1])
            missing.append(cid)
            log(f"[{cid}] NOT STARTED: estimate {need:.0f} s does not fit in the remaining {budget.remaining():.0f} s")
            continue
        hb.set(phase=f"measuring {cid}")
        t0 = C.Timer()
        log(f"[{cid}] building / locating")
        pack, reused = None, False
        if glb_path is not None:
            reused = True
        else:
            d.mkdir(parents=True, exist_ok=True)
            glb_path = d / "carrier.glb"
            if runner.enabled and (spec["kind"] in DEGRADE or spec["kind"] in DEGRADE_ENV):
                try:
                    runner.ensure_good(env, UNIT_DEFAULTS["build_carrier"][1], est["build_carrier"])
                except G.BudgetExhausted as exc:
                    missing.append(cid)
                    log(f"[{cid}] NOT STARTED: the good pack must be rebuilt first: {exc}")
                    continue
                except FF.FidelityRefused as exc:
                    budget.end()
                    row.update(status="BUILD_REFUSED", reason=str(exc))
                    rows.append(row)
                    log(f"  REFUSED: {exc}")
                    continue
            hard_build = build_hard_max(spec)
            bu = budget.begin(f"build:{cid}", max(est["build_carrier"], build_est_floor(spec)), hard_build)
            log(f"[budget] {budget.heartbeat_line()}")
            try:
                if runner.enabled:
                    pack = runner.build(cid, spec, glb_path, env, hard_build)
                elif spec["kind"] == "good":
                    pack = build_good(surface(), {**spec}, st, log)
                    if cid == GOOD_BASE_ID:
                        good_pack = pack
                elif spec["kind"] == "coarser":
                    pack = build_good(surface(), {**spec}, CB.Settings(**{**st.__dict__, "strict": False}), log)
                elif spec["kind"] in DEGRADE_ENV:
                    if env.good_glb is None:
                        raise FF.FidelityRefused("the good carrier's GLB is not available for the band / cheek selection: run the base positive first")
                    pack = DEGRADE_ENV[spec["kind"]](spec, env)(get_good_pack().clone())
                else:
                    pack = DEGRADE[spec["kind"]](spec)(get_good_pack().clone())
            except (CB.CarrierBakeRefused, FF.FidelityRefused) as exc:
                budget.end()
                row.update(status="BUILD_REFUSED", reason=str(exc))
                rows.append(row)
                log(f"  REFUSED: {exc}")
                continue
            sha = pack.emit(glb_path, {"synthetic_control": True, "calibration": True, "control_id": cid, "label": f"{LABEL}/{CAL}", "not_a_relay_candidate": True})
            budget.end()
            est["build_carrier"] = max(30.0, 0.5 * est["build_carrier"] + 0.5 * bu["actual_s"])
        d.mkdir(parents=True, exist_ok=True)
        if cid == GOOD_BASE_ID:
            env.good_glb, good_sha = glb_path, sha
        t_emit = t0.lap()
        try:
            mu = budget.begin(f"measure:{cid}", est["measure_carrier"], UNIT_DEFAULTS["measure_carrier"][1])
        except G.BudgetExhausted as exc:
            missing.append(cid)
            log(f"[{cid}] built but NOT measured (checkpoint at the phase boundary; carrier kept at {glb_path}): {exc}")
            continue
        log(f"[budget] {budget.heartbeat_line()}")
        if runner.enabled:
            meas = runner.measure(cid, glb_path, d, equivalence, UNIT_DEFAULTS["measure_carrier"][1])
        else:
            meas = measure_pack(src, ctx, surface(), glb_path, d, equivalence=equivalence)
        budget.end()
        est["measure_carrier"] = max(30.0, 0.5 * est["measure_carrier"] + 0.5 * mu["actual_s"])
        row.update({"glb_sha256": sha, "glb_bytes": Path(glb_path).stat().st_size, "glb": f"{CAL}/{LABEL}/{cid}/carrier.glb", "glb_reused_from_previous_run": reused,
                    "geometry": meas["geometry"], "appearance": meas["appearance"], "local_defects": meas["local_defects"], "agg": meas["agg"], "local_agg": meas["local_agg"],
                    "channels": meas["channels"], "_timings": {"emit_s": t_emit, **meas["_timings"]}})
        if pack is not None:
            row["density"] = pack_density(pack)
            row["construction"] = {"method": pack.mesh.info.get("method") or (pack.mesh.info.get("reconstruct") and "degraded copy of "+GOOD_BASE_ID+""),
                                   "spec": {k: v for k, v in spec.items() if k not in ("id", "polarity", "kind", "description", "violates", "local_violates", "local_declared")}, "note": pack.note,
                                   "floor": pack.mesh.info.get("floor"), "base_sha": good_sha if spec["kind"] in DEGRADE or spec["kind"] in DEGRADE_ENV else None}
            row["evidence"] = pack_evidence(pack)
        else:
            for k in ("density", "construction", "evidence"):
                row[k] = pr.get(k)
        # 2. the DURABLE checkpoint, written the moment the control is finished (a kill loses at most the control in flight); summary-only: the layers are discarded
        ck = {k: row[k] for k in CHECKPOINT_FIELDS if k in row}
        (cache_dir / f"{cache_key('measured', sha, C.canon(ctx.cams))}.json").write_text(json.dumps(ck, sort_keys=True, default=_json_default), encoding="utf-8")
        if spec["kind"] in DEGRADE_ENV or pack is not None:
            (cache_dir / f"b-{built_key(cid, spec, good_sha, ctx)}.json").write_text(json.dumps({"glb_sha256": sha}), encoding="utf-8")
        (d / "row.json").write_text(json.dumps({**row, "_tool_version": TOOL_VERSION, "_source_sha": ctx.source_sha}, sort_keys=True, default=_json_default), encoding="utf-8")
        if not (a.keep_layers or cid in keep_ids):
            for sub in ("geo", "appearance"):
                shutil.rmtree(d / sub, ignore_errors=True)
        rows.append(row)
        n_done += 1
        hb.set(n=n_done)
        log(f"  {cid}: done; depth_p95 {row['agg']['depth_p95_norm']}  normal_p99 {row['agg']['normal_p99_deg']}  albedo_p95 {row['agg']['albedo_err_p95']}  local {len(row['local_agg'] or {})} keys")
    hb.set(phase="deriving the class")
    measured = [r for r in rows if "agg" in r]
    incomplete = bool(missing) or any(r.get("status") == "BUILD_REFUSED" for r in rows)
    calib_rows = [r for r in measured if r["polarity"] in ("positive", "negative")]
    if not any(r["polarity"] == "positive" for r in calib_rows) or not any(r["polarity"] == "negative" for r in calib_rows):
        raise FF.FidelityRefused("derivation needs at least one measured positive and one measured negative control")
    enforce_floor(measured)
    derived = derive_class(calib_rows, a.alpha, ctx.eye_views, contract, source_glb=a.source)
    limits_sha = C.canon([derived["blocks"], derived["channel_limits"]])
    log(f"optimized_carrier limits derived (sha {limits_sha[:12]}) from {len(calib_rows)} controls; judging from the checkpointed numbers")
    proof_oc = numeric_proof(measured, derived["proposal"])
    sc = source_copy_blocks(contract)
    proposal_sc = {"geometry": {"matched_view_max": sc["thresholds"]["matched_view_max"], "normal_p99_deg_max": sc["thresholds"]["normal_p99_deg_max"], "material_mismatch_max": sc["thresholds"]["material_mismatch_max"]},
                   "appearance": sc["appearance_thresholds"], "local": sc["local_defect_thresholds"]}
    proof_sc = numeric_proof(measured, proposal_sc)
    layer_proof = None
    if a.proof_ids and a.proof_root:
        hb.set(phase="layer-based reader proof for a named subset")
        pr_root = Path(a.proof_root).resolve()
        ids = [i for i in a.proof_ids.split(",") if i]
        sub = [r for r in measured if r["id"] in ids and (pr_root / CAL / LABEL / r["id"] / "geo").is_dir()]
        dirs = {r["id"]: pr_root / CAL / LABEL / r["id"] for r in sub}
        common = Path(os.path.commonpath([str(pr_root), str(out)]))           # the reader requires every bound file (source captures AND the controls' layers) under ONE root
        lp_oc = C.reader_proof(src, ctx, common, dirs, sub, derived["proposal"], contract, out_dir=_proof_dir(out, "layer-optimized_carrier"))
        lp_sc = C.reader_proof(src, ctx, common, dirs, sub, proposal_sc, contract, out_dir=_proof_dir(out, "layer-source_copy_integrity"))
        layer_proof = {"ids": [r["id"] for r in sub], "optimized_carrier": {i: verdict_row(lp_oc["per_control"][i], channel_fails(next(r for r in sub if r["id"] == i)["agg"], derived["channel_limits"])) for i in dirs},
                       "source_copy_integrity": {i: verdict_row(lp_sc["per_control"][i], []) for i in dirs}}
    for r in measured:
        chf = channel_fails(r["agg"], derived["channel_limits"])
        r["optimized_carrier"] = {"channel_fails": chf, **verdict_row(proof_oc["per_control"][r["id"]], chf)}
        r["source_copy_integrity"] = verdict_row(proof_sc["per_control"][r["id"]], [])
        r["expected"] = {"positive": "PASS", "heldout": "PASS", "retired_heldout": "REPORT_ONLY", "legacy": "REPORT_ONLY", "probe": "REPORT_ONLY", "validation": "PASS", "negative": "FAIL"}[r["polarity"]]
        r["optimized_carrier"]["as_expected"] = None if r["polarity"] in ("probe", "legacy", "retired_heldout") else r["optimized_carrier"]["inseparable_metrics_disabled"]["verdict"] == r["expected"]
        if r["kind"] == "good":
            r["quality_floor"] = floor_status(r)
        r["source_copy_integrity"]["as_expected"] = r["source_copy_integrity"]["inseparable_metrics_disabled"]["verdict"] == "FAIL"
    reference = None
    if a.with_interface and not incomplete and getattr(a, "expect_limits_sha256", None) != limits_sha:
        raise FF.FidelityRefused(f"H1 (the interface reference) is measured ONLY against limits frozen and hashed beforehand: derived limits sha {limits_sha} != --expect-limits-sha256 {getattr(a, 'expect_limits_sha256', None)}")
    if a.with_interface and not incomplete:
        hb.set(phase="interface reference")
        try:
            budget.begin("interface_reference", *UNIT_DEFAULTS["interface_reference"])
        except G.BudgetExhausted as exc:
            missing.append("interface_reference")
            incomplete = True
            log(f"[interface_reference] NOT STARTED: {exc}")
        else:
            log(f"[budget] {budget.heartbeat_line()}")
            if runner.enabled:
                reference = runner.interface(derived, contract, equivalence, proposal_sc, UNIT_DEFAULTS["interface_reference"][1])
            else:
                reference = interface_reference(a, ctx, src, surface(), st, out, derived, contract, equivalence, src_blocks=proposal_sc, log=log)
            budget.end()
    budget.begin("finalize_ledger", *UNIT_DEFAULTS["finalize"], mandatory=True)
    block = threshold_class_block(derived, a.alpha, contract)
    # the circuit breaker: persistent, append-only, outside --out-dir (tools.relay_fidelity_guard); two consecutive unchanged signatures stop the lane
    open_keys = sorted(derived["open_keys"])                                       # Phase 4: only a key that is still OPEN after the classification counts toward the circuit signature
    unexpected = sorted(f"{r['id']}:optimized_carrier" for r in measured if r["optimized_carrier"]["as_expected"] is False)
    status = "INCOMPLETE_DIAGNOSTIC" if incomplete else "PROPOSED_NOT_FROZEN"
    cstate = circuit.record_run(complete=not incomplete, sig=G.signature(open_keys, unexpected), dep_hash=dep_hash, out_dir=str(out), ledger_sha256=None, measured=len(calib_rows))
    tripped = cstate["tripped"]
    budget.end()
    ledger = {"schema": LEDGER_SCHEMA, "status": status, "missing_controls": missing,
              "circuit_breaker": {"tripped": tripped, "inseparable_keys": open_keys, "unexpected": unexpected, "runs": cstate["runs"], "history": str(circuit.path), "key": circuit.key, "dependency_hash": dep_hash,
                                  "rule": f"{G.TRIP_RUNS} consecutive complete runs with an unchanged signature stop the lane"},
              "tool": {"name": TOOL_NAME, "version": TOOL_VERSION, "carrier_bake": f"{CB.TOOL_NAME}/{CB.TOOL_VERSION}",
              "face_fidelity": FF.TOOL_VERSION, "face_appearance": APP.TOOL_VERSION, "face_local_defects": FLD.TOOL_VERSION, "calibrate": C.TOOL_VERSION, "numpy": np.__version__},
              "labels": [LABEL, CAL, "not a Relay candidate", "not an approval"],
              "inputs": {"source_sha256": ctx.source_sha, "camera_set_sha256": C.canon(ctx.cams), "mask_definition_sha256": built["definition"]["definition_sha256"], "mask_set_sha256": built["sha256"],
                         "interface_sha256": C.sha_file(a.interface), "topology_sha256": C.sha_file(a.topology), "registration_record_sha256": C.sha_file(a.registration),
                         "contract_sha256": C.sha_file(a.contract), "material_equivalence": equivalence},
              "method": {"decimation": "quadric vertex clustering (deterministic, seeded grid offset, bisection on the coarse cell size)", "focus_box_half_m": list(FOCUS_HALF), "focus_ratio": FOCUS_RATIO,
                         "focus_centre_m": list(FOCUS_CENTRE), "reconstruction": CB.Settings(max_distance=MAX_DISTANCE, atlas_size=4096, normal_mode="stored").declared(), "channel_samples": SAMPLES, "channel_seed": SEED_CHANNEL,
                         "atlas": "triangle-pair cells (declared simple chart atlas), non-mirrored, one unique chart per triangle", "alpha": a.alpha, "rule": derived["rule"], "local_rule": derived["local_rule"],
                         "population": "view metrics take depth / normal / material over visible pixels OUTSIDE the transition mask (tool relay_fidelity_calibrate v" + C.TOOL_VERSION + "); local-defect keys per face_local_defects v" + FLD.TOOL_VERSION,
                         "summary_only": "capture layers are discarded after measuring; each control is a durable checkpoint in the content-addressed cache (key: carrier sha256 + camera set + tool versions)"},
              "outcome_classes": CB.OUTCOME_CLASSES,
              "threshold_classes": {"optimized_carrier": block},
              "controls": [strip(r) for r in rows],
              "optimized_carrier_proposed": {"status": status, "alpha": a.alpha, "limits_sha256": limits_sha, "class_sha256": FF.threshold_class_sha(FF.CLASS_OPTIMIZED_CARRIER, block),
                                             "inseparable": derived["inseparable"], "classification": derived["classification"], "key_dispositions": derived["key_dispositions"],
                                             "structural_check": derived["structural_check"], "open_keys": derived["open_keys"], "inapplicable": INAPPLICABLE, "structural_fills": derived["structural_fills"], "channel_derivation_evidence": derived["channel_evidence"],
                                             "appearance_controls_sha256": derived["appearance_controls_sha256"], "local_controls_sha256": derived["local_controls_sha256"],
                                             "rule": "P = worst positive over declared GOOD carriers; N = best negative among DEGRADED carriers that declare the metric; N > P -> P + alpha (N - P); else inseparable, no limit. "
                                                     "Smaller-is-worse metrics mirrored. Held-out good carriers take no part."},
              "reader_proof": {"optimized_carrier": _proof_summary(proof_oc), "source_copy_integrity": _proof_summary(proof_sc), "layer_based_subset": layer_proof,
                               "note": "numeric: the reader's recomputation functions (face_appearance.threshold_failures, face_local_defects.threshold_failures, the geometry loop of face_records.fidelity_receipt_problems) applied to "
                                       "the checkpointed numbers of every control. layer_based_subset: the full reader (re-hashes the bound capture files and recomputes every number) for the named subset whose layers are on disk. "
                                       "as_proposed: every null limit fails closed. inseparable_metrics_disabled: each null replaced by an unreachable value so the existing limits are judged on their own."},
              "source_copy_integrity": {"status": "UNCHANGED", "source": "docs/afgen/relay-baseline/operational-contract-proposal.json",
                                        "class_sha256": FF.threshold_class_sha(FF.CLASS_SOURCE_COPY, (contract.get("threshold_classes") or {}).get(FF.CLASS_SOURCE_COPY) or {})},
              "reference_interface": reference,
              "timings": {"wall_s": round(budget.elapsed(), 1), "budget": budget.declaration(), "source_capture": {"geometry_s": src.geo_s, "appearance_s": src.app_s}}, "environment": {"peak_working_set_mib": C.peak_mb(), "python": sys.version.split()[0], "platform": sys.platform}}
    ledger["ledger_sha256"] = C.canon({k: v for k, v in ledger.items() if k not in ("timings", "environment", "ledger_sha256")} | {"controls": [strip_timing(c) for c in ledger["controls"]]})
    if a.ledger:
        Path(a.ledger).write_text(json.dumps(ledger, sort_keys=True, indent=1, default=_json_default) + "\n", encoding="utf-8")
    if a.write_proposal and not incomplete:
        write_class(a.contract, block, ledger["ledger_sha256"], a.ledger)
    elif a.write_proposal:
        log("INCOMPLETE: the contract proposal was NOT written (partial outputs stay diagnostic)")
    return ledger


def _proof_dir(out, name):
    d = Path(out) / f"proof-{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _proof_summary(proof: dict) -> dict:
    return {"modes": proof["modes"], "open_geometry": proof["open_geometry"], "open_appearance": proof["open_appearance"], "open_local": proof["open_local"]}


def write_class(contract_path, block, ledger_sha, ledger_path):
    """Fill threshold_classes.optimized_carrier of the contract proposal.  status stays DRAFT_UNMEASURED / REFUSED; source_copy_integrity is not touched."""
    d = json.loads(Path(contract_path).read_text("utf-8"))
    assert d["status"] == "DRAFT_UNMEASURED" and d["operational_use"] == "REFUSED"
    before = canon_sc = C.canon(d["threshold_classes"][FF.CLASS_SOURCE_COPY])
    d["threshold_classes"][FF.CLASS_OPTIMIZED_CARRIER] = block
    note = d.get("threshold_classes_note") or {}
    note[FF.CLASS_OPTIMIZED_CARRIER] = ("PROPOSED_NOT_FROZEN. Derived by tools/relay_fidelity_carrier_control.py from declared GOOD carriers vs DEGRADED carriers (midpoint rule, held-out carrier excluded) with the "
                                        "masked geometry population and the local-defect gate. A null limit is INSEPARABLE or undeclared and fails closed (UNMEASURED). The class is separate from "
                                        "source_copy_integrity; a receipt must name it and carry its hash.")
    d["threshold_classes_note"] = note
    cal = d.setdefault("PROPOSAL", {}).setdefault("carrier_calibration", {})
    cal.update({"ledger": ledger_path and "docs/afgen/relay-baseline/carrier-control-ledger.json", "ledger_sha256": ledger_sha, "tool": f"{TOOL_NAME}/{TOOL_VERSION}",
                "threshold_class": FF.CLASS_OPTIMIZED_CARRIER, "threshold_class_sha256": FF.threshold_class_sha(FF.CLASS_OPTIMIZED_CARRIER, block), "status": "PROPOSED_NOT_FROZEN"})
    assert C.canon(d["threshold_classes"][FF.CLASS_SOURCE_COPY]) == before
    Path(contract_path).write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def strip(r):
    return {k: v for k, v in r.items() if k != "glb_location"}


def strip_timing(c):
    return {k: v for k, v in c.items() if k != "_timings"}


def interface_reference(a, ctx, src, S, st, out, derived, contract, equivalence, *, src_blocks, log):
    """Reconstruct the REAL interface as the carrier topology (its own UV atlas, its own two materials) -- a labelled DRY RUN, measured as a REFERENCE only, after the limits are fixed."""
    log("[REFERENCE] reconstructing the reviewed interface as the carrier (dry run, non-strict)")
    t = C.Timer()
    rec_m = json.loads(Path(a.registration).read_text("utf-8"))
    M = np.asarray(rec_m["target_to_source_gltf"], float)
    car, js, binc = CB.load_carrier_glb(a.interface, M)
    mats = CB.resolve_materials(js, binc, Path(a.interface).parent)
    names = [m.name for m in mats]
    sizes = {}
    for g in car.group_names:
        m = mats[names.index(g)] if g in names else None
        sizes[g] = (m.base.size[0] if (m is not None and m.base is not None) else 4096)
    stx = CB.Settings(max_distance=MAX_DISTANCE, strict=False, texture_sizes=sizes, atlas_size=4096)
    rec = CB.reconstruct(S, car, stx, own_atlas=True)
    t_rec = t.lap()
    ev = rec.evidence
    rid = "REFERENCE_interface_reconstruction"
    d = out / CAL / LABEL / rid
    d.mkdir(parents=True, exist_ok=True)
    pack = Pack(rec, S.single_material())
    glb = d / "carrier.glb"
    sha = pack.emit(glb, {"synthetic_control": True, "calibration": True, "reference_only": True, "label": "REFERENCE_interface_reconstruction_dry_run", "not_a_relay_candidate": True})
    meas = measure_pack(src, ctx, S, glb, d, equivalence=equivalence)
    row = {"id": rid, "polarity": "reference", "status": None}
    proof = C.reader_proof(src, ctx, out, {rid: d}, [row], derived["proposal"], contract, out_dir=_proof_dir(out, "reference-optimized_carrier"))
    proof_sc = C.reader_proof(src, ctx, out, {rid: d}, [row], src_blocks_to_proposal(src_blocks), contract, out_dir=_proof_dir(out, "reference-source_copy_integrity"))
    chf = channel_fails(meas["agg"], derived["channel_limits"])
    return {"label": "REFERENCE_ONLY_NOT_A_CONTROL_NOT_A_CANDIDATE", "limits_sha256_at_measurement": C.canon([derived["blocks"], derived["channel_limits"]]), "interface_sha256": C.sha_file(a.interface),
            "registration_id": rec_m.get("registration_id"), "texture_sizes": sizes, "evidence": evidence_digest(ev), "would_refuse": ev["would_refuse"], "would_refuse_reasons": ev["would_refuse_reasons"],
            "glb_sha256": sha, "glb_bytes": glb.stat().st_size, "density": head_density(rec.mesh), "geometry": meas["geometry"], "appearance": meas["appearance"], "local_defects": meas["local_defects"],
            "agg": meas["agg"], "local_agg": meas["local_agg"], "channels": meas["channels"],
            "optimized_carrier": {"channel_fails": chf, **verdict_row(proof["per_control"][rid], chf)}, "source_copy_integrity": verdict_row(proof_sc["per_control"][rid], []),
            "_timings": {"reconstruct_s": t_rec, **meas["_timings"]}}


def src_blocks_to_proposal(p):
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Production-representative carrier controls and the proposed optimized_carrier class (host only).")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--interface", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--registration", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-interface", action="store_true", help="(accepted, ignored: the interface reference is opt-in via --with-interface)")
    ap.add_argument("--with-interface", action="store_true", help="also reconstruct and measure the real interface as a labelled REFERENCE (expensive; complete runs only)")
    ap.add_argument("--keep-layers", action="store_true", help="keep the capture layers of EVERY control (about 0.46 GB each); default is summary-only")
    ap.add_argument("--keep-layers-ids", default=None, help="comma list of control ids whose layers are kept")
    ap.add_argument("--reuse-dir", default=None, help="directory of a previous run (<dir>/calibration/synthetic-control/<id>/carrier.glb): a GLB whose sha256 equals the previous ledger's is measured, not rebuilt")
    ap.add_argument("--prev-ledger", default=None, help="the previous ledger (carrier hashes, construction and bake evidence of the reused controls)")
    ap.add_argument("--cache-dir", default=None, help="content-addressed cache of per-control numeric evidence (default <out-dir>/cache); share it between runs")
    ap.add_argument("--import-checkpoints", action="append", default=None, help="a killed run's out-dir: its finished controls' numeric evidence is imported into the cache (nothing is moved or deleted)")
    ap.add_argument("--budget-s", type=float, default=2700.0, help="wall-clock budget; on exhaustion the run exits cleanly with a partial ledger flagged INCOMPLETE_DIAGNOSTIC (exit 3)")
    ap.add_argument("--heartbeat-s", type=float, default=300.0)
    ap.add_argument("--no-isolate-units", dest="isolate_units", action="store_false", default=True,
                    help="run the expensive units in-process (NO hard time bound: a hung numpy / PIL call cannot be killed).  Default: each unit runs in a bounded child process")
    ap.add_argument("--unit-cleanup-s", type=float, default=CLEANUP_S, help="declared cleanup allowance added to the remaining budget in each unit's real timeout")
    ap.add_argument("--override-circuit", action="store_true", help="needs --lead-diagnosis AND a changed test/control dependency hash since the tripped run; a bare flag refuses")
    ap.add_argument("--expect-limits-sha256", default=None, help="REQUIRED with --with-interface: the frozen limits hash; the interface (H1) is measured only if the freshly derived limits hash equals it")
    ap.add_argument("--lead-diagnosis", default=None, help="file holding the Lead's written diagnosis (path, sha256 and text are recorded in the circuit history)")
    ap.add_argument("--mission", default=DEFAULT_MISSION, help="circuit-history key component")
    ap.add_argument("--circuit-dir", default=None, help="persistent circuit history directory (default <repo-root>/builds/_work/<mission>/fidelity-circuit); NOT inside --out-dir")
    ap.add_argument("--proof-ids", default=None, help="comma list: run the full layer-re-hashing reader on these controls (their layers must exist under --proof-root)")
    ap.add_argument("--proof-root", default=None)
    ap.add_argument("--write-proposal", action="store_true", help="fill threshold_classes.optimized_carrier of --contract (complete runs only; status stays DRAFT_UNMEASURED / REFUSED)")
    a = ap.parse_args(argv)
    try:
        ledger = run(a)
    except FF.FidelityRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except G.UnitFailed as exc:
        print(f"UNIT FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"ledger_sha256": ledger["ledger_sha256"], "status": ledger["status"], "missing_controls": ledger["missing_controls"], "inseparable": (ledger.get("optimized_carrier_proposed") or {}).get("inseparable")}, indent=1))
    return 3 if ledger["status"] != "PROPOSED_NOT_FROZEN" else 0


if __name__ == "__main__":
    raise SystemExit(main())
