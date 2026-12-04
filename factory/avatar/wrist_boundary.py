"""Wrist-boundary calibration estimator (Lord Z wrist, any hand).  PURE functions: arrays in, per-sector evidence out.  Nothing here is fitted to a candidate cuff.

The boundary between forearm and hand is NOT known; the Hand-bone weight crossing is a rig-based SEED.  This estimator combines FOUR independent kinds of evidence per 5-degree sector:

  weight     the rig seed (Hand-bone weight 0.25 crossing), supplied by the caller
  neck       the narrowest station of the outward-surface radius profile (the wrist narrows, then the hand flares)
  curvature  the station where the radius profile's second derivative is largest and positive (flare onset)
  flare      the station where the outward normal's axial component has turned away from the wedge's own forearm baseline

NOTE: on the approved Lord Z Left hand no sector resolved from geometry alone (profile and flare never agreed); the 6 resolved sectors are geometric+rig-seed agreements and DO NOT establish the anatomical boundary.
A sector is RESOLVED only when at least two independent FAMILIES agree within AGREE_MM, one of them geometric: profile (neck and curvature, read from one radius profile, count once and must agree with each other), flare, weight (the seed corroborates, it never decides alone); its value is the median of that cluster.  It is then checked
against its neighbourhood (isolated spikes are rejected) and a sector with too little evidence stays UNRESOLVED: never interpolated, never filled from the neighbours, never defaulted to the seed.
Left and right are separate calls with no shared state.  The visible-crease estimate is the consensus of the geometric candidates alone.
"""
from __future__ import annotations

import math

import numpy as np

SECTORS = 72
AGREE_MM = 4.0
SPIKE_MM = 6.0                # a resolved value farther than this from the median of its resolved neighbours is an isolated spike
NEIGHBOUR_RADIUS = 3          # sectors on each side
MIN_NEIGHBOURS = 2
WINDOW_MM = (-25.0, 40.0)
BIN_MM = 2.0
WEDGE = 3                     # sectors each side pooled per sector
FLARE_DELTA_NZ = -0.10
CURVATURE_MIN = 0.01          # mm^-1 of radius second difference per (bin)^2 -> a real flare, not noise
NECK_MIN_RISE_MM = 0.8        # the radius must rise this much distal of the neck, or there is no neck
UNRESOLVED = None
GEOMETRIC = ("profile", "flare")


def sector_of(theta):
    return (((theta + math.pi) / (2 * math.pi) * SECTORS).astype(int)) % SECTORS


def _wedge_mask(sec, j):
    d = np.minimum((sec - j) % SECTORS, (j - sec) % SECTORS)
    return d <= WEDGE


def geometric_candidates(st, rad, nz, sec, outward):
    """Per sector {neck, curvature, flare}: station (mm) or None.  st/rad/nz/sec are per-triangle (axial station, distance from the axis, axial normal component, sector)."""
    lo, hi = WINDOW_MM
    edges = np.arange(lo, hi + BIN_MM, BIN_MM)
    centres = (edges[:-1] + edges[1:]) / 2
    out = []
    for j in range(SECTORS):
        w = outward & _wedge_mask(sec, j) & (st >= lo - 40) & (st <= hi)
        cand = {"neck": None, "curvature": None, "flare": None}
        prof = np.full(len(centres), np.nan)
        for k in range(len(centres)):
            m = w & (st >= edges[k] - BIN_MM / 2) & (st < edges[k + 1] + BIN_MM / 2)
            if m.sum() >= 2:
                prof[k] = np.median(rad[m])
        ok = np.isfinite(prof)
        if ok.sum() >= 8:
            k_neck = int(np.nanargmin(prof))
            if 0 < k_neck < len(prof) - 1 and np.nanmax(prof[k_neck:]) - prof[k_neck] >= NECK_MIN_RISE_MM and np.nanmax(prof[:k_neck + 1]) - prof[k_neck] >= 0.0:
                cand["neck"] = float(centres[k_neck])
            d2 = np.full(len(prof), np.nan)
            for k in range(1, len(prof) - 1):
                if ok[k - 1] and ok[k] and ok[k + 1]:
                    d2[k] = (prof[k + 1] - 2 * prof[k] + prof[k - 1]) / (BIN_MM ** 2)
            if np.isfinite(d2).any() and np.nanmax(d2) >= CURVATURE_MIN:                       # flare ONSET: the first station reaching half of the strongest curvature
                onset = np.where(np.nan_to_num(d2, nan=-1.0) >= max(CURVATURE_MIN, 0.5 * np.nanmax(d2)))[0]
                cand["curvature"] = float(centres[int(onset[0])])
        base = w & (st >= -60) & (st <= -30)
        if base.sum() >= 3:
            b = float(np.median(nz[base]))
            for s0 in np.arange(lo, hi, 1.0):
                m = w & (np.abs(st - s0) <= 4.0)
                if m.sum() >= 3 and float(np.median(nz[m])) - b <= FLARE_DELTA_NZ:
                    if s0 > lo:                                   # already flared at the first scan station = no onset was seen, not an onset at the window edge
                        cand["flare"] = float(s0)
                    break
        out.append(cand)
    return out


def profile_candidate(c: dict, agree_mm=AGREE_MM):
    """The radius-profile family: `neck` and `curvature` are read from the SAME profile, so they count as ONE piece of evidence, and only when they agree with each other."""
    n, k = c.get("neck"), c.get("curvature")
    if n is None or k is None or abs(n - k) > agree_mm:
        return None
    return (n + k) / 2.0


def consensus(fam: dict, agree_mm=AGREE_MM, min_members=2, min_geometric=1, geometric=GEOMETRIC):
    """(value, members) from {family: station|None} over the families profile / flare / weight: the largest cluster within agree_mm with at least `min_members` independent families, at least
    `min_geometric` of them geometric; (None, []) otherwise.  The rig seed corroborates, it can never resolve a sector alone."""
    items = [(n, v) for n, v in fam.items() if v is not None and np.isfinite(v)]
    best = []
    for _, v0 in items:
        cl = [(n, v) for n, v in items if abs(v - v0) <= agree_mm]
        if len(cl) >= min_members and sum(1 for n, _ in cl if n in geometric) >= min_geometric and len(cl) > len(best):
            best = cl
    if not best:
        return None, []
    return float(np.median([v for _, v in best])), sorted(n for n, _ in best)


def reject_spikes(values, spike_mm=SPIKE_MM, radius=NEIGHBOUR_RADIUS, min_neighbours=MIN_NEIGHBOURS):
    """values: length-72 list of float|None (periodic).  Returns (kept, rejected_indices).  A value with fewer than `min_neighbours` resolved neighbours cannot be checked and is rejected as unsupported;
    a value farther than spike_mm from the median of its resolved neighbours is an isolated spike.  Nothing is added."""
    kept = list(values)
    rejected = []
    for j, v in enumerate(values):
        if v is None:
            continue
        nb = [values[(j + d) % len(values)] for d in range(-radius, radius + 1) if d != 0 and values[(j + d) % len(values)] is not None]
        if len(nb) < min_neighbours or abs(v - float(np.median(nb))) > spike_mm:
            kept[j] = None
            rejected.append(j)
    return kept, rejected


def calibrate(st, rad, nz, sec, outward, weight_seed):
    """The per-sector calibration record for ONE hand.  weight_seed: length-72 list of float|None (the rig crossing)."""
    geo = geometric_candidates(st, rad, nz, sec, outward)
    raw, members, visible = [], [], []
    for j in range(SECTORS):
        w = None if weight_seed[j] is None or not np.isfinite(weight_seed[j]) else float(weight_seed[j])
        fam = {"profile": profile_candidate(geo[j]), "flare": geo[j]["flare"], "weight": w}
        v, mem = consensus(fam)
        raw.append(v)
        members.append(mem)
        gv, _ = consensus({"profile": fam["profile"], "flare": fam["flare"]}, min_members=2, min_geometric=2)
        visible.append(gv)
    boundary, rej = reject_spikes(raw)
    visible_k, vrej = reject_spikes(visible)
    return {"candidates": [dict(geo[j], weight=(None if weight_seed[j] is None else float(weight_seed[j]))) for j in range(SECTORS)],
            "boundary_mm": boundary, "agreeing": [members[j] if boundary[j] is not None else [] for j in range(SECTORS)],
            "spike_rejected": rej, "visible_crease_mm": visible_k, "visible_spike_rejected": vrej,
            "unresolved": [j for j in range(SECTORS) if boundary[j] is None],
            "resolved_count": sum(1 for v in boundary if v is not None),
            "visible_resolved_count": sum(1 for v in visible_k if v is not None)}
