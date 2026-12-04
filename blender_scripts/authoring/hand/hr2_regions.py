"""Independent anatomical regions of the hands, from MESH GEOMETRY and BONE
LANDMARKS only. No vertex weight is read here, and neither is the gate's
dominant-bone classifier.

Pure numpy (no Blender), so it can be tested and re-run on any export made
by `hr2_export.py`.

WHAT IS MEASURED, per side
--------------------------
* Digit axes: proximal-bone head -> distal-bone tail of each of the five
  digits (rig LANDMARKS, not weights). Every vertex gets, per digit,
  `t` (fraction along the axis, 0 at the digit root bone head, 1 at the
  tip) and `d` (perpendicular distance to the axis line, mm).
* Ownership by GEOMETRY: the digit whose axis is nearest (cylinder
  distance), and the second nearest.
* The web/crotch line of each adjacent pair, MEASURED ON THE MESH: the
  surface crossing points of the equidistant surface d_a == d_b (mesh
  edges whose endpoints straddle it); the crotch is the crossing with the
  greatest reach along the fingers -- distal of it the mesh has no surface
  on that boundary (air between the fingers).
* Hand extent: same side of the body, distal of the wrist plane
  (LeftHand/RightHand bone head, normal along the hand bone).

REGIONS
-------
  FINGER:<Side>:<Digit>   nearest axis = digit and t >= the digit first
                          (proximal-most) crotch t, not in a web
  WEB:<Side>:<A>+<B>      between two adjacent digits (nearest two are
                          {A,B}, lateral ratio <= WEB_RATIO) and within
                          WEB_BAND_MM of the crotch along the fingers
  PALM:<Side>             every other hand vertex (palm, dorsum, heel,
                          thenar): proximal of the crotch lines
Precedence: WEB, then FINGER, then PALM.

The parameters below are recorded in the labels file with the method
string, so the file is reproducible and is hash-addressed.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

DIGIT_ORDER = ("Thumb", "Index", "Middle", "Ring", "Little")
FINGERS = ("Index", "Middle", "Ring", "Little")
WEB_RATIO = 0.35        # |d_a - d_b| / (d_a + d_b) at most, inside a web
WEB_BAND_MM = 12.0      # web extends this far either side of the crotch
FINGER_REACH_MM = 60.0  # a finger vertex is within this of its own axis
METHOD = ("hr2-regions/1: digit-axis cylinder ownership + "
          "mesh-measured crotch lines")


def _unit(v):
    return v / np.linalg.norm(v)


def side_axes(bones, side):
    """{digit: (root_head, tip_tail)} in mm, from the bone landmarks."""
    out = {}
    for digit in DIGIT_ORDER:
        p = bones[f"{side}{digit}Proximal"]["head"]
        d = bones[f"{side}{digit}Distal"]["tail"]
        out[digit] = (np.asarray(p), np.asarray(d))
    return out


def digit_coords(co, axes):
    """t and d for every vertex against every digit axis line."""
    t, d = {}, {}
    for digit, (p0, p1) in axes.items():
        u = p1 - p0
        length = np.linalg.norm(u)
        u = u / length
        rel = co - p0
        along = rel @ u
        t[digit] = along / length
        perp = rel - np.outer(along, u)
        d[digit] = np.linalg.norm(perp, axis=1)
    return t, d


def hand_extent(co, bones, side):
    sgn = 1.0 if side == "Left" else -1.0
    hb = bones[f"{side}Hand"]
    n = _unit(np.asarray(hb["tail"]) - np.asarray(hb["head"]))
    tw = (co - np.asarray(hb["head"])) @ n
    # same side of the body: beyond half the wrist's own lateral distance,
    # which keeps legs and torso out without a hard-coded length
    lateral = 0.5 * abs(float(np.asarray(hb["head"])[0]))
    return (co[:, 0] * sgn > lateral) & (tw > 0.0)


def build(co, edges, bones):
    """co in mm. Returns dict with `region` (str array, '' = not hand),
    `owner` (digit by geometry), `t_owner`, `web_ratio`, `crotches`."""
    n = len(co)
    region = np.full(n, "", dtype=object)
    owner = np.full(n, "", dtype=object)
    t_own = np.full(n, np.nan)
    ratio = np.full(n, np.nan)
    crotches = {}
    for side in ("Left", "Right"):
        axes = side_axes(bones, side)
        ok = hand_extent(co, bones, side)
        t, d = digit_coords(co, axes)
        dmat = np.stack([d[k] for k in DIGIT_ORDER], axis=1)
        order = np.argsort(dmat, axis=1)
        first, second = order[:, 0], order[:, 1]
        idx = np.arange(n)
        d1, d2 = dmat[idx, first], dmat[idx, second]
        r = np.abs(d1 - d2) / np.maximum(d1 + d2, 1e-9)
        finger_dir = _unit(np.mean([_unit(axes[k][1] - axes[k][0])
                                    for k in FINGERS], axis=0))
        c0 = np.mean([axes[k][0] for k in FINGERS], axis=0)
        f = (co - c0) @ finger_dir
        pair_t = {}
        for a, b in zip(DIGIT_ORDER[:-1], DIGIT_ORDER[1:]):
            g = d[a] - d[b]
            i, j = edges[:, 0], edges[:, 1]
            ids = [DIGIT_ORDER.index(a), DIGIT_ORDER.index(b)]
            cross = (ok[i] & ok[j] & (g[i] * g[j] < 0)
                     & np.isin(first[i], ids) & np.isin(first[j], ids))
            ii, jj = i[cross], j[cross]
            if len(ii) == 0:
                continue
            w = g[ii] / (g[ii] - g[jj])
            pf = f[ii] + w * (f[jj] - f[ii])
            pos = co[ii] + w[:, None] * (co[jj] - co[ii])
            best = int(np.argmax(pf))
            p = pos[best]
            entry = {"point_mm": [round(float(x), 3) for x in p],
                     "f_mm": round(float(pf[best]), 3),
                     "crossings": int(len(ii))}
            for k in (a, b):
                p0, p1 = axes[k]
                u = p1 - p0
                entry[f"t_{k}"] = round(float(((p - p0) @ u) / (u @ u)), 4)
            crotches[f"{side}:{a}+{b}"] = entry
            pair_t[(a, b)] = entry
        # A digit starts at its proximal-most crotch with a NEIGHBOUR OF ITS
        # OWN KIND: the four fingers start at their finger-finger crotches
        # (the thumb-index web is a web, not the start of the index); the
        # thumb starts where it leaves the thumb-index web.
        start = {}
        for k in DIGIT_ORDER:
            if k == "Thumb":
                vals = [e["t_Thumb"] for (a, b), e in pair_t.items()
                        if a == "Thumb"]
            else:
                vals = [e[f"t_{k}"] for (a, b), e in pair_t.items()
                        if k in (a, b) and "Thumb" not in (a, b)]
            start[k] = min(vals) if vals else 0.0
        f_of = {key: e["f_mm"] for key, e in pair_t.items()}
        for v in np.nonzero(ok)[0]:
            nearest = DIGIT_ORDER[first[v]]
            near2 = DIGIT_ORDER[second[v]]
            owner[v] = nearest
            t_own[v] = t[nearest][v]
            ratio[v] = r[v]
            lab = f"PALM:{side}"
            key = tuple(sorted((nearest, near2), key=DIGIT_ORDER.index))
            adjacent = abs(DIGIT_ORDER.index(nearest)
                           - DIGIT_ORDER.index(near2)) == 1
            if (adjacent and key in f_of and r[v] <= WEB_RATIO
                    and abs(f[v] - f_of[key]) <= WEB_BAND_MM):
                lab = f"WEB:{side}:{key[0]}+{key[1]}"
            elif (t[nearest][v] >= start[nearest]
                  and d[nearest][v] < FINGER_REACH_MM):
                lab = f"FINGER:{side}:{nearest}"
            region[v] = lab
    return {"region": region, "owner": owner, "t_owner": t_own,
            "web_ratio": ratio, "crotches": crotches}


def hop_to_boundary(region, edges):
    """Edge-hops from each labelled vertex to the boundary of its own
    region: 1 for a vertex with a mesh neighbour of a DIFFERENT label
    (or an unlabelled one), 2 for its same-label neighbours, and so on.
    Weight blending across a region boundary is the expected transition
    between anatomies; blending deep INSIDE a region is not."""
    adj = {}
    for a, b in np.asarray(edges).tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    hop = {}
    frontier = []
    for v, nbs in adj.items():
        if not region[v]:
            continue
        if any(region[n] != region[v] for n in nbs):
            hop[v] = 1
            frontier.append(v)
    while frontier:
        nxt = []
        for v in frontier:
            for n in adj.get(v, ()):
                if region[n] == region[v] and n not in hop:
                    hop[n] = hop[v] + 1
                    nxt.append(n)
        frontier = nxt
    return hop


def labels_document(built, export_sha256, params=None):
    reg = built["region"]
    doc = {
        "schema": "af-hand-regions/1",
        "method": METHOD,
        "parameters": {"WEB_RATIO": WEB_RATIO, "WEB_BAND_MM": WEB_BAND_MM,
                       "FINGER_REACH_MM": FINGER_REACH_MM, **(params or {})},
        "inputs": {"export_npz_sha256": export_sha256,
                   "uses_weights": False,
                   "uses_gate_dominant_classifier": False},
        "crotches": built["crotches"],
        "counts": {},
        "labels": {str(i): str(r) for i, r in enumerate(reg) if r},
    }
    for r in reg:
        if r:
            doc["counts"][r] = doc["counts"].get(r, 0) + 1
    return doc


def sha256_of(doc):
    body = json.dumps({k: doc[k] for k in ("schema", "method", "parameters",
                                           "inputs", "crotches", "labels")},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()
