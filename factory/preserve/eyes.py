# factory/preserve/eyes.py
"""Candidate L (Gary's ruling, 2026-09-22): Lord Z's eyes are found
GEOMETRICALLY among the `cloth_green` faces, never by a colour threshold.

`classify_colours` sweeps the two green eyes into `cloth_green` because
the leaf-green rule catches them and no eye rule exists (see
`docs/r14/evidence/preserve-states/README.md`). The eye green is the
same hue family as the garment leaf green, so a chroma cut would be a
narrow, fragile separation. What actually separates the eyes is
geometry: they are two edge-connected components of green that lie
entirely on the head, at the front of it, one on each side, of matched
size, and separated from every other non-speckle green face by a wide
band of no green at all.

This module is a POST-CLASSIFICATION step on a probe's `face_class`:
it never edits the probe package (which is read-only evidence) and never
touches the classifier. It returns a reclassified COPY in which exactly
the selected components carry `eye` (class 4), plus a record of every
measurement the selection rests on. When the pattern is not the
bilateral pair, it refuses (`SURFACE_CLASS_UNRESOLVED`) rather than
picking the best two: an eye origin is read from a proven pair or it is
not read at all.

Every threshold below is either DERIVED from the probe's own geometry
and the rig authority (the foundation contract) or a DECISION recorded
with its basis in the output. None is a bare typed constant.

  - "above the shoulders": the foundation's `head-neck` interface
    station (the neck loop the head terminates in, confidence HIGH). A
    component must lie ENTIRELY above it. The shoulder stations
    themselves (0.266 m, confidence LOW, the armpit/drape separation)
    are recorded but not used as the cut, because the garment's green
    collar rises above them; the head-neck station is the threshold
    that separates in the measured probe.
  - "forward": the front half of the head's own extent along the
    foundation's forward axis, measured from the probe faces above the
    head-neck station.
  - "bilateral": one component on each side of the head's lateral
    midline, measured the same way.
  - "speckle": a green component with fewer faces than the ownership
    rules' `island_absorb.max_faces` is texture speckle, not a surface
    (that rule's own words), so it is never a candidate; it is recorded.
  - "comparable": the smaller of the pair is at least
    `COMPARABLE_RATIO_MIN` of the larger -- DECISION, recorded.
  - "separated": each selected component is at least `SEPARATION_M`
    from every other non-speckle green vertex outside the pair --
    DECISION, the 50 mm band named in Gary's ruling, recorded.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from blender_scripts.authoring.lb_retopo.common import MAT_CLASS_ID
from factory.preserve.refusals import refuse

GREEN_CLASS = int(MAT_CLASS_ID["cloth_green"])
EYE_CLASS = int(MAT_CLASS_ID["eye"])

#: DECISION: the smaller eye component must carry at least this fraction of
#: the larger's faces. The measured pair is 506/514 = 0.984; a bilateral
#: feature sampled at ~2 mm^2 per face cannot differ by a quarter without one
#: side being a different feature.
COMPARABLE_RATIO_MIN = 0.75
#: DECISION: the margin every selected component must keep from every other
#: non-speckle green vertex outside the pair. Gary's ruling names the 50 mm
#: band of no green between the eyes and the garment as the authority.
SEPARATION_M = 0.050
#: DERIVED rule: a candidate's centroid must sit in the front half of the
#: head's extent along the forward axis (fraction 0 = most forward face).
FORWARD_FRACTION_MAX = 0.5

AXES = {"X": 0, "Y": 1, "Z": 2}


@dataclass(frozen=True, slots=True)
class EyeSelection:
    face_ids: np.ndarray        # probe face indices now carrying EYE_CLASS (both eyes)
    face_class: np.ndarray      # a reclassified COPY of the probe's face_class
    record: dict                # every measurement, JSON-serialisable


# --- inputs read from the authorities ------------------------------------------------------------


def _axis(spec: str) -> tuple[int, float]:
    """'+Z' -> (2, +1.0); '-Y' -> (1, -1.0)."""
    spec = str(spec).strip().upper()
    if len(spec) != 2 or spec[0] not in "+-" or spec[1] not in AXES:
        refuse("SURFACE_CLASS_UNRESOLVED", f"foundation axis {spec!r} is not one of +/-X/Y/Z")
    return AXES[spec[1]], 1.0 if spec[0] == "+" else -1.0


def frame_from_foundation(foundation: dict) -> dict:
    """The head-neck station, the shoulder stations and the axes, with
    provenance, read from the foundation contract (the rig authority)."""
    ifaces = foundation.get("interfaces") or {}
    hn = ((ifaces.get("head-neck") or {}).get("station") or {})
    if not isinstance(hn.get("z_m"), (int, float)):
        refuse("SURFACE_CLASS_UNRESOLVED", "the foundation carries no measured head-neck station; the "
               "head threshold is read from the rig authority and never typed")
    shoulders = {}
    for side in ("left", "right"):
        st = ((ifaces.get(f"shoulder-{side}") or {}).get("station") or {})
        if isinstance(st.get("z_m"), (int, float)):
            shoulders[side] = {"z_m": float(st["z_m"]), "confidence": st.get("confidence"),
                               "method": st.get("method")}
    blender = (foundation.get("coordinate_system") or {}).get("blender") or {}
    up_i, up_s = _axis(blender.get("up", "+Z"))
    fw_i, fw_s = _axis(blender.get("forward", "-Y"))
    if up_i == fw_i:
        refuse("SURFACE_CLASS_UNRESOLVED", "the foundation's up and forward axes coincide")
    lat_i = ({0, 1, 2} - {up_i, fw_i}).pop()
    return {"head_station_z_m": float(hn["z_m"]),
            "head_station_source": {"contract": "contracts/components/lord-z/foundation.json",
                                    "path": "interfaces.head-neck.station.z_m",
                                    "method": hn.get("method"), "confidence": hn.get("confidence")},
            "shoulder_stations": shoulders,
            "shoulder_stations_note": "recorded for reference; NOT the cut: the garment's green collar "
                                      "rises above the shoulder stations, the head-neck station is what "
                                      "separates the head from the garment",
            "axes": {"up": blender.get("up", "+Z"), "forward": blender.get("forward", "-Y"),
                     "source": "foundation.coordinate_system.blender"},
            "_up": (up_i, up_s), "_forward": (fw_i, fw_s), "_lateral": lat_i}


def speckle_threshold(rules: dict) -> dict:
    absorb = (rules or {}).get("island_absorb") or {}
    if not isinstance(absorb.get("max_faces"), int):
        refuse("SURFACE_CLASS_UNRESOLVED", "the ownership rules carry no island_absorb.max_faces; the "
               "speckle threshold is read from the recorded rule and never typed")
    return {"max_faces": int(absorb["max_faces"]),
            "source": {"contract": "contracts/preserve/lord-z/ownership-rules.json",
                       "path": "island_absorb.max_faces", "rule": absorb.get("rule")}}


# --- geometry -------------------------------------------------------------------------------------


def green_components(F: np.ndarray, green: np.ndarray, n_vertices: int) -> np.ndarray:
    """Edge-connected component label per green face (labels are dense
    0..k-1). Two faces are connected when they share an edge (both
    endpoints), computed by min-label propagation with pointer jumping."""
    Fg = np.asarray(F, dtype=np.int64)[green]
    if len(Fg) == 0:
        return np.zeros(0, dtype=np.int64)
    E = np.sort(np.vstack([Fg[:, [0, 1]], Fg[:, [1, 2]], Fg[:, [2, 0]]]), axis=1)
    key = E[:, 0] * np.int64(n_vertices) + E[:, 1]
    face_of = np.tile(np.arange(len(Fg), dtype=np.int64), 3)
    order = np.argsort(key, kind="stable")
    key, face_of = key[order], face_of[order]
    same = key[1:] == key[:-1]                    # consecutive entries sharing an edge
    a, b = face_of[:-1][same], face_of[1:][same]  # (an edge with 3+ faces links them all in a chain)
    label = np.arange(len(Fg), dtype=np.int64)
    if len(a):
        while True:
            m = np.minimum(label[a], label[b])
            new = label.copy()
            np.minimum.at(new, a, m)
            np.minimum.at(new, b, m)
            new = new[new]
            if np.array_equal(new, label):
                break
            label = new
    return np.unique(label, return_inverse=True)[1].astype(np.int64)


def _nearest(P: np.ndarray, Q: np.ndarray, chunk: int = 32) -> float:
    """Exact min vertex-vertex distance between two point sets (inf when either is empty)."""
    if len(P) == 0 or len(Q) == 0:
        return float("inf")
    best = np.inf
    for i in range(0, len(P), chunk):
        d = np.linalg.norm(P[i:i + chunk, None, :] - Q[None, :, :], axis=2)
        best = min(best, float(d.min()))
    return best


def _r(x) -> float:
    return round(float(x), 6)


def _bbox(P: np.ndarray) -> dict:
    lo, hi = P.min(axis=0), P.max(axis=0)
    return {"min_m": [_r(v) for v in lo], "max_m": [_r(v) for v in hi], "extent_m": [_r(v) for v in hi - lo]}


# --- the selection --------------------------------------------------------------------------------


def select_eye_components(V, F, face_class, *, foundation: dict, rules: dict) -> EyeSelection:
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    face_class = np.asarray(face_class, dtype=np.int64)
    frame = frame_from_foundation(foundation)
    speck = speckle_threshold(rules)
    up_i, up_s = frame["_up"]
    fw_i, fw_s = frame["_forward"]
    lat_i = frame["_lateral"]
    z_head = frame["head_station_z_m"]

    centroid = V[F].mean(axis=1)
    height = up_s * V[:, up_i]                           # height along the up axis, per vertex
    # the head's own frame: every probe face whose centroid lies above the head-neck station
    head = up_s * centroid[:, up_i] > z_head
    if not head.any():
        refuse("SURFACE_CLASS_UNRESOLVED", "no probe face lies above the head-neck station", station_z_m=z_head)
    fwd = fw_s * centroid[head, fw_i]                    # larger = more forward
    fwd_front, fwd_back = float(fwd.max()), float(fwd.min())
    lat = centroid[head, lat_i]
    lat_mid = float((lat.min() + lat.max()) / 2.0)
    head_frame = {"faces": int(head.sum()),
                  "forward_extent_m": {"front": _r(fw_s * fwd_front), "back": _r(fw_s * fwd_back)},
                  "lateral_extent_m": [_r(lat.min()), _r(lat.max())], "lateral_midline_m": _r(lat_mid),
                  "rule": "faces whose centroid lies above the head-neck station; forward fraction 0 is "
                          "the head's most forward face and 1 its rearmost; bilateral is one component "
                          "on each side of the lateral midline of that extent"}

    green = np.flatnonzero(face_class == GREEN_CLASS)
    if green.size == 0:
        refuse("SURFACE_CLASS_UNRESOLVED", "the probe carries no cloth_green face; there is no green to "
               "separate the eyes from", green_faces=0)
    label = green_components(F, green, len(V))
    n_comp = int(label.max()) + 1
    sizes = np.bincount(label, minlength=n_comp)
    Fg = F[green]
    # per-component lowest vertex height (a component is ON the head when all of it is above the station)
    comp_min_h = np.full(n_comp, np.inf)
    np.minimum.at(comp_min_h, label, height[Fg].min(axis=1))
    on_head = comp_min_h > z_head
    comp_max_h = np.full(n_comp, -np.inf)
    np.maximum.at(comp_max_h, label, height[Fg].max(axis=1))
    is_speckle = sizes < speck["max_faces"]

    def describe(ci: int) -> dict:
        faces = green[label == ci]
        verts = np.unique(F[faces])
        c = centroid[faces].mean(axis=0)
        f_frac = (fwd_front - fw_s * c[fw_i]) / (fwd_front - fwd_back) if fwd_front > fwd_back else 0.0
        return {"component": int(ci), "faces": int(faces.size), "vertices": int(verts.size),
                "centroid_m": [_r(v) for v in c], "bbox": _bbox(V[verts]),
                "lowest_vertex_m": _r(comp_min_h[ci]),
                "forward_fraction": _r(f_frac),
                "lateral_side": "+" if c[lat_i] > lat_mid else "-",
                "speckle": bool(is_speckle[ci])}

    above = np.flatnonzero(on_head)
    islands_on_head = [describe(int(ci)) for ci in above]
    candidates, rejected = [], []
    for d in islands_on_head:
        if d["speckle"]:
            rejected.append({**d, "reason": f"speckle: fewer than {speck['max_faces']} faces "
                                            f"(ownership-rules island_absorb)"})
        elif d["forward_fraction"] > FORWARD_FRACTION_MAX:
            rejected.append({**d, "reason": f"not forward: fraction {d['forward_fraction']} > "
                                            f"{FORWARD_FRACTION_MAX} of the head's extent"})
        else:
            candidates.append(d)
    non_speckle_below = int(((~on_head) & (~is_speckle)).sum())
    base = {"rule": "Candidate L (Gary 2026-09-22): geometric, never a colour threshold",
            "green_class": GREEN_CLASS, "eye_class": EYE_CLASS,
            "green_faces": int(green.size), "green_components": n_comp,
            "green_components_non_speckle": int((~is_speckle).sum()),
            "green_components_non_speckle_below_head_station": non_speckle_below,
            "garment_green_highest_vertex_m": _r(comp_max_h[~is_speckle & ~on_head].max())
            if non_speckle_below else None,
            "head_station_z_m": z_head, "head_station_source": frame["head_station_source"],
            "shoulder_stations": frame["shoulder_stations"],
            "shoulder_stations_note": frame["shoulder_stations_note"],
            "axes": frame["axes"], "head_frame": head_frame,
            "speckle_threshold": speck,
            "decisions": {"comparable_ratio_min": {"kind": "DECISION", "value": COMPARABLE_RATIO_MIN,
                                                   "why": "a bilateral feature sampled at ~2 mm^2 per face "
                                                          "cannot differ by a quarter and be the same feature"},
                          "separation_m": {"kind": "DECISION", "value": SEPARATION_M,
                                           "why": "the 50 mm band of no green Gary's ruling names as the "
                                                  "authority; measured against every non-speckle green "
                                                  "vertex outside the pair"},
                          "forward_fraction_max": {"kind": "DERIVED", "value": FORWARD_FRACTION_MAX,
                                                   "why": "the front half of the head's own extent"}},
            "islands_on_head": islands_on_head, "rejected": rejected, "candidates": candidates}
    if len(candidates) != 2:
        refuse("SURFACE_CLASS_UNRESOLVED",
               f"{len(candidates)} forward non-speckle green component(s) lie on the head, not the bilateral "
               f"pair; sizes {[c['faces'] for c in candidates]}; the eye origin is read from a proven pair or "
               f"not at all", **base)
    a, b = candidates
    if a["lateral_side"] == b["lateral_side"]:
        refuse("SURFACE_CLASS_UNRESOLVED", f"both candidates lie on the {a['lateral_side']} side of the head's "
               f"lateral midline; the pair is not bilateral", **base)
    ratio = min(a["faces"], b["faces"]) / max(a["faces"], b["faces"])
    if ratio < COMPARABLE_RATIO_MIN:
        refuse("SURFACE_CLASS_UNRESOLVED", f"candidate face counts {a['faces']} and {b['faces']} (ratio "
               f"{ratio:.3f}) are not comparable (min {COMPARABLE_RATIO_MIN})", ratio=_r(ratio), **base)

    pair = [a["component"], b["component"]]
    pair_mask = np.isin(label, pair)
    other_mask = (~pair_mask) & (~is_speckle[label])
    speck_mask = is_speckle[label]
    Q_other = V[np.unique(Fg[other_mask])]
    Q_speck = V[np.unique(Fg[speck_mask])]
    seps = []
    for d, other_ci in ((a, b["component"]), (b, a["component"])):
        P = V[np.unique(Fg[label == d["component"]])]
        seps.append({"component": d["component"], "faces": d["faces"],
                     "nearest_other_green_m": _r(_nearest(P, Q_other)),
                     "nearest_speckle_m": _r(_nearest(P, Q_speck)),
                     "to_other_eye_m": _r(_nearest(P, V[np.unique(Fg[label == other_ci])]))})
    base["separation"] = seps
    short = [s for s in seps if s["nearest_other_green_m"] < SEPARATION_M]
    if short:
        refuse("SURFACE_CLASS_UNRESOLVED", "a candidate is within the separation margin of other non-speckle "
               "green: " + ", ".join(f"component {s['component']} at {s['nearest_other_green_m']} m" for s in short)
               + f" (min {SEPARATION_M} m)", **base)

    face_ids = np.sort(green[pair_mask])
    out = face_class.copy()
    out[face_ids] = EYE_CLASS
    verts = np.unique(F[face_ids])
    base["selected"] = {"components": [a, b], "faces": int(face_ids.size), "vertices": int(verts.size),
                        "size_ratio": _r(ratio), "bbox": _bbox(V[verts]),
                        "vertex_mean_m": [_r(v) for v in V[verts].mean(axis=0)],
                        "reclassified_to": EYE_CLASS,
                        "face_ids_sha256": hashlib.sha256(face_ids.tobytes()).hexdigest()}
    base["mouth_line"] = {"status": "UNKNOWN",
                          "why": "no mouth-line feature was located and none is invented (Gary 2026-09-22)"}
    return EyeSelection(face_ids, out, base)
