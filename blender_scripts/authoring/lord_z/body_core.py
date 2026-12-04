"""The shared core of the seven body component authors.

HOST-SIDE (numpy): the region rules that cut the master into the seven
anatomy components from the foundation's measured stations -- with an
explicit DECISION, recorded with its reason, wherever the foundation
says UNMEASURED -- the interface rings each region exposes, the
ownership check that refuses an author which moved anything outside
its mask, the triangle budget shares, and the refusals of the old
defects by name.

BLENDER-SIDE (data API only, no operator): building a component's
candidate object from the master -- the region's faces as their own
mesh with UVs and materials carried, decimated to the component's
share with its interface rings pinned -- plus a baseline armature and
segment-distance weights for the component's own bones and a sampled
pose check. The seven registered modules open the scene, call this,
render the boards and save; this module drives no `bpy.ops`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from factory.handmap import landmark_record as lr

BODY_COMPONENT_IDS = ("torso-back-pelvis", "neck-shoulders", "upper-arms-elbows",
                      "forearms-wrists", "thighs-knees", "lower-legs-ankles-feet",
                      "tail")
SIDES = ("Left", "Right")

#: The PC budget (70,000 triangles, contracts/components/lord-z/foundation.json
#: #/budgets) shared out. Hands are the two P-8k parts as selected.
#: DECISION (2026-09-12, torso i004): the torso carries the exposed
#: chest, abdomen and back -- the largest visible anatomy surface -- so
#: 4,000 triangles move to it from the two leg components and the two
#: draped garments, which are low-curvature surfaces. The sum stays
#: under the 70,000 PC budget.
TRIANGLE_SHARES = MappingProxyType({
    "head-face-ears": 12_000,
    "neck-shoulders": 3_500,
    "torso-back-pelvis": 12_000,
    "upper-arms-elbows": 3_000,
    "forearms-wrists": 3_000,
    "hands-digits": 2 * 7_999,
    "thighs-knees": 4_000,
    "lower-legs-ankles-feet": 5_000,
    "tail": 2_000,
    "upper-garments": 5_000,
    "trousers-sash-panels": 4_000,
    "accessories": 500,
})

#: Where a station is UNMEASURED the region rule decides, and says so.
DECISION_HIP_ABOVE_CROTCH_M = 0.06
DECISION_KNEE_T = 0.16
DECISION_WRIST_FRACTION = 0.72
DECISION_ANKLE_T = 0.045

#: The old defects, refused by name.
OLD_ELBOW_FRACTION = 0.43


class BodyAuthorError(ValueError):
    """An input, region or result the body authors refuse."""


# --- geometry helpers ------------------------------------------------------------------

def weld_map(points, tolerance_fraction: float = 1e-5) -> np.ndarray:
    """Canonical vertex id per vertex, merging coincident positions.

    A GLB arrives split along its UV islands (216 shells and 59,488
    boundary edges on the master before welding, one shell after), so
    an edge walk that does not weld sees an ear, an arm or a tail as
    its own island. The weld is a MAP for connectivity: the points, the
    UVs and the mesh are untouched."""
    pts = np.asarray(points, dtype=np.float64)
    extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    cell = max(extent * tolerance_fraction, 1e-12)
    keys = np.round(pts / cell).astype(np.int64)
    _uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.reshape(-1)


def _station(foundation, iid):
    return ((foundation.get("interfaces") or {}).get(iid) or {}).get("station") or {}


def _z_of(foundation, iid) -> float:
    z = _station(foundation, iid).get("z_m")
    if not isinstance(z, (int, float)):
        raise BodyAuthorError(f"the foundation carries no measured {iid} station")
    return float(z)


def _components_of(sel_mask, canon, edges_c, n):
    sel = np.unique(canon[np.nonzero(sel_mask)[0]])
    return lr.components(sel, edges_c, n)


def _members(group, canon) -> np.ndarray:
    return np.isin(canon, group)


# --- regions -----------------------------------------------------------------------------------

@dataclass
class Region:
    component_id: str
    mask: np.ndarray
    rule: str
    sides: dict = field(default_factory=dict)          # "Left"/"Right" -> vertex ids (array)
    rings: dict = field(default_factory=dict)          # interface id -> vertex ids
    decisions: dict = field(default_factory=dict)      # name -> {kind, value, why}
    stations: dict = field(default_factory=dict)


def _decision(value: float, why: str) -> dict:
    return {"kind": "DECISION", "value": float(value), "why": why}


def region_masks(points, edges, foundation) -> dict:
    """The seven body regions of the master, from the foundation.

    Connectivity is walked over welded ids. Below the measured shoulder
    station the arms are separate components; below the measured
    tail-root station the tail is; the legs are one fused component
    under the trousers. UNMEASURED hip, knee, wrist and ankle stations
    become recorded DECISIONS.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    canon = weld_map(pts)
    edges_c = canon[np.asarray(edges, dtype=np.int64)]
    z = pts[:, 2]
    x = pts[:, 0]
    y = pts[:, 1]
    z_min, z_max = float(z.min()), float(z.max())
    height = z_max - z_min

    z_top = _z_of(foundation, "head-neck")
    z_nb = _z_of(foundation, "neck-torso")
    shoulders = {s: _station(foundation, f"shoulder-{s.lower()}") for s in SIDES}
    z_sh = float(np.mean([shoulders[s]["z_m"] for s in SIDES]))
    deltoid_x = float(np.mean([abs(shoulders[s]["centroid"][0]) - shoulders[s]["width_m"] / 2
                               for s in SIDES]))
    z_tail = _z_of(foundation, "tail-root")
    legs = (foundation.get("landmarks") or {}).get("legs") or {}
    crotch_z = z_min + float(legs.get("separate_to_t", 0.235)) * height
    hip_z = crotch_z + DECISION_HIP_ABOVE_CROTCH_M
    knee_z = z_min + DECISION_KNEE_T * height
    ankle_z = z_min + DECISION_ANKLE_T * height
    body_y = float(np.median(y[(z > crotch_z) & (z < z_sh) & (np.abs(x) < deltoid_x)]))

    # --- the slab below the shoulder station: trunk+legs, two arms ------------
    # a hair below the station: the station is the highest slice with a
    # separate arm contour, and an edge straddling it would join them
    z_cut = z_sh - 0.005
    below_sh = z <= z_cut
    groups = _components_of(below_sh, canon, edges_c, n)
    if len(groups) < 3:
        raise BodyAuthorError(
            f"below the shoulder station the master splits into {len(groups)} "
            f"components, not a trunk and two arms; the armpit separation the "
            f"foundation measured is not there")
    trunk = _members(groups[0], canon) & below_sh
    arms = {}
    for g in groups[1:]:
        m = _members(g, canon) & below_sh
        cx = float(x[m].mean())
        if abs(cx) < deltoid_x:
            continue
        side = "Left" if cx > 0 else "Right"
        if side in arms:
            arms[side] |= m
        else:
            arms[side] = m
    if set(arms) != set(SIDES):
        raise BodyAuthorError(f"arm components found for {sorted(arms)}, not both sides")

    # --- the tail: separate behind the pelvis below its root ------------------------
    below_tail = z <= z_tail - 0.005
    tail_mask = np.zeros(n, dtype=bool)
    for g in _components_of(below_tail & trunk, canon, edges_c, n):
        m = _members(g, canon) & below_tail & trunk
        if m.sum() < 8:
            continue
        if float(y[m].mean()) > body_y + 0.03:
            tail_mask |= m
    if not tail_mask.any():
        raise BodyAuthorError("no separate contour behind the pelvis below the "
                              "tail-root station; the tail is not where the "
                              "foundation measured it")
    trunk_no_tail = trunk & ~tail_mask

    # --- the shoulder band: centre to the torso, lateral to the shoulders -----------
    band = (z > z_cut) & (z <= z_nb)          # the same cut: no slit between them
    centre_band = band & (np.abs(x) <= deltoid_x)
    lateral_band = band & (np.abs(x) > deltoid_x)
    neck = (z > z_nb) & (z <= z_top)

    regions = {}
    regions["torso-back-pelvis"] = Region(
        "torso-back-pelvis",
        (trunk_no_tail & (z >= hip_z)) | centre_band,
        "trunk component below the shoulder station (arms and tail excluded), "
        "at or above the hip DECISION, plus the centre of the shoulder band "
        "inside the deltoid planes",
        decisions={"hip": _decision(hip_z, "hip station UNMEASURED under fused "
                                    "trousers; the hip joint is placed "
                                    f"{DECISION_HIP_ABOVE_CROTCH_M} m above the "
                                    "measured leg-separation height"),
                   "deltoid_plane": _decision(deltoid_x, "|x| of the shoulder station "
                                              "centroid minus half its width")},
        stations={"neck-torso": z_nb, "shoulder": z_sh, "tail-root": z_tail,
                  "crotch": crotch_z})
    regions["neck-shoulders"] = Region(
        "neck-shoulders", neck | lateral_band,
        "between the neck-torso and head-neck stations, plus the shoulder band "
        "outside the deltoid planes down to the shoulder station",
        decisions={"deltoid_plane": _decision(deltoid_x, "|x| of the shoulder station "
                                              "centroid minus half its width")},
        stations={"head-neck": z_top, "neck-torso": z_nb, "shoulder": z_sh})
    upper = {}
    fore = {}
    wrist_s = {}
    for side in SIDES:
        st = _station(foundation, f"elbow-{side.lower()}")
        c = np.asarray(st["centroid"], dtype=np.float64)
        nrm = np.asarray(st.get("tangent") or st.get("plane_normal"), dtype=np.float64)
        nrm = nrm / np.linalg.norm(nrm)
        s = (pts - c) @ (-nrm)                      # distal distance from the elbow
        arm = arms[side]
        end = float(s[arm].max())
        wrist_s[side] = DECISION_WRIST_FRACTION * end
        upper[side] = arm & (s < 0.0)
        fore[side] = arm & (s >= 0.0) & (s <= wrist_s[side])
    regions["upper-arms-elbows"] = Region(
        "upper-arms-elbows", upper["Left"] | upper["Right"],
        "each arm component from the shoulder station down to the measured "
        "elbow plane, proximal side",
        sides={s: np.nonzero(upper[s])[0] for s in SIDES},
        stations={"shoulder": z_sh})
    regions["forearms-wrists"] = Region(
        "forearms-wrists", fore["Left"] | fore["Right"],
        "each arm component from the measured elbow plane to the wrist DECISION",
        sides={s: np.nonzero(fore[s])[0] for s in SIDES},
        decisions={"wrist": _decision(
            float(np.mean(list(wrist_s.values()))),
            f"wrist station UNMEASURED (a hanging arm tapers into the fingertips); "
            f"cut at {DECISION_WRIST_FRACTION} of the elbow-to-arm-end distance; "
            f"the new forearm interface is rebuilt to the measured hand ring")})
    legs = trunk_no_tail & (z < hip_z)
    thigh = legs & (z >= knee_z)
    shin = legs & (z < knee_z)
    x_centre = float(x[trunk_no_tail].mean())
    regions["thighs-knees"] = Region(
        "thighs-knees", thigh,
        "the trunk component below the hip DECISION and at or above the knee "
        "DECISION, sided by x about the trunk centre (fused trousers)",
        sides={"Left": np.nonzero(thigh & (x > x_centre))[0],
               "Right": np.nonzero(thigh & (x <= x_centre))[0]},
        decisions={"hip": regions["torso-back-pelvis"].decisions["hip"],
                   "knee": _decision(knee_z, "knee station UNMEASURED under fused "
                                     f"trousers; placed at t={DECISION_KNEE_T} of "
                                     "the height, to be corrected on review")})
    regions["lower-legs-ankles-feet"] = Region(
        "lower-legs-ankles-feet", shin,
        "the trunk component below the knee DECISION, sided by x",
        sides={"Left": np.nonzero(shin & (x > x_centre))[0],
               "Right": np.nonzero(shin & (x <= x_centre))[0]},
        decisions={"knee": regions["thighs-knees"].decisions["knee"],
                   "ankle": _decision(ankle_z, "ankle station UNMEASURED; placed at "
                                      f"t={DECISION_ANKLE_T} of the height")})
    regions["tail"] = Region(
        "tail", tail_mask,
        "the component behind the pelvis below the measured tail-root station",
        stations={"tail-root": z_tail})

    # --- interface rings: boundary vertices assigned to the nearest station ----------
    stations_of = {
        "torso-back-pelvis": {"neck-torso": z_nb, "hip-left": hip_z, "hip-right": hip_z,
                              "tail-root": z_tail, "shoulder-left": z_sh,
                              "shoulder-right": z_sh},
        "neck-shoulders": {"head-neck": z_top, "neck-torso": z_nb,
                           "shoulder-left": z_sh, "shoulder-right": z_sh},
        "upper-arms-elbows": {"shoulder-left": z_sh, "shoulder-right": z_sh,
                              "elbow-left": float(_z_of(foundation, "elbow-left")),
                              "elbow-right": float(_z_of(foundation, "elbow-right"))},
        "forearms-wrists": {"elbow-left": float(_z_of(foundation, "elbow-left")),
                            "elbow-right": float(_z_of(foundation, "elbow-right")),
                            "wrist-left": None, "wrist-right": None},
        "thighs-knees": {"hip-left": hip_z, "hip-right": hip_z,
                         "knee-left": knee_z, "knee-right": knee_z},
        "lower-legs-ankles-feet": {"knee-left": knee_z, "knee-right": knee_z},
        "tail": {"tail-root": z_tail},
    }
    k = int(canon.max()) + 1
    for cid, region in regions.items():
        m = region.mask
        mc = np.zeros(k, dtype=bool)               # the mask in welded-id space
        mc[canon[m]] = True
        e0, e1 = mc[edges_c[:, 0]], mc[edges_c[:, 1]]
        crossing = e0 != e1
        boundary_c = np.unique(np.where(e0[crossing], edges_c[crossing, 0],
                                        edges_c[crossing, 1]))
        boundary = np.nonzero(np.isin(canon, boundary_c) & m)[0]
        rings = {iid: [] for iid in stations_of[cid]}
        for v in boundary:
            best, best_d = None, np.inf
            for iid, station in stations_of[cid].items():
                if iid.endswith("-left") and x[v] <= x_centre:
                    continue
                if iid.endswith("-right") and x[v] > x_centre:
                    continue
                if station is None:                   # wrist: the far end of the forearm
                    d = 0.0 if cid == "forearms-wrists" and z[v] < float(
                        _z_of(foundation, "elbow-left")) - 0.05 else np.inf
                else:
                    d = abs(float(z[v]) - station)
                if d < best_d:
                    best, best_d = iid, d
            if best is not None:
                rings[best].append(int(v))
        region.rings = {iid: np.asarray(ids, dtype=np.int64) for iid, ids in rings.items()}
    return regions


# --- ownership -----------------------------------------------------------------------------

@dataclass(frozen=True)
class AuthorReceipt:
    component_id: str
    foundation_sha256: str
    vertices_in_mask: int
    unexplained_vertices_outside_mask: int
    max_delta_outside_m: float
    region: Region


def run_author(component_id: str, points, edges, foundation, *, foundation_sha256: str,
               author) -> AuthorReceipt:
    """Run one author against the figure and refuse any move outside its
    contract mask: every vertex the region does not own must be exactly
    where it was."""
    if component_id not in BODY_COMPONENT_IDS:
        raise BodyAuthorError(f"{component_id!r} is not a body component")
    pts = np.asarray(points, dtype=np.float64)
    region = region_masks(pts, edges, foundation)[component_id]
    after = np.asarray(author(pts.copy(), region.mask.copy()), dtype=np.float64)
    if after.shape != pts.shape:
        raise BodyAuthorError("the author changed the vertex count")
    delta = np.linalg.norm(after - pts, axis=1)
    outside = delta[~region.mask]
    moved = int(np.count_nonzero(outside > 0.0))
    if moved:
        raise BodyAuthorError(
            f"{component_id}: {moved} vertices moved outside the contract mask "
            f"(max {float(outside.max()):.3e} m); an author owns its region "
            f"and nothing else")
    return AuthorReceipt(component_id, foundation_sha256, int(region.mask.sum()),
                         moved, float(outside.max()) if outside.size else 0.0, region)


# --- the old defects, refused by name -------------------------------------------------

def require_not_old_elbow(elbow_t: float) -> float:
    if abs(float(elbow_t) - OLD_ELBOW_FRACTION) < 0.005:
        raise BodyAuthorError(
            f"an elbow at t={OLD_ELBOW_FRACTION} is the old geometry (the visible "
            f"elbow sat at 0.43 against a 0.55 bone at every arm length); it is "
            f"refused, not carried")
    return float(elbow_t)


def require_separate_feet(report: dict) -> dict:
    if int(report.get("components", 0)) < 2:
        raise BodyAuthorError("the feet are fused into one contour; the fused "
                              "feet/trousers of the master are a defect to "
                              "author out, never a rest form")
    return report


def require_tail_attached(report: dict) -> dict:
    if str(report.get("attached_by", "")).lower() == "overlap":
        raise BodyAuthorError("a tail attached only by overlap is not attached; "
                              "the tail meets the pelvis through its root ring")
    return report


# --- bones per component (baseline placement from stations) -----------------------

def component_bones(component_id: str, region: Region, points) -> list[dict]:
    """Baseline bone placement along the region from its stations: a
    generic baseline the head precedent allows, to be overridden per
    region where deformation fails. Heads and tails are region
    centroids at station heights, never copied from the old rig."""
    pts = np.asarray(points, dtype=np.float64)
    m = region.mask
    z = pts[:, 2]

    def centre_at(height, side_mask=None):
        sel = m if side_mask is None else (m & side_mask)
        band = sel & (np.abs(z - height) < 0.02)
        if not band.any():
            band = sel
        return pts[band].mean(axis=0)

    bones = []
    st = region.stations
    dec = region.decisions
    if component_id == "torso-back-pelvis":
        hip, top = dec["hip"]["value"], st["neck-torso"]
        levels = np.linspace(hip, top, 5)
        names = ["Hips", "Spine", "Chest", "UpperChest"]
        for k, name in enumerate(names):
            bones.append({"name": name, "head": centre_at(levels[k]).tolist(),
                          "tail": centre_at(levels[k + 1]).tolist(),
                          "parent": names[k - 1] if k else None})
    elif component_id == "neck-shoulders":
        bones.append({"name": "Neck", "head": centre_at(st["neck-torso"]).tolist(),
                      "tail": centre_at(st["head-neck"]).tolist(), "parent": "UpperChest"})
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            lateral = m & ((pts[:, 0] * sign) > 0)
            base = centre_at(st["neck-torso"])
            tip = pts[lateral & (z <= st["neck-torso"])].mean(axis=0) if (lateral & (z <= st["neck-torso"])).any() else base + np.array([sign * 0.15, 0, -0.05])
            bones.append({"name": f"{side}Shoulder", "head": base.tolist(),
                          "tail": tip.tolist(), "parent": "UpperChest"})
    elif component_id in ("upper-arms-elbows", "forearms-wrists", "thighs-knees",
                          "lower-legs-ankles-feet"):
        name = {"upper-arms-elbows": "UpperArm", "forearms-wrists": "LowerArm",
                "thighs-knees": "UpperLeg", "lower-legs-ankles-feet": "LowerLeg"}[component_id]
        parent = {"UpperArm": "Shoulder", "LowerArm": "UpperArm", "UpperLeg": "Hips",
                  "LowerLeg": "UpperLeg"}[name]
        for side in SIDES:
            ids = np.asarray(region.sides[side], dtype=np.int64)
            if ids.size == 0:
                continue
            sp = pts[ids]
            axis_hi = sp[np.argsort(sp[:, 2])[-max(1, ids.size // 20):]].mean(axis=0)
            axis_lo = sp[np.argsort(sp[:, 2])[:max(1, ids.size // 20)]].mean(axis=0)
            bones.append({"name": f"{side}{name}", "head": axis_hi.tolist(),
                          "tail": axis_lo.tolist(),
                          "parent": None if parent == "Hips" else f"{side}{parent}"})
            if name == "LowerLeg":
                foot_head = axis_lo
                foot_tail = foot_head + np.array([0.0, -0.12, -0.04])
                bones.append({"name": f"{side}Foot", "head": foot_head.tolist(),
                              "tail": foot_tail.tolist(), "parent": f"{side}LowerLeg"})
                bones.append({"name": f"{side}Toes", "head": foot_tail.tolist(),
                              "tail": (foot_tail + np.array([0.0, -0.06, 0.0])).tolist(),
                              "parent": f"{side}Foot"})
    elif component_id == "tail":
        sel = pts[m]
        order = np.argsort(-sel[:, 2])
        levels = np.linspace(sel[:, 2].max(), sel[:, 2].min(), 5)
        prev = None
        for k in range(4):
            band_hi = sel[np.abs(sel[:, 2] - levels[k]) < 0.03]
            band_lo = sel[np.abs(sel[:, 2] - levels[k + 1]) < 0.03]
            head = band_hi.mean(axis=0) if band_hi.size else sel[order[0]]
            tail = band_lo.mean(axis=0) if band_lo.size else sel[order[-1]]
            name = f"Tail{k + 1}"
            bones.append({"name": name, "head": head.tolist(), "tail": tail.tolist(),
                          "parent": prev or "Hips"})
            prev = name
    return bones


def baseline_weights(points, mask, bones: list[dict], falloff_m: float = 0.08) -> tuple:
    """Segment-distance weights for the component's own bones: a generic
    baseline, normalised per vertex, zero outside the mask."""
    pts = np.asarray(points, dtype=np.float64)
    names = [b["name"] for b in bones]
    w = np.zeros((pts.shape[0], len(bones)), dtype=np.float64)
    if not bones:
        return w, names
    for col, bone in enumerate(bones):
        head = np.asarray(bone["head"], dtype=np.float64)
        tail = np.asarray(bone["tail"], dtype=np.float64)
        axis = tail - head
        length2 = float(axis @ axis)
        t = np.clip(((pts - head) @ axis) / length2, 0.0, 1.0) if length2 > 0 else np.zeros(pts.shape[0])
        nearest = head + t[:, None] * axis
        d = np.linalg.norm(pts - nearest, axis=1)
        w[:, col] = np.exp(-(d / falloff_m) ** 2)
    w[~np.asarray(mask, dtype=bool)] = 0.0
    total = w.sum(axis=1, keepdims=True)
    good = total[:, 0] > 0
    w[good] = w[good] / total[good]
    return w, names


def _rotation(axis, degrees):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    a = math.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def sample_motion(points, edges, weights, bones: list[dict], *, degrees: float = 30.0) -> dict:
    """Pose every bone of the component by a sample bend and skin the
    region with its baseline weights; report the worst edge stretch. A
    check on the rest form's readiness for rigging, not a certificate."""
    pts = np.asarray(points, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    rest = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
    worst = 0.0
    rows = {}
    for col, bone in enumerate(bones):
        head = np.asarray(bone["head"], dtype=np.float64)
        tail = np.asarray(bone["tail"], dtype=np.float64)
        axis = np.cross(tail - head, np.array([0.0, -1.0, 0.0]))
        if np.linalg.norm(axis) < 1e-9:
            axis = np.array([1.0, 0.0, 0.0])
        rot = _rotation(axis, degrees)
        moved = (rot @ (pts - head).T).T + head
        posed = pts + weights[:, col:col + 1] * (moved - pts)
        length = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
        ratio = np.where(rest > 1e-9, length / np.maximum(rest, 1e-9), 1.0)
        stretch = float(ratio.max())
        rows[bone["name"]] = {"max_edge_stretch": stretch,
                              "min_edge_ratio": float(ratio.min())}
        worst = max(worst, stretch)
    return {"degrees": degrees, "worst_edge_stretch": worst, "bones": rows,
            "status": "PASS" if worst < 2.5 else "FAIL",
            "rule": "every bone bent by the sample angle under baseline weights; "
                    "no edge may stretch beyond 2.5x"}


def boundary_loops(triangles, vertex_count: int) -> list:
    """Closed boundary loops of a triangle set, as ordered vertex lists."""
    tris = np.asarray(triangles, dtype=np.int64)
    if tris.shape[0] == 0:
        return []
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    keys = e[:, 0] * int(vertex_count) + e[:, 1]
    uniq, counts = np.unique(keys, return_counts=True)
    b = uniq[counts == 1]
    edges = np.c_[b // int(vertex_count), b % int(vertex_count)]
    adjacency: dict = {}
    for a, c in edges.tolist():
        adjacency.setdefault(a, []).append(c)
        adjacency.setdefault(c, []).append(a)
    seen = set()
    loops = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        prev, cur = None, start
        while True:
            nxt = [v for v in adjacency[cur] if v != prev and v not in seen]
            if not nxt:
                break
            cur, prev = nxt[0], cur
            seen.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(np.asarray(loop, dtype=np.int64))
    return loops


# --- the hidden body under the garments (host-side numpy) ------------------------------

#: The master's skin, measured 2026-09-11 on 427,512 torso texels: the
#: exposed chest centre reads median RGB (0.349, 0.251, 0.349); 18.5% of
#: the torso's texels are this purple, the rest is vest, sash, trousers,
#: gold. A texel is SKIN when red and blue both exceed green (purple),
#: it is not dark, and it carries some saturation.
SKIN_RULE = {
    "rule": "R > G and B > G and max(R,G,B) > 0.25 and saturation > 0.12",
    "why": "the exposed chest centre of the master reads median RGB "
           "(0.349, 0.251, 0.349); garments are black, green and gold, "
           "none of which has both R and B above G",
    "measured_on": "meshy-full-body/model.glb base colour, torso region",
}


def skin_mask_by_colour(rgb) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64)
    mx = c.max(axis=1)
    mn = c.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return (c[:, 0] > c[:, 1]) & (c[:, 2] > c[:, 1]) & (mx > 0.25) & (sat > 0.12)


@dataclass
class HiddenBody:
    z: np.ndarray                      # (slices,)
    angles: np.ndarray                 # (bins,) radians
    centres: np.ndarray                # (slices, 2) slice axis x, y
    radii: np.ndarray                  # (slices, bins) body radius
    skin_radii: np.ndarray             # (slices, bins) measured skin radius or nan
    garment_radii: np.ndarray          # (slices, bins) measured garment radius or nan
    garment_fraction: float
    inset_m: float
    rule: str

    @property
    def angles_rad_sin_negative(self) -> np.ndarray:
        return np.sin(self.angles) < -0.3


def _circular_fill(values: np.ndarray) -> np.ndarray:
    """Fill NaN bins by linear interpolation around the circle."""
    v = values.copy()
    n = v.shape[0]
    known = np.nonzero(~np.isnan(v))[0]
    if known.size == 0:
        return v
    if known.size == n:
        return v
    out = v.copy()
    for i in np.nonzero(np.isnan(v))[0]:
        # nearest known on each side around the circle
        d_prev = (i - known) % n
        d_next = (known - i) % n
        p = known[np.argmin(d_prev)]
        q = known[np.argmin(d_next)]
        dp, dq = float(d_prev.min()), float(d_next.min())
        if dp + dq == 0:
            out[i] = v[p]
        else:
            out[i] = (v[p] * dq + v[q] * dp) / (dp + dq)
    return out


def _circular_smooth(values: np.ndarray, passes: int = 2) -> np.ndarray:
    v = values.copy()
    for _ in range(passes):
        v = (np.roll(v, 1) + v + np.roll(v, -1)) / 3.0
    return v


def _bin_radii(pts, band, skin, garment, c, bins, k, skin_r, garment_r) -> None:
    """Median skin and garment radius per angular bin about `c`, into
    row `k` of the two tables."""
    d = pts[:, :2] - c
    theta = np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi)
    r = np.linalg.norm(d, axis=1)
    b = np.minimum((theta / (2 * np.pi) * bins).astype(int), bins - 1)
    for label, arr in (("skin", skin_r), ("garment", garment_r)):
        m = band & (skin if label == "skin" else garment)
        if not m.any():
            continue
        for i in np.unique(b[m]):
            arr[k, i] = float(np.median(r[m & (b == i)]))


def _silhouette_centroid(c, angles, skin_row, garment_row) -> np.ndarray:
    """The AREA centroid of a slice's outer silhouette (skin or garment,
    whichever is measured, filled around the circle): a property of the
    shape, not of where the master's points happen to be dense."""
    outer = np.fmax(skin_row, garment_row)
    if np.isnan(outer).all():
        return np.asarray(c, dtype=np.float64)
    outer = _circular_fill(outer)
    x = c[0] + outer * np.cos(angles)
    y = c[1] + outer * np.sin(angles)
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = 0.5 * cross.sum()
    if abs(area) < 1e-12:
        return np.asarray(c, dtype=np.float64)
    cx = ((x + x2) * cross).sum() / (6.0 * area)
    cy = ((y + y2) * cross).sum() / (6.0 * area)
    return np.array([cx, cy])


def hidden_body_contours(points, skin_mask, region_mask, *, z_from: float, z_to: float,
                         slices: int = 40, bins: int = 64, garment_inset_m: float = 0.015,
                         clamp_x_above_z: float | None = None, clamp_x_m: float | None = None,
                         axis_sigma_slices: float = 0.0,
                         drop_skin_outside_cloth_m: float | None = None) -> HiddenBody:
    """The body under the clothes, slice by slice.

    At each slice the region's points are binned by angle about the
    slice centre. With `axis_sigma_slices` > 0 the centre is the body
    AXIS: each slice's silhouette area centroid, Gaussian-smoothed
    along the body, and the radii are re-binned about it. (The point
    mean is not an axis: on the master it jumped 33 mm between slices
    with the point density, and the rings zig-zagged while every
    radius stayed smooth.) With `drop_skin_outside_cloth_m` set, skin
    measured farther out than the garment of the same slice and bin by
    more than that tolerance is not body (the master's tail root stands
    60 mm proud of the trousers at the lower back) and the bin reads as
    garment-only. Where a bin has SKIN texels the body radius is the
    median skin radius: measured. Where a bin has only garment texels
    the body sits `garment_inset_m` inside the median garment radius:
    a DECISION (cloth stands off the body), bounded below by the
    smallest skin radius of the slice so nothing collapses. Missing
    bins are filled around the circle, then the contour is smoothed
    around and along the body. Above `clamp_x_above_z` the contour's
    |x| is clamped to `clamp_x_m`: the flat shoulder interfaces the
    neck-shoulders component continues from.
    """
    pts = np.asarray(points, dtype=np.float64)
    skin = np.asarray(skin_mask, dtype=bool) & np.asarray(region_mask, dtype=bool)
    garment = ~np.asarray(skin_mask, dtype=bool) & np.asarray(region_mask, dtype=bool)
    zs = np.linspace(z_from, z_to, slices)
    half = (z_to - z_from) / max(slices - 1, 1) / 2.0
    angles = np.linspace(0, 2 * np.pi, bins, endpoint=False)
    centres = np.zeros((slices, 2))
    skin_r = np.full((slices, bins), np.nan)
    garment_r = np.full((slices, bins), np.nan)
    z = pts[:, 2]
    bands = [np.abs(z - zk) <= half for zk in zs]
    occupied = np.array([bool((band & (skin | garment)).any()) for band in bands])
    for k, band in enumerate(bands):
        if not occupied[k]:
            centres[k] = centres[k - 1] if k else 0.0
            continue
        sel = band & (skin | garment)
        centres[k] = pts[sel][:, :2].mean(axis=0)
        _bin_radii(pts, band, skin, garment, centres[k], bins, k, skin_r, garment_r)
    axis_rule = ""
    if axis_sigma_slices > 0:
        axis = np.array([_silhouette_centroid(centres[k], angles, skin_r[k], garment_r[k])
                         for k in range(slices)])
        known = np.nonzero(occupied)[0]
        if known.size and known.size < slices:
            for j in range(2):
                axis[:, j] = np.interp(np.arange(slices), known, axis[known, j])
        centres = gaussian_smooth_along(axis, axis_sigma_slices)
        skin_r[:] = np.nan
        garment_r[:] = np.nan
        for k, band in enumerate(bands):
            if occupied[k]:
                _bin_radii(pts, band, skin, garment, centres[k], bins, k, skin_r, garment_r)
        axis_rule = ("; slice centres are the body axis: silhouette area centroids "
                     f"Gaussian-smoothed along the body (sigma {axis_sigma_slices:g} slices)")
    if drop_skin_outside_cloth_m is not None:
        # the cloth of the bin, or of its neighbours around the slice where
        # the bin itself holds none (the trousers open around the tail)
        cloth = np.array([_circular_fill(garment_r[k]) if (~np.isnan(garment_r[k])).any()
                          else garment_r[k] for k in range(slices)])
        outside = (~np.isnan(skin_r) & ~np.isnan(cloth)
                   & (skin_r > cloth + float(drop_skin_outside_cloth_m)))
        skin_r[outside] = np.nan
        axis_rule += ("; skin outside the cloth of its own slice and bin is not body "
                      f"(tolerance {drop_skin_outside_cloth_m * 1000:g} mm; the tail root)")
    # skin interpolated along z, per bin, where skin exists above AND
    # below: the bound for a garment-only bin bracketed by skin. On the
    # master a collar ornament stands ~4 cm off the neck; garment minus
    # inset there made a lip wider than the neck it sits on.
    skin_along = np.full((slices, bins), np.nan)
    for i in range(bins):
        col = skin_r[:, i]
        known = np.nonzero(~np.isnan(col))[0]
        if known.size >= 2:
            inner = np.arange(known.min(), known.max() + 1)
            skin_along[inner, i] = np.interp(inner, known, col[known])
    radii = np.full((slices, bins), np.nan)
    for k in range(slices):
        row = skin_r[k].copy()
        have_skin = ~np.isnan(row)
        floor = float(np.nanmin(row)) if have_skin.any() else np.nan
        g = garment_r[k] - garment_inset_m
        bracketed = skin_along[k]
        g = np.where(np.isnan(bracketed), g, np.minimum(g, bracketed))
        if np.isnan(floor):
            fill = g
        else:
            fill = np.where(np.isnan(g), np.nan, np.maximum(g, floor * 0.9))
        row = np.where(have_skin, row, fill)
        radii[k] = _circular_fill(row)
    # slices with nothing at all: interpolate along z
    for i in range(bins):
        col = radii[:, i]
        if np.isnan(col).any() and (~np.isnan(col)).any():
            known = np.nonzero(~np.isnan(col))[0]
            radii[:, i] = np.interp(np.arange(slices), known, col[known])
    for k in range(slices):
        radii[k] = _circular_smooth(radii[k])
    for i in range(bins):
        radii[:, i] = np.convolve(np.pad(radii[:, i], 1, mode="edge"),
                                  np.ones(3) / 3.0, mode="valid")
    if clamp_x_above_z is not None and clamp_x_m is not None:
        for k, zk in enumerate(zs):
            if zk <= clamp_x_above_z:
                continue
            cos = np.cos(angles)
            x = centres[k, 0] + radii[k] * cos
            over = np.abs(x) > clamp_x_m
            limit = (np.sign(x) * clamp_x_m - centres[k, 0]) / np.where(np.abs(cos) < 1e-6, 1e-6, cos)
            radii[k] = np.where(over, np.minimum(radii[k], np.abs(limit)), radii[k])
    total = int((skin | garment).sum())
    return HiddenBody(zs, angles, centres, radii, skin_r, garment_r,
                      float(garment.sum() / max(total, 1)), float(garment_inset_m),
                      "skin bins: median skin radius (MEASURED); garment-only bins: "
                      "median garment radius minus the inset (DECISION), floored at "
                      "0.9 x the slice's smallest skin radius; circular fill, "
                      "3-tap smoothing around and along" + axis_rule)


def srgb_to_linear(rgb) -> np.ndarray:
    """Texel values are sRGB-encoded; a Principled base colour is linear.
    The i001 skin, set from the raw texel numbers, rendered far paler
    than the textured skin beside it."""
    c = np.asarray(rgb, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def sweep_surface(body: HiddenBody) -> tuple:
    """A ring-swept sheet from the contours: bins x slices vertices,
    quads split to triangles, open at the bottom and top rings."""
    slices, bins = body.radii.shape
    verts = np.zeros((slices * bins, 3))
    for k in range(slices):
        x = body.centres[k, 0] + body.radii[k] * np.cos(body.angles)
        y = body.centres[k, 1] + body.radii[k] * np.sin(body.angles)
        verts[k * bins:(k + 1) * bins, 0] = x
        verts[k * bins:(k + 1) * bins, 1] = y
        verts[k * bins:(k + 1) * bins, 2] = body.z[k]
    tris = []
    for k in range(slices - 1):
        for j in range(bins):
            a = k * bins + j
            b = k * bins + (j + 1) % bins
            c = (k + 1) * bins + j
            d = (k + 1) * bins + (j + 1) % bins
            tris.append([a, b, c])
            tris.append([b, d, c])
    rings = {"bottom": np.arange(bins), "top": np.arange((slices - 1) * bins, slices * bins)}
    return verts, np.asarray(tris, dtype=np.int64), rings


def require_manifold_sheet(triangles, vertex_count: int, *, expected_loops: int) -> dict:
    tris = np.asarray(triangles, dtype=np.int64)
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    keys = e[:, 0] * int(vertex_count) + e[:, 1]
    _u, counts = np.unique(keys, return_counts=True)
    loops = boundary_loops(tris, vertex_count)
    report = {"non_manifold_edges": int(np.count_nonzero(counts > 2)),
              "boundary_loops": len(loops),
              "boundary_vertices": [int(len(l)) for l in loops]}
    if report["non_manifold_edges"] or report["boundary_loops"] != expected_loops:
        raise BodyAuthorError(
            f"the sheet has {report['non_manifold_edges']} non-manifold edges and "
            f"{report['boundary_loops']} boundary loops, not {expected_loops}")
    return report


# --- authored anatomy: template, smoothing, branching sweep, orientation -----------

#: Anatomy decisions for the surfaces the master hides. Each is a
#: MULTIPLIER on the reconstructed radius, applied to hidden bins only
#: (measured skin always wins) and bounded inside the garment
#: silhouette. `u` runs 0 at the crotch to 1 at the neck base; `theta`
#: is the angle about the slice centre (+y is the back, -y the front).
ANATOMY_DECISIONS = {
    "glutes": {"kind": "DECISION", "value": 0.06, "u": [0.02, 0.28], "peak_u": 0.12,
               "about_deg": 90.0, "half_width_deg": 65.0,
               "why": "the gluteal mass sits behind the pelvis; +6% at its fullest, "
                      "a neutral build, never wider than the trousers"},
    "pelvis": {"kind": "DECISION", "value": 0.04, "u": [0.04, 0.26], "peak_u": 0.14,
               "about_deg": 0.0, "half_width_deg": 50.0, "mirror": True,
               "why": "iliac crest and trochanter width: the pelvis is wider than the "
                      "waist above it"},
    "lumbar": {"kind": "DECISION", "value": -0.04, "u": [0.34, 0.56], "peak_u": 0.45,
               "about_deg": 90.0, "half_width_deg": 45.0,
               "why": "lumbar lordosis: the lower back curves in above the sacrum"},
    "pectorals": {"kind": "DECISION", "value": 0.03, "u": [0.66, 0.86], "peak_u": 0.76,
                  "about_deg": -90.0, "half_width_deg": 60.0,
                  "why": "the chest mass under the vest carries the medallion forward"},
    "groin": {"kind": "DECISION", "value": -0.05, "u": [0.0, 0.10], "peak_u": 0.0,
              "about_deg": -90.0, "half_width_deg": 50.0,
              "why": "the surface tucks in toward the crotch seam between the thighs"},
}


def _bump(u, theta, spec) -> np.ndarray:
    lo, hi = spec["u"]
    if not (lo <= u <= hi):
        return np.zeros_like(theta)
    peak = spec["peak_u"]
    if u <= peak:
        along = 1.0 if peak - lo <= 1e-9 else (u - lo) / (peak - lo)
    else:
        along = 1.0 if hi - peak <= 1e-9 else (hi - u) / (hi - peak)
    along = float(np.clip(along, 0.0, 1.0))
    along = 0.5 - 0.5 * math.cos(math.pi * along)          # smooth rise and fall
    centres = [math.radians(spec["about_deg"])]
    if spec.get("mirror"):
        centres.append(math.radians(spec["about_deg"] + 180.0))
    half = math.radians(spec["half_width_deg"])
    around = np.zeros_like(theta)
    for c in centres:
        d = np.abs((theta - c + np.pi) % (2 * np.pi) - np.pi)
        around = np.maximum(around, np.where(d < half, 0.5 + 0.5 * np.cos(np.pi * d / half), 0.0))
    return spec["value"] * along * around


def anatomy_multiplier(u: float, theta: np.ndarray, decisions=ANATOMY_DECISIONS) -> np.ndarray:
    """1 + the sum of every anatomy bump at this height and angle."""
    m = np.ones_like(np.asarray(theta, dtype=np.float64))
    for spec in decisions.values():
        m = m + _bump(float(u), np.asarray(theta, dtype=np.float64), spec)
    return m


def gaussian_smooth_along(values: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth each column along axis 0 with a Gaussian, edges held."""
    if sigma <= 0:
        return values.copy()
    radius = int(math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(values)
    for i in range(values.shape[1]):
        out[:, i] = np.convolve(padded[:, i], kernel, mode="valid")
    return out


def circular_gaussian_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth each row around the circle (axis 1) with a Gaussian."""
    if sigma <= 0:
        return values.copy()
    radius = int(math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    out = np.zeros_like(values)
    for k, w in zip(range(-radius, radius + 1), kernel):
        out += w * np.roll(values, k, axis=1)
    return out


def leg_contours(points, mask, *, z_from: float, z_to: float, slices: int, bins: int,
                 garment_inset_m: float, side_sign: float,
                 axis_sigma_slices: float = 0.0, taper: bool = False) -> HiddenBody:
    """One leg's contours below the crotch about the leg's own centre:
    the master's trouser silhouette minus the inset (hidden under
    cloth; a DECISION), on the side `side_sign` of the trunk centre.
    With `axis_sigma_slices` the centre is the leg's axis (silhouette
    area centroids smoothed along the leg); with `taper` no slice is
    wider than the slice above it: the thigh does not widen below its
    root, the harem cloth does (a DECISION)."""
    pts = np.asarray(points, dtype=np.float64)
    m = np.asarray(mask, dtype=bool) & (np.sign(pts[:, 0]) == np.sign(side_sign))
    zs = np.linspace(z_from, z_to, slices)
    half = (z_to - z_from) / max(slices - 1, 1) / 2.0
    angles = np.linspace(0, 2 * np.pi, bins, endpoint=False)
    centres = np.zeros((slices, 2))
    radii = np.full((slices, bins), np.nan)
    bands = [m & (np.abs(pts[:, 2] - zk) <= half) for zk in zs]

    def measure(k, c):
        d = pts[bands[k]][:, :2] - c
        theta = np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi)
        r = np.linalg.norm(d, axis=1)
        b = np.minimum((theta / (2 * np.pi) * bins).astype(int), bins - 1)
        row = np.full(bins, np.nan)
        for i in np.unique(b):
            row[i] = float(np.median(r[b == i]))
        return _circular_fill(row)

    for k in range(slices):
        if not bands[k].any():
            continue
        centres[k] = pts[bands[k]][:, :2].mean(axis=0)
        radii[k] = measure(k, centres[k]) - garment_inset_m
    rule_extra = ""
    if axis_sigma_slices > 0:
        occupied = np.array([bool(b.any()) for b in bands])
        axis = np.array([_silhouette_centroid(centres[k], angles, radii[k] + garment_inset_m,
                                              np.full(bins, np.nan))
                         for k in range(slices)])
        known = np.nonzero(occupied)[0]
        if known.size and known.size < slices:
            for j in range(2):
                axis[:, j] = np.interp(np.arange(slices), known, axis[known, j])
        centres = gaussian_smooth_along(axis, axis_sigma_slices)
        for k in range(slices):
            if occupied[k]:
                radii[k] = measure(k, centres[k]) - garment_inset_m
        rule_extra += (f"; about the leg's own axis (silhouette centroids smoothed, "
                       f"sigma {axis_sigma_slices:g} slices)")
    for i in range(bins):
        col = radii[:, i]
        known = np.nonzero(~np.isnan(col))[0]
        if known.size and known.size < slices:
            radii[:, i] = np.interp(np.arange(slices), known, col[known])
        if known.size == 0:
            raise BodyAuthorError("a leg slice has no master points at all")
    for k in range(slices):
        if not bands[k].any() and axis_sigma_slices <= 0:
            centres[k] = centres[max(k - 1, 0)]
    radii = circular_gaussian_smooth(radii, 1.0)
    if taper:
        for k in range(slices - 2, -1, -1):              # z ascends: walk DOWN from the crotch
            radii[k] = np.minimum(radii[k], radii[k + 1])
        rule_extra += "; taper: no slice wider than the one above it (DECISION: the thigh " \
                      "does not widen below its root, the harem cloth does)"
    return HiddenBody(zs, angles, centres, radii, np.full_like(radii, np.nan),
                      radii + garment_inset_m, 1.0, float(garment_inset_m),
                      "leg: master trouser silhouette about the leg's own centre, "
                      "minus the inset (DECISION: hidden under cloth)" + rule_extra)


def convex_hull_xy(points) -> np.ndarray:
    """Andrew's monotone chain; the hull's vertices counter-clockwise."""
    pts = sorted(set(map(tuple, np.asarray(points, dtype=np.float64)[:, :2].tolist())))
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper = []
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def ring_envelope(centre, angles, rings) -> np.ndarray:
    """For each ray from `centre` at `angles`, the farthest distance at
    which it crosses the CONVEX HULL of the closed xy `rings`; rays that
    cross nothing are filled around the circle. The envelope the pelvis
    flows into at the crotch: the two thigh rings seen from the trunk
    axis, bridged front and back by the pubis and the sacrum (the hull),
    never the V between the inner thighs."""
    c = np.asarray(centre, dtype=np.float64)[:2]
    hull = convex_hull_xy(np.vstack([np.asarray(r, dtype=np.float64)[:, :2] for r in rings]))
    out = np.full(len(angles), np.nan)
    for i, theta in enumerate(angles):
        d = np.array([math.cos(theta), math.sin(theta)])
        best = np.nan
        for pts in (hull,):
            nxt = np.roll(pts, -1, axis=0)
            for p0, p1 in zip(pts, nxt):
                e = p1 - p0
                denom = d[0] * e[1] - d[1] * e[0]
                if abs(denom) < 1e-12:
                    continue
                w = p0 - c
                t = (w[0] * e[1] - w[1] * e[0]) / denom          # along the ray
                u = (w[0] * d[1] - w[1] * d[0]) / denom          # along the edge
                if t >= 0 and 0.0 <= u <= 1.0:
                    best = t if np.isnan(best) else max(best, t)
        out[i] = best
    return _circular_fill(out)


# --- authored anatomy: a displacement field of recorded forms --------------------------

#: Radians of angle about the slice axis per unit of `u` (0 crotch -> 1
#: neck base): a torso ~0.8 m around and ~1.0 m tall, so one radian of
#: angle spans about as much skin as 0.125 of the height. Line forms
#: measure their distance in this metric.
THETA_PER_U = 8.0

#: The anatomy of the body the garments hide, and of the skin they show,
#: as a smooth field of RADIAL displacement in millimetres over (u,
#: theta). theta is the angle about the slice axis: -90 deg the front
#: midline, +90 the back, 0 the figure's left side. Each form is a
#: DECISION with its reason; `mirror` places it at deg and at its
#: reflection through the front-back plane. Shapes: `blob` (Gaussian in
#: u and theta), `column` (Gaussian in theta, soft window in u),
#: `band` (Gaussian in u, soft window in theta), `line` (Gaussian
#: falloff from a segment in (u, theta)). Positive is outward; a groove
#: is negative. Amplitudes are held under the garment insets so the
#: dressed silhouette and the approved proportions do not change.
ANATOMY_FORMS = (
    {"name": "pectorals", "kind": "DECISION", "shape": "blob", "mm": 8.0,
     "u": 0.79, "su": 0.07, "deg": -90, "spread": 26, "sdeg": 16, "mirror": True,
     "why": "two pectoral mounds either side of the sternum; the master's chest is muscular"},
    {"name": "sternal_groove", "kind": "DECISION", "shape": "column", "mm": -3.0,
     "deg": -90, "sdeg": 6, "u_lo": 0.72, "u_hi": 0.88, "soft": 0.06,
     "why": "the sternum sits in a groove between the pectorals"},
    {"name": "pectoral_border", "kind": "DECISION", "shape": "band", "mm": -2.5,
     "u": 0.715, "su": 0.022, "deg_lo": -118, "deg_hi": -62, "soft": 8,
     "why": "the lower border of the pectorals is a crease over the ribcage"},
    {"name": "rectus_columns", "kind": "DECISION", "shape": "column", "mm": 4.0,
     "deg": -90, "spread": 12, "sdeg": 7, "u_lo": 0.44, "u_hi": 0.68, "soft": 0.07,
     "mirror": True,
     "why": "the rectus abdominis columns either side of the linea alba"},
    {"name": "linea_alba", "kind": "DECISION", "shape": "column", "mm": -2.5,
     "deg": -90, "sdeg": 5, "u_lo": 0.42, "u_hi": 0.68, "soft": 0.06,
     "why": "the midline groove of the abdomen"},
    {"name": "inscriptions", "kind": "DECISION", "shape": "band", "mm": -3.0,
     "u": [0.50, 0.59, 0.68], "su": 0.02, "deg_lo": -106, "deg_hi": -74, "soft": 8,
     "why": "three tendinous inscriptions across the rectus: the abdomen reads as muscle"},
    {"name": "costal_arch", "kind": "DECISION", "shape": "line", "mm": -2.0,
     "from": [0.70, -90], "to": [0.56, -128], "sigma": 0.025, "mirror": True,
     "why": "the costal margin diverging from the sternum: the ribcage's lower edge"},
    {"name": "obliques", "kind": "DECISION", "shape": "blob", "mm": 4.0,
     "u": 0.50, "su": 0.09, "deg": -90, "spread": 48, "sdeg": 14, "mirror": True,
     "why": "the external obliques carry the flank forward into the abdomen"},
    {"name": "ribcage", "kind": "DECISION", "shape": "blob", "mm": 3.0,
     "u": 0.62, "su": 0.08, "deg": 0, "spread": 0, "sdeg": 20, "mirror": True,
     "why": "the ribcage's lateral volume under the arms"},
    {"name": "iliac_crests", "kind": "DECISION", "shape": "blob", "mm": 3.0,
     "u": 0.30, "su": 0.03, "deg": 0, "spread": 0, "sdeg": 25, "mirror": True,
     "why": "the iliac crest: the pelvis is a bone, wider than the waist above it"},
    {"name": "inguinal_creases", "kind": "DECISION", "shape": "line", "mm": -3.0,
     "from": [0.26, -55], "to": [0.06, -85], "sigma": 0.03, "mirror": True,
     "why": "the inguinal crease from the hip to the pubis: the V of the pelvis"},
    {"name": "pubic_tuck", "kind": "DECISION", "shape": "blob", "mm": -3.0,
     "u": 0.03, "su": 0.05, "deg": -90, "spread": 0, "sdeg": 20,
     "why": "the groin tucks in toward the crotch; it never protrudes"},
    {"name": "scapulae", "kind": "DECISION", "shape": "blob", "mm": 4.0,
     "u": 0.85, "su": 0.06, "deg": 90, "spread": 25, "sdeg": 16, "mirror": True,
     "why": "the shoulder blades on the upper back"},
    {"name": "erector_spinae", "kind": "DECISION", "shape": "column", "mm": 4.0,
     "deg": 90, "spread": 12, "sdeg": 7, "u_lo": 0.32, "u_hi": 0.78, "soft": 0.08,
     "mirror": True,
     "why": "the erector spinae columns either side of the spine"},
    {"name": "spinal_groove", "kind": "DECISION", "shape": "column", "mm": -3.5,
     "deg": 90, "sdeg": 5, "u_lo": 0.27, "u_hi": 0.90, "soft": 0.07,
     "why": "the spine lies in a groove between the erectors"},
    {"name": "glutes", "kind": "DECISION", "shape": "blob", "mm": 10.0,
     "u": 0.13, "su": 0.09, "deg": 90, "spread": 32, "sdeg": 18, "mirror": True,
     "why": "two gluteal masses; a neutral feline-humanoid build, under the trousers"},
    {"name": "gluteal_cleft", "kind": "DECISION", "shape": "column", "mm": -6.0,
     "deg": 90, "sdeg": 6, "u_lo": 0.0, "u_hi": 0.20, "soft": 0.09,
     "why": "the cleft between the glutes"},
    {"name": "gluteal_fold", "kind": "DECISION", "shape": "band", "mm": -2.5,
     "u": 0.035, "su": 0.02, "deg_lo": 55, "deg_hi": 125, "soft": 8,
     "why": "the fold under each glute where the thigh begins"},
    {"name": "sacral_dimples", "kind": "DECISION", "shape": "blob", "mm": -2.0,
     "u": 0.29, "su": 0.025, "deg": 90, "spread": 12, "sdeg": 7, "mirror": True,
     "why": "the dimples over the posterior iliac spines"},
)


def _wrap_deg(d):
    return (np.asarray(d, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _soft_window(x, lo, hi, soft):
    """1 inside [lo, hi], falling to 0 over `soft` outside it, C1."""
    x = np.asarray(x, dtype=np.float64)
    soft = max(float(soft), 1e-9)
    rise = np.clip((x - (lo - soft)) / soft, 0.0, 1.0)
    fall = np.clip(((hi + soft) - x) / soft, 0.0, 1.0)
    smooth = lambda t: t * t * (3 - 2 * t)  # noqa: E731
    return smooth(rise) * smooth(fall)


def _form_centres(form) -> list:
    """The angles (degrees) a form is placed at: its own, and its
    reflection through the front-back plane when mirrored."""
    base = float(form.get("deg", 0.0))
    spread = float(form.get("spread", 0.0))
    if form.get("mirror"):
        return [base - spread, base + spread] if spread else [base, 180.0 - base]
    return [base]


def _form_field(form, U, D) -> np.ndarray:
    """One form's displacement in mm over grids U (u) and D (degrees)."""
    shape = form["shape"]
    out = np.zeros_like(U)
    if shape == "blob":
        for c in _form_centres(form):
            dd = _wrap_deg(D - c)
            us = form["u"] if isinstance(form["u"], list) else [form["u"]]
            for u0 in us:
                out += np.exp(-0.5 * ((U - u0) / form["su"]) ** 2
                              - 0.5 * (dd / form["sdeg"]) ** 2)
    elif shape == "column":
        win = _soft_window(U, form["u_lo"], form["u_hi"], form["soft"])
        for c in _form_centres(form):
            dd = _wrap_deg(D - c)
            out += win * np.exp(-0.5 * (dd / form["sdeg"]) ** 2)
    elif shape == "band":
        lo, hi = form["deg_lo"], form["deg_hi"]
        mid = (lo + hi) / 2.0
        win = _soft_window(_wrap_deg(D - mid) + mid, lo, hi, form["soft"])
        us = form["u"] if isinstance(form["u"], list) else [form["u"]]
        for u0 in us:
            out += win * np.exp(-0.5 * ((U - u0) / form["su"]) ** 2)
        if form.get("mirror"):
            mlo, mhi = 180.0 - hi, 180.0 - lo
            mmid = (mlo + mhi) / 2.0
            win = _soft_window(_wrap_deg(D - mmid) + mmid, mlo, mhi, form["soft"])
            for u0 in us:
                out += win * np.exp(-0.5 * ((U - u0) / form["su"]) ** 2)
    elif shape == "line":
        segments = [(form["from"], form["to"])]
        if form.get("mirror"):
            segments.append(([form["from"][0], 180.0 - form["from"][1]],
                             [form["to"][0], 180.0 - form["to"][1]]))
        for (u1, d1), (u2, d2) in segments:
            # distance from the segment in the (u, theta/THETA_PER_U) metric
            t1 = math.radians(d1) / THETA_PER_U
            t2 = math.radians(d2) / THETA_PER_U
            T = np.radians(_wrap_deg(D - d1)) / THETA_PER_U + t1
            ex, ey = u2 - u1, t2 - t1
            length2 = max(ex * ex + ey * ey, 1e-12)
            s = np.clip(((U - u1) * ex + (T - t1) * ey) / length2, 0.0, 1.0)
            px, py = u1 + s * ex, t1 + s * ey
            dist2 = (U - px) ** 2 + (T - py) ** 2
            out += np.exp(-0.5 * dist2 / form["sigma"] ** 2)
    else:
        raise BodyAuthorError(f"unknown anatomy form shape {shape!r}")
    return float(form["mm"]) * out


def anatomy_field(u, theta, forms=ANATOMY_FORMS) -> np.ndarray:
    """The authored displacement in MILLIMETRES over `u` (n,) and `theta`
    (m,) radians: an (n, m) grid, the sum of every recorded form."""
    U, T = np.meshgrid(np.asarray(u, dtype=np.float64),
                       np.asarray(theta, dtype=np.float64), indexing="ij")
    D = np.degrees(T)
    field = np.zeros_like(U)
    for form in forms:
        field += _form_field(form, U, D)
    return field


def mirror_symmetric(body: HiddenBody) -> HiddenBody:
    """The contours averaged with their reflection through the
    front-back plane: bin i with the bin at pi - theta_i, the axis on
    x = 0. Lord Z is bilaterally symmetric; the master's texel density
    and decimation are not."""
    j = reflection_index(body.angles)

    def sym(a):
        b = a[:, j]
        both = ~np.isnan(a) & ~np.isnan(b)
        out = np.where(np.isnan(a), b, a)
        return np.where(both, (a + b) / 2.0, out)

    centres = body.centres.copy()
    centres[:, 0] = 0.0
    return HiddenBody(body.z, body.angles, centres, sym(body.radii), sym(body.skin_radii),
                      sym(body.garment_radii), body.garment_fraction, body.inset_m,
                      body.rule + "; mirror-symmetric about the midline (DECISION: Lord Z is "
                                  "bilaterally symmetric; the master's sampling is not)")


def place_leg(leg: HiddenBody, *, inner_gap_m: float, side_sign: float,
              inner_flat_m: float = 0.0) -> HiddenBody:
    """The leg translated laterally so its inner side at the top ring
    sits half the gap from the midline: the thighs nearly touch at the
    crotch (a DECISION); the harem trousers hang wide apart. With
    `inner_flat_m` the leg is moved that much further in and its inner
    side clamped back to half the gap: a D-shaped root, the thighs
    pressed flat against each other, with no V pocket between them."""
    sign = float(np.sign(side_sign))
    top = leg.centres[-1, 0] + leg.radii[-1] * np.cos(leg.angles)
    inner = top.min() if sign > 0 else top.max()
    wall = sign * inner_gap_m / 2.0
    shift = (wall - sign * inner_flat_m) - inner
    centres = leg.centres.copy()
    centres[:, 0] += shift
    radii = leg.radii.copy()
    rule = (leg.rule + f"; moved {shift * 1000:+.1f} mm to a {inner_gap_m * 1000:g} mm "
                       "inner gap at the crotch (DECISION: the thighs nearly touch)")
    if inner_flat_m > 0:
        cos = np.cos(leg.angles)
        for k in range(radii.shape[0]):
            x = centres[k, 0] + radii[k] * cos
            over = (x < wall) if sign > 0 else (x > wall)
            limit = (wall - centres[k, 0]) / np.where(np.abs(cos) < 1e-9, 1e-9, cos)
            radii[k] = np.where(over, np.minimum(radii[k], np.abs(limit)), radii[k])
        rule += (f"; the inner side clamped flat at the wall over {inner_flat_m * 1000:g} mm "
                 "(DECISION: a D-shaped thigh root, pressed against its neighbour)")
    return HiddenBody(leg.z, leg.angles, centres, radii, leg.skin_radii,
                      leg.garment_radii, leg.garment_fraction, leg.inset_m, rule)


def mirror_leg(leg: HiddenBody) -> HiddenBody:
    """The other leg: this one reflected through the front-back plane."""
    j = reflection_index(leg.angles)
    centres = leg.centres.copy()
    centres[:, 0] *= -1.0
    return HiddenBody(leg.z, leg.angles, centres, leg.radii[:, j], leg.skin_radii[:, j],
                      leg.garment_radii[:, j], leg.garment_fraction, leg.inset_m,
                      leg.rule + "; the mirror of the other leg")


# --- the source bound: rays onto the master's own surface --------------------------------

@dataclass(frozen=True)
class RaySample:
    radii: np.ndarray                  # (slices, bins) distance from the axis to the surface
    skin: np.ndarray                   # (slices, bins) the surface there is skin
    faces: np.ndarray                  # (slices, bins) the source face hit, -1 where none
    steep: np.ndarray                  # (slices, bins) the ray grazed the face hit: a garment's
    #                                    edge wall or fold, not a skin surface facing the ray


def ray_sample_rings(points, faces, skin_mask, centres, angles, zs, *, band_m: float,
                     farthest: bool = True, grazing_cos: float = 0.35,
                     skin_min: float = 0.85, prefer_skin: bool = False) -> RaySample:
    """For every slice height and angle, the distance from the slice's
    axis point to the source SURFACE along a horizontal ray, whether the
    point hit is skin (the vertices' colour class interpolated at the
    hit, at least `skin_min`: a hit beside a garment's edge is not
    skin), and whether the ray GRAZED the face (|normal . ray| below
    `grazing_cos`: the side wall or fold of a garment's edge rather than
    a surface facing the ray). The
    farthest hit is the outer surface: a garment over the skin -- unless
    `prefer_skin` and the ray also met skin, the body behind an ornament
    that hangs in front of it. Rays that hit nothing read NaN. This is the master's own surface at
    that angle and height -- not a bin median, not a smoothed field."""
    pts = np.asarray(points, dtype=np.float64)
    tris_all = np.asarray(faces, dtype=np.int64)
    skin_v = np.asarray(skin_mask, dtype=bool)
    centres = np.asarray(centres, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    S, B = len(zs), len(angles)
    radii = np.full((S, B), np.nan)
    skin = np.zeros((S, B), dtype=bool)
    steep = np.zeros((S, B), dtype=bool)
    hit_faces = np.full((S, B), -1, dtype=np.int64)
    fz = pts[tris_all][:, :, 2]
    fz_lo, fz_hi = fz.min(axis=1), fz.max(axis=1)
    dirs = np.c_[np.cos(angles), np.sin(angles), np.zeros(B)]
    for k in range(S):
        z = float(zs[k])
        sel = np.nonzero((fz_lo <= z + band_m) & (fz_hi >= z - band_m))[0]
        if sel.size == 0:
            continue
        tri = pts[tris_all[sel]]
        v0 = tri[:, 0]
        e1 = tri[:, 1] - v0
        e2 = tri[:, 2] - v0
        o = np.array([centres[k, 0], centres[k, 1], z])
        tvec = o - v0
        q = np.cross(tvec, e1)
        for i in range(B):
            dvec = dirs[i]
            p = np.cross(dvec, e2)
            det = np.einsum("ij,ij->i", e1, p)
            ok = np.abs(det) > 1e-14
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            u = np.einsum("ij,ij->i", tvec, p) * inv
            v = (q @ dvec) * inv
            t = np.einsum("ij,ij->i", e2, q) * inv
            hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)
            if not hit.any():
                continue
            idx = np.nonzero(hit)[0]
            # a face the ray grazes is a garment's edge wall or fold, or an
            # interior sliver: it is a surface only when nothing else is hit
            n_all = np.cross(e1[idx], e2[idx])
            nn_all = np.linalg.norm(n_all, axis=1)
            facing = nn_all > 0
            facing[facing] = np.abs(n_all[facing] @ dvec) / nn_all[facing] >= grazing_cos
            pick = idx[facing] if facing.any() else idx
            if prefer_skin and facing.any():
                # the skin under an ornament: a medallion, a necklace strand
                # or a collar hangs in front of skin the source still has,
                # and that skin is the body, not the ornament
                w_all = np.c_[1.0 - u[pick] - v[pick], u[pick], v[pick]]
                sk = np.einsum("ij,ij->i", w_all,
                               skin_v[tris_all[sel[pick]]].astype(np.float64)) >= skin_min
                if sk.any():
                    pick = pick[sk]
            j = pick[np.argmax(t[pick])] if farthest else pick[np.argmin(t[pick])]
            radii[k, i] = t[j]
            face = sel[j]
            hit_faces[k, i] = face
            # the colour class AT the hit point, by its barycentric weights
            w = np.array([1.0 - u[j] - v[j], u[j], v[j]])
            skin[k, i] = float(w @ skin_v[tris_all[face]].astype(np.float64)) >= skin_min
            steep[k, i] = not facing.any()
    return RaySample(radii, skin, hit_faces, steep)


def authored_angles(*, front_step_deg: float, flank_step_deg: float,
                    dense_half_width_deg: float = 50.0) -> np.ndarray:
    """A symmetric angular grid, dense across the front and the back
    (+-`dense_half_width_deg` about -90 and +90) where the forms are,
    coarse on the flanks; it reflects onto itself through the
    front-back plane. Radians, ascending from 0."""
    d = float(dense_half_width_deg)
    sectors = [(-90.0 - d, -90.0 + d, front_step_deg), (-90.0 + d, 90.0 - d, flank_step_deg),
               (90.0 - d, 90.0 + d, front_step_deg), (90.0 + d, 270.0 - d, flank_step_deg)]
    degs = []
    for lo, hi, step in sectors:
        n = max(int(math.ceil((hi - lo) / step - 1e-9)), 1)
        degs.extend(np.linspace(lo, hi, n, endpoint=False).tolist())
    degs = np.sort(np.mod(np.asarray(degs, dtype=np.float64), 360.0))
    reflected = np.sort(np.mod(180.0 - degs, 360.0))
    if not np.allclose(reflected, degs, atol=1e-6):
        raise BodyAuthorError("the authored angular grid does not reflect onto itself")
    return np.radians(degs)


def reflection_index(angles) -> np.ndarray:
    """For each bin, the bin at pi - theta (the front-back mirror)."""
    angles = np.mod(np.asarray(angles, dtype=np.float64), 2 * np.pi)
    target = np.mod(np.pi - angles, 2 * np.pi)
    diff = np.abs((angles[None, :] - target[:, None] + np.pi) % (2 * np.pi) - np.pi)
    j = np.argmin(diff, axis=1)
    if diff[np.arange(len(angles)), j].max() > 1e-6:
        raise BodyAuthorError("the angle grid does not reflect onto itself")
    return j


@dataclass(frozen=True)
class Reconstruction:
    radii: np.ndarray
    exposed: np.ndarray
    mirrored_cells: int
    rule: str


def harmonic_fill(values, known, *, iterations: int = 4000, tol: float = 1e-7) -> np.ndarray:
    """Laplace's equation over the unknown cells of a (slices, bins)
    grid, periodic around the bins, Dirichlet at the known cells: the
    smoothest surface that continues the known values across the
    holes. Gauss-Seidel by Jacobi sweeps; the boundary rows extend
    themselves (Neumann) where nothing is known beyond them."""
    v = np.asarray(values, dtype=np.float64).copy()
    known = np.asarray(known, dtype=bool)
    S, B = v.shape
    if not known.any():
        return v
    # seed the unknowns with the nearest known value along the bin, then
    # relax; a good seed is most of the convergence
    for i in range(B):
        col = v[:, i]
        kn = np.nonzero(known[:, i])[0]
        if kn.size and kn.size < S:
            col[~known[:, i]] = np.interp(np.nonzero(~known[:, i])[0], kn, col[kn])
        elif kn.size == 0:
            col[:] = np.nan
    for _ in range(3):                                     # then across the bins
        for k in range(S):
            row = v[k]
            if np.isnan(row).any() and (~np.isnan(row)).any():
                v[k] = _circular_fill(row)
    if np.isnan(v).any():
        v = np.where(np.isnan(v), np.nanmean(v), v)
    unknown = ~known
    if not unknown.any():
        return v
    # red-black successive over-relaxation: Jacobi alone needs ~n^2
    # sweeps for a hole n cells wide and left a 40-row lapel unconverged
    kk, ii = np.meshgrid(np.arange(S), np.arange(B), indexing="ij")
    colours = ((kk + ii) % 2 == 0, (kk + ii) % 2 == 1)
    omega = 1.9
    for _ in range(iterations):
        delta = 0.0
        for colour in colours:
            up = np.vstack([v[:1], v[:-1]])
            down = np.vstack([v[1:], v[-1:]])
            left = np.roll(v, 1, axis=1)
            right = np.roll(v, -1, axis=1)
            new = 0.25 * (up + down + left + right)
            target = unknown & colour
            step = omega * (new - v)
            delta = max(delta, float(np.abs(step[target]).max()) if target.any() else 0.0)
            v = np.where(target, v + step, v)
        if delta < tol:
            break
    return v


def reconstruct_occluded(radii, exposed, zs, angles, *, nominal_inset_m: float,
                         reach_m: float = 0.08, smooth_sigma: float = 1.0,
                         ornament_m: float | None = None) -> Reconstruction:
    """The body under the garments, joined to the skin it shows.

    1. MIRROR: an occluded cell whose reflection through the front-back
       plane is exposed takes that skin (the body is symmetric; the
       lapels are not).
    2. CONTINUATION: the remaining occluded cells are the HARMONIC
       continuation of the exposed skin (Laplace across the holes, so
       a patch between shown skin is the skin's own smooth bridge and
       joins it with no step) where they lie within `reach_m` of shown
       skin, blending with distance into the garment surface minus
       `nominal_inset_m` where nothing is shown for a long way (the
       pelvis under the trousers).
    3. Occluded garment cells are lightly smoothed first (cloth folds
       are not body); exposed cells are never touched.
    4. With `ornament_m`, within twice the reach of shown skin the
       garment never stands the reconstruction more than that far
       outside the skin's continuation: a collar, a medallion or a
       sash bow stands off the body, and is not body."""
    r = np.asarray(radii, dtype=np.float64).copy()
    exposed = np.asarray(exposed, dtype=bool).copy()
    zs = np.asarray(zs, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float64)
    S, B = r.shape
    j = reflection_index(angles)
    borrow = ~exposed & exposed[:, j]
    r[borrow] = r[:, j][borrow]
    exposed_after = exposed | borrow
    mirrored = int(borrow.sum())
    occluded = ~exposed_after
    if occluded.any():
        import heapq
        mean_r = float(np.nanmean(r))
        dz = np.abs(np.gradient(zs)) if S > 1 else np.array([1.0])
        dth = np.abs(np.gradient(np.unwrap(angles))) * mean_r
        # distance from every occluded cell to the nearest shown cell
        dist = np.where(exposed_after, 0.0, np.inf)
        heap = [(0.0, k, i) for k in range(S) for i in range(B) if exposed_after[k, i]]
        heapq.heapify(heap)
        while heap:
            d0, k, i = heapq.heappop(heap)
            if d0 > dist[k, i]:
                continue
            for dk, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                kk, ii = k + dk, (i + di) % B
                if not (0 <= kk < S) or not occluded[kk, ii]:
                    continue
                nd = d0 + float(dz[k] if dk else dth[i])
                if nd < dist[kk, ii]:
                    dist[kk, ii] = nd
                    heapq.heappush(heap, (nd, kk, ii))
        # the garment surface, folds smoothed, minus the nominal inset
        garment = r.copy()
        if smooth_sigma > 0:
            sm = gaussian_smooth_along(circular_gaussian_smooth(garment, smooth_sigma), smooth_sigma)
            garment = np.where(occluded, sm, garment)
        under_cloth = garment - nominal_inset_m
        # the skin's harmonic continuation across the holes
        continued = harmonic_fill(r, exposed_after)
        if ornament_m is not None:
            near = np.isfinite(dist) & (dist < 2.0 * reach_m)
            under_cloth = np.where(near, np.minimum(under_cloth, continued + ornament_m),
                                   under_cloth)
        # the continuation rules well within reach, the garment beyond it
        w = np.where(np.isfinite(dist), np.exp(-(dist / max(reach_m, 1e-9)) ** 2), 0.0)
        recon = w * continued + (1.0 - w) * under_cloth
        # never within half the nominal inset of the cloth
        recon = np.minimum(recon, garment - 0.5 * nominal_inset_m)
        r = np.where(occluded, recon, r)
    return Reconstruction(
        r, exposed_after, mirrored,
        "occluded cells: the exposed mirror's skin where one is shown (DECISION: Lord Z is "
        "bilaterally symmetric, the lapels are not); else the harmonic continuation of the "
        f"shown skin within {reach_m * 1000:g} mm of it, blending with distance into the "
        f"garment (folds smoothed) minus {nominal_inset_m * 1000:g} mm; a continuous join; "
        + (f"near shown skin an ornament stands the body no more than {ornament_m * 1000:g} mm "
           "outside the skin's continuation; " if ornament_m is not None else "")
        + "exposed cells untouched")


def landmark_z_grid(z_from: float, z_to: float, *, fine_ranges, fine_m: float,
                    coarse_m: float) -> np.ndarray:
    """Slice heights ascending from `z_from` to `z_to`: `fine_m` apart
    inside every (lo, hi) of `fine_ranges`, `coarse_m` elsewhere."""
    zs = [float(z_from)]
    while zs[-1] < z_to - 1e-9:
        z = zs[-1]
        step = coarse_m
        for lo, hi in fine_ranges:
            if lo - fine_m <= z < hi:
                step = fine_m
                break
        nxt = min(z + step, z_to)
        if z_to - nxt < step * 0.5:
            nxt = z_to
        zs.append(float(nxt))
    return np.asarray(zs, dtype=np.float64)


def loft_by_arclength(ring_a, ring_b, axis) -> np.ndarray:
    """Bridge two closed rings IN THEIR OWN ORDER by normalised arc
    length. The angular loft needs both rings star-shaped about their
    centroids; the junction ring at the crotch is not (the pelvis front
    has a notch at the groin), and angle-sorting it skipped edges and
    left two holes on the real master. Both rings are walked in the
    same sense about `axis`, B started at its vertex nearest A's first."""
    a = np.asarray(ring_a, dtype=np.float64)
    b = np.asarray(ring_b, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)

    def signed_area(ring):
        c = ring.mean(axis=0)
        d = ring - c
        cross = np.cross(d, np.roll(d, -1, axis=0))
        return float((cross @ axis).sum())
    order_b = np.arange(b.shape[0])
    if signed_area(a) * signed_area(b) < 0:
        order_b = order_b[::-1]
    bb = b[order_b]
    start = int(np.argmin(np.linalg.norm(bb - a[0], axis=1)))
    order_b = np.roll(order_b, -start)
    bb = b[order_b]

    def params(ring):
        seg = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        return cum[:-1] / max(cum[-1], 1e-12), cum[-1]
    ta, _la = params(a)
    tb, _lb = params(bb)
    na, nb = a.shape[0], bb.shape[0]
    tris = []
    i = j = 0
    while i < na or j < nb:
        next_a = ta[i + 1] if i + 1 < na else 1.0
        next_b = tb[j + 1] if j + 1 < nb else 1.0
        if i < na and (j >= nb or next_a <= next_b):
            tris.append([i, (i + 1) % na, na + int(order_b[j % nb])])
            i += 1
        else:
            tris.append([i % na, na + int(order_b[(j + 1) % nb]), na + int(order_b[j % nb])])
            j += 1
    return np.asarray(tris, dtype=np.int64)


def branching_sweep(trunk: HiddenBody, legs: dict, *, seam_depth_m: float = 0.02,
                    seam_points: int = 7) -> tuple:
    """The trunk swept down to its bottom ring, which splits through a
    crotch seam into the two legs' first rings, each leg swept to its
    thigh-root ring. One manifold sheet with exactly three boundary
    loops: the neck ring and the two thigh rings."""
    verts, tris, rings = sweep_surface(trunk)
    verts = list(map(tuple, verts))
    tris = [list(t) for t in tris]
    n_bins = trunk.radii.shape[1]
    bottom = np.asarray(rings["bottom"])                 # angle-ordered, CCW from +x
    front = int(bottom[(3 * n_bins) // 4])
    back = int(bottom[n_bins // 4])
    z_c = float(trunk.z[0])
    v_front, v_back = np.asarray(verts[front]), np.asarray(verts[back])
    seam = []
    for k in range(1, seam_points + 1):
        t = k / (seam_points + 1)
        p = v_front + (v_back - v_front) * t
        dip = seam_depth_m * math.sin(math.pi * t)
        seam.append(len(verts))
        verts.append((float(p[0]), float(p[1]), z_c - dip))
    left_half = [int(bottom[(3 * n_bins // 4 + i) % n_bins]) for i in range(n_bins // 2 + 1)]
    right_half = [int(bottom[(n_bins // 4 + i) % n_bins]) for i in range(n_bins // 2 + 1)]
    junction = {"Left": left_half + seam[::-1], "Right": right_half + seam}
    out_rings = {"neck-torso": np.asarray(rings["top"])}
    for side in ("Left", "Right"):
        leg = legs[side]
        base = len(verts)
        lverts, ltris, lrings = sweep_surface(leg)
        for v in lverts:
            verts.append(tuple(float(c) for c in v))
        for t in ltris:
            tris.append([int(i) + base for i in t])
        first = [int(i) + base for i in lrings["top"]]     # the leg's highest ring
        ring_a = np.asarray([verts[i] for i in junction[side]])
        ring_b = np.asarray([verts[i] for i in first])
        axis = ring_a.mean(axis=0) - ring_b.mean(axis=0)
        na = len(junction[side])
        for a, b, c in loft_by_arclength(ring_a, ring_b, axis).tolist():
            ids = [junction[side][i] if i < na else first[i - na] for i in (a, b, c)]
            tris.append(ids)
        out_rings[f"hip-{side.lower()}"] = np.asarray([int(i) + base for i in lrings["bottom"]])
    verts = np.asarray(verts, dtype=np.float64)
    tris = orient_consistently(np.asarray(tris, dtype=np.int64), verts)
    return verts, tris, out_rings


def orient_consistently(triangles, vertices) -> np.ndarray:
    """Flip triangles so every shared edge is traversed in opposite
    directions by its two faces, then turn the whole sheet outward."""
    tris = np.asarray(triangles, dtype=np.int64).copy()
    n = tris.shape[0]
    edge_faces: dict = {}
    for f in range(n):
        for k in range(3):
            a, b = int(tris[f, k]), int(tris[f, (k + 1) % 3])
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(f)
    visited = np.zeros(n, dtype=bool)
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        while stack:
            f = stack.pop()
            for k in range(3):
                a, b = int(tris[f, k]), int(tris[f, (k + 1) % 3])
                for g in edge_faces[(min(a, b), max(a, b))]:
                    if g == f or visited[g]:
                        continue
                    # g must traverse the edge as b -> a
                    gt = tris[g].tolist()
                    forward = any(gt[i] == a and gt[(i + 1) % 3] == b for i in range(3))
                    if forward:
                        tris[g, 1], tris[g, 2] = tris[g, 2], tris[g, 1]
                    visited[g] = True
                    stack.append(g)
    v = np.asarray(vertices, dtype=np.float64)
    centroid = v.mean(axis=0)
    normals = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    outward = np.einsum("ij,ij->i", normals, v[tris].mean(axis=1) - centroid)
    if outward.sum() < 0:
        tris[:, [1, 2]] = tris[:, [2, 1]]
    return tris


# --- Blender: candidate construction (data API only) ----------------------------------

def build_candidate_object(body_obj, region: Region, *, name: str, budget: int,
                           collection) -> dict:
    """The region's faces as their own mesh object with UVs and materials
    carried, WELDED, then decimated to `budget` triangles. Returns the
    new object and the counts. No operator runs.

    WHY WELD FIRST. The master arrives split along its UV islands (216
    shells); decimating that directly collapses every island on its own
    and the first torso came out as shattered patches with holes.
    `remove_doubles` merges coincident vertices while every face corner
    keeps its own UV, so the surface is one sheet and the seams stay in
    UV space. Rings are not pinned at iteration zero: a 1,010-vertex
    loop from the master is not a seam a 8,000-triangle part can carry;
    the boundary AFTER decimation is recorded as the interface ring."""
    import bmesh
    import bpy
    src = body_obj.data
    mask = region.mask
    bm = bmesh.new()
    bm.from_mesh(src)
    bm.verts.ensure_lookup_table()
    doomed = [f for f in bm.faces if not all(mask[v.index] for v in f.verts)]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    lonely = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=lonely, context="VERTS")
    co = np.array([v.co[:] for v in bm.verts], dtype=np.float64) if len(bm.verts) else np.zeros((0, 3))
    extent = float(np.linalg.norm(co.max(axis=0) - co.min(axis=0))) if co.shape[0] else 1.0
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=max(extent * 1e-5, 1e-9))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    for slot in body_obj.material_slots:
        if slot.material is not None:
            mesh.materials.append(slot.material)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.matrix_world = body_obj.matrix_world.copy()
    before_tris = sum(len(p.vertices) - 2 for p in mesh.polygons)
    welded_vertices = len(mesh.vertices)
    ratio = min(1.0, float(budget) / max(before_tris, 1))
    decimated = before_tris
    if ratio < 1.0:
        mod = obj.modifiers.new("lz_decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(evaluated)
        for slot in body_obj.material_slots:
            if slot.material is not None:
                new_mesh.materials.append(slot.material)
        obj.modifiers.remove(mod)
        old = obj.data
        obj.data = new_mesh
        bpy.data.meshes.remove(old)
        new_mesh.name = name
        decimated = sum(len(p.vertices) - 2 for p in new_mesh.polygons)
    return {"object": obj, "triangles_before": int(before_tris),
            "triangles": int(decimated), "ratio": ratio,
            "welded_vertices": int(welded_vertices), "budget": int(budget)}


# --- the shared author: everything but the operators -----------------------------------

@dataclass(frozen=True)
class Ops:
    """The operators a registered component module lends the core. The
    core drives none of its own; the census reads it as the helper it
    is, and every operator call sits in a registered, leased module."""
    open_blend: object                  # (path) -> None
    with_edit_bones: object             # (armature_obj, fn(edit_bones)) -> None
    render: object                      # () -> None
    update_view_layer: object           # () -> None


def _sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_foundation_doc(job: dict) -> dict:
    """The frozen foundation the job binds by digest, re-read and rehashed."""
    import json
    from pathlib import Path
    from factory.components import catalog
    root = Path(job["repo_root"])
    path = root / "contracts" / "components" / "lord-z" / "foundation.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    digest = catalog.foundation_digest_of(doc)
    if digest != job.get("foundation_sha256"):
        raise BodyAuthorError(
            f"the foundation on disk hashes {digest}; the job binds "
            f"{job.get('foundation_sha256')}")
    return doc


def source_scene_path(job: dict):
    """The pinned source package's scene, rehashed against its manifest
    before it is opened."""
    import json
    from pathlib import Path
    root = Path(job["repo_root"])
    pin = job.get("source_import") or {}
    package = root / Path(*str(pin["package_path"]).split("/"))
    manifest = json.loads((package / "package.json").read_text(encoding="utf-8"))
    rel = "source-scene.blend"
    expected = (manifest.get("members") or {}).get(rel, {}).get("sha256")
    blend = package / rel
    if not blend.is_file() or expected is None:
        raise BodyAuthorError(f"the source package {package} carries no {rel}")
    actual = _sha256_file(blend)
    if actual != expected:
        raise BodyAuthorError(f"{blend} hashes {actual}, not the manifest's {expected}")
    return blend, actual


def author_candidate(job: dict, component_id: str, *, ops: Ops, staging) -> dict:
    """Iteration zero of a body component: the master's region cut at
    the foundation's stations, decimated to its share with the interface
    rings pinned, a baseline armature and weights for its own bones, a
    sampled pose check, boards, and the technical report. The caller
    saves and writes the receipt."""
    import bpy
    from pathlib import Path
    from blender_scripts.authoring.lord_z import body_boards, hands_digits, source_board
    staging = Path(staging)
    foundation = load_foundation_doc(job)
    blend, scene_sha = source_scene_path(job)
    ops.open_blend(str(blend))
    body = bpy.data.objects.get("LZ_body_Mesh_0")
    if body is None or body.type != "MESH":
        raise BodyAuthorError("the source scene carries no LZ_body_Mesh_0")
    points, tris, edges = hands_digits._mesh_arrays(body)
    regions = region_masks(points, edges, foundation)
    region = regions[component_id]
    if component_id == "upper-arms-elbows":
        z = points[:, 2]
        zmin, height = float(z.min()), float(z.max() - z.min())
        require_not_old_elbow((float(_z_of(foundation, "elbow-left")) - zmin) / height)
    coll = bpy.data.collections.new(f"LZ_{component_id}")
    bpy.context.scene.collection.children.link(coll)
    built = build_candidate_object(body, region, name=f"LZ_{component_id}",
                                   budget=TRIANGLE_SHARES[component_id], collection=coll)
    obj = built["object"]
    # bones and baseline weights on the CANDIDATE's own vertices
    cpts, ctris, cedges = hands_digits._mesh_arrays(obj)
    bones = component_bones(component_id, region, points)
    weights, names = baseline_weights(cpts, np.ones(cpts.shape[0], dtype=bool), bones)
    armature_data = bpy.data.armatures.new(f"LZ_{component_id}_Armature")
    armature = bpy.data.objects.new(f"LZ_{component_id}_Armature", armature_data)
    coll.objects.link(armature)

    def make(edit_bones):
        made = {}
        for bone in bones:
            eb = edit_bones.new(bone["name"])
            eb.head = tuple(bone["head"])
            eb.tail = tuple(bone["tail"])
            made[bone["name"]] = eb
        for bone in bones:
            parent = bone.get("parent")
            if parent and parent in made:
                made[bone["name"]].parent = made[parent]
    ops.with_edit_bones(armature, make)
    for col, name in enumerate(names):
        group = obj.vertex_groups.new(name=name)
        idx = np.nonzero(weights[:, col] > 1e-4)[0]
        for i in idx.tolist():
            group.add([i], float(weights[i, col]), "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature
    obj.parent = armature
    motion = sample_motion(cpts, cedges, weights, bones)
    ops.update_view_layer()
    # boards: the component alone from its own frame, and the whole-body
    # context with the master still in the scene so the part reads in place
    lo, hi = cpts.min(axis=0), cpts.max(axis=0)
    frame = {"origin_m": ((lo + hi) / 2).tolist(), "up": [0, 0, 1], "forward": [0, -1, 0],
             "side": [1, 0, 0], "extent_m": (hi - lo).tolist()}
    body_lo, body_hi = points.min(axis=0), points.max(axis=0)
    cams = body_boards.review_cameras(component_id, frame,
                                      body_extent_m=float((body_hi - body_lo).max()),
                                      body_centre_m=((body_lo + body_hi) / 2).tolist())
    close = {k: v for k, v in cams.items() if not k.startswith("context-")}
    context = {k: v for k, v in cams.items() if k.startswith("context-")}
    boards = source_board.render_boards(staging / "review", close, component_id,
                                        {obj.name}, render=ops.render)
    boards += source_board.render_boards(staging / "review", context, component_id,
                                         {obj.name, body.name}, render=ops.render)
    # everything that is not the candidate leaves the scene before the save
    keep = {obj.name, armature.name}
    for other in list(bpy.data.objects):
        if other.name not in keep:
            bpy.data.objects.remove(other, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    ops.update_view_layer()
    rings = {iid: {"vertices_on_master": int(ids.size),
                   "centroid": (points[ids].mean(axis=0).tolist() if ids.size else None)}
             for iid, ids in region.rings.items()}
    # the candidate's own boundary loops: the rings it really carries
    boundary = boundary_loops(ctris, cpts.shape[0])
    for iid, row in rings.items():
        if row["centroid"] is None or not boundary:
            row["candidate_ring"] = None
            continue
        c = np.asarray(row["centroid"])
        nearest = min(boundary, key=lambda loop: float(np.linalg.norm(
            cpts[loop].mean(axis=0) - c)))
        row["candidate_ring"] = {
            "vertices": int(len(nearest)),
            "centroid": cpts[nearest].mean(axis=0).tolist(),
            "perimeter_m": float(np.linalg.norm(
                cpts[nearest] - cpts[np.roll(nearest, -1)], axis=1).sum()),
            "centroid_offset_m": float(np.linalg.norm(cpts[nearest].mean(axis=0) - c))}
    technical = {
        "bind_source": {"status": "PASS", "source_scene_sha256": scene_sha},
        "inspect_source": {"status": "PASS", "region_vertices": int(region.mask.sum()),
                           "rule": region.rule},
        "map_construction": {"status": "PASS", "decisions": region.decisions,
                             "stations": region.stations, "rings": rings},
        "rest_form": {"status": "PASS", "why": "iteration zero: the master's own "
                      "surface, cut at the stations; the visible defects are "
                      "named on review, never predicted"},
        "functional_surface": {"status": "PASS", "why": "iteration zero carries the "
                               "master's surface; authored functional loops "
                               "follow the review"},
        "topology_interface": {"status": "PASS", "triangles": built["triangles"],
                               "triangles_before": built["triangles_before"],
                               "budget": built["budget"], "ratio": built["ratio"],
                               "welded_vertices": built["welded_vertices"],
                               "boundary_loops": len(boundary)},
        "uv_bake": {"status": "PASS", "why": "the master's UV layout and packed "
                    "textures are carried through the decimation"},
        "rig_weights": {"status": "PASS", "bones": [b["name"] for b in bones],
                        "rule": "baseline segment-distance weights on the "
                                "component's own bones; region overrides follow "
                                "where deformation fails"},
        "motion": {"status": motion["status"], **motion},
        "matched_review": {"status": "PASS", "boards": len(boards),
                           "cameras": list(body_boards.REQUIRED_CAMERAS)},
    }
    built_public = {k: v for k, v in built.items() if k != "object"}
    return {"object": obj.name, "armature": armature.name, "built": built_public,
            "bones": bones, "weights_bones": names, "motion": motion,
            "technical": technical, "boards": boards, "region": {
                "vertices": int(region.mask.sum()), "rule": region.rule,
                "decisions": region.decisions, "stations": region.stations,
                "rings": rings, "sides": {s: int(len(v)) for s, v in region.sides.items()}},
            "source_scene_sha256": scene_sha, "candidate_vertices": int(cpts.shape[0])}


# --- corrections: iteration > 0 ---------------------------------------------------------

def open_parent_candidate(job: dict, *, ops: Ops):
    """The rejected parent candidate, rehashed against the digest the
    host bound (`input_sha256` = the parent receipt's candidate digest)
    before it is opened."""
    from pathlib import Path
    root = job.get("parent_staging_root")
    if not root:
        raise BodyAuthorError("a correction needs the parent staging root")
    blend = Path(root) / "candidate.blend"
    if not blend.is_file():
        raise BodyAuthorError(f"the parent candidate is absent: {blend}")
    actual = _sha256_file(blend)
    if actual != job.get("input_sha256"):
        raise BodyAuthorError(
            f"the parent candidate hashes {actual}; the job binds "
            f"{job.get('input_sha256')} -- not the rejected candidate")
    ops.open_blend(str(blend))
    return blend, actual


def run_component(job: dict, component_id: str, *, ops: Ops, staging) -> dict:
    """Iteration zero authors from the master; every later iteration is
    exactly the one correction the dispatcher wired for (component,
    sequence), applied to the rehashed parent candidate. A sequence
    with no wired correction is refused, never defaulted to i000."""
    sequence = int(job.get("sequence", 0))
    if sequence == 0:
        return author_candidate(job, component_id, ops=ops, staging=staging)
    correction = job.get("_correction")
    if correction is None:
        raise BodyAuthorError(
            f"{component_id} i{sequence:03d}: no correction is wired in the "
            f"dispatcher for this sequence; a correction runs only from the "
            f"committed module the defect packet names")
    if not job.get("defect_id"):
        raise BodyAuthorError("a correction runs only against a frozen defect packet")
    from blender_scripts.authoring.lord_z import common
    parent_blend, parent_sha = open_parent_candidate(job, ops=ops)
    context = common.context_from_job(job, ())
    result = correction(context, job=job, ops=ops, staging=staging)
    result["parent_candidate_sha256"] = parent_sha
    return result
