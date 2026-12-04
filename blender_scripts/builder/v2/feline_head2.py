"""LB-2R2 — `feline-head-2.0.0`, the premium feline head foundation.

WHAT CHANGED, AND WHY IT HAD TO

1.0.0 and 1.1.0 were both rejected at the visual gate. The second
rejection named the real cause: the head read as a blunt pig/bat
creature with no chin, slit eyes and blocky ears. That was never a
parameter problem. Both versions built every horizontal slice as an
ELLIPSE and then added smooth radial bumps — and an ellipse has no
brow, no cheekbone, no nasal bridge and no chin. A head made of
ellipses can only ever be a smooth slab.

2.0.0 replaces the surface architecture above the frozen weld:

  - CROSS-SECTIONS ARE AUTHORED ANATOMY, NOT ELLIPSES. Each slice is
    lofted through named lateral STATIONS (midline, bridge, flank,
    whisker, cheek_front, cheekbone, temple, side, rear_side,
    occiput) taken from `feline_anatomy`. Planes exist because they
    are drawn, not because a bump was added.
  - THE FACE IS DENSE WHERE ANATOMY IS. Rows are placed at named
    LEVELS (chin, lip, mouth, muzzle, nose_tip, nose_root, midface,
    eye, brow, forehead, cranium, crown) and subdivided between them,
    instead of spreading uniform rows over the whole skull.
  - EYES GET REAL EYELID LOOPS. The aperture is an authored ALMOND
    with an outer-upward slant, and the surface between the orbital
    rim and that almond is rebuilt as CONCENTRIC LID RINGS — radial
    loops that can blink, rather than a rectangle cut out of a grid.
  - THE MOUTH GETS LIP LOOPS on the same machinery, over the real
    oral cavity.
  - EARS are lofted from an authored silhouette (broad root, long
    taper, pointed apex, outward flare, real concha) instead of being
    a scaled copy of a saddle-shaped hole.

What is NOT negotiable and is unchanged: row 0 IS the frozen 54-vertex
neck-interface ring, so the weld stays exact by construction; exact
bilateral symmetry is structural (only +x and the centreline are
authored, everything else is written as an exact mirror); generation
is pure deterministic math; and no bones, eyeballs, materials or UVs
are created here.
"""

from __future__ import annotations

import json as _json
import math
import os as _os
from pathlib import Path as _Path

from builder.v2 import feline_anatomy as fa

FELINE_HEAD2_VERSION = "feline-head-2.0.0"
MILESTONE = "LB-2R2"

MERIDIANS = 54            # the frozen interface width; the weld
FRONT_INDEX = 7           # ring_ordered index of the FRONT centreline
HALF = MERIDIANS // 2

# rows inserted BETWEEN consecutive anatomy levels (face gets more)
LEVEL_SUBDIV = {
    ("weld", "throat"): 1,
    ("throat", "jaw_base"): 1,
    ("jaw_base", "jaw_angle"): 1,
    ("jaw_angle", "chin"): 2,
    ("chin", "lip_lower"): 1,
    ("lip_lower", "mouth"): 1,
    ("mouth", "muzzle"): 1,
    ("muzzle", "nose_tip"): 1,
    ("nose_tip", "nose_root"): 1,
    ("nose_root", "midface"): 1,
    ("midface", "eye"): 1,
    ("eye", "brow"): 1,
    ("brow", "forehead"): 1,
    ("forehead", "cranium"): 2,
    ("cranium", "crown"): 2,
}

REGION_SKIN = "skin"
REGION_MUZZLE = "muzzle"
REGION_WHISKER = "whisker_pad"
REGION_NOSE = "nose"
REGION_BROW = "brow"
REGION_CHEEK = "cheek"
REGION_JAW = "jaw"
REGION_CHIN = "chin"
REGION_EYE_LID = "eye_lid"
REGION_EYE_RIM = "eye_rim"
REGION_EYE_SOCKET = "eye_socket"
REGION_LIP = "lip"
REGION_ORAL = "oral_cavity"
REGION_EAR_OUTER = "ear_outer"
REGION_EAR_INNER = "ear_inner"
REGION_INTERFACE = "neck_interface"


class FelineHead2Error(RuntimeError):
    """A refusal: a contract this module will not silently bend."""


def _round6(value: float) -> float:
    out = round(value + 0.0, 6)
    return 0.0 if out == 0.0 else out


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 0.0 if x < edge0 else 1.0
    t = (x - edge0) / (edge1 - edge0)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


def meridian_k(j: int) -> int:
    return (j - FRONT_INDEX) % MERIDIANS


def k_to_j(k: int) -> int:
    return (k + FRONT_INDEX) % MERIDIANS


def mirror_k(k: int) -> int:
    return (MERIDIANS - k) % MERIDIANS


def station_t(k: int) -> float:
    """Meridian -> position around the HALF section (0 front, 1 rear).
    k and MERIDIANS-k map to the same t, which is what lets the
    mirror be exact."""
    kk = k if k <= HALF else MERIDIANS - k
    return kk / HALF


# ---------------------------------------------------------------------------
# Cross-section lofting: the anatomy table -> a point per meridian
# ---------------------------------------------------------------------------

def _interp_station(row, t: float) -> tuple[float, float]:
    """Monotone piecewise interpolation across the authored stations.
    Linear between neighbours (so an authored plane stays a plane),
    with a smoothstep easing that removes faceting without rounding
    the anatomy away."""
    ts = [fa.STATION_T[name] for name in fa.STATIONS]
    if t <= ts[0]:
        return row[0]
    if t >= ts[-1]:
        return row[-1]
    for i in range(len(ts) - 1):
        if ts[i] <= t <= ts[i + 1]:
            span = ts[i + 1] - ts[i]
            local = (t - ts[i]) / span if span > 1e-12 else 0.0
            eased = local * local * (3.0 - 2.0 * local)
            blend = 0.5 * local + 0.5 * eased
            ax, ay = row[i]
            bx, by = row[i + 1]
            return (ax + (bx - ax) * blend, ay + (by - ay) * blend)
    return row[-1]


def _row_levels() -> list[tuple[str, float, float]]:
    """Every lattice row as (label, z, blend-from-previous-level)."""
    rows: list[tuple[str, float, float]] = [("weld", 0.0, 0.0)]
    order = fa.LEVEL_ORDER
    for i in range(len(order) - 1):
        lower, upper = order[i], order[i + 1]
        z0, z1 = fa.LEVELS[lower], fa.LEVELS[upper]
        extra = LEVEL_SUBDIV.get((lower, upper), 1)
        for step in range(1, extra + 1):
            frac = step / (extra + 1)
            rows.append((f"{lower}->{upper}", z0 + (z1 - z0) * frac,
                         frac))
        rows.append((upper, z1, 1.0))
    return rows


def _section_at(z: float) -> list[tuple[float, float]]:
    """The authored cross-section interpolated to an arbitrary z."""
    order = fa.LEVEL_ORDER
    named = [(fa.LEVELS[n], n) for n in order if n in fa.SECTIONS]
    named.sort()
    if z <= named[0][0]:
        return list(fa.SECTIONS[named[0][1]])
    if z >= named[-1][0]:
        return list(fa.SECTIONS[named[-1][1]])
    for i in range(len(named) - 1):
        z0, n0 = named[i]
        z1, n1 = named[i + 1]
        if z0 <= z <= z1:
            span = z1 - z0
            local = (z - z0) / span if span > 1e-12 else 0.0
            eased = local * local * (3.0 - 2.0 * local)
            blend = 0.45 * local + 0.55 * eased
            a, b = fa.SECTIONS[n0], fa.SECTIONS[n1]
            return [(a[s][0] + (b[s][0] - a[s][0]) * blend,
                     a[s][1] + (b[s][1] - a[s][1]) * blend)
                    for s in range(len(a))]
    return list(fa.SECTIONS[named[-1][1]])


def _interface_local(interface: dict):
    ring = interface["ring_ordered"]
    if len(ring) != MERIDIANS:
        raise FelineHead2Error(
            f"neck interface has {len(ring)} vertices; the head "
            f"lattice is built for exactly {MERIDIANS}")
    centroid = interface["centroid"]
    origin = (0.0, centroid[1], centroid[2])
    positions = interface["positions"]
    local = []
    for k in range(MERIDIANS):
        px, py, pz = positions[k_to_j(k)]
        local.append((px - origin[0], py - origin[1], pz - origin[2]))
    return local, origin


WELD_BLEND_Z = fa.LEVELS["jaw_base"]


def build_rows(interface: dict, params: dict) -> list[list[tuple]]:
    """Every lattice row in head-local space; row 0 IS the interface.

    Only k <= HALF is evaluated; k > HALF is written as the exact
    mirror, so bilateral exactness is a property of construction.
    """
    local, _origin = _interface_local(interface)
    scale_w = params["width_scale"]
    scale_d = params["depth_scale"]
    scale_h = params["height_scale"]
    rows: list[list[tuple]] = []
    for label, z, _frac in _row_levels():
        section = _section_at(z)
        z_scaled = z * scale_h
        # the interface's own shape fades out over the weld band, so
        # the head continues the body's surface instead of stepping
        blend = _smoothstep(0.0, WELD_BLEND_Z * scale_h, z_scaled)
        decay = 1.0 - blend
        points: list[tuple] = [None] * MERIDIANS
        for k in range(HALF + 1):
            t = station_t(k)
            sx, sy = _interp_station(section, t)
            ix, iy, iz = local[k]
            x = ix * decay + sx * scale_w * blend
            y = iy * decay + sy * scale_d * blend
            zz = z_scaled + iz * decay
            if k == 0 or k == HALF:
                x = 0.0
            points[k] = (x, y, zz)
            if 0 < k < HALF:
                mx, my, mz = points[k]
                points[mirror_k(k)] = (-mx, my, mz)
        rows.append(points)
    return rows, [label for label, _z, _f in _row_levels()]


# ---------------------------------------------------------------------------
# Shared surgical machinery (proven in 1.x): open a patch, walk its
# rim along the surviving faces' directed edges, rebuild inside it.
# ---------------------------------------------------------------------------

def _boundary_loop(faces: list, removed: set) -> list[list[int]]:
    kept_edges = set()
    for index, face in enumerate(faces):
        if index in removed:
            continue
        for corner in range(len(face)):
            kept_edges.add((face[corner],
                            face[(corner + 1) % len(face)]))
    directed: dict[int, int] = {}
    for index in removed:
        face = faces[index]
        for corner in range(len(face)):
            a = face[corner]
            b = face[(corner + 1) % len(face)]
            if (b, a) in kept_edges:
                if a in directed:
                    raise FelineHead2Error(
                        f"cut patch is not a simple disc at vertex {a}")
                directed[a] = b
    loops = []
    seen = set()
    for start in sorted(directed):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        node = directed[start]
        while node != start:
            if node in seen:
                raise FelineHead2Error("cut rim is not a loop")
            loop.append(node)
            seen.add(node)
            node = directed[node]
        loops.append(loop)
    return loops


def _cut_patch(faces: list, grid: list, rows: list, ks: list) -> set:
    wanted = set()
    for row in rows[:-1]:
        lower, upper = grid[row], grid[row + 1]
        for slot in range(len(ks) - 1):
            k, nk = ks[slot], ks[slot + 1]
            wanted.add((lower[k], lower[nk], upper[nk], upper[k]))
    cut = {i for i, f in enumerate(faces) if tuple(f) in wanted}
    if len(cut) != len(wanted):
        raise FelineHead2Error(
            f"cut patch matched {len(cut)} of {len(wanted)} faces")
    return cut


def _centroid(points) -> tuple:
    n = len(points)
    return (sum(p[0] for p in points) / n,
            sum(p[1] for p in points) / n,
            sum(p[2] for p in points) / n)


def _bridge(faces: list, previous: list, current: list) -> None:
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n],
                      current[(slot + 1) % n], current[slot]))


def _add_ring(verts, regions, points, region) -> list[int]:
    indices = []
    for point in points:
        indices.append(len(verts))
        verts.append(point)
        regions.append(region)
    return indices


# ---------------------------------------------------------------------------
# THE PARAMETER GROUP FILES — per-region BUILDER-knob ownership (AF-RC1G)
#
# `PARAMS` used to be one flat dict of builder knobs living in this
# module. AF-RC1G dispatches PARALLEL regional correction workers
# (cranium / orbital / nose-muzzle / jaw-chin / ears / neck), and while
# every knob sat in one dict the concurrency was a fiction: five lanes
# would all have edited the same eleven lines.
#
# So the knobs live in `data/feline_head/<group>.json`, one file per
# ownership group, and this module reassembles them into exactly the
# same `PARAMS` dict it always exposed. Nothing that imports
# `feline_head2` changes, and no consumer needs to know the split
# happened.
#
# WHY A SECOND DIRECTORY, NEXT TO `data/feline/`
#
# `data/feline/` is the ANATOMY contract -- levels, cross-sections,
# landmark dicts, target bands -- split by AF-RC1 and read by
# `factory/rc1/corrections.py`. Head-BUILDER knobs are a different
# thing, so they get their own directory. A correction lane owning a
# region owns BOTH of its region's files and nothing else:
#
#   data/feline_head/common.json       width/depth/height_scale --
#                                      whole-head scales, owned by NO
#                                      region; the Avatar Lead edits
#                                      it, never a regional worker.
#                                      Also carries `param_order`.
#   data/feline_head/cranium.json      cranium / crown / forehead
#   data/feline_head/orbital.json      brow_lift, eye_gain
#   data/feline_head/nose_muzzle.json  muzzle_gain
#   data/feline_head/jaw_chin.json     cheek_gain, chin_gain
#   data/feline_head/ears.json         ear_gain
#   data/feline_head/neck.json         the weld-band transition
#
# `cranium.json` and `neck.json` are PRESENT AND EMPTY. 2.0.0 shapes
# the cranium from the authored cross-sections alone, and the weld
# band is driven by `WELD_BLEND_Z`, which is anatomy rather than a
# builder knob. No knob was invented to fill them: an empty group file
# is the honest statement that the seam exists and nothing occupies it
# yet, and it is what a future cranium or neck correction writes into
# without touching another lane's file.
#
# THIS IS AN ARCHITECTURE-ONLY TRANSFORMATION. It moved no number and
# changed no geometry: `tests/unit/v2/test_feline_head2_regions.py`
# pins the assembled avatar's geometry hash, `feline_anatomy.report()`
# and the 84 anatomy self-checks against the pre-split values. JSON is
# safe to round-trip through because Python serialises a float as the
# shortest string that reads back as the identical double -- a
# property the test suite verifies rather than assumes.
# ---------------------------------------------------------------------------

CANONICAL_PARAM_DIR = (_Path(__file__).resolve().parent / "data"
                       / "feline_head")

#: A CANDIDATE knob set may be supplied through this variable, exactly
#: as `feline_anatomy.REGION_DIR_ENV` does for the anatomy contract: a
#: challenger copies the group files into its own namespace, changes
#: only the file it owns, and builds against that -- without ever
#: writing into the canonical set. Unset (the normal case) means the
#: canonical directory, so nothing about a default build depends on
#: the environment.
PARAM_DIR_ENV = "AF_RC1G_FELINE_HEAD_PARAM_DIR"
PARAM_DIR = _Path(_os.environ.get(PARAM_DIR_ENV)
                  or CANONICAL_PARAM_DIR)
USING_CANDIDATE_PARAMS = (
    PARAM_DIR.resolve() != CANONICAL_PARAM_DIR.resolve())

#: The shared group. Named, so the whole-head scales are explicitly
#: shared rather than silently left in whichever region file.
SHARED_PARAM_GROUP = "common"

#: Group file -> what a worker owning it may change. These are the
#: same six names `feline_anatomy.REGION_FILES` uses, so one region is
#: one lane across both directories.
PARAM_FILES = ("neck", "jaw_chin", "nose_muzzle", "orbital",
               "cranium", "ears")


def _load_param_group(name: str) -> dict:
    path = PARAM_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"head parameter group file {path} is missing; PARAMS "
            f"cannot be assembled without every group")
    return _json.loads(path.read_text(encoding="utf-8"))


def load_param_groups() -> dict:
    """Every builder-knob group file, keyed by group name."""
    return {name: _load_param_group(name) for name in PARAM_FILES}


def param_file_for(knob: str) -> _Path:
    """The file a correction lane must edit to change `knob` -- the
    question a regional worker actually needs answered."""
    if knob not in PARAM_OWNER:
        raise FelineHead2Error(f"unknown head parameter: {knob!r}")
    return PARAM_DIR / f"{PARAM_OWNER[knob]}.json"


_PARAM_COMMON = _json.loads(
    (PARAM_DIR / "common.json").read_text(encoding="utf-8"))
_PARAM_GROUPS = load_param_groups()

#: Whole-head scales. They act on every row in `build_rows()`, so they
#: belong to no single regional worker.
SHARED_PARAMS = dict(_PARAM_COMMON["shared_params"])

#: The authored order of PARAMS, from common.json. PARAMS is ordered
#: by this and not by which group file happened to be read first --
#: the knob order is a property of the contract, not of the file
#: layout.
PARAM_ORDER = tuple(_PARAM_COMMON["param_order"])

#: Which file owns each knob -- the map a correction worker needs in
#: order to know which file is its own. The shared scales map to
#: `SHARED_PARAM_GROUP`, never to a region.
PARAM_OWNER = {knob: SHARED_PARAM_GROUP for knob in SHARED_PARAMS}
for _group in PARAM_FILES:
    for _knob in _PARAM_GROUPS[_group]["params"]:
        if _knob in PARAM_OWNER:
            raise ValueError(
                f"head parameter {_knob!r} is owned by two group files")
        PARAM_OWNER[_knob] = _group

#: Group name -> the knobs it owns. `common` is included so the
#: partition can be read off one structure.
PARAM_GROUP_KNOBS = {SHARED_PARAM_GROUP: tuple(SHARED_PARAMS)}
for _group in PARAM_FILES:
    PARAM_GROUP_KNOBS[_group] = tuple(_PARAM_GROUPS[_group]["params"])

_knob_values: dict = dict(SHARED_PARAMS)
for _group in PARAM_FILES:
    for _knob, _value in _PARAM_GROUPS[_group]["params"].items():
        _knob_values[_knob] = _value

_unordered = sorted(set(_knob_values) - set(PARAM_ORDER))
if _unordered:
    raise ValueError(
        f"head parameter(s) {_unordered} are defined by a group file "
        f"but absent from param_order; every knob must be ordered")
_unowned = sorted(set(PARAM_ORDER) - set(_knob_values))
if _unowned:
    raise ValueError(
        f"the group files do not cover head parameter(s) {_unowned}; "
        f"every knob in param_order must be owned by exactly one group")

#: The assembled defaults. Same keys, same values, same order as
#: before the split.
PARAMS = {name: _knob_values[name] for name in PARAM_ORDER}


# ---------------------------------------------------------------------------
# Region tagging from anatomy (z / lateral station), not from guesses
# ---------------------------------------------------------------------------

def _vertex_region(z: float, t: float) -> str:
    L = fa.LEVELS
    if z <= L["jaw_angle"]:
        return REGION_JAW
    if z <= L["lip_lower"]:
        return REGION_CHIN if t < 0.30 else REGION_JAW
    if z <= L["nose_root"]:
        if t < 0.10:
            return REGION_NOSE if z >= L["nose_tip"] else REGION_MUZZLE
        if t < 0.24:
            return REGION_MUZZLE
        if t < 0.42:
            return REGION_WHISKER
        return REGION_CHEEK
    if z <= L["eye"]:
        return REGION_CHEEK if t > 0.30 else REGION_SKIN
    if z <= L["brow"]:
        return REGION_BROW if t < 0.60 else REGION_SKIN
    return REGION_SKIN


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

def build_head(interface: dict, params: dict | None = None) -> dict:
    """Build the LB-2R2 premium feline head on the APPROVED body's
    derived neck interface."""
    p = dict(PARAMS)
    if params:
        unknown = sorted(set(params) - set(PARAMS))
        if unknown:
            raise FelineHead2Error(f"unknown head parameters: {unknown}")
        p.update(params)

    _local, origin = _interface_local(interface)
    rows, labels = build_rows(interface, p)

    verts: list[tuple] = []
    regions: list[str] = []
    grid: list[list[int]] = []
    for index, row in enumerate(rows):
        z_local = row[0][2]
        indices = []
        for k in range(MERIDIANS):
            x, y, z = row[k]
            verts.append((x + origin[0], y + origin[1], z + origin[2]))
            indices.append(len(verts) - 1)
            regions.append(REGION_INTERFACE if index == 0
                           else _vertex_region(z_local, station_t(k)))
        grid.append(indices)

    faces: list[tuple] = []
    for index in range(len(grid) - 1):
        lower, upper = grid[index], grid[index + 1]
        for k in range(MERIDIANS):
            nk = (k + 1) % MERIDIANS
            faces.append((lower[k], lower[nk], upper[nk], upper[k]))

    top = grid[-1]
    crown = _centroid([verts[i] for i in top])
    crown_index = len(verts)
    verts.append((0.0, crown[1], crown[2]))
    regions.append(REGION_SKIN)
    for k in range(MERIDIANS):
        faces.append((top[k], top[(k + 1) % MERIDIANS], crown_index))

    metadata: dict = {"eyes": {}, "ears": {}}
    for side_name, side in (("L", 1.0), ("R", -1.0)):
        metadata["eyes"][side_name] = _insert_eye(
            verts, faces, regions, grid, labels, side, side_name, p,
            origin)
    metadata["mouth"] = _insert_mouth(verts, faces, regions, grid,
                                      labels, p, origin)
    for side_name, side in (("L", 1.0), ("R", -1.0)):
        metadata["ears"][side_name] = _insert_ear(
            verts, faces, regions, grid, labels, side, side_name, p,
            origin)

    verts = [(_round6(x), _round6(y), _round6(z)) for x, y, z in verts]
    return _compact({
        "version": FELINE_HEAD2_VERSION,
        "milestone": MILESTONE,
        "anatomy": fa.ANATOMY_VERSION,
        "verts": verts,
        "faces": [tuple(f) for f in faces],
        "regions": regions,
        "interface_slots": list(grid[0]),
        "crown_index": crown_index,
        "grid_rows": [list(r) for r in grid],
        "row_labels": labels,
        "params": p,
        "metadata": metadata,
    })


_INDEX_KEYS = ("aperture_rim", "lip_rim", "base_rim", "orbital_rim",
               "pierce_anchor_vertices")
_RING_KEYS = ("lid_rings", "socket_rings", "cavity_rings",
              "shell_rings", "lip_rings")
_SCALAR_KEYS = ("socket_back", "cavity_back", "tip")


def _remap_metadata(node, remap):
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key in _INDEX_KEYS and isinstance(value, list):
                out[key] = [remap[i] for i in value]
            elif key in _RING_KEYS and isinstance(value, list):
                out[key] = [[remap[i] for i in ring] for ring in value]
            elif key in _SCALAR_KEYS and isinstance(value, int):
                out[key] = remap[value]
            else:
                out[key] = _remap_metadata(value, remap)
        return out
    if isinstance(node, list):
        return [_remap_metadata(item, remap) for item in node]
    return node


def _compact(head: dict) -> dict:
    used = sorted({v for face in head["faces"] for v in face})
    if len(used) == len(head["verts"]):
        head["dropped_vertices"] = 0
        return head
    remap = {old: new for new, old in enumerate(used)}
    if any(i not in remap for i in head["interface_slots"]):
        raise FelineHead2Error(
            "compaction would drop interface vertices")
    head["verts"] = [head["verts"][old] for old in used]
    head["regions"] = [head["regions"][old] for old in used]
    head["faces"] = [tuple(remap[v] for v in f) for f in head["faces"]]
    head["interface_slots"] = [remap[i]
                               for i in head["interface_slots"]]
    head["crown_index"] = remap[head["crown_index"]]
    head["metadata"] = _remap_metadata(head["metadata"], remap)
    head["grid_rows"] = [[remap.get(i) for i in row]
                         for row in head["grid_rows"]]
    head["dropped_vertices"] = max(used) + 1 - len(used)
    return head


def _rows_between(labels: list, z_lo: float, z_hi: float,
                  rows_z: list) -> list[int]:
    picked = [i for i, z in enumerate(rows_z)
              if z_lo <= z <= z_hi and i >= 1]
    if len(picked) < 2:
        raise FelineHead2Error(
            f"row span {z_lo:.3f}..{z_hi:.3f} is too narrow")
    return picked


def _order_arc(selected: set) -> list[int]:
    """Order a contiguous set of meridians ALONG THE RING, so
    consecutive entries differ by exactly +1 (mod MERIDIANS).

    Sorting by index or by station_t is wrong: the right-hand side
    walks the ring backwards and a span across the front midline
    wraps. Faces are built as (k, k+1), so a patch selected in any
    other order matches nothing.
    """
    if len(selected) < 2:
        raise FelineHead2Error("meridian span too narrow")
    if len(selected) == MERIDIANS:
        return list(range(MERIDIANS))
    starts = [k for k in selected
              if (k - 1) % MERIDIANS not in selected]
    if len(starts) != 1:
        raise FelineHead2Error(
            f"meridian span is not one contiguous arc: {sorted(selected)}")
    ordered = [starts[0]]
    while len(ordered) < len(selected):
        nxt = (ordered[-1] + 1) % MERIDIANS
        if nxt not in selected:
            raise FelineHead2Error("meridian arc is broken")
        ordered.append(nxt)
    return ordered


def _ks_between(t_lo: float, t_hi: float, side: float) -> list[int]:
    selected = set()
    for k in range(MERIDIANS):
        t = station_t(k)
        if not (t_lo <= t <= t_hi):
            continue
        if side > 0 and k <= HALF:
            selected.add(k)
        elif side < 0 and (k >= HALF or k == 0):
            selected.add(k)
        elif side == 0:
            selected.add(k)
    return _order_arc(selected)


def _rows_z(grid, verts, origin) -> list[float]:
    return [verts[row[0]][2] - origin[2] for row in grid]


def _almond(theta: float, half_w: float, half_h: float,
            slant: float, side: float) -> tuple[float, float]:
    """An almond eye outline: pointed at both canthi, fuller above
    than below, and rotated by the outer-upward slant. Returns the
    (lateral, vertical) offset from the aperture centre."""
    u = math.cos(theta)
    v = math.sin(theta)
    # sharpen the corners: |cos| raised toward 1 keeps the canthi
    # pointed instead of round
    lateral = half_w * (1.0 if u >= 0 else -1.0) * abs(u) ** 0.82
    fullness = 1.0 if v >= 0.0 else 0.78          # upper lid fuller
    vertical = half_h * v * fullness * (1.0 - 0.35 * u * u) ** 0.5
    angle = math.radians(slant) * side
    ca, sa = math.cos(angle), math.sin(angle)
    return (lateral * ca - vertical * sa,
            lateral * sa + vertical * ca)


def _insert_eye(verts, faces, regions, grid, labels, side, side_name,
                p, origin) -> dict:
    """A large slanted almond aperture surrounded by CONCENTRIC EYELID
    LOOPS, over a real S4-ready socket.

    1.x cut a rectangle out of a lat-long grid, which is why the eyes
    read as slits and the surface pinched toward the midline. Here the
    orbital patch is opened, its rim kept as the outer lid loop, and
    the surface between that rim and the authored almond is rebuilt as
    radial rings — loops that can actually blink.
    """
    eye = fa.EYE
    rows_z = _rows_z(grid, verts, origin)
    gain = p["eye_gain"]
    half_w = eye["aperture_width"] * 0.5 * gain
    half_h = eye["aperture_height"] * 0.5 * gain
    centre_x = side * (eye["inner_x"] + eye["outer_x"]) * 0.5
    centre_z = eye["centre_z"]

    z_lo = centre_z - (half_h + eye["orbit_rim_lift"] * 2.2)
    z_hi = centre_z + (half_h + eye["orbit_rim_lift"] * 2.6)
    rows = _rows_between(labels, z_lo, z_hi, rows_z)
    inner_t = 0.055
    outer_t = 0.455
    ks = _ks_between(inner_t, outer_t, side)
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise FelineHead2Error(
            f"eye patch left {len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]

    rim_points = [verts[i] for i in rim]
    rim_centre = _centroid(rim_points)
    # the aperture plane: outward normal from the head axis
    nx = 1.0 if side > 0 else -1.0
    normal = (nx * 0.62, -0.785, 0.0)
    length = math.sqrt(sum(c * c for c in normal))
    normal = tuple(c / length for c in normal)
    lateral_axis = (normal[1] * -1.0, normal[0], 0.0)
    length = math.sqrt(sum(c * c for c in lateral_axis))
    lateral_axis = tuple(c / length for c in lateral_axis)

    def almond_point(theta: float) -> tuple:
        lat, vert = _almond(theta, half_w, half_h, eye["slant_deg"],
                            side)
        return (rim_centre[0] + lateral_axis[0] * lat,
                rim_centre[1] + lateral_axis[1] * lat
                - normal[1] * 0.0,
                rim_centre[2] + vert)

    # each rim vertex keeps its angular position around the eye, so the
    # lid rings stay quad and untwisted
    thetas = []
    for index in rim:
        point = verts[index]
        lat = ((point[0] - rim_centre[0]) * lateral_axis[0]
               + (point[1] - rim_centre[1]) * lateral_axis[1])
        vert = point[2] - rim_centre[2]
        thetas.append(math.atan2(vert, lat if abs(lat) > 1e-9 else 1e-9))

    lid_rings = max(int(eye["lid_rings"]), 1)
    previous = list(rim)
    created_rings = []
    for step in range(1, lid_rings + 1):
        s = step / (lid_rings + 1)
        points = []
        for slot, index in enumerate(rim):
            target = almond_point(thetas[slot])
            source = verts[index]
            eased = s * s * (3.0 - 2.0 * s)
            # lids sink toward the aperture as they approach it
            sink = -eye["orbit_rim_lift"] * (1.0 - (1.0 - s) ** 2)
            points.append((
                source[0] + (target[0] - source[0]) * eased
                + normal[0] * sink,
                source[1] + (target[1] - source[1]) * eased
                + normal[1] * sink,
                source[2] + (target[2] - source[2]) * eased))
        current = _add_ring(verts, regions, points, REGION_EYE_LID)
        _bridge(faces, previous, current)
        created_rings.append(current)
        previous = current

    aperture_points = [almond_point(theta) for theta in thetas]
    aperture = _add_ring(verts, regions, aperture_points,
                         REGION_EYE_RIM)
    _bridge(faces, previous, aperture)

    # the socket behind it
    depth = eye["socket_depth"]
    socket_rings = []
    previous = aperture
    for step in (0.45, 1.0):
        points = []
        for slot in range(len(aperture)):
            base = verts[aperture[slot]]
            shrink = 1.0 - 0.42 * step
            points.append((
                rim_centre[0] + (base[0] - rim_centre[0]) * shrink
                - normal[0] * depth * step,
                rim_centre[1] + (base[1] - rim_centre[1]) * shrink
                - normal[1] * depth * step,
                rim_centre[2] + (base[2] - rim_centre[2]) * shrink
                - normal[2] * depth * step))
        current = _add_ring(verts, regions, points, REGION_EYE_SOCKET)
        _bridge(faces, previous, current)
        socket_rings.append(current)
        previous = current
    back_point = _centroid([verts[i] for i in previous])
    back = len(verts)
    verts.append(back_point)
    regions.append(REGION_EYE_SOCKET)
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n], back))

    outer = max(aperture_points, key=lambda pt: abs(pt[0]))
    inner = min(aperture_points, key=lambda pt: abs(pt[0]))
    return {
        "side": side_name,
        "orbital_rim": list(rim),
        "lid_rings": [list(r) for r in created_rings],
        "aperture_rim": list(aperture),
        "aperture_vertex_count": len(aperture),
        "socket_rings": [list(r) for r in socket_rings],
        "socket_back": back,
        "rim_centre": [_round6(c) for c in rim_centre],
        "socket_axis": [_round6(c) for c in normal],
        "aperture_width_m": _round6(half_w * 2.0),
        "aperture_height_m": _round6(half_h * 2.0),
        "slant_deg": eye["slant_deg"],
        "outer_canthus": [_round6(c) for c in outer],
        "inner_canthus": [_round6(c) for c in inner],
        "reserved_eye_radius_m": eye["reserved_eye_radius"],
        "reserved_eye_centre": [
            _round6(rim_centre[i] - normal[i]
                    * eye["reserved_eye_radius"] * 0.35)
            for i in range(3)],
        "lid_clearance_m": eye["lid_clearance"],
        "socket_depth_m": depth,
        "gaze_frame": {"forward": [_round6(-c) for c in normal],
                       "up": [0.0, 0.0, 1.0]},
        "consumer": "LB-5 / S4 (no eye geometry in LB-2R2)",
    }


def _insert_mouth(verts, faces, regions, grid, labels, p,
                  origin) -> dict:
    """Lip loops over a REAL oral cavity, tucked under the muzzle."""
    mouth = fa.MOUTH
    rows_z = _rows_z(grid, verts, origin)
    z_lo = mouth["line_z"] - 0.016
    z_hi = mouth["line_z"] + 0.014
    rows = _rows_between(labels, z_lo, z_hi, rows_z)
    ks = _ks_between(0.0, 0.235, 0.0)   # spans the front midline
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise FelineHead2Error(
            f"mouth patch left {len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]
    rim_centre = _centroid([verts[i] for i in rim])

    lip_rings = max(int(mouth["lip_rings"]), 1)
    previous = list(rim)
    created = []
    for step in range(1, lip_rings + 1):
        s = step / (lip_rings + 1)
        points = []
        for index in rim:
            source = verts[index]
            shrink = 1.0 - 0.45 * s
            points.append((
                rim_centre[0] + (source[0] - rim_centre[0]) * shrink,
                rim_centre[1] + (source[1] - rim_centre[1]) * shrink
                + mouth["cavity_depth"] * 0.10 * s,
                rim_centre[2] + (source[2] - rim_centre[2]) * shrink))
        current = _add_ring(verts, regions, points, REGION_LIP)
        _bridge(faces, previous, current)
        created.append(current)
        previous = current

    cavity_rings = []
    for step in (0.5, 1.0):
        points = []
        for index in previous:
            source = verts[index]
            shrink = 1.0 - 0.5 * step
            points.append((
                rim_centre[0] + (source[0] - rim_centre[0]) * shrink,
                rim_centre[1] + (source[1] - rim_centre[1]) * shrink
                + mouth["cavity_depth"] * step,
                rim_centre[2] + (source[2] - rim_centre[2]) * shrink))
        current = _add_ring(verts, regions, points, REGION_ORAL)
        _bridge(faces, previous, current)
        cavity_rings.append(current)
        previous = current
    back_point = _centroid([verts[i] for i in previous])
    back = len(verts)
    verts.append(back_point)
    regions.append(REGION_ORAL)
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n], back))

    lip_points = [verts[i] for i in created[-1]]
    return {
        "lip_rim": list(rim),
        "lip_rings": [list(r) for r in created],
        "lip_vertex_count": len(rim),
        "cavity_rings": [list(r) for r in cavity_rings],
        "cavity_back": back,
        "cavity_depth_m": mouth["cavity_depth"],
        "corner_left": [_round6(c) for c in
                        max(lip_points, key=lambda v: v[0])],
        "corner_right": [_round6(c) for c in
                         min(lip_points, key=lambda v: v[0])],
        "viseme_substrate": "structural only — a closed cavity, "
                            "concentric lip loops and left/right "
                            "corner poles; no viseme authored (LB-7)",
        "consumer": "LB-7 expressions / visemes",
    }


def _insert_ear(verts, faces, regions, grid, labels, side, side_name,
                p, origin) -> dict:
    """A tall Sphynx ear lofted from an AUTHORED silhouette: broad
    structural root, long taper, pointed apex, outward flare and a
    real concha. 1.x scaled the saddle-shaped root hole, which folded
    the shell; here the cross-section is generated from the silhouette
    at each height and only its ROOT is tied to the skull."""
    ear = fa.EAR
    gain = p["ear_gain"]
    rows_z = _rows_z(grid, verts, origin)
    rows = _rows_between(labels, ear["root_front_z"],
                         ear["root_back_z"], rows_z)
    ks = _ks_between(ear["root_t_lo"], ear["root_t_hi"], side)
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise FelineHead2Error(
            f"ear patch left {len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]

    rim_points = [verts[i] for i in rim]
    rim_centre = _centroid(rim_points)
    height = ear["height"] * gain
    tip = (rim_centre[0] + side * ear["flare_x"],
           rim_centre[1] + ear["lean_y"],
           rim_centre[2] + height)

    # angular position of each rim vertex about the ear's own axis, so
    # the lofted rings stay quad
    thetas = []
    for index in rim:
        point = verts[index]
        thetas.append(math.atan2(point[1] - rim_centre[1],
                                 (point[0] - rim_centre[0]) * side))

    def silhouette(s: float) -> tuple[float, float]:
        """(half-width, half-thickness) at height fraction s."""
        if s <= 0.18:
            width = ear["base_width"] * 0.5
        elif s <= 0.45:
            f = _smoothstep(0.18, 0.45, s)
            width = (ear["base_width"] * 0.5
                     + f * (ear["mid_width"] * 0.5
                            - ear["base_width"] * 0.5))
        else:
            f = _smoothstep(0.45, 1.0, s)
            f = f ** 1.35            # long elegant taper to the apex
            width = (ear["mid_width"] * 0.5
                     + f * (ear["tip_width"] * 0.5
                            - ear["mid_width"] * 0.5))
        thick = ear["thickness"] * (1.0 - 0.72 * _smoothstep(0.0, 1.0,
                                                             s))
        return width, max(thick, 0.0012)

    rings = max(int(ear["rings"]), 3)
    previous = list(rim)
    created = []
    for step in range(1, rings + 1):
        s = step / rings
        width, thick = silhouette(s)
        cx = rim_centre[0] + (tip[0] - rim_centre[0]) * s
        cy = rim_centre[1] + (tip[1] - rim_centre[1]) * s
        cz = rim_centre[2] + height * s
        blend = _smoothstep(0.0, 0.30, s)
        points = []
        for slot, theta in enumerate(thetas):
            lat = math.cos(theta) * width
            fore = math.sin(theta) * thick
            # the concha: a smooth scoop on the forward face, deepest
            # low on the ear, vanishing continuously at the rim edges
            forward = max(0.0, -math.sin(theta))
            fore += (ear["concha_depth"] * forward
                     * _smoothstep(0.0, 0.45, s)
                     * (1.0 - _smoothstep(0.45, 0.95, s)))
            target = (cx + side * lat, cy + fore, cz)
            source = verts[rim[slot]]
            points.append((
                source[0] + (target[0] - source[0]) * blend
                + (tip[0] - rim_centre[0]) * s * (1.0 - blend),
                source[1] + (target[1] - source[1]) * blend
                + (tip[1] - rim_centre[1]) * s * (1.0 - blend),
                source[2] + (target[2] - source[2]) * blend
                + height * s * (1.0 - blend)))
        current = _add_ring(verts, regions, points, REGION_EAR_OUTER)
        _bridge(faces, previous, current)
        created.append(current)
        previous = current

    apex_point = _centroid([verts[i] for i in previous])
    apex = len(verts)
    verts.append((apex_point[0], apex_point[1], apex_point[2]))
    regions.append(REGION_EAR_OUTER)
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n], apex))

    for ring in created:
        for index in ring:
            if verts[index][1] < rim_centre[1]:
                regions[index] = REGION_EAR_INNER

    pierce_ring = created[min(int(ear["pierce_ring_fraction"] * rings),
                              rings - 1)]
    anchors = sorted(pierce_ring,
                     key=lambda i: (-abs(verts[i][0]), verts[i][2]))[:3]
    return {
        "side": side_name,
        "base_rim": list(rim),
        "base_vertex_count": len(rim),
        "shell_rings": [list(r) for r in created],
        "tip": apex,
        "tip_point": [_round6(c) for c in verts[apex]],
        "base_centre": [_round6(c) for c in rim_centre],
        "height_m": _round6(height),
        "base_width_m": ear["base_width"],
        "pierce_anchor_vertices": sorted(anchors),
        "aux_bone_anchor": {
            "head": [_round6(c) for c in rim_centre],
            "tail": [_round6(c) for c in verts[apex]],
            "note": "RESERVED for LB-4 auxiliary ear bones; the frozen "
                    "54-core skeleton is untouched and the ear binds "
                    "rigidly to Head in LB-2R2",
        },
        "consumer": "LB-4 auxiliary rigging / LB-10 ear jewellery",
    }
