"""AF-R2 / G-ID -- `gator-head-1.0.0`, Detective Gumbo Gator's head.

WHY THIS MODULE EXISTS

Gumbo's blockout built clean, 48/48 bones, exit 0 -- and expressed
nothing. Its entire difference from Kairo's blockout was build, height
and colour: a humanoid proxy. Gumbo reads as Gumbo when he has a
SNOUT, and nothing else on his list matters before that.

THIS IS A THIRD HEAD MODULE, NOT A NEW PIPELINE. It follows
`feline_head2` line for line where the contract is shared, and it
inherits that module's non-negotiables:

  - ROW 0 IS THE FROZEN 54-VERTEX NECK-INTERFACE RING, so the weld is
    exact by construction. (54 here is a MESH ring width. It has
    nothing to do with the frozen core skeleton, which is 48 bones.)
  - EXACT BILATERAL SYMMETRY IS STRUCTURAL. Only `+x` and the
    centreline are authored; everything else is written as an exact
    mirror. That holds for the surgery too: the right orbit is not
    recomputed from its own rim, it is written as the mirror of the
    left, because `atan2` and `cos` give no guarantee that two
    independent evaluations of a mirrored angle agree to the last bit.
  - PURE DETERMINISTIC MATH. No `bpy`, no randomness, no I/O.
  - NO BONES, EYEBALLS, MATERIALS, UVs OR COLOUR are created here.

WHAT MAKES IT A GATOR AND NOT A SLAB

`feline-head-1.0.0` and `1.1.0` were both rejected at the visual gate,
and the second rejection named the cause: every horizontal slice was
an ELLIPSE with smooth radial bumps added, and an ellipse has no brow,
no cheekbone, no nasal bridge and no chin.

A crocodilian punishes that harder. So nothing here is an ellipse plus
a bump for the snout:

  1. THE ROSTRUM IS A BOX. Its side walls are authored at four named
     lateral stations that hold near-constant half-width over the
     middle 60% of the snout, and its tip is squared rather than
     tapered. `gator_anatomy.ellipse_half_width_at()` states what an
     ellipse through the same endpoints would have given, and the
     authored wall is required to beat it by a stated margin.
  2. THE MAXILLARY SHELF IS A PLANE. The upper jaw is authored wider
     at the shelf level than at either the tooth row below it or the
     dorsum above it, so it overhangs.
  3. THE ROSTRAL STEP IS A LOFT. Forward reach collapses 184 mm
     between the `rostrum` and `orbital` levels; the rows subdivided
     across that span ARE the snout's dorsal ramp.
  4. THE MOUTH IS A SLOT, not a hole. It runs most of the skull's
     length, carries separate upper and lower lip loops, and closes
     over an oral cavity that is shrunk ANISOTROPICALLY so a 200 mm
     mouth does not collapse into a marble.
  5. THE ORBITS STAND PROUD. A horizontal-slice lattice cannot express
     two dorsal bosses with a valley between them as cross-sections --
     a single closed loop at one z has no way to be absent in the
     middle -- so the boss is built by the orbital surgery, which
     lifts the whole orbital rim out along the gaze axis before the
     lids are built.

WHAT IS DELIBERATELY ABSENT FROM 1.0.0

No teeth, no scutes or scale plating, no tongue, no articulated jaw,
no ear, no eyeball, no colour, no UVs, no bones. Silhouette is
identity; those are detail. `docs/r2/GATOR-HEAD.md` records each one
and what it would take.

NOBODY HAS SEEN THIS. This module was authored and measured
host-side. It has never been rendered, and no claim here is a claim
about how it looks.
"""

from __future__ import annotations

import math

from builder.v2 import gator_anatomy as ga

GATOR_HEAD_VERSION = "gator-head-1.0.0"
MILESTONE = "AF-R2"

MERIDIANS = 54            # the frozen interface width; the weld
FRONT_INDEX = 7           # ring_ordered index of the FRONT centreline
HALF = MERIDIANS // 2

#: Rows inserted BETWEEN consecutive anatomy levels. `rostrum` ->
#: `orbital` gets the most rows in the head on purpose: that span is
#: the snout's dorsal ramp, where 184 mm of forward reach is given up
#: over 22 mm of height. Under-sample it and the ramp becomes a
#: crease.
LEVEL_SUBDIV = {
    ("weld", "throat"): 1,
    ("throat", "gular"): 1,
    ("gular", "mandible"): 2,
    ("mandible", "mouth"): 2,
    ("mouth", "maxilla"): 2,
    ("maxilla", "rostrum"): 2,
    ("rostrum", "orbital"): 4,
    ("orbital", "brow"): 2,
    ("brow", "cranial"): 2,
    ("cranial", "crown"): 1,
}

REGION_INTERFACE = "neck_interface"
REGION_THROAT = "throat"
REGION_GULAR = "gular"
REGION_JAW_LOWER = "jaw_lower"
REGION_ROSTRUM = "rostrum"
REGION_ROSTRUM_DORSUM = "rostrum_dorsum"
REGION_NARIS_PAD = "naris_pad"
REGION_NARIS = "naris"
REGION_LIP_UPPER = "lip_upper"
REGION_LIP_LOWER = "lip_lower"
REGION_ORAL = "oral_cavity"
REGION_JUGAL = "jugal"
REGION_ORBITAL = "orbital_boss"
REGION_EYE_LID = "eye_lid"
REGION_EYE_RIM = "eye_rim"
REGION_EYE_SOCKET = "eye_socket"
REGION_BROW = "brow"
REGION_TEMPORAL = "temporal"
REGION_CRANIAL = "cranial_table"
REGION_OCCIPUT = "occiput"

#: Every region a built head may carry. A vertex outside this set is a
#: tagging bug, and the test suite asserts the closure.
REGIONS = (
    REGION_INTERFACE, REGION_THROAT, REGION_GULAR, REGION_JAW_LOWER,
    REGION_ROSTRUM, REGION_ROSTRUM_DORSUM, REGION_NARIS_PAD,
    REGION_NARIS, REGION_LIP_UPPER, REGION_LIP_LOWER, REGION_ORAL,
    REGION_JUGAL, REGION_ORBITAL, REGION_EYE_LID, REGION_EYE_RIM,
    REGION_EYE_SOCKET, REGION_BROW, REGION_TEMPORAL, REGION_CRANIAL,
    REGION_OCCIPUT,
)

#: The levels whose cross-sections describe the SNOUT. The rostral
#: knobs act on these and on no others, so widening the snout cannot
#: silently widen the neck.
SNOUT_LEVELS = ("gular", "mandible", "mouth", "maxilla", "rostrum")

#: Builder knobs. Flat and inline for the same reason
#: `gator_anatomy` keeps its numbers inline: this lane owns no data
#: directory, and one lane authoring one head has no concurrency to
#: protect. `PARAM_ORDER` is authored, not derived from dict order.
PARAM_ORDER = (
    "width_scale", "depth_scale", "height_scale",
    "rostrum_reach", "rostrum_breadth", "shelf_gain",
    "eye_gain", "boss_gain", "naris_gain",
)

#: Whole-head scales. They act on every row, so they belong to no
#: region -- the same split `feline_head2` draws between
#: `data/feline_head/common.json` and the regional group files.
SHARED_PARAMS = ("width_scale", "depth_scale", "height_scale")

PARAM_OWNER = {
    "width_scale": "common",
    "depth_scale": "common",
    "height_scale": "common",
    "rostrum_reach": "rostrum",
    "rostrum_breadth": "rostrum",
    "shelf_gain": "rostrum",
    "naris_gain": "rostrum",
    "eye_gain": "orbital",
    "boss_gain": "orbital",
}

PARAMS = {name: 1.0 for name in PARAM_ORDER}

WELD_BLEND_Z = ga.NECK["weld_blend_z"]


class GatorHeadError(RuntimeError):
    """A refusal: a contract this module will not silently bend."""


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------

def _round6(value: float) -> float:
    out = round(value + 0.0, 6)
    return 0.0 if out == 0.0 else out


def _neg(value: float) -> float:
    """Mirror one coordinate without ever producing -0.0, which would
    make an otherwise exact mirror compare unequal."""
    return 0.0 if value == 0.0 else -value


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
    k and MERIDIANS-k map to the same t, which is what lets the mirror
    be exact."""
    kk = k if k <= HALF else MERIDIANS - k
    return kk / HALF


def _centroid(points) -> tuple:
    n = len(points)
    return (sum(p[0] for p in points) / n,
            sum(p[1] for p in points) / n,
            sum(p[2] for p in points) / n)


# ---------------------------------------------------------------------------
# The knobs -> the authored sections
# ---------------------------------------------------------------------------

def scaled_sections(params: dict) -> dict:
    """The anatomy's cross-sections with the rostral knobs applied.

    The knobs are ramped to nothing at the commissure by `t`, so a
    longer or broader snout stays continuous with the face instead of
    stepping at the corner of the mouth, and they are applied only to
    `SNOUT_LEVELS`, so they cannot reach the neck or the cranium.
    """
    reach = params["rostrum_reach"]
    breadth = params["rostrum_breadth"]
    shelf = params["shelf_gain"]
    out: dict = {}
    for level, row in ga.SECTIONS.items():
        if level not in SNOUT_LEVELS:
            out[level] = [tuple(pair) for pair in row]
            continue
        new_row = []
        for index, (half_w, y) in enumerate(row):
            t = ga.STATION_T[ga.STATIONS[index]]
            # 1 at the tip, 0 from the commissure back
            w = 1.0 - _smoothstep(0.20, ga.MOUTH["corner_t"], t)
            new_row.append((half_w * (1.0 + (breadth - 1.0) * w),
                            y * (1.0 + (reach - 1.0) * w)))
        out[level] = new_row
    # The shelf knob scales the OVERHANG itself -- the difference
    # between the maxilla and the tooth row -- not the maxilla's
    # absolute width, so "more overhang" cannot mean "wider head".
    # It acts ONLY on the snout stations: the maxilla level's widest
    # station is `temporal`, the jaw-muscle mass, and that is the
    # widest point in the whole head. A shelf knob that reached it
    # would be a head-width knob wearing the shelf's name.
    if shelf != 1.0:
        tooth = out["mouth"]
        shelf_row = out["maxilla"]
        out["maxilla"] = [
            (tooth[i][0]
             + (shelf_row[i][0] - tooth[i][0]) * shelf,
             shelf_row[i][1])
            if (ga.STATION_T[ga.STATIONS[i]] <= ga.MOUTH["corner_t"])
            else shelf_row[i]
            for i in range(len(shelf_row))]
    return out


# ---------------------------------------------------------------------------
# Cross-section lofting: the anatomy table -> a point per meridian
# ---------------------------------------------------------------------------

def _interp_station(row, t: float) -> tuple[float, float]:
    """Monotone piecewise interpolation across the authored stations.
    Linear between neighbours -- so an authored plane STAYS a plane --
    with a smoothstep easing that removes faceting without rounding the
    anatomy away. The snout's parallel walls only survive because this
    is mostly linear."""
    ts = [ga.STATION_T[name] for name in ga.STATIONS]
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


def row_levels() -> list[tuple[str, float, float]]:
    """Every lattice row as (label, z, blend-from-previous-level)."""
    rows: list[tuple[str, float, float]] = [("weld", 0.0, 0.0)]
    order = ga.LEVEL_ORDER
    for i in range(len(order) - 1):
        lower, upper = order[i], order[i + 1]
        z0, z1 = ga.LEVELS[lower], ga.LEVELS[upper]
        extra = LEVEL_SUBDIV.get((lower, upper), 1)
        for step in range(1, extra + 1):
            frac = step / (extra + 1)
            rows.append((f"{lower}->{upper}", z0 + (z1 - z0) * frac,
                         frac))
        rows.append((upper, z1, 1.0))
    return rows


def _section_at(sections: dict, z: float) -> list[tuple[float, float]]:
    """The authored cross-section interpolated to an arbitrary z."""
    order = ga.LEVEL_ORDER
    named = [(ga.LEVELS[n], n) for n in order if n in sections]
    named.sort()
    if z <= named[0][0]:
        return list(sections[named[0][1]])
    if z >= named[-1][0]:
        return list(sections[named[-1][1]])
    for i in range(len(named) - 1):
        z0, n0 = named[i]
        z1, n1 = named[i + 1]
        if z0 <= z <= z1:
            span = z1 - z0
            local = (z - z0) / span if span > 1e-12 else 0.0
            eased = local * local * (3.0 - 2.0 * local)
            blend = 0.45 * local + 0.55 * eased
            a, b = sections[n0], sections[n1]
            return [(a[s][0] + (b[s][0] - a[s][0]) * blend,
                     a[s][1] + (b[s][1] - a[s][1]) * blend)
                    for s in range(len(a))]
    return list(sections[named[-1][1]])


def _interface_local(interface: dict):
    ring = interface["ring_ordered"]
    if len(ring) != MERIDIANS:
        raise GatorHeadError(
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


def elliptical_snout_sections() -> dict:
    """THE COUNTERFACTUAL: this head with the REJECTED architecture.

    Every snout station forward of the commissure has its half-width
    replaced by the ellipse through the same tip and the same
    commissure -- `gator_anatomy.ellipse_half_width_at()`. Levels,
    heights, forward reach, landmarks and the whole cranium are
    untouched, so the ONLY difference between this head and the real
    one is the thing the second feline rejection named: an elliptical
    wall instead of authored lateral stations.

    This exists so the module's central claim is falsifiable rather
    than asserted. `tests/unit/v2/test_gator_head.py` builds both
    heads and requires the authored wall to beat this one by a stated
    margin across the forward rostrum; if the snout ever degenerates
    into an ellipse plus a bump, that margin collapses and the suite
    fails. A test suite a smooth slab can pass is the exact failure
    mode that cost two heads.
    """
    out: dict = {}
    for level, row in ga.SECTIONS.items():
        if level not in SNOUT_LEVELS:
            out[level] = [tuple(pair) for pair in row]
            continue
        new_row = []
        for index, (half_w, y) in enumerate(row):
            name = ga.STATIONS[index]
            if ga.STATION_T[name] <= ga.MOUTH["corner_t"]:
                new_row.append((ga.ellipse_half_width_at(level, name),
                                y))
            else:
                new_row.append((half_w, y))
        out[level] = new_row
    return out


def build_rows(interface: dict, params: dict, sections: dict | None = None):
    """Every lattice row in head-local space; row 0 IS the interface.

    Only k <= HALF is evaluated; k > HALF is written as the exact
    mirror, so bilateral exactness is a property of construction.
    """
    local, _origin = _interface_local(interface)
    if sections is None:
        sections = scaled_sections(params)
    scale_w = params["width_scale"]
    scale_d = params["depth_scale"]
    scale_h = params["height_scale"]
    rows: list[list[tuple]] = []
    labels: list[str] = []
    for label, z, _frac in row_levels():
        section = _section_at(sections, z)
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
                points[mirror_k(k)] = (_neg(mx), my, mz)
        rows.append(points)
        labels.append(label)
    return rows, labels


# ---------------------------------------------------------------------------
# Surgical machinery: open a patch, walk its rim along the surviving
# faces' directed edges, rebuild inside it. Proven in `feline_head2`.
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
                    raise GatorHeadError(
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
                raise GatorHeadError("cut rim is not a loop")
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
        raise GatorHeadError(
            f"cut patch matched {len(cut)} of {len(wanted)} faces")
    return cut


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


def _rows_z(grid, verts, origin) -> list[float]:
    return [verts[row[0]][2] - origin[2] for row in grid]


def _rows_between(z_lo: float, z_hi: float, rows_z: list) -> list[int]:
    picked = [i for i, z in enumerate(rows_z)
              if z_lo <= z <= z_hi and i >= 1]
    if len(picked) < 2:
        raise GatorHeadError(
            f"row span {z_lo:.4f}..{z_hi:.4f} holds {len(picked)} "
            f"row(s); a patch needs at least 2")
    if picked != list(range(picked[0], picked[-1] + 1)):
        raise GatorHeadError(
            f"row span {z_lo:.4f}..{z_hi:.4f} is not contiguous: "
            f"{picked}")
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
        raise GatorHeadError("meridian span too narrow")
    if len(selected) == MERIDIANS:
        return list(range(MERIDIANS))
    starts = [k for k in selected
              if (k - 1) % MERIDIANS not in selected]
    if len(starts) != 1:
        raise GatorHeadError(
            f"meridian span is not one contiguous arc: "
            f"{sorted(selected)}")
    ordered = [starts[0]]
    while len(ordered) < len(selected):
        nxt = (ordered[-1] + 1) % MERIDIANS
        if nxt not in selected:
            raise GatorHeadError("meridian arc is broken")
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


def _mirror_map(verts, rim_left, rim_right) -> dict:
    """Left rim vertex -> the right rim vertex at its exact mirror.

    The lattice is mirrored bit-for-bit by construction, so this is an
    exact dictionary lookup and not a nearest-neighbour search. If it
    ever misses, the lattice symmetry is broken and that is a defect
    worth raising rather than tolerating."""
    by_position = {verts[i]: i for i in rim_right}
    if len(by_position) != len(rim_right):
        raise GatorHeadError("right rim has duplicate positions")
    mapping = {}
    for i in rim_left:
        x, y, z = verts[i]
        key = (_neg(x), y, z)
        if key not in by_position:
            raise GatorHeadError(
                f"left rim vertex {i} at {(x, y, z)} has no exact "
                f"mirror on the right rim; lattice symmetry is broken")
        mapping[i] = by_position[key]
    return mapping


def _mirror_feature(verts, faces, regions, rim_map, moved, created,
                    added_faces) -> dict:
    """Write the right-hand copy of a left-hand feature EXACTLY.

    `moved` are lattice rim vertices the left feature displaced (the
    orbital boss does this); their mirrors are displaced to the
    mirrored position rather than being recomputed. `created` are the
    vertices the left feature added, in creation order. `added_faces`
    are the faces it added; each is remapped and REVERSED, because
    mirroring geometry flips winding and reversing the loop flips it
    back."""
    remap = dict(rim_map)
    for left_index in moved:
        x, y, z = verts[left_index]
        verts[rim_map[left_index]] = (_neg(x), y, z)
    for left_index in created:
        x, y, z = verts[left_index]
        remap[left_index] = len(verts)
        verts.append((_neg(x), y, z))
        regions.append(regions[left_index])
    mirrored_faces = []
    for face in added_faces:
        mirrored = tuple(remap[v] for v in reversed(face))
        faces.append(mirrored)
        mirrored_faces.append(mirrored)
    return remap


# ---------------------------------------------------------------------------
# Region tagging from anatomy (z / lateral station / forward reach),
# not from guesses
# ---------------------------------------------------------------------------

def _vertex_region(z: float, t: float, y: float) -> str:
    L = ga.LEVELS
    base_y = ga.ROSTRUM["base_y"]
    eps = 1e-9
    if z <= L["throat"] + eps:
        return REGION_THROAT
    if z <= L["gular"] + eps:
        return REGION_GULAR if t < 0.45 else REGION_THROAT
    if z <= L["mouth"] + eps:
        if y < base_y:
            return REGION_JAW_LOWER
        return REGION_JAW_LOWER if t < 0.50 else REGION_TEMPORAL
    if z <= L["rostrum"] + eps:
        if y < base_y:
            return REGION_ROSTRUM
        return REGION_JUGAL if t < 0.50 else REGION_TEMPORAL
    if z <= L["orbital"] + eps:
        if y < base_y:
            return REGION_ROSTRUM_DORSUM
        return REGION_ORBITAL if t < 0.50 else REGION_TEMPORAL
    if z <= L["brow"] + eps:
        return REGION_BROW if t < 0.62 else REGION_TEMPORAL
    return REGION_CRANIAL if t < 0.75 else REGION_OCCIPUT


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

def build_head(interface: dict, params: dict | None = None,
               sections: dict | None = None) -> dict:
    """Build `gator-head-1.0.0` on a body's derived neck interface.

    `sections` overrides the authored cross-sections. The ONLY
    supported use is `elliptical_snout_sections()`, which builds the
    counterfactual the test suite measures this head against. A
    normal build passes None and gets the authored anatomy.
    """
    p = dict(PARAMS)
    if params:
        unknown = sorted(set(params) - set(PARAMS))
        if unknown:
            raise GatorHeadError(f"unknown head parameters: {unknown}")
        p.update(params)

    _local, origin = _interface_local(interface)
    rows, labels = build_rows(interface, p, sections)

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
            regions.append(
                REGION_INTERFACE if index == 0
                else _vertex_region(z_local, station_t(k), y))
        grid.append(indices)

    faces: list[tuple] = []
    for index in range(len(grid) - 1):
        lower, upper = grid[index], grid[index + 1]
        for k in range(MERIDIANS):
            nk = (k + 1) % MERIDIANS
            faces.append((lower[k], lower[nk], upper[nk], upper[k]))

    # The cranial table is closed by a FAN AT ITS OWN HEIGHT, not by a
    # dome: the apex sits at the crown ring's centroid z, so the top of
    # a gator skull reads as a plate.
    top = grid[-1]
    crown = _centroid([verts[i] for i in top])
    crown_index = len(verts)
    verts.append((0.0, crown[1], crown[2]))
    regions.append(REGION_CRANIAL)
    for k in range(MERIDIANS):
        faces.append((top[k], top[(k + 1) % MERIDIANS], crown_index))

    metadata: dict = {}
    metadata["eyes"] = _insert_eyes(verts, faces, regions, grid, p,
                                    origin)
    metadata["mouth"] = _insert_mouth(verts, faces, regions, grid, p,
                                      origin)
    metadata["naris"] = _insert_naris(verts, faces, regions, grid, p,
                                      origin)

    verts = [(_round6(x), _round6(y), _round6(z)) for x, y, z in verts]
    return _compact({
        "version": GATOR_HEAD_VERSION,
        "milestone": MILESTONE,
        "anatomy": ga.ANATOMY_VERSION,
        "verts": verts,
        "faces": [tuple(f) for f in faces],
        "regions": regions,
        "interface_slots": list(grid[0]),
        "crown_index": crown_index,
        "grid_rows": [list(r) for r in grid],
        "row_labels": labels,
        "params": p,
        # A counterfactual head must never be mistaken for the real
        # one downstream, so it says so in its own payload.
        "elliptical_control": sections is not None,
        "metadata": metadata,
    })


_INDEX_KEYS = ("aperture_rim", "lip_rim", "orbital_rim", "pad_rim",
               "crest_rim", "naris_vertices")
_RING_KEYS = ("lid_rings", "socket_rings", "cavity_rings",
              "lip_rings", "pad_rings")
_SCALAR_KEYS = ("socket_back", "cavity_back", "pad_apex")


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
        raise GatorHeadError(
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


# ---------------------------------------------------------------------------
# The orbits
# ---------------------------------------------------------------------------

def _almond(theta: float, half_w: float, half_h: float,
            slant: float) -> tuple[float, float]:
    """A gator eye outline: pointed at both canthi, fuller above than
    below, slanted outward-and-up. Authored for the LEFT eye only; the
    right is written as its mirror."""
    u = math.cos(theta)
    v = math.sin(theta)
    lateral = half_w * (1.0 if u >= 0 else -1.0) * abs(u) ** 0.82
    fullness = 1.0 if v >= 0.0 else 0.80
    vertical = half_h * v * fullness * (1.0 - 0.35 * u * u) ** 0.5
    angle = math.radians(slant)
    ca, sa = math.cos(angle), math.sin(angle)
    return (lateral * ca - vertical * sa,
            lateral * sa + vertical * ca)


def _insert_eyes(verts, faces, regions, grid, p, origin) -> dict:
    """Two orbital bosses standing PROUD of the cranial table, gaze
    up-and-forward, over S4-ready sockets.

    A cat's orbit faces front and can be cut out of the face. A
    gator's sits on TOP of the skull, so the patch is opened on the
    dorso-lateral surface and its whole rim is lifted along the gaze
    axis before the lids are built: that lift IS the boss. The
    horizontal-slice lattice cannot express the boss as a
    cross-section -- one closed loop at one z has no way to be absent
    between two bumps -- which is why it is built here instead.

    BOTH PATCHES ARE OPENED BEFORE EITHER IS REBUILT, because
    `_cut_patch` addresses faces by index and rebuilding the left
    would invalidate the right's indices. The left is then authored
    and the right is written as its exact mirror.
    """
    eye = ga.EYE
    rows_z = _rows_z(grid, verts, origin)
    rows = _rows_between(eye["cut_z_lo"], eye["cut_z_hi"], rows_z)
    ks_left = _ks_between(eye["cut_t_lo"], eye["cut_t_hi"], 1.0)
    ks_right = _ks_between(eye["cut_t_lo"], eye["cut_t_hi"], -1.0)
    if set(ks_left) & set(ks_right):
        raise GatorHeadError(
            "the two orbital patches share a meridian; they would cut "
            "each other")
    cut_left = _cut_patch(faces, grid, rows, ks_left)
    cut_right = _cut_patch(faces, grid, rows, ks_right)
    loops = _boundary_loop(faces, cut_left | cut_right)
    if len(loops) != 2:
        raise GatorHeadError(
            f"the orbital patches left {len(loops)} rims, expected 2")
    keyed = {}
    for loop in loops:
        mean_x = sum(verts[i][0] for i in loop) / len(loop)
        keyed["L" if mean_x > 0 else "R"] = loop
    if set(keyed) != {"L", "R"}:
        raise GatorHeadError("the orbital rims are not one per side")
    rim_left, rim_right = keyed["L"], keyed["R"]
    rim_map = _mirror_map(verts, rim_left, rim_right)
    drop = cut_left | cut_right
    faces[:] = [f for i, f in enumerate(faces) if i not in drop]

    left, created, added = _build_orbit(verts, faces, regions,
                                        rim_left, p)
    _mirror_feature(verts, faces, regions, rim_map, rim_left, created,
                    added)

    right = dict(left)
    right["side"] = "R"
    right["orbital_rim"] = [rim_map[i] for i in rim_left]
    remap = dict(rim_map)
    for offset, left_index in enumerate(created):
        remap[left_index] = len(verts) - len(created) + offset
    for key in ("aperture_rim",):
        right[key] = [remap[i] for i in left[key]]
    for key in ("lid_rings", "socket_rings"):
        right[key] = [[remap[i] for i in ring] for ring in left[key]]
    right["socket_back"] = remap[left["socket_back"]]
    for key in ("rim_centre", "boss_centre", "outer_canthus",
                "inner_canthus", "reserved_eye_centre"):
        x, y, z = left[key]
        right[key] = [_neg(x), y, z]
    nx, ny, nz = left["socket_axis"]
    right["socket_axis"] = [_neg(nx), ny, nz]
    gaze = left["gaze_frame"]["forward"]
    right["gaze_frame"] = {"forward": [_neg(gaze[0]), gaze[1],
                                       gaze[2]],
                           "up": [0.0, 0.0, 1.0]}
    return {"L": left, "R": right}


def _build_orbit(verts, faces, regions, rim, p):
    """Author the LEFT orbit. Returns (metadata, created vertices in
    creation order, faces added in creation order)."""
    eye = ga.EYE
    gain = p["eye_gain"]
    half_w = eye["aperture_width"] * 0.5 * gain
    half_h = eye["aperture_height"] * 0.5 * gain

    # The gaze axis: out, forward and UP. A cat's is out and forward
    # only; the up component is what makes this a gator.
    normal = (eye["gaze_out"], -eye["gaze_forward"], eye["gaze_up"])
    length = math.sqrt(sum(c * c for c in normal))
    normal = tuple(c / length for c in normal)

    # THE BOSS. Lift the whole orbital rim out along the gaze axis
    # before anything is built inside it; the surrounding skull faces
    # share these vertices, so the lift raises a mound rather than
    # detaching a disc.
    lift = eye["boss_lift"] * p["boss_gain"]
    boss_before = _centroid([verts[i] for i in rim])
    for index in rim:
        x, y, z = verts[index]
        verts[index] = (x + normal[0] * lift, y + normal[1] * lift,
                        z + normal[2] * lift)

    created: list[int] = []
    added: list[tuple] = []
    first_vert = len(verts)
    first_face = len(faces)

    rim_points = [verts[i] for i in rim]
    rim_centre = _centroid(rim_points)
    lateral_axis = (-normal[1], normal[0], 0.0)
    length = math.sqrt(sum(c * c for c in lateral_axis))
    lateral_axis = tuple(c / length for c in lateral_axis)

    def almond_point(theta: float) -> tuple:
        lat, vert = _almond(theta, half_w, half_h, eye["slant_deg"])
        return (rim_centre[0] + lateral_axis[0] * lat,
                rim_centre[1] + lateral_axis[1] * lat,
                rim_centre[2] + vert)

    # each rim vertex keeps its angular position around the eye, so
    # the lid rings stay quad and untwisted
    thetas = []
    for index in rim:
        point = verts[index]
        lat = ((point[0] - rim_centre[0]) * lateral_axis[0]
               + (point[1] - rim_centre[1]) * lateral_axis[1])
        vert = point[2] - rim_centre[2]
        thetas.append(math.atan2(vert,
                                 lat if abs(lat) > 1e-9 else 1e-9))

    lid_rings = max(int(eye["lid_rings"]), 1)
    previous = list(rim)
    lid = []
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
                source[2] + (target[2] - source[2]) * eased
                + normal[2] * sink))
        current = _add_ring(verts, regions, points, REGION_EYE_LID)
        _bridge(faces, previous, current)
        lid.append(current)
        previous = current

    aperture_points = [almond_point(theta) for theta in thetas]
    aperture = _add_ring(verts, regions, aperture_points,
                         REGION_EYE_RIM)
    _bridge(faces, previous, aperture)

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

    created = list(range(first_vert, len(verts)))
    added = list(faces[first_face:])

    outer = max(aperture_points, key=lambda pt: abs(pt[0]))
    inner = min(aperture_points, key=lambda pt: abs(pt[0]))
    proud = sum((rim_centre[i] - boss_before[i]) * normal[i]
                for i in range(3))
    meta = {
        "side": "L",
        "orbital_rim": list(rim),
        "lid_rings": [list(r) for r in lid],
        "aperture_rim": list(aperture),
        "aperture_vertex_count": len(aperture),
        "socket_rings": [list(r) for r in socket_rings],
        "socket_back": back,
        "rim_centre": [_round6(c) for c in rim_centre],
        "boss_centre": [_round6(c) for c in boss_before],
        "boss_proud_m": _round6(proud),
        "socket_axis": [_round6(c) for c in normal],
        "aperture_width_m": _round6(half_w * 2.0),
        "aperture_height_m": _round6(half_h * 2.0),
        "slant_deg": eye["slant_deg"],
        "outer_canthus": [_round6(c) for c in outer],
        "inner_canthus": [_round6(c) for c in inner],
        "reserved_eye_radius_m": eye["reserved_eye_radius"],
        "reserved_eye_centre": [
            _round6(rim_centre[i]
                    - normal[i] * eye["reserved_eye_radius"] * 0.35)
            for i in range(3)],
        "lid_clearance_m": eye["lid_clearance"],
        "socket_depth_m": depth,
        # `normal` points OUT of the head -- the sockets are pushed
        # along -normal, into it -- so the direction the eye looks IS
        # +normal. `feline_head2` negates here; on this head that
        # would report a gator staring backwards and down into its
        # own skull, which is why it is measured in the suite.
        "gaze_frame": {"forward": [_round6(c) for c in normal],
                       "up": [0.0, 0.0, 1.0]},
        "consumer": "a later lane fits the eyeball; gator-head-1.0.0 "
                    "creates no eye geometry and no colour",
    }
    return meta, created, added


# ---------------------------------------------------------------------------
# The mouth
# ---------------------------------------------------------------------------

def _insert_mouth(verts, faces, regions, grid, p, origin) -> dict:
    """A SLOT running most of the skull's length, with separate upper
    and lower lip loops, over a real oral cavity.

    The cavity may not be shrunk isotropically toward its centroid the
    way a cat's small round mouth can be: this rim is roughly 200 mm
    long and 20 mm tall, and an isotropic shrink would pull the tip of
    the snout back into the middle of the head. The shrink is
    anisotropic -- y is preserved far more than x and z -- so the
    cavity stays a slot.

    The patch spans the front midline, so it is its own mirror: the
    rim's x-centroid is exactly 0.0 (every off-midline vertex is
    present with its exact negation), and every derived point is built
    by scaling about that centroid. Symmetry is therefore exact
    without a mirroring step.
    """
    mouth = ga.MOUTH
    rows_z = _rows_z(grid, verts, origin)
    rows = _rows_between(mouth["cut_z_lo"], mouth["cut_z_hi"], rows_z)
    ks = _ks_between(0.0, mouth["corner_t"], 0.0)
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise GatorHeadError(
            f"mouth patch left {len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]
    rim_centre = _centroid([verts[i] for i in rim])
    if rim_centre[0] != 0.0:
        raise GatorHeadError(
            f"the mouth rim is not centred on the midline "
            f"(x={rim_centre[0]!r}); its symmetry is not exact")
    line_z = rim_centre[2]

    lip_rings = max(int(mouth["lip_rings"]), 1)
    previous = list(rim)
    created = []
    for step in range(1, lip_rings + 1):
        s = step / (lip_rings + 1)
        points = []
        for index in rim:
            source = verts[index]
            shrink = 1.0 - 0.30 * s
            points.append((
                rim_centre[0] + (source[0] - rim_centre[0]) * shrink,
                # y is barely drawn in: the slot must stay long
                rim_centre[1] + (source[1] - rim_centre[1])
                * (1.0 - 0.06 * s)
                + mouth["cavity_depth"] * 0.08 * s,
                rim_centre[2] + (source[2] - rim_centre[2]) * shrink))
        current = _add_ring(verts, regions, points, REGION_LIP_UPPER)
        # THE JAW SPLIT: a lip vertex above the mouth line belongs to
        # the maxilla, below it to the mandible. That is the division
        # a later jaw bone weights against, and it is the reason the
        # lip loops exist at all in 1.0.0.
        for slot, index in enumerate(current):
            if verts[index][2] < line_z:
                regions[index] = REGION_LIP_LOWER
        _bridge(faces, previous, current)
        created.append(current)
        previous = current

    cavity_rings = []
    for shrink in mouth["cavity_shrink"]:
        sx, sy, sz = shrink
        points = []
        for index in previous:
            source = verts[index]
            points.append((
                rim_centre[0] + (source[0] - rim_centre[0]) * sx,
                rim_centre[1] + (source[1] - rim_centre[1]) * sy
                + mouth["cavity_depth"] * (1.0 - sy),
                rim_centre[2] + (source[2] - rim_centre[2]) * sz))
        current = _add_ring(verts, regions, points, REGION_ORAL)
        _bridge(faces, previous, current)
        cavity_rings.append(current)
        previous = current
    back_point = _centroid([verts[i] for i in previous])
    back = len(verts)
    verts.append((0.0, back_point[1], back_point[2]))
    regions.append(REGION_ORAL)
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n], back))

    rim_points = [verts[i] for i in rim]
    front = min(rim_points, key=lambda v: v[1])
    corner_l = max(rim_points, key=lambda v: v[0])
    return {
        "lip_rim": list(rim),
        "lip_rings": [list(r) for r in created],
        "lip_vertex_count": len(rim),
        "cavity_rings": [list(r) for r in cavity_rings],
        "cavity_back": back,
        "cavity_depth_m": mouth["cavity_depth"],
        "line_z": _round6(line_z),
        "mouth_front": [_round6(c) for c in front],
        "corner_left": [_round6(c) for c in corner_l],
        "corner_right": [_round6(c) for c in
                         min(rim_points, key=lambda v: v[0])],
        "jawline_length_m": _round6(corner_l[1] - front[1]),
        "upper_lip_vertices": sum(
            1 for ring in created for i in ring
            if regions[i] == REGION_LIP_UPPER),
        "lower_lip_vertices": sum(
            1 for ring in created for i in ring
            if regions[i] == REGION_LIP_LOWER),
        "jaw_substrate": "structural only -- separate upper and lower "
                         "lip loops over a closed cavity. NO jaw bone "
                         "and NO articulation is authored here; "
                         "gator-head-1.0.0 creates no bones at all",
        "teeth": "NONE in 1.0.0. The silhouette is the identity; teeth "
                 "are detail and did not fall out of the lip loops "
                 "for free",
    }


# ---------------------------------------------------------------------------
# The narial pad
# ---------------------------------------------------------------------------

def _insert_naris(verts, faces, regions, grid, p, origin) -> dict:
    """A raised pad at the very tip of the dorsum, carrying two nares.

    Like the mouth this patch spans the front midline and is its own
    mirror, so no mirroring step is needed -- but it is also the
    coarsest feature in the head. The frozen 54-meridian ring puts
    only five meridians across the tip, so the two nares are two
    vertices of the crest ring pushed in, not modelled tubes. That is
    the honest limit of this lattice at this density, and
    `docs/r2/GATOR-HEAD.md` records what a finer naris would cost.
    """
    naris = ga.NARIS
    gain = p["naris_gain"]
    rows_z = _rows_z(grid, verts, origin)
    rows = _rows_between(naris["cut_z_lo"], naris["cut_z_hi"], rows_z)
    ks = _ks_between(0.0, naris["pad_t_hi"], 0.0)
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise GatorHeadError(
            f"naris patch left {len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]
    rim_centre = _centroid([verts[i] for i in rim])
    if rim_centre[0] != 0.0:
        raise GatorHeadError(
            f"the naris rim is not centred on the midline "
            f"(x={rim_centre[0]!r}); its symmetry is not exact")

    pad_rings = []
    previous = list(rim)
    for inset, lift in ((naris["pad_inset"], naris["pad_lift"]),
                        (naris["crest_inset"], naris["crest_lift"])):
        points = []
        for index in rim:
            x, y, z = verts[index]
            points.append((
                rim_centre[0] + (x - rim_centre[0]) * (1.0 - inset),
                rim_centre[1] + (y - rim_centre[1]) * (1.0 - inset),
                z + lift * gain))
        current = _add_ring(verts, regions, points, REGION_NARIS_PAD)
        _bridge(faces, previous, current)
        pad_rings.append(current)
        previous = current

    apex_point = _centroid([verts[i] for i in previous])
    apex = len(verts)
    verts.append((0.0, apex_point[1],
                  apex_point[2] + naris["crest_lift"] * 0.35 * gain))
    regions.append(REGION_NARIS_PAD)
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n], apex))

    # THE TWO NARES. Pick the crest vertex nearest +naris_x, then take
    # its EXACT mirror rather than searching again, so the pair is
    # symmetric by construction and cannot be split by a tie.
    crest = pad_rings[-1]
    target = naris["naris_x"]
    left_index = min((i for i in crest if verts[i][0] > 0.0),
                     key=lambda i: (abs(verts[i][0] - target), i),
                     default=None)
    if left_index is None:
        raise GatorHeadError(
            "the crest ring has no vertex left of the midline; the "
            "nares cannot be placed symmetrically")
    lx, ly, lz = verts[left_index]
    right_index = None
    for i in crest:
        if verts[i] == (_neg(lx), ly, lz):
            right_index = i
            break
    if right_index is None:
        raise GatorHeadError(
            f"crest vertex {left_index} has no exact mirror; the "
            f"naris pad is not symmetric")
    depth = naris["naris_depth"] * gain
    for index in (left_index, right_index):
        x, y, z = verts[index]
        verts[index] = (x, y, z - depth)
        regions[index] = REGION_NARIS

    return {
        "pad_rim": list(rim),
        "pad_rings": [list(r) for r in pad_rings],
        "pad_apex": apex,
        "naris_vertices": sorted((left_index, right_index)),
        "naris_depth_m": _round6(depth),
        "pad_lift_m": _round6(naris["pad_lift"] * gain),
        "pad_centre": [_round6(c) for c in rim_centre],
        "resolution_note": "two nares as two displaced crest vertices "
                           "-- the frozen 54-meridian ring gives the "
                           "tip only five meridians, so modelled "
                           "nostril tubes are not available at this "
                           "density",
    }
