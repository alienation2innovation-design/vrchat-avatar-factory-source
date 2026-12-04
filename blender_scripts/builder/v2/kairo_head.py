"""AF-R2 — `kairo-head-1.0.0`, Kairo's head and his asymmetric crown.

A THIRD head module, not a new pipeline. It inherits the architecture
`feline_head2` proved and does not reinvent it:

  - ROW 0 IS THE FROZEN 54-VERTEX NECK-INTERFACE RING, in the frozen
    traversal, so the weld is exact BY CONSTRUCTION rather than by
    tolerance. (54 is the MESH ring width. The bone count is 48 and
    the two are unrelated -- do not conflate them.)
  - CROSS-SECTIONS ARE AUTHORED ANATOMY, NOT ELLIPSES. Every slice is
    lofted through the named lateral stations in `kairo_anatomy`. Two
    feline heads were rejected at the visual gate for building each
    slice as an ellipse plus radial bumps, and an ellipse has no brow,
    no cheekbone, no nasal bridge and no chin.
  - BILATERAL SYMMETRY IS STRUCTURAL. Only `k <= HALF` and the
    centreline are authored; `k > HALF` is written as the exact
    mirror. Symmetry is therefore a property of construction, not
    something a test hopes to find.
  - PURE DETERMINISTIC MATH. No `bpy`, no randomness, no I/O.
  - NO BONES, EYEBALLS, MATERIALS OR UVs are created here.

WHERE SYMMETRY DELIBERATELY STOPS

Exactly one place: `_insert_crown_spur`. Kairo's crown is called out
as "Asymmetric bone-like void growths. Right side dominant." and
`Kairo6.png` draws two genuinely different pieces rather than a
mirrored pair, so the asymmetry is the CHARACTER, not a defect.

It is authored as a NAMED DEPARTURE and never as a symmetric shape
that was nudged afterwards. The skull, the eyes, the mouth and the
ears are all exact mirrors; the crown spurs are built from the same
silhouette on both sides with DIFFERENT, EXPLICITLY NAMED scalar
multipliers -- `dominant` on the character's right, `recessive` on the
left. At `crown_asymmetry == 0` those multipliers are both exactly
1.0, so the entire head including the crown is bit-for-bit
symmetric. That is what makes the departure MEASURABLE instead of a
tolerance: any asymmetry this head has is the crown's, and its size is
`crown_report()["tip_divergence_mm"]`.

THE BLOCKED DECISION THIS MODULE DOES NOT ANSWER

GD-K-4 -- how far from mirrored the growths are -- is OPEN and belongs
to Gary. Head geometry is not adjustable later, so it is a real block
on COMMITTING a crown. It is not a reason to stall.

So the magnitude is a parameter (`crown_asymmetry`) and
`kairo_anatomy.CROWN_LADDER` declares five candidate values spanning
subtle to pronounced, as data a render lane consumes to put pictures
in front of Gary. This follows the precedent that chose the 1.16 hand
scale from a rendered proportion ladder rather than from numbers.
`PARAMS["crown_asymmetry"]` defaults to the middle rung SO THAT
SOMETHING BUILDS. It carries no approval, `CROWN_ASYMMETRY_DECIDED` is
False, and nothing in this module or its tests may claim otherwise.
"""

from __future__ import annotations

import math

from builder.v2 import kairo_anatomy as ka

KAIRO_HEAD_VERSION = "kairo-head-1.0.0"
MILESTONE = "AF-R2"

MERIDIANS = 54            # the frozen interface width; the weld
FRONT_INDEX = 7           # ring_ordered index of the FRONT centreline
HALF = MERIDIANS // 2

#: Rows inserted BETWEEN consecutive anatomy levels. The face gets
#: more, because that is where the anatomy is.
LEVEL_SUBDIV = {
    ("weld", "throat"): 1,
    ("throat", "jaw_base"): 1,
    ("jaw_base", "jaw_angle"): 1,
    ("jaw_angle", "chin"): 2,
    ("chin", "lip_lower"): 1,
    ("lip_lower", "mouth"): 1,
    ("mouth", "subnasal"): 2,
    ("subnasal", "nose_tip"): 1,
    ("nose_tip", "midface"): 1,
    ("midface", "eye"): 2,
    ("eye", "nasion"): 1,
    ("nasion", "brow"): 1,
    ("brow", "forehead"): 2,
    ("forehead", "cranium"): 2,
    ("cranium", "crown"): 2,
}

REGION_SKIN = "skin"
REGION_JAW = "jaw"
REGION_CHIN = "chin"
REGION_LIP = "lip"
REGION_ORAL = "oral_cavity"
REGION_NOSE = "nose"
REGION_CHEEK = "cheek"
REGION_BROW = "brow"
REGION_TEMPLE = "temple"
REGION_FOREHEAD = "forehead"
REGION_CRANIUM = "cranium"
REGION_EYE_LID = "eye_lid"
REGION_EYE_RIM = "eye_rim"
REGION_EYE_SOCKET = "eye_socket"
REGION_EAR_OUTER = "ear_outer"
REGION_EAR_INNER = "ear_inner"
REGION_CROWN = "crown_growth"
REGION_INTERFACE = "neck_interface"

#: The regions the crown occupies. Everything NOT in here is required
#: to be exactly bilaterally symmetric.
CROWN_REGIONS = frozenset({REGION_CROWN})


class KairoHeadError(RuntimeError):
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
    `k` and `MERIDIANS - k` map to the same t, which is exactly what
    lets the mirror be exact."""
    kk = k if k <= HALF else MERIDIANS - k
    return kk / HALF


# ---------------------------------------------------------------------------
# Builder knobs
#
# Every knob here is WIRED. `feline_head2` ships two group files that
# are present and empty rather than inventing knobs to fill them, and
# the same honesty applies: this module declares no parameter it does
# not act on.
# ---------------------------------------------------------------------------

PARAMS = {
    "width_scale": 1.0,
    "depth_scale": 1.0,
    "height_scale": 1.0,
    "eye_gain": 1.0,
    "ear_gain": 1.0,
    "crown_gain": 1.0,
    #: GD-K-4. NOT A DECISION -- see the module docstring.
    "crown_asymmetry": ka.CROWN_ASYMMETRY_DEFAULT,
}

#: Restated here so a consumer reading only this module cannot mistake
#: the default for an answer.
CROWN_DECISION = ka.CROWN_DECISION
CROWN_ASYMMETRY_DECIDED = ka.CROWN_ASYMMETRY_DECIDED
CROWN_LADDER = ka.CROWN_LADDER


# ---------------------------------------------------------------------------
# Cross-section lofting: the anatomy table -> a point per meridian
# ---------------------------------------------------------------------------

def _interp_station(row, t: float) -> tuple[float, float]:
    """Monotone piecewise interpolation across the authored stations.
    Linear between neighbours -- so an AUTHORED PLANE STAYS A PLANE --
    with a smoothstep easing that removes faceting without rounding
    the anatomy away. This is the whole reason a brow survives to the
    mesh instead of becoming a bump on a slab."""
    ts = [ka.STATION_T[name] for name in ka.STATIONS]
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
    order = ka.LEVEL_ORDER
    for i in range(len(order) - 1):
        lower, upper = order[i], order[i + 1]
        z0, z1 = ka.LEVELS[lower], ka.LEVELS[upper]
        extra = LEVEL_SUBDIV.get((lower, upper), 1)
        for step in range(1, extra + 1):
            frac = step / (extra + 1)
            rows.append((f"{lower}->{upper}", z0 + (z1 - z0) * frac,
                         frac))
        rows.append((upper, z1, 1.0))
    return rows


def _section_at(z: float) -> list[tuple[float, float]]:
    """The authored cross-section interpolated to an arbitrary z."""
    order = ka.LEVEL_ORDER
    named = [(ka.LEVELS[n], n) for n in order if n in ka.SECTIONS]
    named.sort()
    if z <= named[0][0]:
        return list(ka.SECTIONS[named[0][1]])
    if z >= named[-1][0]:
        return list(ka.SECTIONS[named[-1][1]])
    for i in range(len(named) - 1):
        z0, n0 = named[i]
        z1, n1 = named[i + 1]
        if z0 <= z <= z1:
            span = z1 - z0
            local = (z - z0) / span if span > 1e-12 else 0.0
            eased = local * local * (3.0 - 2.0 * local)
            blend = 0.45 * local + 0.55 * eased
            a, b = ka.SECTIONS[n0], ka.SECTIONS[n1]
            return [(a[s][0] + (b[s][0] - a[s][0]) * blend,
                     a[s][1] + (b[s][1] - a[s][1]) * blend)
                    for s in range(len(a))]
    return list(ka.SECTIONS[named[-1][1]])


def _interface_local(interface: dict):
    ring = interface["ring_ordered"]
    if len(ring) != MERIDIANS:
        raise KairoHeadError(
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


WELD_BLEND_Z = ka.LEVELS["jaw_base"]


def build_rows(interface: dict, params: dict):
    """Every lattice row in head-local space; row 0 IS the interface.

    Only `k <= HALF` is evaluated; `k > HALF` is written as the exact
    mirror, so bilateral exactness is a property of construction and
    not of a tolerance.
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
# Shared surgical machinery: open a patch, walk its rim along the
# surviving faces' directed edges, rebuild inside it.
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
                    raise KairoHeadError(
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
                raise KairoHeadError("cut rim is not a loop")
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
        raise KairoHeadError(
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


def _rows_between(labels: list, z_lo: float, z_hi: float,
                  rows_z: list) -> list[int]:
    picked = [i for i, z in enumerate(rows_z)
              if z_lo <= z <= z_hi and i >= 1]
    if len(picked) < 2:
        raise KairoHeadError(
            f"row span {z_lo:.3f}..{z_hi:.3f} is too narrow")
    return picked


def _order_arc(selected: set) -> list[int]:
    """Order a contiguous set of meridians ALONG THE RING, so
    consecutive entries differ by exactly +1 (mod MERIDIANS).

    Sorting by index or by station_t is wrong: the right-hand side
    walks the ring backwards and a span across the front midline
    wraps. Faces are built as (k, k+1), so a patch selected in any
    other order matches nothing."""
    if len(selected) < 2:
        raise KairoHeadError("meridian span too narrow")
    if len(selected) == MERIDIANS:
        return list(range(MERIDIANS))
    starts = [k for k in selected
              if (k - 1) % MERIDIANS not in selected]
    if len(starts) != 1:
        raise KairoHeadError(
            f"meridian span is not one contiguous arc: "
            f"{sorted(selected)}")
    ordered = [starts[0]]
    while len(ordered) < len(selected):
        nxt = (ordered[-1] + 1) % MERIDIANS
        if nxt not in selected:
            raise KairoHeadError("meridian arc is broken")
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


# ---------------------------------------------------------------------------
# Region tagging from anatomy (z / lateral station), not from guesses
# ---------------------------------------------------------------------------

def _vertex_region(z: float, t: float) -> str:
    L = ka.LEVELS
    if z <= L["jaw_angle"]:
        return REGION_JAW
    if z <= L["lip_lower"]:
        return REGION_CHIN if t < 0.26 else REGION_JAW
    if z <= L["subnasal"]:
        return REGION_LIP if t < 0.22 else REGION_CHEEK
    if z <= L["midface"]:
        return REGION_NOSE if t < 0.13 else REGION_CHEEK
    if z <= L["nasion"]:
        return REGION_NOSE if t < 0.10 else REGION_CHEEK
    if z <= L["brow"]:
        return REGION_BROW if t < 0.55 else REGION_TEMPLE
    if z <= L["forehead"]:
        return REGION_FOREHEAD if t < 0.62 else REGION_TEMPLE
    return REGION_CRANIUM


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

def build_head(interface: dict, params: dict | None = None) -> dict:
    """Build `kairo-head-1.0.0` on a frozen 54-vertex neck interface."""
    p = dict(PARAMS)
    if params:
        unknown = sorted(set(params) - set(PARAMS))
        if unknown:
            raise KairoHeadError(f"unknown head parameters: {unknown}")
        p.update(params)
    ka.crown_scales(p["crown_asymmetry"])   # refuses out of 0..1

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
    apex = _centroid([verts[i] for i in top])
    apex_index = len(verts)
    verts.append((0.0, apex[1], apex[2]))
    regions.append(REGION_CRANIUM)
    for k in range(MERIDIANS):
        faces.append((top[k], top[(k + 1) % MERIDIANS], apex_index))

    metadata: dict = {"eyes": {}, "ears": {}, "crown": {}}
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
    metadata["crown"] = _insert_crown(verts, faces, regions, grid,
                                      labels, p, origin)

    verts = [(_round6(x), _round6(y), _round6(z)) for x, y, z in verts]
    return _compact({
        "version": KAIRO_HEAD_VERSION,
        "milestone": MILESTONE,
        "anatomy": ka.ANATOMY_VERSION,
        "reference_generation": ka.REFERENCE_GENERATION,
        "verts": verts,
        "faces": [tuple(f) for f in faces],
        "regions": regions,
        "interface_slots": list(grid[0]),
        "apex_index": apex_index,
        "grid_rows": [list(r) for r in grid],
        "row_labels": labels,
        "params": p,
        "metadata": metadata,
    })


_INDEX_KEYS = ("aperture_rim", "lip_rim", "base_rim", "orbital_rim",
               "root_rim", "pierce_anchor_vertices")
_RING_KEYS = ("lid_rings", "socket_rings", "cavity_rings",
              "shell_rings", "lip_rings", "spur_rings")
_SCALAR_KEYS = ("socket_back", "cavity_back", "tip", "tip_index")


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
        raise KairoHeadError(
            "compaction would drop interface vertices")
    head["verts"] = [head["verts"][old] for old in used]
    head["regions"] = [head["regions"][old] for old in used]
    head["faces"] = [tuple(remap[v] for v in f) for f in head["faces"]]
    head["interface_slots"] = [remap[i]
                               for i in head["interface_slots"]]
    head["apex_index"] = remap[head["apex_index"]]
    head["metadata"] = _remap_metadata(head["metadata"], remap)
    head["grid_rows"] = [[remap.get(i) for i in row]
                         for row in head["grid_rows"]]
    head["dropped_vertices"] = max(used) + 1 - len(used)
    return head


# ---------------------------------------------------------------------------
# Eyes
# ---------------------------------------------------------------------------

def _almond(theta: float, half_w: float, half_h: float,
            slant: float, side: float) -> tuple[float, float]:
    """A sharp almond outline: pointed at both canthi, fuller above
    than below, rotated by the outer-upward slant. Kairo's eyes are
    SHARP and masculine rather than the feline's large soft almond, so
    the canthi are sharpened harder and the upper-lid fullness is
    lower."""
    u = math.cos(theta)
    v = math.sin(theta)
    lateral = half_w * (1.0 if u >= 0 else -1.0) * abs(u) ** 0.74
    fullness = 1.0 if v >= 0.0 else 0.72
    vertical = half_h * v * fullness * (1.0 - 0.38 * u * u) ** 0.5
    angle = math.radians(slant) * side
    ca, sa = math.cos(angle), math.sin(angle)
    return (lateral * ca - vertical * sa,
            lateral * sa + vertical * ca)


def _insert_eye(verts, faces, regions, grid, labels, side, side_name,
                p, origin) -> dict:
    """A sharp slanted almond aperture surrounded by CONCENTRIC EYELID
    LOOPS over a real socket -- the same machinery `feline_head2`
    proved, so these lids can blink later instead of being a rectangle
    cut out of a lat-long grid."""
    eye = ka.EYE
    rows_z = _rows_z(grid, verts, origin)
    gain = p["eye_gain"]
    half_w = eye["aperture_width"] * 0.5 * gain
    half_h = eye["aperture_height"] * 0.5 * gain
    centre_z = eye["centre_z"]

    z_lo = centre_z - (half_h + eye["orbit_rim_lift"] * 2.2)
    z_hi = centre_z + (half_h + eye["orbit_rim_lift"] * 2.6)
    rows = _rows_between(labels, z_lo, z_hi, rows_z)
    ks = _ks_between(0.055, 0.42, side)
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise KairoHeadError(
            f"eye patch left {len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]

    rim_centre = _centroid([verts[i] for i in rim])
    nx = 1.0 if side > 0 else -1.0
    normal = (nx * 0.58, -0.815, 0.0)
    length = math.sqrt(sum(c * c for c in normal))
    normal = tuple(c / length for c in normal)
    lateral_axis = (normal[1] * -1.0, normal[0], 0.0)
    length = math.sqrt(sum(c * c for c in lateral_axis))
    lateral_axis = tuple(c / length for c in lateral_axis)

    def almond_point(theta: float) -> tuple:
        lat, vert = _almond(theta, half_w, half_h, eye["slant_deg"],
                            side)
        return (rim_centre[0] + lateral_axis[0] * lat,
                rim_centre[1] + lateral_axis[1] * lat,
                rim_centre[2] + vert)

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
    created_rings = []
    for step in range(1, lid_rings + 1):
        s = step / (lid_rings + 1)
        points = []
        for slot, index in enumerate(rim):
            target = almond_point(thetas[slot])
            source = verts[index]
            eased = s * s * (3.0 - 2.0 * s)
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
        "lid_clearance_m": eye["lid_clearance"],
        "socket_depth_m": depth,
        "gaze_frame": {"forward": [_round6(-c) for c in normal],
                       "up": [0.0, 0.0, 1.0]},
        "iris": "acid green #B7FF2A, self-lit, dark sclera -- MATERIAL "
                "and a later lane; no eyeball geometry is created here",
        "consumer": "expression / eye-tracking lane",
    }


# ---------------------------------------------------------------------------
# Mouth
# ---------------------------------------------------------------------------

def _insert_mouth(verts, faces, regions, grid, labels, p,
                  origin) -> dict:
    """Lip loops over a REAL oral cavity.

    The canon calls for a "small mouth with a faint smug set". The SET
    IS NOT AUTHORED HERE. A one-corner-up neutral mesh is a permanent
    asymmetry no blendshape can undo, and it would break the
    structural bilateral symmetry the whole head rests on -- leaving
    the crown's deliberate asymmetry unmeasurable, because there would
    be a second source of it. The neutral mouth is symmetric; the smug
    default expression is a blendshape for the expression lane."""
    mouth = ka.MOUTH
    rows_z = _rows_z(grid, verts, origin)
    z_lo = mouth["line_z"] - 0.014
    z_hi = mouth["line_z"] + 0.012
    rows = _rows_between(labels, z_lo, z_hi, rows_z)
    ks = _ks_between(0.0, 0.20, 0.0)   # spans the front midline
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise KairoHeadError(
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
            # a slight BILATERAL corner lift: present on both sides,
            # so it gives the mouth a set without an asymmetry
            lift = (mouth["corner_lift"] * s
                    * _smoothstep(0.35, 1.0,
                                  abs(source[0] - rim_centre[0])
                                  / max(mouth["half_width"], 1e-9)))
            points.append((
                rim_centre[0] + (source[0] - rim_centre[0]) * shrink,
                rim_centre[1] + (source[1] - rim_centre[1]) * shrink
                + mouth["cavity_depth"] * 0.10 * s,
                rim_centre[2] + (source[2] - rim_centre[2]) * shrink
                + lift))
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
        "smug_set": mouth["smug_set"],
        "viseme_substrate": "structural only -- a closed cavity, "
                            "concentric lip loops and left/right "
                            "corner poles; no viseme authored",
        "consumer": "expressions / visemes lane",
    }


# ---------------------------------------------------------------------------
# Ears
# ---------------------------------------------------------------------------

def _insert_ear(verts, faces, regions, grid, labels, side, side_name,
                p, origin) -> dict:
    """A long pointed ear SWEPT BACK, lofted from an authored
    silhouette with a real concha.

    Swept back is the whole read, and it is why the axis carries more
    backward sweep (`sweep_y`) than upward rise (`rise_z`): an ear
    with the rise dominant is an upright elf spike, which is a
    different character."""
    ear = ka.EAR
    gain = p["ear_gain"]
    rows_z = _rows_z(grid, verts, origin)
    rows = _rows_between(labels, ear["root_front_z"],
                         ear["root_back_z"], rows_z)
    ks = _ks_between(ear["root_t_lo"], ear["root_t_hi"], side)
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise KairoHeadError(
            f"ear patch left {len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]

    rim_centre = _centroid([verts[i] for i in rim])
    tip = (rim_centre[0] + side * ear["flare_x"] * gain,
           rim_centre[1] + ear["sweep_y"] * gain,
           rim_centre[2] + ear["rise_z"] * gain)

    thetas = []
    for index in rim:
        point = verts[index]
        thetas.append(math.atan2(point[2] - rim_centre[2],
                                 (point[1] - rim_centre[1])))

    def silhouette(s: float) -> tuple[float, float]:
        """(half-width, half-thickness) at length fraction s."""
        if s <= 0.20:
            width = ear["base_width"] * 0.5
        elif s <= 0.48:
            f = _smoothstep(0.20, 0.48, s)
            width = (ear["base_width"] * 0.5
                     + f * (ear["mid_width"] * 0.5
                            - ear["base_width"] * 0.5))
        else:
            f = _smoothstep(0.48, 1.0, s) ** 1.4   # long taper
            width = (ear["mid_width"] * 0.5
                     + f * (ear["tip_width"] * 0.5
                            - ear["mid_width"] * 0.5))
        thick = ear["thickness"] * (1.0 - 0.74
                                    * _smoothstep(0.0, 1.0, s))
        return width * gain, max(thick, 0.0012)

    rings = max(int(ear["rings"]), 3)
    previous = list(rim)
    created = []
    for step in range(1, rings + 1):
        # stops short of the tip; the apex vertex is the tip, so the
        # ear ends in a point rather than a flat cap
        s = step / (rings + 1)
        width, thick = silhouette(s)
        cx = rim_centre[0] + (tip[0] - rim_centre[0]) * s
        cy = rim_centre[1] + (tip[1] - rim_centre[1]) * s
        cz = rim_centre[2] + (tip[2] - rim_centre[2]) * s
        blend = _smoothstep(0.0, 0.30, s)
        points = []
        for slot, theta in enumerate(thetas):
            along = math.cos(theta) * width
            out = math.sin(theta) * thick
            # the concha: a smooth scoop on the outward face, deepest
            # low on the ear, vanishing continuously at the rim edges
            outward = max(0.0, math.sin(theta))
            out -= (ear["concha_depth"] * outward
                    * _smoothstep(0.0, 0.45, s)
                    * (1.0 - _smoothstep(0.45, 0.95, s)))
            target = (cx + side * out, cy + along, cz + along * 0.35)
            source = verts[rim[slot]]
            points.append((
                source[0] + (target[0] - source[0]) * blend
                + (tip[0] - rim_centre[0]) * s * (1.0 - blend),
                source[1] + (target[1] - source[1]) * blend
                + (tip[1] - rim_centre[1]) * s * (1.0 - blend),
                source[2] + (target[2] - source[2]) * blend
                + (tip[2] - rim_centre[2]) * s * (1.0 - blend)))
        current = _add_ring(verts, regions, points, REGION_EAR_OUTER)
        _bridge(faces, previous, current)
        created.append(current)
        previous = current

    apex_point = (tip[0], tip[1], tip[2])
    apex = len(verts)
    verts.append(apex_point)
    regions.append(REGION_EAR_OUTER)
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n], apex))

    for ring in created:
        for index in ring:
            if abs(verts[index][0]) < abs(rim_centre[0]):
                regions[index] = REGION_EAR_INNER

    pierce_ring = created[min(int(ear["pierce_ring_fraction"] * rings),
                              rings - 1)]
    anchors = sorted(pierce_ring,
                     key=lambda i: (verts[i][2], -abs(verts[i][0])))[:3]
    axis = (tip[0] - rim_centre[0], tip[1] - rim_centre[1],
            tip[2] - rim_centre[2])
    return {
        "side": side_name,
        "base_rim": list(rim),
        "base_vertex_count": len(rim),
        "shell_rings": [list(r) for r in created],
        "tip": apex,
        "tip_point": [_round6(c) for c in verts[apex]],
        "base_centre": [_round6(c) for c in rim_centre],
        "length_m": _round6(math.sqrt(sum(c * c for c in axis))),
        "sweep_over_rise": _round6(ear["sweep_y"] / ear["rise_z"]),
        "pierce_anchor_vertices": sorted(anchors),
        "ear_drop": "a fine chain drop is drawn at ONE ear in Kairo2 / "
                    "Kairo6; which ear is ambiguity K2-A7 and is NOT "
                    "resolved here. Both ears carry anchors so either "
                    "answer is buildable.",
        "aux_bone_anchor": {
            "head": [_round6(c) for c in rim_centre],
            "tail": [_round6(c) for c in verts[apex]],
            "note": "RESERVED; the frozen 48-bone core is untouched "
                    "and the ear binds rigidly to Head",
        },
        "consumer": "auxiliary rigging / ear jewellery lane",
    }


# ---------------------------------------------------------------------------
# THE CROWN -- the one deliberate departure from bilateral symmetry
# ---------------------------------------------------------------------------

def _insert_crown_spur(verts, faces, regions, grid, labels, side,
                       side_name, spur, scale, splay_scale, gain,
                       origin) -> dict:
    """One bone-like Void growth.

    Both sides call this function with the SAME authored silhouette
    and DIFFERENT named multipliers -- `dominant` on the character's
    right, `recessive` on the left. That is what makes the asymmetry a
    named departure rather than a symmetric shape someone nudged: at
    `scale == splay_scale == 1.0` on both sides the two spurs are
    exact mirrors, and every deviation from that is one number.

    The spur cross-section is faceted rather than round -- these read
    as BONE, not as smooth cones. The no-ellipses rule that governs
    the skull is about facial planes; a growth is legitimately a
    tapered solid, and its facets are what keep it from reading as a
    horn stuck on a slab."""
    rows_z = _rows_z(grid, verts, origin)
    rows = _rows_between(labels, ka.CROWN["root_z_lo"],
                         ka.CROWN["root_z_hi"], rows_z)
    ks = _ks_between(spur["t_lo"], spur["t_hi"], side)
    cut = _cut_patch(faces, grid, rows, ks)
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise KairoHeadError(
            f"crown spur {spur['name']}/{side_name} left "
            f"{len(loops)} rims, expected 1")
    rim = loops[0]
    faces[:] = [f for i, f in enumerate(faces) if i not in cut]

    rim_centre = _centroid([verts[i] for i in rim])
    # the spur axis: outward (splay), backward (sweep), up (rise).
    # `splay` carries its own multiplier so the dominant side splays
    # wider as well as growing longer.
    tip = (rim_centre[0] + side * spur["splay"] * splay_scale * gain,
           rim_centre[1] + spur["sweep"] * scale * gain,
           rim_centre[2] + spur["rise"] * scale * gain)

    # Angular position of each rim vertex about the spur axis, then
    # RESPACED UNIFORMLY IN THAT SAME ORDER.
    #
    # The rim is a narrow, tall rectangle of skull, so its raw angles
    # cluster hard against the two long sides -- two thirds of the
    # vertices land within a few degrees of straight up or straight
    # down. Lofting on those raw angles put adjacent ring vertices
    # almost on top of each other and produced 3.4e-9 m^2 sliver
    # triangles at the tip. Respacing by RANK keeps each vertex's
    # neighbours (so the bridge quads still cannot twist) while giving
    # the spur's cross-section an even perimeter.
    raw = [math.atan2(verts[i][2] - rim_centre[2],
                      (verts[i][0] - rim_centre[0]) * side)
           for i in rim]
    thetas = [0.0] * len(rim)
    for rank, slot in enumerate(sorted(range(len(rim)),
                                       key=lambda s: raw[s])):
        thetas[slot] = -math.pi + 2.0 * math.pi * rank / len(rim)

    rings = max(int(spur["rings"]), 3)
    previous = list(rim)
    created = []
    for step in range(1, rings + 1):
        # the last loft ring stops SHORT of the tip and the apex
        # vertex is the tip itself, so the spur ends in a cone. Running
        # the rings all the way to s == 1 collapsed the final ring onto
        # a single point: 5 coincident vertices, zero-area faces and a
        # 179.86 deg dihedral, all from one degenerate cap.
        s = step / (rings + 1)
        # a long bone taper: wide at the root, pinching toward a point
        # but never reaching zero width, for the same reason
        taper = (1.0 - 0.88 * _smoothstep(0.0, 1.0, s) ** 0.85)
        width = spur["root_width"] * 0.5 * taper * gain
        cx = rim_centre[0] + (tip[0] - rim_centre[0]) * s
        cy = rim_centre[1] + (tip[1] - rim_centre[1]) * s
        cz = rim_centre[2] + (tip[2] - rim_centre[2]) * s
        blend = _smoothstep(0.0, 0.32, s)
        points = []
        for slot, theta in enumerate(thetas):
            # a 3-lobed facet: bone, not a cone
            facet = 1.0 + 0.22 * math.cos(3.0 * theta)
            lat = math.cos(theta) * width * facet
            vert = math.sin(theta) * width * facet * 0.82
            target = (cx + side * lat, cy, cz + vert)
            source = verts[rim[slot]]
            points.append((
                source[0] + (target[0] - source[0]) * blend
                + (tip[0] - rim_centre[0]) * s * (1.0 - blend),
                source[1] + (target[1] - source[1]) * blend
                + (tip[1] - rim_centre[1]) * s * (1.0 - blend),
                source[2] + (target[2] - source[2]) * blend
                + (tip[2] - rim_centre[2]) * s * (1.0 - blend)))
        current = _add_ring(verts, regions, points, REGION_CROWN)
        _bridge(faces, previous, current)
        created.append(current)
        previous = current

    # the apex IS the authored tip, not the last ring's centroid --
    # that is what makes the spur pointed instead of flat-capped, and
    # it is also what `tip_divergence_mm` measures.
    apex_point = (tip[0], tip[1], tip[2])
    apex = len(verts)
    verts.append(apex_point)
    regions.append(REGION_CROWN)
    n = len(previous)
    for slot in range(n):
        faces.append((previous[slot], previous[(slot + 1) % n], apex))

    axis = (tip[0] - rim_centre[0], tip[1] - rim_centre[1],
            tip[2] - rim_centre[2])
    return {
        "name": spur["name"],
        "side": side_name,
        "root_rim": list(rim),
        "spur_rings": [list(r) for r in created],
        "tip_index": apex,
        "tip_point": [_round6(c) for c in apex_point],
        "root_centre": [_round6(c) for c in rim_centre],
        "length_m": _round6(math.sqrt(sum(c * c for c in axis))),
        "scale": _round6(scale),
        "splay_scale": _round6(splay_scale),
    }


def _insert_crown(verts, faces, regions, grid, labels, p,
                  origin) -> dict:
    """Both crown clusters, and the measured record of how far they
    depart from a mirror."""
    asymmetry = p["crown_asymmetry"]
    gain = p["crown_gain"]
    scales = ka.crown_scales(asymmetry)

    # THE DOMINANT SIDE IS THE CHARACTER'S RIGHT, WHICH IS -x.
    # Read as the character's right by anatomical convention, matching
    # every other side-named field in this repo. This is an ASSUMPTION
    # recorded in `kairo_anatomy.DOMINANT_SIDE_ASSUMPTION`, not a
    # decision, and a front-view render shows it on the VIEWER's left.
    sides = (
        ("L", 1.0, scales["recessive"], scales["recessive_splay"]),
        ("R", -1.0, scales["dominant"], scales["dominant_splay"]),
    )

    spurs: dict = {"L": [], "R": []}
    for side_name, side, scale, splay in sides:
        for spur in ka.CROWN["spurs"]:
            spurs[side_name].append(_insert_crown_spur(
                verts, faces, regions, grid, labels, side, side_name,
                spur, scale, splay, gain, origin))

    # THE MEASURED DEPARTURE. Per matched spur, the distance between
    # the left tip and the MIRROR of the right tip. Because both tips
    # are the root centre plus a vector whose multipliers are affine
    # in `asymmetry`, and the root centres are exact mirrors, this
    # quantity is EXACTLY LINEAR in `asymmetry` and exactly 0.0 at 0 --
    # which is what lets the ladder be ordered rather than merely
    # sampled.
    divergences = []
    for left, right in zip(spurs["L"], spurs["R"]):
        lt = left["tip_point"]
        rt = right["tip_point"]
        mirrored = (-rt[0], rt[1], rt[2])
        divergences.append({
            "spur": left["name"],
            "left_tip": list(lt),
            "right_tip_mirrored": [_round6(c) for c in mirrored],
            "tip_divergence_mm": _round6(1000.0 * math.sqrt(
                sum((lt[i] - mirrored[i]) ** 2 for i in range(3)))),
            "length_ratio_dominant_over_recessive": _round6(
                right["length_m"] / left["length_m"]
                if left["length_m"] else 0.0),
        })

    return {
        "spurs": spurs,
        "asymmetry": asymmetry,
        "scales": {k: _round6(v) for k, v in scales.items()},
        "per_spur": divergences,
        "tip_divergence_mm": _round6(
            max(d["tip_divergence_mm"] for d in divergences)),
        "dominant_side": ka.DOMINANT_SIDE_ASSUMPTION,
        "dominant_side_x_sign": ka.DOMINANT_SIDE_X_SIGN,
        "dominant_side_is_an_assumption": (
            "the Kairo5 callout says 'Right side dominant' without "
            "saying whose right; this reads it as the CHARACTER's "
            "right (-x) by anatomical convention. A front-view render "
            "therefore shows it on the VIEWER's left. One sign flip "
            "if Gary reads it the other way."),
        "decision": ka.CROWN_DECISION,
        "decision_status": ka.CROWN_DECISION_STATUS,
        "decided": ka.CROWN_ASYMMETRY_DECIDED,
        "ladder": [dict(step) for step in ka.CROWN_LADDER],
        "material": ka.CROWN["material"],
        "attachment": ka.CROWN["attachment"],
    }


# ---------------------------------------------------------------------------
# Measurement helpers a render / review lane consumes
# ---------------------------------------------------------------------------

def crown_report(head: dict) -> dict:
    """The crown's asymmetry, as measured on a built head."""
    return dict(head["metadata"]["crown"])


def symmetry_violations(head: dict, epsilon: float = 1e-9,
                        include_crown: bool = False) -> list:
    """Vertices with no mirror partner.

    By default the CROWN IS EXCLUDED, because it is asymmetric by
    design and including it would report the character as a defect.
    Everything else must come back empty -- exactly empty, not
    within a tolerance, because the mirror is written by construction.
    """
    verts = head["verts"]
    regions = head["regions"]
    lookup: dict[tuple, int] = {}
    for index, (x, y, z) in enumerate(verts):
        if not include_crown and regions[index] in CROWN_REGIONS:
            continue
        lookup[(round(x, 6), round(y, 6), round(z, 6))] = index
    bad = []
    for index, (x, y, z) in enumerate(verts):
        if not include_crown and regions[index] in CROWN_REGIONS:
            continue
        key = (round(-x, 6), round(y, 6), round(z, 6))
        if key not in lookup:
            bad.append(index)
    return bad


def crown_ladder_builds(interface: dict,
                        params: dict | None = None) -> list[dict]:
    """One built head per rung of `CROWN_LADDER` -- the pictures a
    render lane turns into Gary's pick-one for GD-K-4.

    This produces CANDIDATES. It does not rank them, and nothing in
    this module has an opinion about which is right.
    """
    out = []
    for step in ka.CROWN_LADDER:
        p = dict(params or {})
        p["crown_asymmetry"] = step["asymmetry"]
        head = build_head(interface, p)
        out.append({
            "id": step["id"],
            "asymmetry": step["asymmetry"],
            "reads_as": step["reads_as"],
            "head": head,
            "tip_divergence_mm":
                head["metadata"]["crown"]["tip_divergence_mm"],
        })
    return out


def report(head: dict) -> dict:
    """A compact record of what was built."""
    return {
        "version": head["version"],
        "milestone": head["milestone"],
        "anatomy": head["anatomy"],
        "reference_generation": head["reference_generation"],
        "counts": {
            "verts": len(head["verts"]),
            "faces": len(head["faces"]),
            "meridians": MERIDIANS,
            "rows": len(head["grid_rows"]),
        },
        "params": dict(head["params"]),
        "crown": {
            "asymmetry": head["metadata"]["crown"]["asymmetry"],
            "tip_divergence_mm":
                head["metadata"]["crown"]["tip_divergence_mm"],
            "decision": head["metadata"]["crown"]["decision"],
            "decided": head["metadata"]["crown"]["decided"],
            "dominant_side": head["metadata"]["crown"]["dominant_side"],
        },
        "anatomy_derived": ka.report()["derived"],
        "not_authored_here": [
            "bones", "eyeballs", "materials", "UVs", "hair",
            "blendshapes / visemes / the smug default expression",
            "the tail, the coat, the boots and Nix",
        ],
    }
