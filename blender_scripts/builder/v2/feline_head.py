"""LB-2 — the deterministic Lord Beeruz FELINE HEAD module.

The first true Beeruz geometry stage: an ORIGINAL feline head built
by pure math (no bpy, no sculpt, no ops primitives, no randomness)
that terminates in the audited 54-vert neck interface of the
APPROVED body (GATE-LB-BODY -> BEERUZ_BODY_A "Lean Deity"), so the
weld is exact BY CONSTRUCTION rather than by fitting.

ARCHITECTURE (the reusable factory pattern, not a one-off asset)

  1. SKULL LATTICE — a lat-long quad grid of MERIDIANS columns and
     SKULL_RINGS rows rising from the neck interface to a crown pole.
     Row 0 IS the interface ring (the same vertices, in the frozen
     `ring_ordered` traversal), so ring 0 needs no matching step: the
     head simply continues the body's surface.
  2. SHAPE FIELDS — smooth additive fields in head-local space
     (muzzle, nose, whisker pads, chin, brow, cheekbone, occiput,
     cranium taper). Every field is weighted by the same weld blend,
     so all of them vanish at row 0: nothing a field does can ever
     disturb the interface.
  3. SURGICAL INSERTS — one reusable primitive, `cut_and_extrude`,
     opens a patch of the lattice, walks its boundary loop in a
     deterministic order and extrudes that loop along a path:
       - INWARD  -> eye sockets (S4-ready) and the real oral cavity;
       - OUTWARD -> the giant upright ears.
     A protrusion and a cavity are the same operation with opposite
     sign, so ears/sockets/mouth share one audited code path.

EXACT SYMMETRY is structural, not incidental: only the character's
LEFT half (+x) and the two centreline meridians are authored; every
-x vertex is written as the exact mirror of its partner and every
centreline x is forced to exactly 0.0 (the discipline
body_morphology already uses). Mirrors are recorded, so the caller
gets a partner map for free.

WHAT THIS MODULE DELIBERATELY DOES NOT DO
  - no bones: the frozen 54-core skeleton contract is untouched.
    Head geometry binds rigidly to `Head` exactly like the human
    head did; ear auxiliary bones are LB-4's business and the ear
    geometry is merely PREPARED for them (anchor rings recorded).
  - no eyeballs: LB-2 ships S4-READY sockets (hollow socket, ordered
    aperture rim, recorded centre/radius/gaze frame/lid clearance)
    and lets LB-5 place actual eye geometry.
  - no materials, markings, clothing or jewellery: only semantic
    region tags for the later stages to consume.
  - no canonical promotion: the head is a DERIVED deterministic
    result, exactly like the Beeruz body.

ORIGINALITY: shapes are authored from the approved PRIMARY reference
sheet's DIRECTION (lean cosmic feline deity, giant upright Sphynx
ears, short muzzle, narrow skull) as original parametric geometry.
No protected Beerus proportions, markings, collar or symbols are
reproduced, and the EXCLUDED_FROM_DESIGN_TARGET graffiti reference
is not a modelling target.
"""

from __future__ import annotations

import math

FELINE_HEAD_VERSION = "feline-head-1.1.0"
MILESTONE = "LB-2R1"

# TOPOLOGY REVISION (LB-2R1, 1.0.0 -> 1.1.0). Gary rejected the 1.0.0
# proportions at the visual gate: a bulbous rear capsule with a small
# face pasted on the front, a weak muzzle, a near-vertical forehead, a
# narrow human jaw, tall/skinny rabbit ears and a cylindrical neck
# transition. Two things changed, and both are deliberate:
#   - the LATTICE is finer (22 -> 26 rows), because the 1.0.0 rows were
#     ~9.5 mm apart and the eye aperture, mouth loop and ear root all
#     had to be cut from too coarse a grid — the orbital "pinch" is a
#     resolution and convergence problem, not something to hide under
#     surface displacement;
#   - new shape controls exist that 1.0.0 simply could not express:
#     a real forehead slope, a skull-base tuck (the occiput-to-neck
#     curve that stops the head reading as a cylinder), and gonial
#     (posterior jaw) widening.
# Vertex counts and every geometry hash therefore change by design.
# 1.0.0 remains replayable: it is a tagged commit with its own tests,
# and `PARAMS_1_0_0` below records the exact frozen vector that
# produced the rejected head, so the regression is auditable rather
# than merely abandoned.

# The lattice. MERIDIANS is not a free parameter: it is the width of
# the frozen neck interface, which is what makes the weld exact.
MERIDIANS = 54
SKULL_RINGS = 26          # rows above the interface, before the crown
FRONT_INDEX = 7           # ring_ordered index of the FRONT centreline
BACK_INDEX = 34           # ring_ordered index of the BACK centreline
HALF = MERIDIANS // 2     # 27 -> k = 0 front .. 27 back


def _round6(value: float) -> float:
    """Sign-symmetric rounding (never -0.0), the repo convention."""
    out = round(value + 0.0, 6)
    return 0.0 if out == 0.0 else out


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 0.0 if x < edge0 else 1.0
    t = (x - edge0) / (edge1 - edge0)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


def _falloff(distance: float) -> float:
    """C1 radial falloff on the unit interval (1 at 0, 0 at >= 1)."""
    if distance >= 1.0:
        return 0.0
    if distance <= 0.0:
        return 1.0
    return _smoothstep(0.0, 1.0, 1.0 - distance)


# ---------------------------------------------------------------------------
# The frozen LB-2 shape vector. Every number is metres or a unit
# fraction in HEAD-LOCAL space (origin = interface centroid, +z up,
# -y forward, +x = the character's LEFT). Authoring decisions, all
# explicit; no hidden constants live in the field code.
# ---------------------------------------------------------------------------

PARAMS = {
    # ---- overall skull envelope ----
    "skull_height": 0.2080,       # interface centroid -> crown
    "weld_blend_end": 0.30,       # t where the interface influence ends
    "jaw_half_width": 0.0680,
    "cheek_half_width": 0.0872,   # widest point (cheekbone/whisker line)
    "cranium_half_width": 0.0754,
    "crown_half_width": 0.0330,
    "cheek_t": 0.42,              # height fraction of the widest point
    "cranium_t": 0.70,
    # fore/aft radii (front = muzzle side, back = occiput side)
    "front_depth_low": 0.0500,
    "front_depth_mid": 0.0560,
    "front_depth_high": 0.0500,
    "back_depth_low": 0.0637,
    "back_depth_mid": 0.0724,
    "back_depth_high": 0.0637,
    # the crown must taper fore/aft as well as laterally, or the top of
    # the skull reads as a boxy slab instead of a feline dome
    "front_depth_crown": 0.0230,
    "back_depth_crown": 0.0280,
    "crown_taper_start": 0.780,
    "axis_y_drift": 0.0104,       # axis slides back as it rises
    # ---- muzzle (SHORT and broad: the feline read comes from a low,
    # wide, squared muzzle mass, never from a projecting snout) ----
    "muzzle_t": 0.330,
    "muzzle_project": 0.0125,     # forward (-y) push at the centre
    "muzzle_phi": 0.52,           # angular half-extent (radians)
    "muzzle_t_half": 0.075,       # vertical half-extent (t units)
    "muzzle_flatten": 0.42,       # squares the muzzle front off
    # ---- nose (original feline shape, real nostril dimples) ----
    "nose_t": 0.395,
    "nose_project": 0.0075,
    "nose_phi": 0.30,
    "nose_t_half": 0.038,
    "nose_drop": 0.0036,          # nose tip pulled down
    "nostril_phi": 0.155,
    "nostril_depth": 0.0030,
    "nostril_t": 0.383,
    "nostril_t_half": 0.022,
    # ---- whisker pads ----
    "whisker_phi": 0.52,
    "whisker_t": 0.330,
    "whisker_swell": 0.0110,
    "whisker_phi_half": 0.40,
    "whisker_t_half": 0.076,
    # ---- chin / jaw line ----
    "chin_t": 0.195,
    "chin_project": 0.0050,
    "chin_phi": 0.48,
    "chin_t_half": 0.095,
    "jaw_line_t": 0.250,
    "jaw_line_swell": 0.0053,
    # ---- gonial angle: the POSTERIOR jaw corner. Without it the jaw
    # tapers straight into the neck and reads as a narrow human chin
    # instead of a feline jaw.
    "gonial_phi": 1.62,
    "gonial_t": 0.235,
    "gonial_swell": 0.0,
    "gonial_phi_half": 0.62,
    "gonial_t_half": 0.130,
    # ---- skull-base tuck: the occiput-to-neck curve. Without it the
    # rear of the skull continues the neck cylinder straight up.
    "skullbase_tuck": 0.0,
    "skullbase_t": 0.165,
    "skullbase_phi_half": 1.35,
    "skullbase_t_half": 0.175,
    # ---- brow ridge (over the sockets) ----
    "brow_t": 0.605,
    "brow_phi": 0.74,
    "brow_project": 0.0092,
    "brow_phi_half": 0.52,
    "brow_t_half": 0.086,
    # ---- cheekbone ----
    "cheekbone_t": 0.442,
    "cheekbone_phi": 1.12,
    "cheekbone_swell": 0.0076,
    "cheekbone_phi_half": 0.52,
    "cheekbone_t_half": 0.125,
    # ---- occiput (back of the skull) ----
    "occiput_t": 0.615,
    "occiput_project": 0.0119,
    "occiput_phi_half": 1.20,
    "occiput_t_half": 0.230,
    # ---- forehead plane (feline foreheads are flat, not domed) ----
    "forehead_t": 0.640,
    "forehead_flatten": 0.0050,
    "forehead_phi_half": 0.85,
    "forehead_t_half": 0.190,
    # ---- orbital hollow: the SMOOTH depression the aperture sits in.
    # Without it the cut rim is a hard step in an otherwise convex
    # skull; with it the lids read as lids and the aperture stays open.
    "orbit_phi": 0.660,
    "orbit_t": 0.520,
    "orbit_depth": 0.0080,
    "orbit_phi_half": 0.520,
    "orbit_t_half": 0.150,
    # the nasal bridge between the orbits: levelled, or it stands proud
    # as a rounded column and the face reads long instead of feline
    "bridge_t": 0.505,
    "bridge_flatten": 0.0132,
    "bridge_phi_half": 0.360,
    "bridge_t_half": 0.215,
    # ---- eye sockets (S4-ready) ----
    "eye_phi": 0.720,             # azimuth of the socket centre
    "eye_t": 0.520,               # height of the socket centre
    "eye_phi_half": 0.310,        # patch half-extent, azimuth
    "eye_t_half": 0.078,          # patch half-extent, height
    "eye_rim_recess": 0.0008,     # aperture rim set slightly in
    "eye_socket_depth": 0.0240,   # cavity depth along the socket axis
    "eye_socket_shrink": 0.42,    # funnel taper (keeps the lid open)
    "eye_socket_radius": 0.0155,  # reserved eyeball radius (LB-5)
    "eye_lid_clearance": 0.0038,
    "eye_socket_rings": 3,
    # ---- oral cavity + lip substrate ----
    "mouth_phi": 0.0,
    "mouth_t": 0.285,
    "mouth_phi_half": 0.430,
    "mouth_t_half": 0.048,
    "mouth_lip_recess": 0.0016,
    "mouth_depth": 0.0303,
    "mouth_rings": 3,
    "mouth_taper": 0.62,
    # ---- giant upright Sphynx-style ears ----
    "ear_phi": 1.05,              # azimuth of the ear base centre
    "ear_t": 0.800,               # height of the ear base centre
    "ear_phi_half": 0.420,
    "ear_t_half": 0.115,
    "ear_height": 0.1620,         # base -> tip
    "ear_spread": 0.0360,         # outward (+x) lean of the tip
    "ear_back": 0.0080,           # backward (+y) lean of the tip
    "ear_rings": 9,
    "ear_width_scale": 1.85,      # base loop widening at mid-ear
    "ear_widen_end": 0.55,        # where widening gives way to taper
    "ear_tip_scale": 0.12,
    "ear_thickness": 0.34,        # fore/aft squash of the ear shell
    "ear_concha_depth": 0.0159,   # the front scoop
    "ear_pierce_t": 0.62,         # where the ring anchors sit
}

# The exact 1.0.0 vector Gary REJECTED at the LB-2 visual gate, kept
# so the regression is auditable (what changed, and by how much) rather
# than merely abandoned. Only the fields that LB-2R1 moved are listed;
# everything else was carried forward unchanged.
PARAMS_1_0_0 = {
    "skull_height": 0.2080, "jaw_half_width": 0.0680,
    "cheek_half_width": 0.0872, "cranium_half_width": 0.0754,
    "crown_half_width": 0.0330,
    "front_depth_low": 0.0500, "front_depth_mid": 0.0560,
    "front_depth_high": 0.0500, "front_depth_crown": 0.0230,
    "back_depth_low": 0.0637, "back_depth_mid": 0.0724,
    "back_depth_high": 0.0637, "back_depth_crown": 0.0280,
    "axis_y_drift": 0.0104,
    "muzzle_project": 0.0125, "muzzle_phi": 0.52,
    "muzzle_t_half": 0.075,
    "whisker_swell": 0.0110, "whisker_phi_half": 0.40,
    "chin_project": 0.0050, "chin_phi": 0.48,
    "gonial_swell": 0.0, "skullbase_tuck": 0.0,
    "ear_height": 0.1620, "ear_phi": 1.05, "ear_phi_half": 0.420,
    "ear_t_half": 0.115, "ear_spread": 0.0360,
    "ear_width_scale": 1.85, "ear_widen_end": 0.55,
    "eye_socket_shrink": 0.42, "orbit_phi": 0.660,
    "orbit_phi_half": 0.520, "bridge_flatten": 0.0132,
    "_measured": {"rear_depth_mm": 87.1, "front_depth_mm": 61.7,
                  "rear_front_ratio": 1.41, "ear_h_mm": 161.2,
                  "ear_w_mm": 87.3, "ear_h_over_w": 1.85},
    "_verdict": "REJECTED by Gary at the LB-2 visual gate: bulbous "
                "rear capsule, face pasted on the front, weak muzzle, "
                "vertical forehead, narrow human jaw, tall/skinny "
                "rabbit ears, cylindrical neck transition, pinched "
                "orbital region",
}

# Semantic material/region tags recorded per vertex for the later
# material, markings and expression stages (LB-7/LB-8). No shaders,
# no textures, no UV authoring here.
REGION_SKIN = "skin"
REGION_MUZZLE = "muzzle"
REGION_WHISKER = "whisker_pad"
REGION_NOSE = "nose"
REGION_EYE_RIM = "eye_rim"
REGION_EYE_SOCKET = "eye_socket"
REGION_ORAL = "oral_cavity"
REGION_LIP = "lip"
REGION_EAR_OUTER = "ear_outer"
REGION_EAR_INNER = "ear_inner"
REGION_INTERFACE = "neck_interface"

REGION_ORDER = (REGION_SKIN, REGION_MUZZLE, REGION_WHISKER, REGION_NOSE,
                REGION_LIP, REGION_EYE_RIM, REGION_EYE_SOCKET,
                REGION_ORAL, REGION_EAR_OUTER, REGION_EAR_INNER,
                REGION_INTERFACE)


class FelineHeadError(RuntimeError):
    """A refusal: a contract this module will not silently bend."""


# ---------------------------------------------------------------------------
# Meridian bookkeeping — k is the signed walk from the FRONT centreline
# ---------------------------------------------------------------------------

def meridian_k(j: int) -> int:
    """ring_ordered index -> k, the walk from the front centreline
    (0 = front, 27 = back, 1..26 = +x/left, 28..53 = -x/right)."""
    return (j - FRONT_INDEX) % MERIDIANS


def k_to_j(k: int) -> int:
    return (k + FRONT_INDEX) % MERIDIANS


def azimuth(k: int) -> float:
    """k -> phi in (-pi, pi]: 0 front, +pi/2 the character's left,
    +-pi back. Exactly antisymmetric under k -> MERIDIANS - k."""
    if k <= HALF:
        return math.pi * k / HALF
    return -math.pi * (MERIDIANS - k) / HALF


def is_authored(k: int) -> bool:
    """The +x half plus both centrelines: the only vertices authored
    directly. Everything else is written as an exact mirror."""
    return k <= HALF


def mirror_k(k: int) -> int:
    return (MERIDIANS - k) % MERIDIANS


# ---------------------------------------------------------------------------
# The skull envelope: axis, widths and depths as functions of height
# ---------------------------------------------------------------------------

def _half_width(t: float, p: dict) -> float:
    """Jaw -> cheekbone -> cranium -> crown, C1 between the anchors."""
    if t <= p["cheek_t"]:
        f = _smoothstep(0.0, p["cheek_t"], t)
        return p["jaw_half_width"] + f * (p["cheek_half_width"]
                                          - p["jaw_half_width"])
    if t <= p["cranium_t"]:
        f = _smoothstep(p["cheek_t"], p["cranium_t"], t)
        return p["cheek_half_width"] + f * (p["cranium_half_width"]
                                            - p["cheek_half_width"])
    f = _smoothstep(p["cranium_t"], 1.0, t)
    return p["cranium_half_width"] + f * (p["crown_half_width"]
                                          - p["cranium_half_width"])


def _depth(t: float, p: dict, front: bool) -> float:
    low = p["front_depth_low"] if front else p["back_depth_low"]
    mid = p["front_depth_mid"] if front else p["back_depth_mid"]
    high = p["front_depth_high"] if front else p["back_depth_high"]
    crown = (p["front_depth_crown"] if front
             else p["back_depth_crown"])
    start = p["crown_taper_start"]
    if t <= 0.45:
        f = _smoothstep(0.0, 0.45, t)
        return low + f * (mid - low)
    if t <= start:
        f = _smoothstep(0.45, start, t)
        return mid + f * (high - mid)
    f = _smoothstep(start, 1.0, t)
    return high + f * (crown - high)


def _axis(t: float, p: dict) -> float:
    """Head-local y of the cross-section centre at height t."""
    return p["axis_y_drift"] * _smoothstep(0.0, 1.0, t)


def _base_point(t: float, phi: float, p: dict) -> tuple[float, float]:
    """The un-featured skull cross-section point (x, y) at (t, phi)."""
    width = _half_width(t, p)
    front = math.cos(phi) >= 0.0
    depth = _depth(t, p, front)
    x = width * math.sin(phi)
    y = _axis(t, p) - depth * math.cos(phi)
    return x, y


# ---------------------------------------------------------------------------
# Shape fields. Each returns (dx, dy, dz) in head-local metres and is
# multiplied by the weld blend by the caller, so every one of them is
# exactly zero at the interface.
# ---------------------------------------------------------------------------

def _angular_distance(phi: float, centre: float) -> float:
    d = abs(phi - centre)
    return min(d, 2.0 * math.pi - d)


def _field_weight(phi: float, t: float, centre_phi: float,
                  centre_t: float, phi_half: float,
                  t_half: float) -> float:
    """Elliptical (phi, t) support with C1 falloff to exactly zero."""
    dphi = _angular_distance(phi, centre_phi) / phi_half
    dt = (t - centre_t) / t_half
    return _falloff(math.hypot(dphi, dt))


def _shape_offset(t: float, phi: float, p: dict) -> tuple[float, float, float]:
    """Sum of every feature field at (t, phi). Pure, deterministic."""
    dx = dy = dz = 0.0

    # ---- muzzle: forward push, squared off at the front ----
    w = _field_weight(phi, t, 0.0, p["muzzle_t"], p["muzzle_phi"],
                      p["muzzle_t_half"])
    if w > 0.0:
        flat = 1.0 - p["muzzle_flatten"] * (1.0 - math.cos(phi))
        dy -= p["muzzle_project"] * w * max(flat, 0.0)

    # ---- nose: a small original feline nose on the muzzle front ----
    w = _field_weight(phi, t, 0.0, p["nose_t"], p["nose_phi"],
                      p["nose_t_half"])
    if w > 0.0:
        dy -= p["nose_project"] * w
        dz -= p["nose_drop"] * w

    # ---- nostrils: real apertures as paired dimples ----
    for side in (1.0, -1.0):
        w = _field_weight(phi, t, side * p["nostril_phi"],
                          p["nostril_t"], p["nostril_phi"] * 0.85,
                          p["nostril_t_half"])
        if w > 0.0:
            dy += p["nostril_depth"] * w

    # ---- whisker pads ----
    for side in (1.0, -1.0):
        w = _field_weight(phi, t, side * p["whisker_phi"],
                          p["whisker_t"], p["whisker_phi_half"],
                          p["whisker_t_half"])
        if w > 0.0:
            dx += side * p["whisker_swell"] * w * 0.62
            dy -= p["whisker_swell"] * w

    # ---- chin ----
    w = _field_weight(phi, t, 0.0, p["chin_t"], p["chin_phi"],
                      p["chin_t_half"])
    if w > 0.0:
        dy -= p["chin_project"] * w

    # ---- jaw line ----
    for side in (1.0, -1.0):
        w = _field_weight(phi, t, side * 1.15, p["jaw_line_t"], 0.75,
                          0.150)
        if w > 0.0:
            dx += side * p["jaw_line_swell"] * w

    # ---- gonial angle (posterior jaw corner) ----
    for side in (1.0, -1.0):
        w = _field_weight(phi, t, side * p["gonial_phi"],
                          p["gonial_t"], p["gonial_phi_half"],
                          p["gonial_t_half"])
        if w > 0.0:
            dx += side * p["gonial_swell"] * w

    # ---- skull-base tuck: pull the REAR of the skull base inward so
    # the occiput curves down into the neck instead of continuing it ----
    w = _field_weight(phi, t, math.pi, p["skullbase_t"],
                      p["skullbase_phi_half"], p["skullbase_t_half"])
    if w > 0.0:
        dy -= p["skullbase_tuck"] * w

    # ---- brow ridge ----
    for side in (1.0, -1.0):
        w = _field_weight(phi, t, side * p["brow_phi"], p["brow_t"],
                          p["brow_phi_half"], p["brow_t_half"])
        if w > 0.0:
            dy -= p["brow_project"] * w

    # ---- cheekbone ----
    for side in (1.0, -1.0):
        w = _field_weight(phi, t, side * p["cheekbone_phi"],
                          p["cheekbone_t"], p["cheekbone_phi_half"],
                          p["cheekbone_t_half"])
        if w > 0.0:
            dx += side * p["cheekbone_swell"] * w

    # ---- orbital hollow: inward along the local outward direction,
    # so the lids and the aperture sit in a real socket recess ----
    for side in (1.0, -1.0):
        w = _field_weight(phi, t, side * p["orbit_phi"], p["orbit_t"],
                          p["orbit_phi_half"], p["orbit_t_half"])
        if w > 0.0:
            dx -= math.sin(phi) * p["orbit_depth"] * w
            dy += math.cos(phi) * p["orbit_depth"] * w

    # ---- nasal bridge levelling ----
    w = _field_weight(phi, t, 0.0, p["bridge_t"], p["bridge_phi_half"],
                      p["bridge_t_half"])
    if w > 0.0:
        dy += p["bridge_flatten"] * w

    # ---- occiput ----
    w = _field_weight(phi, t, math.pi, p["occiput_t"],
                      p["occiput_phi_half"], p["occiput_t_half"])
    if w > 0.0:
        dy += p["occiput_project"] * w

    # ---- flat feline forehead ----
    w = _field_weight(phi, t, 0.0, p["forehead_t"],
                      p["forehead_phi_half"], p["forehead_t_half"])
    if w > 0.0:
        dy += p["forehead_flatten"] * w

    return dx, dy, dz


# ---------------------------------------------------------------------------
# Skull lattice
# ---------------------------------------------------------------------------

def _interface_local(interface: dict) -> tuple[list, tuple]:
    """Interface ring positions expressed in head-local coordinates,
    indexed by k. Returns (per-k (x, y, z), origin)."""
    ring = interface["ring_ordered"]
    if len(ring) != MERIDIANS:
        raise FelineHeadError(
            f"neck interface has {len(ring)} vertices; the LB-2 head "
            f"lattice is built for exactly {MERIDIANS} (the frozen "
            "interface width)")
    centroid = interface["centroid"]
    origin = (0.0, centroid[1], centroid[2])
    positions = interface["positions"]
    local = []
    for k in range(MERIDIANS):
        px, py, pz = positions[k_to_j(k)]
        local.append((px - origin[0], py - origin[1], pz - origin[2]))
    return local, origin


def _skull_rows(interface: dict, p: dict) -> list[list[tuple]]:
    """Every lattice row in head-local space, row 0 = the interface.

    Only k <= 27 is evaluated; k > 27 is the exact mirror. That makes
    bilateral exactness a property of the construction rather than a
    tolerance to be measured afterwards.
    """
    local, _origin = _interface_local(interface)
    rows: list[list[tuple]] = []
    for row in range(SKULL_RINGS + 1):
        t = row / SKULL_RINGS
        blend = _smoothstep(0.0, p["weld_blend_end"], t)
        decay = 1.0 - blend
        z_centre = p["skull_height"] * _smoothstep(0.0, 1.0, t)
        points: list[tuple] = [None] * MERIDIANS
        for k in range(HALF + 1):
            phi = azimuth(k)
            ix, iy, iz = local[k]
            bx, by = _base_point(t, phi, p)
            fx, fy, fz = _shape_offset(t, phi, p)
            x = ix * decay + (bx + fx * 1.0) * blend
            y = iy * decay + (by + fy * 1.0) * blend
            z = z_centre + iz * decay + fz * blend
            if k == 0 or k == HALF:
                x = 0.0          # centreline is exactly on the plane
            points[k] = (x, y, z)
            if 0 < k < HALF:
                mx, my, mz = points[k]
                points[mirror_k(k)] = (-mx, my, mz)
        rows.append(points)
    return rows


# ---------------------------------------------------------------------------
# The reusable insert primitive: open a patch, walk its loop, extrude.
# Cavities (eye sockets, oral cavity) and protrusions (ears) are the
# same operation with an opposite path.
# ---------------------------------------------------------------------------

def _boundary_loop(faces: list, removed: set) -> list[list[int]]:
    """Ordered boundary loops of the hole left by `removed`.

    The loop is walked along the DIRECTED edges of the surviving
    faces, so its orientation is inherited from the surface and the
    extrusion below winds consistently without guessing.
    """
    directed: dict[int, int] = {}
    kept_edges = set()
    for index, face in enumerate(faces):
        if index in removed:
            continue
        for corner in range(len(face)):
            a = face[corner]
            b = face[(corner + 1) % len(face)]
            kept_edges.add((a, b))
    for index in removed:
        face = faces[index]
        for corner in range(len(face)):
            a = face[corner]
            b = face[(corner + 1) % len(face)]
            # the hole's rim: an edge of a removed face whose REVERSE
            # is still carried by a surviving face
            if (b, a) in kept_edges:
                if a in directed:
                    raise FelineHeadError(
                        "cut patch is not a simple disc (vertex "
                        f"{a} appears twice on the rim)")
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
                raise FelineHeadError("cut patch rim is not a loop")
            loop.append(node)
            seen.add(node)
            node = directed[node]
        loops.append(loop)
    return loops


def cut_and_extrude(verts: list, faces: list, cut: set, path,
                    rings: int, cap: bool = True,
                    region=None, regions=None) -> dict:
    """Open the patch `cut`, then extrude its rim through `rings`
    steps of `path(point, centre, s)` and close it.

    `path` receives the ORIGINAL rim point, the rim centroid and
    s in (0, 1]; whatever it returns is the new position. Cavities
    move inward, ears move outward — the topology is identical, which
    is why every LB-2 insert is audited through this one function.
    """
    loops = _boundary_loop(faces, cut)
    if len(loops) != 1:
        raise FelineHeadError(
            f"cut patch must leave exactly one rim, found {len(loops)}")
    loop = loops[0]
    n = len(loop)
    centre = (
        sum(verts[i][0] for i in loop) / n,
        sum(verts[i][1] for i in loop) / n,
        sum(verts[i][2] for i in loop) / n,
    )
    kept = [f for i, f in enumerate(faces) if i not in cut]
    faces[:] = kept

    rim = list(loop)
    created: list[list[int]] = []
    previous = rim
    for step in range(1, rings + 1):
        s = step / rings
        current = []
        for original in loop:
            point = path(verts[original], centre, s)
            current.append(len(verts))
            verts.append(point)
            if regions is not None and region is not None:
                regions.append(region)
        for slot in range(n):
            a = previous[slot]
            b = previous[(slot + 1) % n]
            c = current[(slot + 1) % n]
            d = current[slot]
            faces.append((a, b, c, d))
        created.append(current)
        previous = current

    if cap:
        tip = (
            sum(verts[i][0] for i in previous) / n,
            sum(verts[i][1] for i in previous) / n,
            sum(verts[i][2] for i in previous) / n,
        )
        tip_index = len(verts)
        verts.append(tip)
        if regions is not None and region is not None:
            regions.append(region)
        for slot in range(n):
            a = previous[slot]
            b = previous[(slot + 1) % n]
            faces.append((a, b, tip_index))
    else:
        tip_index = None

    return {"rim": rim, "rings": created, "tip": tip_index,
            "centre": centre}


# ---------------------------------------------------------------------------
# Feature placement helpers (index spans, exactly mirrorable)
# ---------------------------------------------------------------------------

def _contiguous_ks(centre_phi: float, phi_half: float) -> list[int]:
    """The meridian span as a CONTIGUOUS walk, so a cut patch is
    always a disc and never two arcs."""
    def offset(k: int) -> float:
        d = azimuth(k) - centre_phi
        while d > math.pi:
            d -= 2.0 * math.pi
        while d < -math.pi:
            d += 2.0 * math.pi
        return d

    ks = [k for k in range(MERIDIANS) if abs(offset(k)) <= phi_half]
    if len(ks) < 2:
        raise FelineHeadError(
            f"meridian span at phi={centre_phi:.3f} is too narrow")
    return sorted(ks, key=offset)


def _row_span(centre_t: float, t_half: float) -> list[int]:
    """Lattice rows within t_half of centre_t. Row 0 is structural
    (it IS the weld) and is never available for cutting."""
    rows = [row for row in range(SKULL_RINGS + 1)
            if abs(row / SKULL_RINGS - centre_t) <= t_half and row >= 1]
    if len(rows) < 2:
        raise FelineHeadError(
            f"row span at t={centre_t:.3f} is too narrow")
    return rows


def _cut_patch(faces: list, grid: list, rows: list, ks: list) -> set:
    """Face indices of the lattice block rows x ks."""
    wanted = set()
    for row in rows[:-1]:
        lower, upper = grid[row], grid[row + 1]
        for slot in range(len(ks) - 1):
            k, nk = ks[slot], ks[slot + 1]
            # the lattice winding, verbatim (see build_head)
            wanted.add((lower[k], lower[nk], upper[nk], upper[k]))
    cut = {i for i, f in enumerate(faces) if tuple(f) in wanted}
    if len(cut) != len(wanted):
        raise FelineHeadError(
            f"cut patch matched {len(cut)} of {len(wanted)} faces")
    return cut


def _normalize(vector: tuple) -> tuple:
    length = math.sqrt(sum(c * c for c in vector))
    if length < 1e-12:
        raise FelineHeadError("cannot normalize a degenerate direction")
    return tuple(c / length for c in vector)


def _centroid(points) -> tuple:
    n = len(points)
    return (sum(pt[0] for pt in points) / n,
            sum(pt[1] for pt in points) / n,
            sum(pt[2] for pt in points) / n)


# ---------------------------------------------------------------------------
# The head build
# ---------------------------------------------------------------------------

def _vertex_region(t: float, phi: float, p: dict) -> str:
    """Semantic region of a lattice vertex — the boundaries the later
    material/markings/expression stages consume."""
    if _field_weight(phi, t, 0.0, p["nose_t"], p["nose_phi"],
                     p["nose_t_half"]) > 0.20:
        return REGION_NOSE
    for side in (1.0, -1.0):
        if _field_weight(phi, t, side * p["whisker_phi"],
                         p["whisker_t"], p["whisker_phi_half"],
                         p["whisker_t_half"]) > 0.20:
            return REGION_WHISKER
    if _field_weight(phi, t, 0.0, p["muzzle_t"], p["muzzle_phi"],
                     p["muzzle_t_half"]) > 0.15:
        return REGION_MUZZLE
    return REGION_SKIN


def build_head(interface: dict, params: dict | None = None) -> dict:
    """Build the complete LB-2 feline head on `interface` (the output
    of body_morphology.derived_neck_interface for the APPROVED body).

    Returns world-space `verts`/`faces`, per-vertex semantic
    `regions`, `interface_slots` (the head vertices that ARE the
    body's interface ring, in ring_ordered order) and the readiness
    metadata LB-4/LB-5/LB-7/LB-10 consume. The body is never touched.
    """
    p = dict(PARAMS)
    if params:
        unknown = sorted(set(params) - set(PARAMS))
        if unknown:
            raise FelineHeadError(f"unknown head parameters: {unknown}")
        p.update(params)

    _local, origin = _interface_local(interface)
    rows = _skull_rows(interface, p)

    verts: list[tuple] = []
    regions: list[str] = []
    grid: list[list[int]] = []
    for row_index, row in enumerate(rows):
        indices = []
        t = row_index / SKULL_RINGS
        for k in range(MERIDIANS):
            x, y, z = row[k]
            verts.append((x + origin[0], y + origin[1], z + origin[2]))
            indices.append(len(verts) - 1)
            regions.append(REGION_INTERFACE if row_index == 0
                           else _vertex_region(t, azimuth(k), p))
        grid.append(indices)

    faces: list[tuple] = []
    for row_index in range(SKULL_RINGS):
        lower, upper = grid[row_index], grid[row_index + 1]
        for k in range(MERIDIANS):
            nk = (k + 1) % MERIDIANS
            faces.append((lower[k], lower[nk], upper[nk], upper[k]))

    top = grid[SKULL_RINGS]
    crown = _centroid([verts[i] for i in top])
    crown = (0.0, crown[1], crown[2])
    crown_index = len(verts)
    verts.append(crown)
    regions.append(REGION_SKIN)
    for k in range(MERIDIANS):
        nk = (k + 1) % MERIDIANS
        faces.append((top[k], top[nk], crown_index))

    metadata: dict = {"eyes": {}, "ears": {}}
    for side_name, side in (("L", 1.0), ("R", -1.0)):
        metadata["eyes"][side_name] = _insert_eye_socket(
            verts, faces, regions, grid, side, side_name, p, origin)
    metadata["mouth"] = _insert_oral_cavity(verts, faces, regions,
                                            grid, p, origin)
    for side_name, side in (("L", 1.0), ("R", -1.0)):
        metadata["ears"][side_name] = _insert_ear(
            verts, faces, regions, grid, side, side_name, p, origin)

    verts = [(_round6(x), _round6(y), _round6(z)) for x, y, z in verts]

    # Opening a patch orphans the vertices that lived strictly inside
    # it; compaction drops exactly those and reindexes everything that
    # references a vertex (the interface slots are always referenced,
    # so the weld cannot be disturbed by this step).
    return _compact({
        "version": FELINE_HEAD_VERSION,
        "milestone": MILESTONE,
        "verts": verts,
        "faces": [tuple(f) for f in faces],
        "regions": regions,
        "interface_slots": list(grid[0]),
        "crown_index": crown_index,
        "grid_rows": [list(row) for row in grid],
        "params": p,
        "metadata": metadata,
    })


# Every metadata key that carries head-vertex indices, so compaction
# can never silently leave a stale reference behind.
_INDEX_KEYS = ("aperture_rim", "lip_rim", "base_rim",
               "pierce_anchor_vertices")
_RING_KEYS = ("socket_rings", "cavity_rings", "shell_rings")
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
    """Drop vertices no face references and reindex, deterministically
    (ascending old index, so the result is a pure function)."""
    used = sorted({v for face in head["faces"] for v in face})
    if len(used) == len(head["verts"]):
        head["dropped_vertices"] = 0
        return head
    remap = {old: new for new, old in enumerate(used)}
    missing = [i for i in head["interface_slots"] if i not in remap]
    if missing:
        raise FelineHeadError(
            "compaction would drop interface vertices; the weld ring "
            "must always be referenced")
    head["verts"] = [head["verts"][old] for old in used]
    head["regions"] = [head["regions"][old] for old in used]
    head["faces"] = [tuple(remap[v] for v in face)
                     for face in head["faces"]]
    head["interface_slots"] = [remap[i]
                               for i in head["interface_slots"]]
    head["crown_index"] = remap[head["crown_index"]]
    head["metadata"] = _remap_metadata(head["metadata"], remap)
    # rows keep their meridian slots: a dropped lattice vertex becomes
    # None rather than shifting its neighbours' k index
    head["grid_rows"] = [[remap.get(i) for i in row]
                         for row in head.pop("grid_rows")]
    head["dropped_vertices"] = max(used) + 1 - len(used)
    return head


def _insert_eye_socket(verts, faces, regions, grid, side, side_name,
                       p, origin) -> dict:
    """A hollow S4-READY socket: an ordered aperture rim, an inward
    funnel and a closed back. LB-5 places the eyeball; LB-2 only
    guarantees the cavity, the rim and the reserved frame."""
    centre_phi = side * p["eye_phi"]
    ks = _contiguous_ks(centre_phi, p["eye_phi_half"])
    rows = _row_span(p["eye_t"], p["eye_t_half"])
    cut = _cut_patch(faces, grid, rows, ks)

    patch = [verts[grid[row][k]] for row in rows for k in ks]
    centre = _centroid(patch)
    # the socket axis, built so the two sides are exact mirrors
    axis = _normalize((abs(centre[0]), centre[1] - origin[1], 0.0))
    axis = (side * axis[0], axis[1], 0.0)

    depth = p["eye_socket_depth"]

    def path(point, rim_centre, s):
        shrink = 1.0 - p["eye_socket_shrink"] * s
        inward = depth * s
        return (
            rim_centre[0] + (point[0] - rim_centre[0]) * shrink
            - axis[0] * inward,
            rim_centre[1] + (point[1] - rim_centre[1]) * shrink
            - axis[1] * inward,
            rim_centre[2] + (point[2] - rim_centre[2]) * shrink
            - axis[2] * inward,
        )

    result = cut_and_extrude(verts, faces, cut, path,
                             int(p["eye_socket_rings"]), cap=True,
                             region=REGION_EYE_SOCKET, regions=regions)

    recess = p["eye_rim_recess"]
    for index in result["rim"]:
        x, y, z = verts[index]
        verts[index] = (x - axis[0] * recess, y - axis[1] * recess,
                        z - axis[2] * recess)
        regions[index] = REGION_EYE_RIM

    rim_centre = _centroid([verts[i] for i in result["rim"]])
    return {
        "side": side_name,
        "aperture_rim": list(result["rim"]),
        "aperture_vertex_count": len(result["rim"]),
        "socket_rings": [list(r) for r in result["rings"]],
        "socket_back": result["tip"],
        "rim_centre": [_round6(c) for c in rim_centre],
        "socket_axis": [_round6(c) for c in axis],
        "reserved_eye_radius_m": p["eye_socket_radius"],
        "reserved_eye_centre": [
            _round6(rim_centre[i] - axis[i] * p["eye_socket_radius"])
            for i in range(3)],
        "lid_clearance_m": p["eye_lid_clearance"],
        "socket_depth_m": depth,
        "gaze_frame": {"forward": [_round6(-c) for c in axis],
                       "up": [0.0, 0.0, 1.0]},
        "consumer": "LB-5 / S4 eye integration (no eye geometry in LB-2)",
    }


def _insert_oral_cavity(verts, faces, regions, grid, p, origin) -> dict:
    """A REAL oral cavity (the r8 'bag lesson' carried into the feline
    head) plus the lip substrate the 15 viseme families need."""
    ks = _contiguous_ks(p["mouth_phi"], p["mouth_phi_half"])
    rows = _row_span(p["mouth_t"], p["mouth_t_half"])
    cut = _cut_patch(faces, grid, rows, ks)

    depth = p["mouth_depth"]
    taper = p["mouth_taper"]

    def path(point, rim_centre, s):
        shrink = 1.0 - taper * s
        return (
            rim_centre[0] + (point[0] - rim_centre[0]) * shrink,
            rim_centre[1] + (point[1] - rim_centre[1]) * shrink
            + depth * s,
            rim_centre[2] + (point[2] - rim_centre[2]) * shrink,
        )

    result = cut_and_extrude(verts, faces, cut, path,
                             int(p["mouth_rings"]), cap=True,
                             region=REGION_ORAL, regions=regions)

    recess = p["mouth_lip_recess"]
    for index in result["rim"]:
        x, y, z = verts[index]
        verts[index] = (x, y + recess, z)
        regions[index] = REGION_LIP

    rim_points = [verts[i] for i in result["rim"]]
    return {
        "lip_rim": list(result["rim"]),
        "lip_vertex_count": len(result["rim"]),
        "cavity_rings": [list(r) for r in result["rings"]],
        "cavity_back": result["tip"],
        "cavity_depth_m": depth,
        "corner_left": [_round6(c)
                        for c in max(rim_points, key=lambda v: v[0])],
        "corner_right": [_round6(c)
                         for c in min(rim_points, key=lambda v: v[0])],
        "viseme_substrate": "structural only — a closed cavity, an "
                            "ordered lip rim and left/right corner "
                            "poles; no viseme is authored (LB-7)",
        "consumer": "LB-7 expressions / visemes",
    }


def _insert_ear(verts, faces, regions, grid, side, side_name, p,
                origin) -> dict:
    """A giant upright Sphynx-style ear: the same insert primitive as
    a socket, walked OUTWARD. The concha is a scoop on the forward
    face; pierce anchors are recorded for LB-10 and the auxiliary-bone
    anchor for LB-4. No bones are created here."""
    centre_phi = side * p["ear_phi"]
    ks = _contiguous_ks(centre_phi, p["ear_phi_half"])
    rows = _row_span(p["ear_t"], p["ear_t_half"])
    cut = _cut_patch(faces, grid, rows, ks)

    height = p["ear_height"]
    up = _normalize((side * p["ear_spread"], p["ear_back"], height))
    rings = int(p["ear_rings"])
    width_top = p["ear_width_scale"]
    tip_scale = p["ear_tip_scale"]
    thickness = p["ear_thickness"]
    concha = p["ear_concha_depth"]

    widen_end = p["ear_widen_end"]

    # Half-depth of the ear root, used to normalise the concha so the
    # scoop is a SMOOTH function of position across the whole shell.
    # (1.0.0 branched on `ry < 0`, which put a C0 discontinuity
    # straight down the ear's midline and creased every ear — the
    # crumpling in the review renders, not a shading artefact.)
    patch = [verts[grid[row][k]] for row in rows for k in ks]
    patch_cy = sum(pt[1] for pt in patch) / len(patch)
    depth_span = max(abs(pt[1] - patch_cy) for pt in patch) * thickness
    depth_span = max(depth_span, 1e-6)

    def path(point, rim_centre, s):
        if s <= widen_end:
            scale = 1.0 + (width_top - 1.0) * _smoothstep(0.0, widen_end,
                                                          s)
        else:
            scale = width_top + (tip_scale - width_top) * _smoothstep(
                widen_end, 1.0, s)
        rx = (point[0] - rim_centre[0]) * scale
        ry = (point[1] - rim_centre[1]) * scale * thickness
        rz = (point[2] - rim_centre[2]) * scale
        # The root rim is saddle-shaped (it wraps a curved skull), so
        # scaling it up amplifies the saddle and the shell folds over
        # itself. Flatten the cross-section into the ear's own plane as
        # it rises: an ear is a blade, and by mid-shell it should be
        # one. This is what stops the ears creasing, rather than
        # hiding the fold behind a smaller scale.
        # ...but only PART of the way: flattening all the way makes the
        # two faces of the blade coplanar (dihedral ~180 deg), which
        # shades badly and is fragile. The ear keeps real volume.
        ry *= 1.0 - 0.50 * _smoothstep(0.0, 0.55, s)
        # concha scoop: weighted smoothly by how far forward this point
        # sits on the shell, so it vanishes continuously at the midline
        forward = -ry / depth_span if depth_span > 1e-9 else 0.0
        forward = 0.0 if forward < 0.0 else (1.0 if forward > 1.0
                                             else forward)
        ry += (concha * _smoothstep(0.0, 1.0, forward)
               * _smoothstep(0.0, 0.55, s)
               * (1.0 - _smoothstep(0.55, 1.0, s)))
        return (rim_centre[0] + rx + up[0] * height * s,
                rim_centre[1] + ry + up[1] * height * s,
                rim_centre[2] + rz + up[2] * height * s)

    result = cut_and_extrude(verts, faces, cut, path, rings, cap=True,
                             region=REGION_EAR_OUTER, regions=regions)

    for ring in result["rings"]:
        for index in ring:
            if verts[index][1] < result["centre"][1]:
                regions[index] = REGION_EAR_INNER

    pierce_ring = result["rings"][
        min(int(p["ear_pierce_t"] * rings), rings - 1)]
    anchors = sorted(pierce_ring,
                     key=lambda i: (-abs(verts[i][0]), verts[i][2]))[:3]
    base_centre = _centroid([verts[i] for i in result["rim"]])
    tip_point = verts[result["tip"]]
    return {
        "side": side_name,
        "base_rim": list(result["rim"]),
        "base_vertex_count": len(result["rim"]),
        "shell_rings": [list(r) for r in result["rings"]],
        "tip": result["tip"],
        "tip_point": [_round6(c) for c in tip_point],
        "base_centre": [_round6(c) for c in base_centre],
        "axis": [_round6(c) for c in up],
        "height_m": height,
        "pierce_anchor_vertices": sorted(anchors),
        "aux_bone_anchor": {
            "head": [_round6(c) for c in base_centre],
            "tail": [_round6(c) for c in tip_point],
            "note": "RESERVED for LB-4 auxiliary ear bones; the frozen "
                    "54-core skeleton contract is untouched and this "
                    "head binds rigidly to Head in LB-2",
        },
        "consumer": "LB-4 auxiliary rigging / LB-10 ear jewellery",
    }
