"""Three regions of one design, so they get ONE set of seams.

NOT `factory/components/interfaces.py`, which is the twelve-component
SEAM REGISTRY -- who claims a join, who owns it, who protects it. This is
the WHOLE-CHARACTER contract: the measured geometry of those joins, and
the surface allocations the authored regions share.

TWO CONTRACTS, AND THE SPLIT IS THE WHOLE DESIGN. A single contract
demanding UV occupancy and texel density before any surface exists is
unsatisfiable, and the only way to make it pass would be to write numbers
nobody measured -- the exact self-report this module exists to refuse. So:

  PRE-AUTHORING GEOMETRY. The shared frame, the three ordered interface
  loops, the eye and mouth landmarks, the region partition, the triangle
  targets and the protected reserve. It binds from the APPROVED GLB plus
  the old candidate's rig anchors, before any Phase 2 surface exists, and
  T4-T6 may not start until it PASSES.

  POST-AUTHORING SURFACE. Actual UV-zone occupancy, measured texel
  density, material-zone occupancy, island placement and the bake
  interfaces. It binds AFTER T4-T6 have produced surfaces and BEFORE T7
  bakes, because every one of its numbers is a measurement OF an authored
  surface.

The head, the hands and the body are internal regions of one character.
If each invents its own connecting loops, its own atlas space and its own
share of the budget, the assembly stage is where that is discovered --
which is exactly how the component-replacement lineage failed, one
station window at a time.

A LOOP IS AN ORDERED CLOSED CURVE, not a slab of vertices near a plane.
The first version of this contract accepted "rings" that were bands: 247
vertices for a wrist, a 238 mm circumference against a 63 mm p90 radius,
15 mm of radial spread at the neck. Those numbers cannot define a seam,
because two regions cannot stitch to a cloud. What binds now is the
ordered intersection curve of the approved surface with an anatomically
anchored plane, resampled to a planned vertex count, and BOTH regions
must consume the identical ordered loop and the identical digest.

No `bpy`, no avatar name, no I/O.
"""
from __future__ import annotations

import hashlib
import json

from factory.qa import measuredfacts

SCHEMA = "af-whole-character-interface/2"
PRE_SCHEMA = "af-pre-authoring-geometry-contract/1"
POST_SCHEMA = "af-post-authoring-surface-contract/1"

#: PRE-AUTHORING. Everything T4-T6 need before they cut a single face.
#: The wrists are two keys because that is Gary's item, not a
#: subdivision of it: the hands are not a mirror pair, and one
#: measurement reused for both sides would rebuild the defect that put a
#: substituted 49.34 mm Left thumb onto the Right.
PRE_AUTHORING_INTERFACES = (
    "frame",                  # shared coordinate frame
    "neck",                   # ordered neck interface loop
    "wrist-left",             # ordered Left wrist interface loop
    "wrist-right",            # ordered Right wrist interface loop
    "eye-recess",             # eye-recess / eyelid landmarks
    "oral-cavity",            # mouth / oral-cavity partition
    "region-ownership",       # which region owns which loop
    "triangle-targets",       # regional targets + protected reserve
)

#: POST-AUTHORING. Every one of these is a measurement OF an authored
#: surface, so none of them can exist before T4-T6.
POST_AUTHORING_INTERFACES = (
    "uv-zones",               # actual occupancy, not a planned rectangle
    "texel-density",          # measured px/m, not a target
    "material-zones",         # actual occupancy
    "island-placement",       # where each island landed, and its margin
    "bake-interfaces",        # cage, ray direction and source pairing
)

#: The pre-authoring interfaces that are a measured loop or landmark set
#: and must carry an envelope. `region-ownership` and `triangle-targets`
#: are allocations over those measurements, not themselves one number.
MEASURED_INTERFACES = ("frame", "neck", "wrist-left", "wrist-right",
                       "eye-recess", "oral-cavity")

#: The three interfaces that must be ORDERED CLOSED CURVES.
LOOP_INTERFACES = ("neck", "wrist-left", "wrist-right")

#: What an ordered loop must carry. Every one of these is something a
#: slab of vertices cannot supply.
LOOP_FIELDS = ("ordered_points_m", "vertex_count", "centroid_m", "normal",
               "perimeter_mm", "planarity_error_mm", "source_triangles",
               "digest", "closed", "self_intersecting")

#: A seam is planar by construction -- it is a plane section. This bounds
#: the numerical error of the intersection, not a modelling choice.
MAX_PLANARITY_ERROR_MM = 0.5

#: A face is soft next to a crisp boot when the densities diverge. Two is
#: generous and still catches the case that matters.
MAX_DENSITY_RATIO = 2.0

#: Unity + lilToon, from contracts/components/lord-z/assembly.json.
MAX_MATERIAL_ZONES = 4

#: Ratified ceiling, the regional allocation, and the reserve no
#: authoring task may spend.
CEILING = 70000
REGIONAL_TOTAL = 68495
RESERVE = 1505


class InterfaceError(ValueError):
    """Nothing is authored against a contract that does not bind."""


# --- the ordered loop ----------------------------------------------------

def loop_digest(ordered_points) -> str:
    """The digest BOTH adjacent regions must consume.

    Over the ordered coordinates, rounded, in order. Order is part of the
    identity: the same points in a different winding are a different
    seam, and two regions stitching to differently-wound copies of "the
    same" loop is a join that looks fine until it is skinned.
    """
    payload = [[round(float(v), 9) for v in point] for point in ordered_points]
    canonical = json.dumps(payload, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def loop_refusals(name, block) -> list:
    """Every reason this is not an ordered closed seam curve, or []."""
    problems = []
    loop = (block or {}).get("loop")
    if not isinstance(loop, dict):
        problems.append(
            f"{name}: no ordered loop. A seam is an ordered closed curve, "
            f"not a slab of vertices near a plane; two regions cannot "
            f"stitch to a cloud")
        return problems

    missing = [f for f in LOOP_FIELDS if f not in loop]
    if missing:
        problems.append(f"{name}: the loop is missing {missing}")
        return problems

    points = loop["ordered_points_m"]
    if not isinstance(points, list) or len(points) < 8:
        problems.append(f"{name}: {len(points or [])} ordered points is not "
                        f"a loop")
        return problems
    if int(loop["vertex_count"]) != len(points):
        problems.append(
            f"{name}: vertex_count {loop['vertex_count']} does not match "
            f"{len(points)} ordered points")
    if not loop.get("closed"):
        problems.append(f"{name}: the curve is not closed; a discontinuous "
                        f"seam has no inside")
    if loop.get("self_intersecting"):
        problems.append(f"{name}: the curve self-intersects")
    if float(loop["planarity_error_mm"]) > MAX_PLANARITY_ERROR_MM:
        problems.append(
            f"{name}: planarity error {loop['planarity_error_mm']} mm above "
            f"{MAX_PLANARITY_ERROR_MM} mm; a plane section that is not "
            f"planar is not a plane section")
    if not loop.get("source_triangles"):
        problems.append(f"{name}: no source triangle lineage; a loop whose "
                        f"provenance is unrecorded cannot be re-derived")
    actual = loop_digest(points)
    if loop["digest"] != actual:
        problems.append(
            f"{name}: the declared digest {str(loop['digest'])[:12]} is not "
            f"the digest of the ordered points ({actual[:12]})")
    if float(loop["perimeter_mm"]) <= 0:
        problems.append(f"{name}: perimeter {loop['perimeter_mm']} mm")
    return problems


def _consumers_refusals(name, block) -> list:
    """Both adjacent regions consume the IDENTICAL ordered loop."""
    problems = []
    loop = (block or {}).get("loop") or {}
    consumers = (block or {}).get("consumed_by")
    if not isinstance(consumers, dict) or len(consumers) < 2:
        return [f"{name}: fewer than two regions declare that they consume "
                f"this loop; a seam with one side is how a failed join "
                f"hides"]
    for region, row in sorted(consumers.items()):
        if not isinstance(row, dict):
            problems.append(f"{name}: {region} declares no consumption row")
            continue
        if row.get("digest") != loop.get("digest"):
            problems.append(
                f"{name}: {region} consumes digest "
                f"{str(row.get('digest'))[:12]}, and the loop is "
                f"{str(loop.get('digest'))[:12]}; the two sides are "
                f"stitching to different curves")
        if int(row.get("vertex_count") or 0) != int(
                loop.get("vertex_count") or -1):
            problems.append(
                f"{name}: {region} consumes {row.get('vertex_count')} "
                f"vertices and the loop has {loop.get('vertex_count')}")
    return problems


def _envelope_refusals(name, block, *, repo_root, operation_id,
                       candidate_sha256) -> list:
    env = (block or {}).get("measurement")
    if not isinstance(env, dict):
        return [f"{name!r} has no measurement envelope; a self-reported "
                f"number is not a measurement"]
    if repo_root is not None:
        return [f"{name!r}: {why}" for why in measuredfacts.verify(
            env, repo_root=repo_root, operation_id=operation_id,
            candidate_sha256=candidate_sha256)]
    missing = [f for f in measuredfacts.REQUIRED_BINDING if not env.get(f)]
    return [f"{name!r}: the envelope is missing {missing}"] if missing else []


# --- PRE-AUTHORING GEOMETRY ---------------------------------------------

def pre_authoring_refusals(contract, *, repo_root=None, operation_id=None,
                           candidate_sha256=None) -> list:
    """Every reason T4-T6 may not start, or [].

    This is the gate. It reads only what exists before any Phase 2
    surface does, and it PASSES or geometry does not begin.
    """
    if not isinstance(contract, dict) or contract.get("schema") != PRE_SCHEMA:
        return [f"this is not a pre-authoring geometry contract; expected "
                f"{PRE_SCHEMA}"]

    interfaces = contract.get("interfaces")
    if not isinstance(interfaces, dict):
        return ["the contract carries no interfaces"]

    problems = []
    for name in PRE_AUTHORING_INTERFACES:
        if not isinstance(interfaces.get(name), dict):
            problems.append(
                f"{name!r} is missing; nothing is authored until all "
                f"{len(PRE_AUTHORING_INTERFACES)} pre-authoring interfaces "
                f"bind")
    if problems:
        return problems

    for name in MEASURED_INTERFACES:
        problems.extend(_envelope_refusals(
            name, interfaces[name], repo_root=repo_root,
            operation_id=operation_id, candidate_sha256=candidate_sha256))

    # the three ordered seam curves
    for name in LOOP_INTERFACES:
        problems.extend(loop_refusals(name, interfaces[name]))
        problems.extend(_consumers_refusals(name, interfaces[name]))

    # the two wrists are two measurements
    left, right = interfaces["wrist-left"], interfaces["wrist-right"]
    ldig = (left.get("loop") or {}).get("digest")
    rdig = (right.get("loop") or {}).get("digest")
    if ldig and ldig == rdig:
        problems.append(
            "wrist-left and wrist-right are the same ordered loop; the two "
            "hands are not a mirror pair (Middle differs 4.40 mm, Thumb "
            "2.55 mm) and neither are their seams")
    lrec = (left.get("measurement") or {}).get("receipt_sha256")
    rrec = (right.get("measurement") or {}).get("receipt_sha256")
    if lrec and lrec == rrec:
        problems.append(
            "wrist-left and wrist-right cite one receipt; a mirror is not a "
            "second measurement")

    # the appearance authority owns the cross-sectional shape
    for name in LOOP_INTERFACES:
        source = (interfaces[name].get("loop") or {}).get("shape_source")
        if source != "approved_glb":
            problems.append(
                f"{name}: the cross-sectional shape came from "
                f"{source!r}. The approved GLB owns visible cross-section; "
                f"the old candidate supplies bone anchors and functional "
                f"measurements only, and its rejected wrist and neck "
                f"surface may not become the new shape authority")

    problems.extend(_ownership_refusals(interfaces["region-ownership"]))
    problems.extend(_target_refusals(interfaces["triangle-targets"]))
    return problems


def _ownership_refusals(block) -> list:
    problems = []
    ownership = (block or {}).get("regions")
    if not isinstance(ownership, dict) or not ownership:
        return ["region-ownership names no regions"]
    seen = {}
    for region, loops in sorted(ownership.items()):
        if not loops:
            problems.append(f"region {region!r} owns nothing; a region with "
                            f"no faces is not a region")
        for loop in loops or ():
            if loop in seen:
                problems.append(
                    f"{loop!r} is owned twice, by {seen[loop]!r} and "
                    f"{region!r}; ownership is a partition")
            else:
                seen[loop] = region
    for loop in sorted(set((block or {}).get("loops") or ()) - set(seen)):
        problems.append(f"{loop!r} is unowned; every boundary loop belongs "
                        f"to exactly one region")
    return problems


def _target_refusals(block) -> list:
    problems = []
    targets = (block or {}).get("regions")
    reserve = (block or {}).get("reserve")
    if not isinstance(targets, dict) or not targets:
        return ["triangle-targets names no regions"]
    total = sum(int(v) for v in targets.values())
    if total != REGIONAL_TOTAL:
        problems.append(
            f"the regional targets total {total}, not {REGIONAL_TOTAL}; the "
            f"difference is the reserve and no authoring task spends it")
    if int(reserve or 0) != RESERVE:
        problems.append(f"the reserve is {reserve!r}, not {RESERVE}")
    if total + int(reserve or 0) > CEILING:
        problems.append(
            f"{total} + {reserve} exceeds the ratified ceiling {CEILING}")
    return problems


# --- POST-AUTHORING SURFACE ---------------------------------------------

def post_authoring_refusals(contract, *, repo_root=None, operation_id=None,
                            candidate_sha256=None) -> list:
    """Every reason T7 may not bake, or [].

    Every number here is a MEASUREMENT OF AN AUTHORED SURFACE. None of it
    can exist before T4-T6, and none of it may be supplied as a plan.
    """
    if not isinstance(contract, dict) or contract.get("schema") != POST_SCHEMA:
        return [f"this is not a post-authoring surface contract; expected "
                f"{POST_SCHEMA}"]
    interfaces = contract.get("interfaces")
    if not isinstance(interfaces, dict):
        return ["the contract carries no interfaces"]

    problems = []
    for name in POST_AUTHORING_INTERFACES:
        if not isinstance(interfaces.get(name), dict):
            problems.append(f"{name!r} is missing")
    if problems:
        return problems

    for name in POST_AUTHORING_INTERFACES:
        problems.extend(_envelope_refusals(
            name, interfaces[name], repo_root=repo_root,
            operation_id=operation_id, candidate_sha256=candidate_sha256))
        if interfaces[name].get("measured_from") != "authored_surface":
            problems.append(
                f"{name!r}: measured_from is "
                f"{interfaces[name].get('measured_from')!r}. Every number "
                f"here is a measurement of a surface that exists; a plan is "
                f"not a measurement")

    problems.extend(_uv_refusals(interfaces["uv-zones"]))
    problems.extend(_density_refusals(interfaces["texel-density"]))

    material = interfaces["material-zones"].get("zones")
    if not isinstance(material, dict) or not material:
        problems.append("material-zones names no zones")
    elif len(material) > MAX_MATERIAL_ZONES:
        problems.append(f"{len(material)} material zones; Unity and lilToon "
                        f"are budgeted {MAX_MATERIAL_ZONES}")

    islands = interfaces["island-placement"].get("islands")
    if not isinstance(islands, list) or not islands:
        problems.append("island-placement names no islands")
    else:
        for island in islands:
            if float(island.get("margin_px") or 0) <= 0:
                problems.append(
                    f"island {island.get('id')!r} has no margin; a packed "
                    f"island with no dilation bleeds at every seam")

    cages = interfaces["bake-interfaces"].get("cages")
    if not isinstance(cages, dict) or not cages:
        problems.append("bake-interfaces names no cages")
    else:
        for region, cage in sorted(cages.items()):
            if not cage.get("starts_outside_source"):
                problems.append(
                    f"bake cage for {region!r} does not start outside the "
                    f"source; a cage inside the surface misses it")
    return problems


def _uv_refusals(block) -> list:
    problems = []
    zones = (block or {}).get("zones")
    if not isinstance(zones, dict) or not zones:
        return ["uv-zones names no zones"]
    names = sorted(zones)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            try:
                clash = _overlap(zones[a], zones[b])
            except (KeyError, TypeError, ValueError):
                problems.append(f"uv zone {a!r} or {b!r} has no page/rect")
                continue
            if clash:
                problems.append(
                    f"uv zones {a!r} and {b!r} overlap; two regions cannot "
                    f"pack into the same texels")
    return problems


def _density_refusals(block) -> list:
    density = (block or {}).get("px_per_m")
    if not isinstance(density, dict) or not density:
        return ["texel-density names no regions"]
    values = {k: float(v) for k, v in density.items() if float(v) > 0}
    if not values:
        return ["texel-density measured nothing above zero"]
    lo, hi = min(values.values()), max(values.values())
    if hi / lo > MAX_DENSITY_RATIO:
        return [f"texel density spans {lo:.1f} px/m "
                f"({min(values, key=values.get)}) to {hi:.1f} px/m "
                f"({max(values, key=values.get)}), a ratio of {hi / lo:.2f} "
                f"above {MAX_DENSITY_RATIO}; a soft face beside a crisp "
                f"boot is a measurable defect here, not a surprise on "
                f"Gary's screen"]
    return []


def _overlap(a, b) -> bool:
    if a.get("page") != b.get("page"):
        return False
    ax0, ay0, ax1, ay1 = [float(v) for v in a["rect"]]
    bx0, by0, bx1, by1 = [float(v) for v in b["rect"]]
    return ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1


def require_pre_authoring(contract, **kwargs) -> dict:
    problems = pre_authoring_refusals(contract, **kwargs)
    if problems:
        raise InterfaceError("; ".join(problems))
    return contract


def require_post_authoring(contract, **kwargs) -> dict:
    problems = post_authoring_refusals(contract, **kwargs)
    if problems:
        raise InterfaceError("; ".join(problems))
    return contract
