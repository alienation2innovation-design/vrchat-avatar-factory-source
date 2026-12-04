"""Canonical region connectors: the body defines the interface.

Gary's factory direction, 2026-09-09.

    BODY -> EXTRACT CANONICAL CONNECTOR -> ADAPT REPLACEMENT TO CONNECTOR
    -> VERIFY EXACT MATCH -> ASSEMBLE -> VERIFY DEFORMATION

WHY THIS REPLACES WHAT CAME BEFORE. The factory used to cut the body and
the replacement part INDEPENDENTLY and then try to make two unrelated
openings fit. That is not a hard problem, it is an ill-posed one: the
arm's opening had 61 vertices and the hand's had 1,533, nothing paired
vertex to vertex, and `bridge_edge_loops` answered by fanning slivers
across the mismatch -- 1,081 true non-manifold edges. Decimating the
hand until the counts were closer made the topology better and the
SHAPE worse: at the ratio that brought the rings within 5x, the
approved surface moved 5.392 mm.

Both of those are the same mistake. A seam produced by SAMPLING two
surfaces separately is a coincidence that has to be repaired. A seam
produced by COPYING one authoritative loop onto the other side is an
identity that needs no repair at all.

So the body-side connector is authoritative. The replacement terminates
in an exact derived copy of it, vertex i to vertex i, and anything else
refuses BEFORE a candidate is written.

WHAT `winding` MEANS HERE, because it is the field most likely to be
read backwards. Both sides store the SAME ordered coordinates -- that is
what makes vertex i coincide with vertex i. What must be COMPLEMENTARY
is whether each side's outward-facing surface runs WITH that stored
order or against it: the arm's distal opening and the hand's proximal
opening face opposite ways along the limb axis. Storing the part's loop
in reversed ORDER instead would place vertex i against vertex n-i and
twist the seam by half a turn -- which passes a count check, passes a
circumference check, and shears the whole wrist.

The three gates, in the order a caller meets them:

    refusals(connector)            -- this artifact is well formed
    pair_refusals(body, part)      -- these two actually correspond
    assembly_refusals(measured)    -- what came out is one solid

Each returns EVERY reason at once. An empty list is the only thing that
authorises the next step: there is no severity field and no warning
tier, for the same reason `factory.attach.contract` has none.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCHEMA_VERSION = "af-region-connector-1"

#: Digest quantisation. Two processes that agree to 1e-6 of a metre --
#: a thousandth of a millimetre -- are the same connector, and without
#: this a digest changes because one machine's last float bit differs.
QUANTUM = 1e-6

#: Sides whose bone names must carry a matching prefix. `centre` is
#: exempt: a tail root or a neck has no handedness to disagree with.
SIDE_PREFIX = {"left": "left", "right": "right"}

#: Regions whose ROLL about the limb axis is fixed by the body's own
#: palm normal, and on this body by nothing else.
#:
#: WHY THIS LIST AND NOT EVERY REGION. `palm_normal` is a HAND
#: instrument -- the whole-hand PCA minor axis of the vertices distal
#: of the child bone's head, signed palmar by claw curl. A neck, an
#: ankle or a shoulder has no palm, so demanding the field there would
#: refuse connectors for a measurement that does not exist. Those
#: regions still need a roll reference and do not have one declared;
#: that is an open contract question and it is not answered by
#: pretending this field covers it.
PALM_NORMAL_REGIONS = ("wrist", "hand")

#: The exact paths inside `frame.anatomy.palm_normal` the assembler
#: dereferences. `blender_scripts/authoring/connector/assemble_region.py`
#: reads `palm_body_rec["thumb_split"]["direction_world"]` without a
#: guard, so a record that carries `direction_world` but no
#: `thumb_split` passes a presence check and raises a KeyError in the
#: writer instead.
PALM_NORMAL_REQUIRED = (("direction_world",),
                        ("band_deg",),
                        ("thumb_split", "direction_world"))

#: UNRATIFIED PROPOSAL (NOT a Gary ruling), M4 item 3. TWO AUTHORITIES, NEVER ONE "BODY".
#:
#: `source_body` was one field doing two jobs, and the ambiguity is what
#: let a connector derived from `c15_solved.blend` be considered for a
#: part derived from the Meshy master. They are different questions:
#:
#:   source_shape_authority -- the immutable Meshy master. Where the
#:                             SHAPE comes from.
#:   receiving_geometry     -- the exact final Showcase candidate. What
#:                             the part is actually attached TO.
#:
#: Both are bound by hash on every receipt, and each interface says
#: which of the two supplied it. A connector that names only a "body"
#: has not answered either question.
AUTHORITIES = ("source_shape_authority", "receiving_geometry")

#: The legacy field the ruling bans. Kept as a NAME so the refusal can
#: say what is wrong rather than merely that something is missing.
AMBIGUOUS_BODY_FIELD = "source_body"

#: UNRATIFIED PROPOSAL (NOT a Gary ruling), M4 item 5. THE SHOULDER GETS ITS OWN FRAME, AND IT IS NOT
#: THE HAND'S.
#:
#: `palm_normal` is a hand instrument -- the whole-hand PCA minor axis
#: of the vertices distal of the child bone's head, signed palmar by
#: claw curl. A shoulder has no palm, and reusing the field would be
#: the `flood_fill_ok: false / substituted: true` failure again: a
#: landmark that cannot be measured borrowing one that can.
#:
#: So a shoulder connector declares three independently measured
#: things, and each names the geometry it was measured on:
#:
#:   arm_axis          -- the source arm axis, measured on the Meshy
#:                        master, NOT inherited from the rig's bone
#:   humeral_station   -- where along that axis the interface sits
#:   dorsal_reference  -- a stable dorsal/up landmark, which is what
#:                        fixes the roll the axis alone leaves free
SHOULDER_REGIONS = ("shoulder", "arm-proximal")

#: Each shoulder-frame member and the subkeys that make it a
#: MEASUREMENT rather than an assertion: a direction, the instrument
#: that produced it, and the authority it was measured on.
SHOULDER_FRAME_REQUIRED = {
    "arm_axis": ("direction_world", "instrument", "measured_on"),
    "humeral_station": ("station_m", "bone", "instrument"),
    "dorsal_reference": ("direction_world", "instrument", "measured_on",
                         "landmark"),
}

#: The minimum vertex count `schema/af-region-connector-1.schema.json`
#: puts on `palm_normal.vertices`. Repeated here because the gate must
#: hold it too: a transcribed palm normal has no vertex count of its
#: own, and ruling 4 forbids inferring one from an obsolete connector.
PALM_NORMAL_MIN_VERTICES = 50


def _quantise(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value / QUANTUM) * QUANTUM if math.isfinite(value) else 0.0
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return {k: _quantise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_quantise(v) for v in value]
    return value


def content_digest(connector):
    """The connector's identity, insertion-order-blind and float-stable.

    `content_digest` itself is excluded, and every number is quantised
    first. A digest that changed with dict insertion order once let two
    processes match a frozen weight digest bit for bit while skinning a
    vertex a femtometre apart; `sort_keys` closes that, and the quantum
    closes the float-noise half of it.
    """
    body = {k: v for k, v in connector.items() if k != "content_digest"}
    payload = json.dumps(_quantise(body), sort_keys=True,
                         separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------
# small vector helpers. numpy is not imported here on purpose: this
# module is the gate, and the gate must import in a bare interpreter.
# --------------------------------------------------------------------

def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _angle_deg(a, b):
    na, nb = _norm(a), _norm(b)
    if na == 0.0 or nb == 0.0:
        return 180.0
    cos = max(-1.0, min(1.0, _dot(a, b) / (na * nb)))
    return math.degrees(math.acos(cos))


def shoulder_frame_refusals(connector):
    """Ruling 5: a shoulder declares its own frame, measured per side.

    Separate from `refusals()`'s body so the ruling reads as one thing,
    and CALLED from it so nobody has to remember to.
    """
    out = []
    frame = connector.get("frame") or {}
    anatomy = frame.get("anatomy") or {}

    # THE HAND INSTRUMENT MAY NOT BE BORROWED.
    if anatomy.get("palm_normal") is not None:
        out.append(
            "a shoulder connector carries frame.anatomy.palm_normal: the "
            "palm normal is a HAND instrument and a shoulder has no "
            "palm. Reusing it is the borrowed-landmark failure this "
            "campaign already shipped once")

    shoulder = anatomy.get("shoulder_frame")
    if not isinstance(shoulder, dict) or not shoulder:
        out.append(
            "frame.anatomy.shoulder_frame is absent: the roll about the "
            "arm axis is undetermined without it, and no shoulder "
            "connector may be produced until the frame is declared and "
            "measured (UNRATIFIED M4 item 5)")
        return out

    for member, keys in sorted(SHOULDER_FRAME_REQUIRED.items()):
        block = shoulder.get(member)
        if not isinstance(block, dict) or not block:
            out.append("frame.anatomy.shoulder_frame.%s is absent" % member)
            continue
        for key in keys:
            value = block.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                out.append("frame.anatomy.shoulder_frame.%s.%s is %r: an "
                           "unmeasured frame member is not a measured one"
                           % (member, key, value))
        measured_on = block.get("measured_on")
        if measured_on is not None and measured_on not in AUTHORITIES:
            out.append("frame.anatomy.shoulder_frame.%s.measured_on is "
                       "%r, not one of %s: a measurement must name the "
                       "geometry it was taken on"
                       % (member, measured_on, " / ".join(AUTHORITIES)))

    # LEFT AND RIGHT ARE MEASURED INDEPENDENTLY. The right hand's thumb
    # was once a MIRRORED COPY of a left thumb that had itself been
    # substituted, and nothing refused it. A side that was mirrored from
    # the other has not been measured.
    if shoulder.get("side_measured_independently") is not True:
        out.append(
            "frame.anatomy.shoulder_frame.side_measured_independently is "
            "not True: Left and Right are measured separately, because a "
            "mirrored copy passes every symmetry check it is compared "
            "against and measures nothing")
    if shoulder.get("mirrored_from"):
        out.append(
            "frame.anatomy.shoulder_frame declares mirrored_from %r: a "
            "reflected frame is not an independent measurement"
            % (shoulder.get("mirrored_from"),))
    return out


def _is_sha256(value):
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdef" for c in value.lower())


def authority_refusals(connector):
    """Ruling 3: both authorities bound by hash, each interface attributed.

    Separated from the rest of `refusals()` so the ruling can be read,
    tested and cited as one thing. It is CALLED from `refusals()`; it is
    not an optional extra check somebody has to remember.
    """
    out = []
    if not isinstance(connector, dict):
        return ["the connector is not an object"]

    for name in AUTHORITIES:
        block = connector.get(name)
        if not isinstance(block, dict) or not block:
            out.append(
                "%s is absent: a receipt must bind BOTH the immutable "
                "Meshy master (the shape authority) and the exact final "
                "Showcase candidate (the receiving geometry). Naming one "
                "'body' is how a c15_solved-derived interface was "
                "considered for a Meshy-derived part" % name)
            continue
        if not str(block.get("path", "")).strip():
            out.append("%s.path is empty: a hash with no file behind it "
                       "cannot be re-verified" % name)
        if not _is_sha256(block.get("sha256")):
            out.append("%s.sha256 is %r, not a 64-hex digest: the "
                       "authority is not bound" % (name, block.get("sha256")))

    # WHICH GEOMETRY SUPPLIED THIS INTERFACE. Binding two hashes and
    # then not saying which one the seam came from leaves exactly the
    # ambiguity the ruling removes.
    supplied = (connector.get("seam_loop") or {}).get("supplied_by")
    if supplied not in AUTHORITIES:
        out.append(
            "seam_loop.supplied_by is %r, not one of %s: the receipt "
            "binds two authorities and must say which one this interface "
            "was taken from" % (supplied, " / ".join(AUTHORITIES)))

    # THE BANNED DESIGNATION, named rather than merely missed.
    if (AMBIGUOUS_BODY_FIELD in connector
            and not all(isinstance(connector.get(n), dict)
                        for n in AUTHORITIES)):
        out.append(
            "the connector carries the ambiguous %r designation and not "
            "the two authorities. `body` was one field doing two jobs -- "
            "where the shape came from and what it attaches to -- and "
            "the two are different questions"
            % AMBIGUOUS_BODY_FIELD)
    return out


def _is_count(value):
    """A non-negative integer, and `True` is not one.

    `bool` subclasses `int`, so `isinstance(True, int)` is True and a
    proof carrying `self_intersections: true` would have been read as
    the count 1 -- or `false` as a clean 0.
    """
    return (isinstance(value, int) and not isinstance(value, bool)
            and value >= 0)


def polyline_length_mm(points):
    """Closed-loop circumference in millimetres, from metres."""
    total = 0.0
    for i, point in enumerate(points):
        total += _norm(_sub(points[(i + 1) % len(points)], point))
    return total * 1000.0


# --------------------------------------------------------------------
# gate 1: the artifact is well formed
# --------------------------------------------------------------------

def refusals(connector, repo_root=None):
    """Every reason this connector may not be used, in one pass."""
    out = []
    if not isinstance(connector, dict):
        return ["the connector is not an object"]

    if connector.get("schema_version") != SCHEMA_VERSION:
        out.append("schema_version is %r, not %r"
                   % (connector.get("schema_version"), SCHEMA_VERSION))

    loop = connector.get("seam_loop") or {}
    count = loop.get("vertex_count")
    if not isinstance(count, int) or count < 3:
        out.append("seam_loop.vertex_count %r is not a loop" % (count,))
        count = None

    # EVERY per-vertex array is the same length as the count it claims.
    # A connector whose normals array is short by one still assembles
    # and shades wrong at exactly one vertex.
    if count is not None:
        for field in ("local_coordinates", "world_coordinates", "normals",
                      "tangents", "uvs", "weights"):
            rows = loop.get(field)
            if rows is None:
                continue
            if len(rows) != count:
                out.append("seam_loop.%s has %d rows against a declared "
                           "vertex_count of %d" % (field, len(rows), count))

    frame = connector.get("frame") or {}
    axes = [frame.get(k) for k in ("normal", "tangent_u", "tangent_v")]
    if all(isinstance(a, list) and len(a) == 3 for a in axes):
        normal, u, v = axes
        for name, axis in (("normal", normal), ("tangent_u", u),
                           ("tangent_v", v)):
            if abs(_norm(axis) - 1.0) > 1e-4:
                out.append("frame.%s is not unit length (%.6f)"
                           % (name, _norm(axis)))
        for a_name, a, b_name, b in (("normal", normal, "tangent_u", u),
                                     ("normal", normal, "tangent_v", v),
                                     ("tangent_u", u, "tangent_v", v)):
            if abs(_dot(a, b)) > 1e-4:
                out.append("frame.%s and frame.%s are not perpendicular "
                           "(dot %.6f)" % (a_name, b_name, _dot(a, b)))
        # THE FRAME IS RIGHT-HANDED. u x v must run with the normal, not
        # against it -- a left-handed frame silently mirrors every local
        # coordinate, and this campaign has already lost 137.6 mm on the
        # right hand to exactly one flipped basis vector.
        if _dot(_cross(u, v), normal) < 0.0:
            out.append("frame is LEFT-handed: tangent_u x tangent_v runs "
                       "against the normal, which mirrors every local "
                       "coordinate derived from it")
    else:
        out.append("frame is missing a normal/tangent_u/tangent_v triple")

    rel = frame.get("bone_relative") or {}
    axis = rel.get("axis")
    if (isinstance(axis, list) and len(axis) == 3
            and isinstance(axes[0], list) and len(axes[0]) == 3):
        if _dot(axis, axes[0]) <= 0.0:
            out.append("frame.normal points against bone_relative.axis; "
                       "the connector normal is defined as +distal")

    # THE ROLL REFERENCE, WHICH THIS GATE USED TO LET THROUGH.
    #
    # Matching the limb axis alone determines the rotation only up to a
    # spin ABOUT that axis: the palm can face anywhere while the seam is
    # exact, the shell is one, and nothing above objects. The body
    # declares where its own palm faces in `frame.anatomy.palm_normal`,
    # and `assemble_region.py` hard-refuses without it -- "there is no
    # fallback." `extract_connector.py` states the same rule from the
    # producing end: "A hand whose palm normal cannot be measured
    # REFUSES here; nothing downstream is handed a default."
    #
    # Both ends required it and this gate did not, so the two H4 wrist
    # connectors -- which predate the palm-normal iteration and carry
    # only `anatomy = {middle, thumb, why}` -- returned `refusals() ==
    # []` while being unusable by the only writer that consumes them.
    # A gate that blesses what its consumer refuses is not a second
    # opinion; the registry's `what_extracted_means` is literally
    # "passes factory.connector.canonical.refusals()", so the empty list
    # was promoting them to EXTRACTED.
    if connector.get("region") in PALM_NORMAL_REGIONS:
        palm = (frame.get("anatomy") or {}).get("palm_normal")
        if not isinstance(palm, dict) or not palm:
            out.append(
                "frame.anatomy.palm_normal is absent: the roll about the "
                "limb axis is then undetermined, and the assembler "
                "refuses this connector outright because the thumb bone "
                "is not a roll reference on this body and there is no "
                "fallback. Re-extract it with the palm-normal extractor")
        else:
            for path in PALM_NORMAL_REQUIRED:
                node = palm
                for key in path:
                    node = node.get(key) if isinstance(node, dict) else None
                    if node is None:
                        break
                if node is None:
                    out.append(
                        "frame.anatomy.palm_normal.%s is absent: the "
                        "assembler dereferences it unguarded, so a "
                        "partial palm_normal raises in the writer rather "
                        "than refusing here" % ".".join(path))

            # RULING 4: MEASURED, NEVER INFERRED FROM AN OBSOLETE
            # CONNECTOR. A palm normal is derived from the approved
            # five-digit hand anatomy and the EXACT receiving wrist. A
            # transcribed one has no vertex count and no instrument of
            # its own, and this campaign has already fabricated a 49.34
            # mm thumb by borrowing from neighbouring digits when a
            # landmark could not be extracted. A landmark that cannot be
            # measured must RAISE; it may never borrow.
            if not str(palm.get("instrument", "")).strip():
                out.append(
                    "frame.anatomy.palm_normal.instrument is empty: a "
                    "roll reference with no named instrument cannot be "
                    "shown to have been measured rather than copied")
            vertices = palm.get("vertices")
            if not _is_count(vertices) or vertices < PALM_NORMAL_MIN_VERTICES:
                out.append(
                    "frame.anatomy.palm_normal.vertices is %r, under the "
                    "%d the instrument needs: a palm normal transcribed "
                    "from another connector has no vertex count of its "
                    "own, and inferring one from an obsolete connector "
                    "is refused"
                    % (vertices, PALM_NORMAL_MIN_VERTICES))
            # A `derived_from_connector_id` refusal was here. Removed:
            # the approved schema puts `additionalProperties: false` on
            # `palm_normal`, so a schema-valid record cannot carry that
            # key and the check could never fire -- and it was added on
            # unratified instructions. The two checks above survive
            # because the APPROVED schema already requires `instrument`
            # (minLength 1) and `vertices` (minimum 50); enforcing them
            # here makes the gate agree with a contract that already
            # exists rather than inventing one.

    # THE SHOULDER'S OWN FRAME -- NOT WIRED IN.
    #
    # `shoulder_frame_refusals` below is PROPOSED_NOT_APPROVED. It was
    # briefly called from here on the strength of instructions that were
    # never issued by Gary (see
    # `quarantine/unauthorized-m4-2026-09-16/INCIDENT.md`), and the
    # contract it validates against was never ratified. A gate may not
    # enforce a requirement no approved contract defines, so the call is
    # removed and the function is kept as a reviewable proposal.
    #
    # This costs nothing today: no shoulder connector exists at any
    # status, so nothing is being let through that was previously
    # refused.

    # SIDE AND BONE NAMES DESCRIBE ONE FACT. A connector labelled left
    # whose bones are the right arm's attaches a mirrored part and
    # passes every geometric check that follows.
    side = connector.get("side")
    bones = connector.get("bones") or {}
    want = SIDE_PREFIX.get(side)
    if want:
        for role in ("parent", "child"):
            name = str(bones.get(role, ""))
            if not name.lower().startswith(want):
                out.append("side is %r but bones.%s is %r, which does not "
                           "name that side" % (side, role, name))

    # ANCHOR. Vertex zero must be reproducible from a stated geometric
    # rule and must actually BE the first stored vertex.
    anchor = loop.get("anchor") or {}
    if not str(anchor.get("rule", "")).strip():
        out.append("seam_loop.anchor.rule is empty: without a geometric "
                   "rule, vertex zero is wherever the iterator started "
                   "and every correspondence is rotated by a constant")
    local = loop.get("local_coordinates")
    if (isinstance(anchor.get("local"), list) and isinstance(local, list)
            and local):
        drift = _norm(_sub(anchor["local"], local[0])) * 1000.0
        if drift > 1e-3:
            out.append("seam_loop.anchor.local is %.6f mm from "
                       "local_coordinates[0]; the anchor is not vertex "
                       "zero" % drift)

    # NO DEGENERATE OR DUPLICATED SEAM VERTICES.
    tol = (connector.get("tolerances") or {}).get("position_mm")
    world = loop.get("world_coordinates")
    if isinstance(world, list) and len(world) >= 3 and isinstance(tol, (int, float)):
        shortest = min(
            _norm(_sub(world[(i + 1) % len(world)], p)) * 1000.0
            for i, p in enumerate(world))
        if shortest <= tol:
            out.append("two consecutive seam vertices are %.6f mm apart, "
                       "within the %.6f mm position tolerance: the loop "
                       "is degenerate there" % (shortest, tol))

    # THE DECLARED CIRCUMFERENCE IS THE MEASURED ONE.
    dims = connector.get("dimensions") or {}
    if isinstance(world, list) and len(world) >= 3:
        measured = polyline_length_mm(world)
        claimed = dims.get("circumference_mm")
        if isinstance(claimed, (int, float)) and abs(measured - claimed) > 0.05:
            out.append("dimensions.circumference_mm is %.4f but the stored "
                       "loop measures %.4f mm" % (claimed, measured))

    # A ZERO-DEPTH COLLAR IS A BUTT JOINT. The same refusal
    # `factory.attach.contract` makes, for the same reason: a transition
    # needs LENGTH to blend over.
    collar = connector.get("collar") or {}
    depth = collar.get("overlap_depth_mm")
    if not isinstance(depth, (int, float)) or depth <= 0.0:
        out.append("collar.overlap_depth_mm is %r: two openings meeting "
                   "edge to edge is a butt joint, not a socket"
                   % (depth,))

    mask = connector.get("transition_mask") or {}
    lo, hi = mask.get("from_station_m"), mask.get("to_station_m")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        if hi <= lo:
            out.append("transition_mask is empty or inverted "
                       "(%r -> %r)" % (lo, hi))
        elif isinstance(depth, (int, float)) and depth > 0:
            span_mm = (hi - lo) * 1000.0
            if span_mm + 1e-6 < depth:
                out.append("transition_mask spans %.3f mm but the collar "
                           "wants %.3f mm of overlap: the collar does not "
                           "fit inside the only region allowed to change"
                           % (span_mm, depth))

    # SEAM WEIGHTS, IF PRESENT, ARE COMPLETE AND NORMALISED.
    weights = loop.get("weights")
    wtol = (connector.get("tolerances") or {}).get("weight", 1e-3)
    if isinstance(weights, list):
        for i, row in enumerate(weights):
            if not isinstance(row, dict) or not row:
                out.append("seam_loop.weights[%d] is empty: an unweighted "
                           "seam vertex collapses to the origin when the "
                           "arm moves" % i)
                continue
            total = sum(float(v) for v in row.values())
            if abs(total - 1.0) > wtol:
                out.append("seam_loop.weights[%d] sums to %.6f, outside "
                           "the %.6f weight tolerance" % (i, total, wtol))

    digest = connector.get("content_digest")
    if isinstance(digest, str):
        actual = content_digest(connector)
        if digest != actual:
            out.append("content_digest is %s but the content hashes to %s"
                       % (digest[:12], actual[:12]))

    # THE TWO AUTHORITIES -- NOT WIRED IN.
    #
    # `authority_refusals` below is PROPOSED_NOT_APPROVED. Calling it
    # here made this gate demand `source_shape_authority`,
    # `receiving_geometry` and `seam_loop.supplied_by` -- three fields
    # the APPROVED schema does not define -- so the gate and the schema
    # disagreed, and the two live wrist connectors returned 5 refusals
    # where only 1 is authorised. The one that is authorised is the
    # palm-normal refusal above: the assembler hard-refuses without it
    # and the extractor refuses to write one without it, so a gate that
    # passed them was a false green. That fix stands on its own.
    #
    # The shape/receiving split may well be the right answer to the F3
    # lineage question. It is not mine to ratify.

    # STALE DIGEST, on every authority the connector names. If the file
    # is reachable and no longer hashes the same, the connector
    # describes an interface that no longer exists.
    for name in (AMBIGUOUS_BODY_FIELD,) + AUTHORITIES:
        source = connector.get(name) or {}
        if not (repo_root is not None and source.get("path")
                and source.get("sha256")):
            continue
        candidate = Path(repo_root) / source["path"]
        if candidate.is_file():
            live = sha256_file(candidate)
            if live != source["sha256"]:
                out.append("%s.sha256 is %s but %s now hashes to "
                           "%s: this connector was derived from geometry "
                           "that has since changed"
                           % (name, source["sha256"][:12], source["path"],
                              live[:12]))
    return out


# --------------------------------------------------------------------
# gate 2: the two sides actually correspond
# --------------------------------------------------------------------

def pair_refusals(body, part):
    """Every reason these two connectors may not be assembled.

    This is the puzzle rule. `body` is authoritative; `part` must be an
    exact derived copy of its seam, differing only in which side of the
    surface faces outward.
    """
    out = []
    if not isinstance(body, dict) or not isinstance(part, dict):
        return ["a connector is not an object"]

    for field, label in (("schema_version", "connector version"),
                         ("region", "region"),
                         ("side", "side")):
        if body.get(field) != part.get(field):
            out.append("%s differs: body %r against part %r"
                       % (label, body.get(field), part.get(field)))

    for field in ("id", "lineage"):
        b = (body.get("avatar") or {}).get(field)
        p = (part.get("avatar") or {}).get(field)
        if b != p:
            out.append("avatar.%s differs: body %r against part %r"
                       % (field, b, p))

    # BOTH AUTHORITIES MUST AGREE, AND SO MUST THE LEGACY FIELD WHILE
    # ANY CONNECTOR STILL CARRIES IT. Comparing only `source_body` was
    # the check that could not see a shape/receiving split at all: two
    # connectors naming the same "body" can still disagree about which
    # geometry supplied the seam.
    for name in (AMBIGUOUS_BODY_FIELD,) + AUTHORITIES:
        b_sha = (body.get(name) or {}).get("sha256")
        p_sha = (part.get(name) or {}).get("sha256")
        if b_sha is None and p_sha is None:
            continue
        if b_sha != p_sha:
            out.append("%s differs: the part names %s and the body "
                       "connector names %s. A connector from another "
                       "revision is stale, however similar its name"
                       % (name, str(p_sha)[:12], str(b_sha)[:12]))

    b_from = (body.get("seam_loop") or {}).get("supplied_by")
    p_from = (part.get("seam_loop") or {}).get("supplied_by")
    if b_from != p_from:
        out.append("the two sides disagree about which authority "
                   "supplied this interface: body %r against part %r"
                   % (b_from, p_from))

    b_id = body.get("connector_id")
    p_id = part.get("connector_id")
    if b_id != p_id:
        out.append("connector_id differs: %r against %r. Reuse requires "
                   "proven compatibility, never name similarity"
                   % (b_id, p_id))

    bl = body.get("seam_loop") or {}
    pl = part.get("seam_loop") or {}
    bn, pn = bl.get("vertex_count"), pl.get("vertex_count")
    if bn != pn:
        out.append("seam vertex counts differ: %r against %r. Vertex i "
                   "connects to vertex i; there is no pairing to make "
                   "when the counts are unequal" % (bn, pn))
        return out

    b_w = (bl.get("winding") or {}).get("outward_follows_stored_order")
    p_w = (pl.get("winding") or {}).get("outward_follows_stored_order")
    if isinstance(b_w, bool) and isinstance(p_w, bool):
        if b_w == p_w:
            out.append("winding is not complementary: both sides report "
                       "outward_follows_stored_order=%r. The arm's distal "
                       "opening and the hand's proximal opening face "
                       "opposite ways, so joining them like this turns "
                       "one of the two surfaces inside out" % b_w)
    else:
        out.append("winding.outward_follows_stored_order is missing on "
                   "one or both sides")

    tol = (body.get("tolerances") or {})
    pos_tol = float(tol.get("position_mm", 0.01))
    nrm_tol = float(tol.get("normal_deg", 5.0))
    uv_tol = tol.get("uv")
    w_tol = float(tol.get("weight", 1e-3))

    b_anchor = (bl.get("anchor") or {}).get("local")
    p_anchor = (pl.get("anchor") or {}).get("local")
    if isinstance(b_anchor, list) and isinstance(p_anchor, list):
        drift = _norm(_sub(b_anchor, p_anchor)) * 1000.0
        if drift > pos_tol:
            out.append("vertex zero is %.6f mm apart between the two "
                       "sides: a shifted anchor rotates EVERY "
                       "correspondence by a constant and still passes "
                       "the count check" % drift)

    b_pts = bl.get("local_coordinates")
    p_pts = pl.get("local_coordinates")
    if isinstance(b_pts, list) and isinstance(p_pts, list) and b_pts:
        worst = max(_norm(_sub(a, b)) * 1000.0 for a, b in zip(b_pts, p_pts))
        if worst > pos_tol:
            out.append("worst seam positional error is %.6f mm, outside "
                       "the %.6f mm tolerance: the part's loop is not an "
                       "exact copy of the canonical one"
                       % (worst, pos_tol))

        # MIRRORED HANDEDNESS. A mirrored part matches the canonical
        # loop reflected across the frame's u axis, and matches nothing
        # else. Detecting it needs the comparison made both ways: a
        # mirrored copy passes a circumference check, an area check and
        # a count check untouched.
        mirrored = max(
            _norm(_sub([-a[0], a[1], a[2]], b)) * 1000.0
            for a, b in zip(b_pts, p_pts))
        if mirrored < worst:
            out.append("the part's seam matches the canonical loop "
                       "MIRRORED (%.6f mm) better than as given (%.6f "
                       "mm): this is the other hand" % (mirrored, worst))

        # REVERSED WINDING, measured rather than trusted. If the part's
        # loop matches the canonical one read BACKWARDS better than
        # forwards, vertex i sits opposite vertex n-i and the seam is
        # twisted by half a turn.
        flipped = [p_pts[0]] + p_pts[:0:-1]
        backwards = max(_norm(_sub(a, b)) * 1000.0
                        for a, b in zip(b_pts, flipped))
        if backwards < worst:
            out.append("the part's seam matches the canonical loop in "
                       "REVERSE order (%.6f mm) better than in order "
                       "(%.6f mm): vertex i is paired with vertex n-i "
                       "and the seam is twisted half a turn"
                       % (backwards, worst))

    b_n, p_n = bl.get("normals"), pl.get("normals")
    if isinstance(b_n, list) and isinstance(p_n, list) and b_n:
        worst = max(_angle_deg(a, b) for a, b in zip(b_n, p_n))
        if worst > nrm_tol:
            out.append("worst seam normal discontinuity is %.3f deg, "
                       "outside the %.3f deg tolerance: the surfaces "
                       "meet at a visible crease" % (worst, nrm_tol))

    b_uv, p_uv = bl.get("uvs"), pl.get("uvs")
    if isinstance(uv_tol, (int, float)) and isinstance(b_uv, list) \
            and isinstance(p_uv, list) and b_uv:
        worst = max(math.hypot(a[0] - b[0], a[1] - b[1])
                    for a, b in zip(b_uv, p_uv))
        if worst > uv_tol:
            out.append("worst seam UV discontinuity is %.6f, outside the "
                       "%.6f tolerance: the texture tears at the seam"
                       % (worst, uv_tol))

    b_wt, p_wt = bl.get("weights"), pl.get("weights")
    # AN EMPTY LIST IS A LIST. Checking only `isinstance(..., list)` and
    # then zipping let a part with `weights: []` compare against nothing
    # and pass: zip stops at the shorter side, so the worst difference
    # over zero pairs is zero. A vacuous comparison is not a passed one.
    if b_wt and not p_wt:
        out.append("the part's seam carries no weights at all: the two "
                   "halves of one seam would deform apart")
    elif isinstance(b_wt, list) and isinstance(p_wt, list) and b_wt:
        worst, where = 0.0, None
        for i, (a, b) in enumerate(zip(b_wt, p_wt)):
            for bone in set(a) | set(b):
                gap = abs(float(a.get(bone, 0.0)) - float(b.get(bone, 0.0)))
                if gap > worst:
                    worst, where = gap, (i, bone)
        if worst > w_tol:
            out.append("seam weights differ by %.6f at vertex %d on %s, "
                       "outside the %.6f tolerance: the two halves of "
                       "one seam would deform apart"
                       % (worst, where[0], where[1], w_tol))

    b_depth = (body.get("collar") or {}).get("overlap_depth_mm")
    p_depth = (part.get("collar") or {}).get("overlap_depth_mm")
    if b_depth != p_depth:
        out.append("collar.overlap_depth_mm differs: %r against %r"
                   % (b_depth, p_depth))
    return out


def may_assemble(body, part, repo_root=None):
    """The single question a caller should ask before assembling."""
    return not (refusals(body, repo_root) or refusals(part, repo_root)
                or pair_refusals(body, part))


# --------------------------------------------------------------------
# gate 3: what came out is one solid
# --------------------------------------------------------------------

#: Every one of these is MEASURED on the assembled candidate. None may
#: be asserted, and a missing key refuses rather than defaulting -- a
#: proof that silently skips the check it lacks evidence for is the
#: false-green pattern this repo names explicitly.
REQUIRED_PROOF = (
    "shells",
    "boundary_edges_at_attachment",
    "true_non_manifold_edges",
    "internal_cap_faces",
    "self_intersections",
    "max_deviation_outside_mask_mm",
    "correspondence_exact",
    "seam_welded",
)


def assembly_refusals(measured, tolerance_mm=0.05,
                      max_angle_deg=15.0):
    """Every reason the assembled candidate is not one continuous body."""
    out = []
    if not isinstance(measured, dict):
        return ["the assembly report is not an object"]

    for key in REQUIRED_PROOF:
        if key not in measured:
            out.append("the assembly report has no %r: an unmeasured "
                       "proof is not a passed one" % key)

    shells = measured.get("shells")
    if isinstance(shells, int) and shells != 1:
        out.append("the candidate is %d shells, not one. Two surfaces "
                   "near each other is a DETACHED PLACEMENT, whatever "
                   "the render looks like" % shells)

    for key, label in (
            ("boundary_edges_at_attachment", "open boundary edges at the "
             "attachment"),
            ("true_non_manifold_edges", "true non-manifold edges (face "
             "multiplicity >= 3)"),
            ("internal_cap_faces", "internal cap faces left inside the "
             "join"),
            ("self_intersections", "self-intersections")):
        if key not in measured:
            continue                      # already refused as missing
        value = measured[key]
        # A COUNT THAT IS NOT A COUNT IS NOT A ZERO. `isinstance(value,
        # int) and value != 0` was the whole test, so `null`, `"n/a"`
        # and the honest string `"UNMEASURED"` all fell straight through
        # it and read as clean. A writer that says it did not measure
        # must not be treated better than one that measured a defect.
        if not _is_count(value):
            out.append("%s is %r, which is not a count: an unmeasured "
                       "proof is not a passed one" % (key, value))
        elif value != 0:
            out.append("%d %s" % (value, label))

    # AN ASSERTED ZERO IS NOT A MEASURED ZERO.
    #
    # `self_intersections` was the literal `0` in BOTH writers --
    # `factory/connector/assemble.py` and the Blender
    # `assemble_region.py` -- written beside seven counts that are
    # genuinely measured, in a report whose own contract says every
    # REQUIRED_PROOF key "is MEASURED on the assembled candidate. None
    # may be asserted." It is the same shape as the drift that read 0.0
    # against an empty comparison, and it is worse in one respect: the
    # drift at least had a probe to be empty. So the count is read only
    # when something says what it was taken over.
    if "self_intersections" in measured:
        probe = measured.get("self_intersection_probe")
        if not isinstance(probe, dict):
            out.append("self_intersections is reported with no "
                       "self_intersection_probe beside it: nothing says "
                       "whether any pair of faces was ever tested, and a "
                       "0 that was asserted is indistinguishable from a "
                       "0 that was measured")
        else:
            if not str(probe.get("method", "")).strip():
                out.append("self_intersection_probe.method is empty: a "
                           "count with no named instrument cannot be "
                           "compared against the next run's")
            faces = probe.get("faces_tested")
            if not _is_count(faces):
                out.append("self_intersection_probe.faces_tested is %r, "
                           "so the self-intersection count was taken over "
                           "an unstated number of faces" % (faces,))
            elif faces == 0:
                out.append("self_intersection_probe.faces_tested is 0: no "
                           "face was examined, so %r is the initialiser "
                           "and not a measurement"
                           % (measured.get("self_intersections"),))

    drift = measured.get("max_deviation_outside_mask_mm")
    if isinstance(drift, (int, float)) and drift > tolerance_mm:
        out.append("geometry outside the adapter mask moved %.6f mm, "
                   "past the %.6f mm tolerance: the approved hand and "
                   "the live body are frozen out there"
                   % (drift, tolerance_mm))

    # ZERO DRIFT AGAINST NOTHING IS NOT ZERO DRIFT.
    #
    # `max_deviation_outside_mask_mm` is a maximum over a comparison,
    # and a maximum over an empty comparison is whatever the writer
    # initialised it to. A run that placed the source cloud wrongly
    # reported `source_vertices: 0` beside `0.0` mm -- and 0.0 clears
    # the tolerance above more comfortably than the run that actually
    # measured 0.000103. The number was not merely unverified, it was
    # BETTER than the true one, which is the direction that gets a
    # candidate promoted.
    #
    # The probe's own vertex counts are the evidence that the number
    # means anything, so a proof that reports drift without them, or
    # with either side empty, is refused rather than read.
    probe = measured.get("preservation_probe")
    if isinstance(drift, (int, float)):
        if not isinstance(probe, dict):
            out.append("the report gives a drift of %.6f mm outside the "
                       "mask with no preservation_probe beside it: "
                       "nothing says what that maximum was taken over"
                       % drift)
        else:
            for key, side in (("distal_vertices", "the candidate"),
                              ("source_vertices", "the part as it "
                               "arrived")):
                count = probe.get(key)
                if not isinstance(count, int):
                    out.append("preservation_probe.%s is %r, so the "
                               "drift outside the mask was taken over an "
                               "unstated number of points" % (key, count))
                elif count == 0:
                    out.append("preservation_probe.%s is 0: the drift "
                               "outside the mask was measured against no "
                               "geometry on %s, and %.6f mm is the "
                               "initialiser, not a measurement"
                               % (key, side, drift))

    if measured.get("correspondence_exact") is not True:
        out.append("the assembly did not run on exact connector "
                   "correspondence")
    if measured.get("seam_welded") is not True:
        out.append("the seam was not welded: an attachment that is only "
                   "coincident is not joined")

    # THE TWIST, which no topology count can see.
    #
    # Pairing canonical vertex i with a part vertex at a different
    # angular position around the ring makes the collar wind up: pinched
    # to a point on one side, passing through itself on the other. And
    # it passes EVERY check above -- one shell, no boundary, no
    # non-manifold edge, no cap -- because a twisted tube is a perfectly
    # good tube. It was found by looking at a render, and this is the
    # instrument that means the next one does not have to be.
    twist = measured.get("seam_correspondence_max_angle_deg")
    if isinstance(twist, (int, float)) and twist > max_angle_deg:
        out.append("the seam correspondence is off by %.3f deg at its "
                   "worst, past the %.3f deg limit: the collar is "
                   "twisted, and no topology count can see that because "
                   "a twisted tube is still one manifold shell"
                   % (twist, max_angle_deg))

    concealed = measured.get("passes_with_concealment_removed")
    if concealed is False:
        out.append("the join only holds with the cuff in place. Clothing "
                   "may conceal a collar; concealment is never the "
                   "connection")
    return out


def load(path, repo_root=None):
    """Read a connector and refuse in one step."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data, refusals(data, repo_root)
