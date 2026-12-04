# -*- coding: utf-8 -*-
"""The Lord Z forearm connector: `af-lord-z-forearm-connector/1`.

`blender_scripts/authoring/lord_z/hands_digits.py:90 require_connectors` has
demanded this schema since the hand component was written, and NOTHING in the
repository produced it -- the only instances were test fixtures, so the hand
component could never run. This is the producer's contract half: it builds the
record and it refuses one, and it does both without Blender so the rules can be
tested before any writer touches a candidate.

THE BODY DEFINES THE SEAM AND THE REPLACEMENT COPIES IT. The ring here is the
measured wrist interface's own ordered points, carried verbatim, not a curve
re-cut from the candidate. `docs/r14/CANONICAL-REGION-CONNECTORS.md` records
what the other way cost: a body opening of 61 vertices bridged to a hand
opening of 1,533 produced 1,081 true non-manifold edges, and decimating the
hand until the counts were within 5x moved the approved surface 5.392 mm.

    "A seam produced by sampling two surfaces separately is a coincidence that
     has to be repaired. A seam produced by copying one authoritative loop onto
     the other side is an identity that needs no repair at all."

AND THE TWO SIDES ARE NOT MIRRORS. Measured on the bound record, wrist-left
winds CCW about its own normal and wrist-right winds CW, and the best X-mirror
match over all 24 shifts and both directions still leaves 9.62 mm of residual.
A record that claims to be the other side reflected is refused, because
`contracts/connectors/registry.json` already says it: "the right ring is NOT
the left ring reflected".
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from factory.components.interfacecontract import loop_digest

SCHEMA = "af-lord-z-forearm-connector/1"
LINEAGE_ID = "lord-z-full-rebuild-v1"
SOURCE_COMPONENT = "forearms-wrists"
SIDES = ("Left", "Right")
INTERFACE_RECORD = "contracts/components/lord-z/pre-authoring-geometry.json"
INTERFACE_KEY = {"Left": "wrist-left", "Right": "wrist-right"}

#: A ring point further than this from the candidate surface is not ON the
#: forearm, and a seam welded to it would open a ledge.
MAX_FIT_MM = 1.0
#: The stored perimeter must agree with the ring it claims to describe.
MAX_PERIMETER_DISAGREEMENT_MM = 0.001
#: A frame must be orthonormal and PROPER. A reflection here mirrors the hand,
#: which `assemble_region.py:1157` refuses for the same reason.
MAX_FRAME_ERROR = 1e-6

#: Refused by name, never by inspection of what they happen to contain.
OLD_ATTACHMENTS = ("contracts/attachment/hand4a-left.json",
                   "contracts/attachment/hand4a-right.json",
                   "contracts/attachment/hand4a")
OLD_CONNECTOR_IDS = ("lord-beeruz-wrist-left-r1", "lord-beeruz-wrist-right-r1",
                     "attachment-hand4a-collars")

REQUIRED_FIELDS = ("schema", "side", "lineage_id", "source_component",
                   "candidate_sha256", "ring_m", "ring_digest", "interface",
                   "frame", "perimeter_m", "winding", "fit_to_candidate")


class ForearmConnectorError(ValueError):
    """An input the connector producer refuses. Never caught to substitute."""


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        raise ForearmConnectorError("a zero-length direction has no unit vector")
    return v / n


def perimeter_m(ring) -> float:
    r = np.asarray(ring, dtype=np.float64)
    return float(np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1).sum())


def signed_area_about(ring, normal) -> float:
    """Twice the signed area of the closed ring projected on `normal`.

    The sign is the WINDING, and it is measured per side and never inherited:
    the two wrists genuinely wind opposite ways.
    """
    r = np.asarray(ring, dtype=np.float64)
    n = _unit(normal)
    c = r.mean(axis=0)
    total = 0.0
    for a, b in zip(r, np.roll(r, -1, axis=0)):
        total += float(np.cross(a - c, b - c) @ n)
    return total


def frame_from(origin, axis, ring):
    """A proper right-handed frame with local x along the limb axis.

    The secondary direction comes from the RING ITSELF -- its first point off
    the centroid -- so the frame is a property of the measured seam and not of
    a world axis that happens to be handy.
    """
    x = _unit(axis)
    r = np.asarray(ring, dtype=np.float64)
    ref = r[0] - r.mean(axis=0)
    ref = ref - x * float(ref @ x)
    y = _unit(ref)
    z = np.cross(x, y)
    return {"origin_m": [float(v) for v in np.asarray(origin, dtype=np.float64)],
            "x": [float(v) for v in x], "y": [float(v) for v in y],
            "z": [float(v) for v in z]}


def frame_matrix(frame):
    return np.array([frame["x"], frame["y"], frame["z"]], dtype=np.float64)


def build_record(side, ring_world, candidate_sha256, interface_block, axis_world,
                 fit_to_candidate, *, station=None):
    """The connector record for one side, or raise.

    `ring_world` is the interface's own ordered points in the candidate frame.
    `fit_to_candidate` is MEASURED by the caller against the actual candidate
    surface and is required: a connector with no fit evidence is UNMEASURED,
    and this producer will not emit one.
    """
    if side not in SIDES:
        raise ForearmConnectorError("side must be Left or Right, not %r" % (side,))
    ring = np.asarray(ring_world, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[1] != 3 or ring.shape[0] < 3:
        raise ForearmConnectorError(
            "ring_m must be a closed ring of at least 3 points in 3-D; got shape %r"
            % (tuple(ring.shape),))
    if not isinstance(fit_to_candidate, dict) or "max_mm" not in fit_to_candidate:
        raise ForearmConnectorError(
            "fit_to_candidate with a measured max_mm is required: a connector whose "
            "ring was never compared with the candidate surface is UNMEASURED, and "
            "UNMEASURED is not a pass")
    loop = interface_block["loop"]
    normal = np.asarray(loop["normal"], dtype=np.float64)
    area = signed_area_about(ring, normal)
    points = [[float(c) for c in p] for p in ring]
    doc = {
        "schema": SCHEMA,
        "side": side,
        "lineage_id": LINEAGE_ID,
        "source_component": SOURCE_COMPONENT,
        "candidate_sha256": str(candidate_sha256),
        "ring_m": points,
        "ring_digest": loop_digest(points),
        "interface": {
            "record": INTERFACE_RECORD,
            "key": INTERFACE_KEY[side],
            "loop_digest": loop["digest"],
            "reconciled_digest": (interface_block.get("reconciled_into_candidate_frame") or {}).get("digest"),
            "vertex_count": int(loop["vertex_count"]),
            "perimeter_mm": float(loop["perimeter_mm"]),
            "normal": [float(c) for c in normal],
            "station": station if station is not None else interface_block.get("station"),
            "binding": ("the ring is the interface's own ordered points carried verbatim; "
                        "the body defines the seam and the replacement copies it")},
        "frame": frame_from(ring.mean(axis=0), axis_world, ring),
        "perimeter_m": perimeter_m(ring),
        "winding": {
            "signed_area_about_normal": area,
            "sense": "CCW" if area > 0.0 else "CW",
            "measured_on_this_side": True,
            "copied_or_mirrored_from_the_other_side": False,
            "why": ("wrist-left winds CCW about its normal and wrist-right winds CW; "
                    "they are not mirrors, and the best X-mirror match over all 24 "
                    "shifts and both directions still leaves 9.62 mm")},
        "fit_to_candidate": dict(fit_to_candidate),
    }
    problems = refusals(doc, interface_block=interface_block)
    if problems:
        raise ForearmConnectorError(
            "the record this producer built does not satisfy its own contract: %s"
            % "; ".join(problems))
    return doc


def refusals(doc, interface_block=None):
    """Every reason this record may not be consumed, by name. Empty means valid."""
    out = []
    if not isinstance(doc, dict):
        return ["the connector is not a record"]

    for field in REQUIRED_FIELDS:
        if field not in doc:
            out.append("%s is missing" % field)
    if out:
        return out

    text = json.dumps(doc, default=str)
    for old in OLD_ATTACHMENTS:
        if old in text:
            out.append("the record names %s: the old hand4a part-side attachments "
                       "are not sources and are refused by name" % old)
            break
    for old in OLD_CONNECTOR_IDS:
        if old in text:
            out.append("the record names %s: the obsolete Lord Beeruz wrist connectors "
                       "and the old collars are NEGATIVE_CONTROL and may not be reused" % old)
            break
    if "collar" in doc:
        out.append("the record carries a collar: the wrist interface is the NEW forearm "
                   "connector, nothing older")

    if doc.get("schema") != SCHEMA:
        out.append("schema is %r, not %r" % (doc.get("schema"), SCHEMA))
    if doc.get("side") not in SIDES:
        out.append("side is %r" % (doc.get("side"),))
    if doc.get("lineage_id") != LINEAGE_ID:
        out.append("lineage_id is %r, not %r" % (doc.get("lineage_id"), LINEAGE_ID))
    if doc.get("source_component") != SOURCE_COMPONENT:
        out.append("source_component is %r; only a %r connector is accepted"
                   % (doc.get("source_component"), SOURCE_COMPONENT))

    sha = str(doc.get("candidate_sha256") or "")
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        out.append("candidate_sha256 is not a full lowercase sha256")

    ring = np.asarray(doc.get("ring_m") or [], dtype=np.float64)
    if ring.ndim != 2 or ring.shape[0] < 3 or ring.shape[1] != 3:
        out.append("ring_m is not a closed ring of at least 3 points in 3-D")
        return out

    points = [[float(c) for c in p] for p in ring]
    if doc.get("ring_digest") != loop_digest(points):
        out.append("ring_digest does not reproduce from ring_m: the ring was edited "
                   "after it was digested, and order is part of the seam's identity")

    stored = float(doc.get("perimeter_m") or 0.0)
    measured = perimeter_m(ring)
    if abs(stored - measured) * 1000.0 > MAX_PERIMETER_DISAGREEMENT_MM:
        out.append("perimeter_m %.9f disagrees with the ring it describes (%.9f)"
                   % (stored, measured))

    frame = doc.get("frame") or {}
    if not all(k in frame for k in ("origin_m", "x", "y", "z")):
        out.append("frame is incomplete: origin_m, x, y and z are all required")
    else:
        M = frame_matrix(frame)
        if np.abs(M @ M.T - np.eye(3)).max() > MAX_FRAME_ERROR:
            out.append("frame axes are not orthonormal")
        else:
            det = float(np.linalg.det(M))
            if abs(det - 1.0) > MAX_FRAME_ERROR:
                out.append("frame carries a reflection (det %.9f): placing a hand through "
                           "it would mirror the hand" % det)

    wind = doc.get("winding") or {}
    if "signed_area_about_normal" not in wind:
        out.append("winding is UNMEASURED: the sense must be measured on this side")
    if wind.get("copied_or_mirrored_from_the_other_side"):
        out.append("winding was copied or mirrored from the other side: the right ring is "
                   "NOT the left ring reflected, and a part welded to a mirrored copy "
                   "passes a circumference check, an area check and a count check "
                   "untouched")
    if not wind.get("measured_on_this_side"):
        out.append("winding does not claim to have been measured on this side")

    fit = doc.get("fit_to_candidate") or {}
    if "max_mm" not in fit:
        out.append("fit_to_candidate is UNMEASURED: a ring never compared with the "
                   "candidate surface is not known to lie on it")
    else:
        try:
            worst = float(fit["max_mm"])
        except (TypeError, ValueError):
            out.append("fit_to_candidate.max_mm is not a number, so it is not a measurement")
        else:
            if not math.isfinite(worst):
                out.append("fit_to_candidate.max_mm is not finite")
            elif worst > MAX_FIT_MM:
                out.append("the ring stands %.4f mm off the candidate surface, past the "
                           "%.1f mm this seam allows: welding to it opens a ledge"
                           % (worst, MAX_FIT_MM))

    if interface_block is not None:
        loop = interface_block.get("loop") or {}
        if doc.get("interface", {}).get("loop_digest") != loop.get("digest"):
            out.append("the record's interface.loop_digest does not match the bound "
                       "interface record: it describes a different seam")
        if int(doc.get("interface", {}).get("vertex_count") or 0) != int(loop.get("vertex_count") or -1):
            out.append("the record's interface.vertex_count does not match the bound "
                       "interface record")
        if ring.shape[0] != int(loop.get("vertex_count") or -1):
            out.append("ring_m carries %d points against the interface's %s: the two sides "
                       "would be stitching to different curves"
                       % (ring.shape[0], loop.get("vertex_count")))
    return out


def pair_refusals(left, right):
    """Reasons the two sides may not be used together."""
    out = []
    for side, doc in (("Left", left), ("Right", right)):
        if (doc or {}).get("side") != side:
            out.append("the %s slot holds a record for side %r" % (side, (doc or {}).get("side")))
    if out:
        return out
    if left.get("ring_digest") == right.get("ring_digest"):
        out.append("both sides carry the SAME ring digest: one side is the other's copy, "
                   "and the two wrists are measured separately and are not mirrors")
    if left.get("candidate_sha256") != right.get("candidate_sha256"):
        out.append("the two sides were extracted from different candidates")
    lw = (left.get("winding") or {}).get("sense")
    rw = (right.get("winding") or {}).get("sense")
    if lw is not None and lw == rw:
        out.append("both sides wind %s about their own normals; measured on the bound "
                   "record the wrists wind oppositely, so one sense was inherited" % lw)
    return out


def record_sha256(doc) -> str:
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
