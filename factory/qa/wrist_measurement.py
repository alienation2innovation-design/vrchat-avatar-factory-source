"""Measurement provenance for the wrist production path.

Every value a wrist gate reads carries ONE of four tags, and the tag --
not the number -- decides whether the gate may answer:

  OBSERVED    measured from the candidate's bytes in THIS run. Must name
              `source_sha256` (64 hex: the file, or a content digest of
              the in-memory mesh that was measured), `frame`, `units`
              and `instrument`. Missing any of them, it is not OBSERVED.
  INFERRED    derived from other values. Must name its `inputs`; each
              input is either a key in the same provenance map that is
              itself OBSERVED or INFERRED (resolved, never trusted), or
              an external artifact `{"path", "sha256"}`.
  DECLARED    asserted by code or config, not measured. It can FAIL a
              gate -- a writer that asserts a defect is not overruled
              into silence -- and it can NEVER make a PASS.
  UNMEASURED  nobody measured it. The value is None and the gate
              reports UNMEASURED.

An UNTAGGED value is treated as UNMEASURED. That is the whole point:
the wrist writer used to pass the literal ``0`` for connector faces it
never counted, and the gate read "zero" as "nothing wrong".

This module also holds the pure material-name policy (so the Blender
writers and the gates share one definition of "debug"), the zero-area
UV census, a radius comparison that refuses to divide unlike radii,
and the register of WITHDRAWN wrist measurements.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

OBSERVED = "OBSERVED"
INFERRED = "INFERRED"
DECLARED = "DECLARED"
UNMEASURED = "UNMEASURED"
TAGS = (OBSERVED, INFERRED, DECLARED, UNMEASURED)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

#: A material name prefix that may never exist in a candidate. Matched
#: CASE-INSENSITIVELY: `station_red_x` is the same board-prep colour as
#: `STATION_RED_X`. `AF_EXTRA_` is what shipped in 879702f1; the rest
#: are the prefixes board-prep, bake and diagnostic scaffolding in this
#: repository have used.
DEBUG_PREFIXES = ("AF_EXTRA_", "AF_DEBUG_", "AF_TMP_", "STATION_RED",
                  "AF_DIAG_")

#: The four ownership roles. Anything else -- including "unknown" -- is
#: not an owner.
OWNERSHIP_ROLES = ("body", "connector", "hand", "bracer")
UNKNOWN_ROLE = "unknown"

#: A UV face below this area samples one texel however large it is.
UV_AREA_EPS = 1e-9


class MeasurementMismatch(ValueError):
    """Two measurements that are not the same quantity were compared."""


# ---------------------------------------------------------------------
# tagging
# ---------------------------------------------------------------------

def observed(value, *, source_sha256, frame, units, instrument, **extra):
    rec = {"tag": OBSERVED, "value": value, "source_sha256": source_sha256,
           "frame": frame, "units": units, "instrument": instrument}
    rec.update(extra)
    return rec


def inferred(value, *, inputs, how, units=None, **extra):
    rec = {"tag": INFERRED, "value": value, "inputs": list(inputs),
           "how": how, "units": units}
    rec.update(extra)
    return rec


def declared(value, *, why, **extra):
    rec = {"tag": DECLARED, "value": value, "why": why}
    rec.update(extra)
    return rec


def unmeasured(why, **extra):
    rec = {"tag": UNMEASURED, "value": None, "why": why}
    rec.update(extra)
    return rec


def assemble(records: dict) -> dict:
    """A gate values document from tagged records.

    Each key gets its value (None when UNMEASURED, so the gate library
    reports it missing) and the whole record goes under `provenance`.
    """
    values = {}
    prov = {}
    for key, rec in records.items():
        tag = rec.get("tag") if isinstance(rec, dict) else None
        if tag not in TAGS:
            raise ValueError("%s: a record needs one of %s, got %r"
                             % (key, TAGS, tag))
        values[key] = None if tag == UNMEASURED else rec.get("value")
        prov[key] = {k: v for k, v in rec.items() if k != "value"}
    values["provenance"] = prov
    return values


def _external_ok(ref) -> bool:
    return (isinstance(ref, dict) and bool(ref.get("path"))
            and bool(_HEX64.match(str(ref.get("sha256") or ""))))


def tag_problem(key, provenance, _seen=None):
    """Why this key's provenance cannot support a PASS, or None.

    Returns (kind, why) where kind is one of UNTAGGED, UNMEASURED,
    MALFORMED, DECLARED.
    """
    _seen = set() if _seen is None else _seen
    if key in _seen:
        return ("MALFORMED", "%s: circular INFERRED inputs" % key)
    _seen = _seen | {key}
    rec = (provenance or {}).get(key)
    if not isinstance(rec, dict) or "tag" not in rec:
        return ("UNTAGGED", "%s carries no provenance tag" % key)
    tag = rec["tag"]
    if tag == UNMEASURED:
        return ("UNMEASURED", "%s: %s" % (key, rec.get("why") or
                                          "UNMEASURED"))
    if tag == DECLARED:
        return ("DECLARED", "%s is DECLARED, not measured: %s"
                % (key, rec.get("why")))
    if tag == OBSERVED:
        missing = [f for f in ("frame", "units", "instrument")
                   if not rec.get(f)]
        if not _HEX64.match(str(rec.get("source_sha256") or "")):
            missing.insert(0, "source_sha256")
        if missing:
            return ("MALFORMED", "%s claims OBSERVED without %s"
                    % (key, missing))
        return None
    if tag == INFERRED:
        inputs = rec.get("inputs") or []
        if not inputs:
            return ("MALFORMED", "%s claims INFERRED with no inputs" % key)
        for ref in inputs:
            if isinstance(ref, str):
                sub = tag_problem(ref, provenance, _seen)
                if sub is not None:
                    return ("MALFORMED", "%s is INFERRED from %s, which "
                            "cannot support it: %s" % (key, ref, sub[1]))
            elif not _external_ok(ref):
                return ("MALFORMED", "%s names an input that is neither a "
                        "tagged key nor a hashed artifact: %r" % (key, ref))
        return None
    return ("MALFORMED", "%s carries an unknown tag %r" % (key, tag))


def guard(check, measurement_keys, declaration_keys=()):
    """Wrap a gate check so provenance decides what its answer means.

    * a measurement key that is untagged, UNMEASURED or malformed ->
      UNMEASURED, whatever the number says;
    * a DECLARED measurement key -> the check may FAIL, never PASS;
    * a declaration key (a role map is a declaration by nature) must be
      tagged and not UNMEASURED; DECLARED and INFERRED are both fine.
    An optional reference key that is None is left to the check, which
    already reports UNMEASURED for an absent bound.
    """
    def guarded(values):
        prov = values.get("provenance")
        blocking, declared_only = [], []
        for key in measurement_keys:
            if key not in values:
                continue
            if values.get(key) is None:
                continue          # absent: the check or library decides
            problem = tag_problem(key, prov)
            if problem is None:
                continue
            (declared_only if problem[0] == DECLARED
             else blocking).append(problem[1])
        for key in declaration_keys:
            if values.get(key) is None:
                continue
            rec = (prov or {}).get(key)
            if not isinstance(rec, dict) or rec.get("tag") not in (
                    DECLARED, INFERRED, OBSERVED):
                blocking.append("%s carries no usable provenance tag" % key)
        if blocking:
            return None, {"provenance": blocking}, None
        passed, measured, limit = check(values)
        if passed is True and declared_only:
            return None, {"provenance": declared_only,
                          "would_have_read": measured}, limit
        return passed, measured, limit
    guarded.__name__ = getattr(check, "__name__", "guarded")
    guarded.__doc__ = check.__doc__
    return guarded


# ---------------------------------------------------------------------
# material-name policy
# ---------------------------------------------------------------------

def is_debug_material(name) -> bool:
    if not name:
        return False
    up = str(name).upper()
    return any(up.startswith(p) for p in DEBUG_PREFIXES)


def debug_materials(names) -> list:
    """The debug-prefixed names, in order, with empty slots skipped."""
    return [n for n in names if n and is_debug_material(n)]


def material_role(name, *, body=(), hand=(), bracer=(), connector=()):
    """One material's ownership role, or "unknown" -- NEVER a fallback.

    Explicit lists win; then the two name patterns this repository uses
    for garments and structure. A material nobody declared is unknown,
    and an unknown owner fails the ownership gate.
    """
    if not name:
        return UNKNOWN_ROLE
    if is_debug_material(name):
        return UNKNOWN_ROLE
    for role, names in (("body", body), ("hand", hand),
                        ("bracer", bracer), ("connector", connector)):
        if name in set(names):
            return role
    low = str(name).lower()
    if "bracer" in low or "cuff" in low:
        return "bracer"
    if "connector" in low:
        return "connector"
    return UNKNOWN_ROLE


# ---------------------------------------------------------------------
# UV coverage
# ---------------------------------------------------------------------

def uv_polygon_area(uvs) -> float:
    a = np.asarray(uvs, dtype=np.float64)
    if a.ndim != 2 or len(a) < 3:
        return 0.0
    x, y = a[:, 0], a[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1))
                           - np.dot(y, np.roll(x, -1))))


def collapsed_uv_faces(face_uvs, eps=UV_AREA_EPS) -> list:
    """Indices of faces whose UV area is below eps -- wherever they sit.
    A face at (0, 0) and a face collapsed at (0.12, 0.09) are the same
    defect: one texel stretched over the whole face."""
    return [i for i, uvs in enumerate(face_uvs)
            if uv_polygon_area(uvs) < eps]


# ---------------------------------------------------------------------
# content digests
# ---------------------------------------------------------------------

def content_digest(arrays: dict) -> str:
    """SHA-256 over named arrays, with name, dtype and shape in the hash,
    so the same bytes under a different shape are a different mesh."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode("utf-8"))
        h.update(str(a.dtype.str).encode("ascii"))
        h.update(repr(tuple(a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------
# radii: a radius is meaningless until its centre and statistic are named
# ---------------------------------------------------------------------

RADIUS_STATISTICS = ("max_over_angles", "mean_over_angles",
                     "median_over_angles", "silhouette_half_width")


def radius(value_mm, *, statistic, centre):
    if statistic not in RADIUS_STATISTICS:
        raise MeasurementMismatch("unknown radius statistic %r" % statistic)
    if not centre:
        raise MeasurementMismatch("a radius needs its centre named")
    return {"value_mm": float(value_mm), "statistic": statistic,
            "centre": str(centre)}


def radius_ratio(numerator, denominator) -> float:
    """numerator / denominator, refused unless they are the same kind of
    radius about the same kind of centre.

    The silhouette sweep of 2026-09-24 divided a cuff maximum OVER
    ANGLES by a forearm MEAN over angles and reported flare 1.13-1.16
    for a cuff built at 0.965.
    """
    for field in ("statistic", "centre"):
        if numerator.get(field) != denominator.get(field):
            raise MeasurementMismatch(
                "cannot divide a %s radius by a %s radius (%s differs)"
                % (numerator.get(field), denominator.get(field), field))
    if not denominator["value_mm"]:
        raise MeasurementMismatch("zero denominator")
    return numerator["value_mm"] / denominator["value_mm"]


# ---------------------------------------------------------------------
# the withdrawn register
# ---------------------------------------------------------------------

#: WRIST-RECONSTRUCTION-PLAN.md section 0, plus the flare class the
#: silhouette sweep hit. None of these may reach executable code as a
#: target, a bound or a validation. `values` are the literals that did.
WITHDRAWN = (
    {"id": "self-confirming-ratio-0.9218",
     "values": (0.8665, 0.9400, 0.9218, 0.905, 0.975),
     "why": "0.8665/0.9400 = 0.9218 is algebra on its own inputs; it "
            "confirmed nothing"},
    {"id": "row-scan-wrap-0.833-0.900",
     "values": (0.833, 0.900),
     "why": "row/column scans on arms at -46.3/+45.4 deg inflate every "
            "raw length by 1/cos = 1.45, and cannot see that each arm "
            "carries two garment bands"},
    {"id": "purple-wrist-3px",
     "values": (0.08, 0.079, 0.077, 0.0782),
     "why": "the colour row clipped the hand; wrist and hand are both "
            "purple, so colour cannot separate them"},
    {"id": "ring-costs-160-triangles",
     "values": (160,),
     "why": "measured 134-194 per side; a cut triangle becomes tri+quad"},
    {"id": "flare-max-over-mean",
     "values": (),
     "why": "a max-over-angles cuff radius divided by a mean-over-angles "
            "forearm radius; reported 1.13-1.16 for a cuff built at "
            "0.965 (lord-z-wrist-sweep-20260924T223751Z)"},
)
