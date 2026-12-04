"""Bilateral transfer policy: what may cross between two sides of a region.

Only two things may be reused across sides, and only under these conditions:

  shared_immutable_input   a side-independent input file, identified by sha256
                           (the Meshy source, the reviewed topology interface).
  unchanged_side_result    a cached RESULT of side X, reused on a later run for
                           side X itself, keyed by X's OWN dependency hashes
                           (`reuse_side_result`). The "opposite side" of the
                           current edit is reused as itself, never as a stand-in.

FORBIDDEN, and enforced by raising BilateralViolation: measurements, verdicts,
pivots, eye centres, source-specific anatomy, and anything mirrored, borrowed,
substituted or defaulted from the other side. A landmark that cannot be
extracted for a side must RAISE; it is never taken from the other side.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SIDES = ("left", "right")
ALLOWED = frozenset({"shared_immutable_input", "unchanged_side_result"})
FORBIDDEN = frozenset({"measurement", "verdict", "pivot", "eye_centre", "eye_center", "anatomy",
                       "landmark", "weight", "clearance", "approval"})
TAINT_KEYS = ("mirrored", "mirrored_from", "borrowed", "borrowed_from", "substituted", "fallback_from", "copied_from_side")


class BilateralViolation(Exception):
    pass


@dataclass
class Transfer:
    kind: str                       # one of ALLOWED, or a FORBIDDEN category
    from_side: str | None
    to_side: str | None
    provenance: dict = field(default_factory=dict)
    sha256: str | None = None       # content hash of the shared input
    deps: dict | None = None        # the producing side's own dependency hashes


def _taint(prov: dict) -> str | None:
    for k in TAINT_KEYS:
        if prov.get(k):
            return k
    return None


def check_transfer(t: Transfer) -> Transfer:
    """Return the transfer if policy permits it, else raise BilateralViolation."""
    kind = t.kind.lower()
    if kind in FORBIDDEN:
        raise BilateralViolation(f"{kind} may never transfer between sides ({t.from_side} -> {t.to_side})")
    if kind not in ALLOWED:
        raise BilateralViolation(f"transfer kind {t.kind!r} is not on the allowlist {sorted(ALLOWED)}")
    taint = _taint(t.provenance or {})
    if taint:
        raise BilateralViolation(f"{t.kind}: provenance carries {taint!r}; mirrored/borrowed values are rejected")
    if kind == "shared_immutable_input":
        if t.from_side is not None or t.to_side is not None:
            raise BilateralViolation("a shared input must be side-independent (from_side/to_side None), "
                                     "not taken from one side for the other")
        if not (isinstance(t.sha256, str) and len(t.sha256) == 64):
            raise BilateralViolation("a shared input must be bound by sha256")
        return t
    # unchanged_side_result: a side's own result for that same side
    if t.from_side not in SIDES or t.from_side != t.to_side:
        raise BilateralViolation(f"a cached result may only be reused for the side that produced it "
                                 f"({t.from_side} -> {t.to_side})")
    deps = t.deps or {}
    if deps.get("side") != t.from_side:
        raise BilateralViolation("the cached result's dependencies do not name its own side")
    own = [k for k, v in deps.items() if k.endswith("sha256") and isinstance(v, str) and len(v) == 64]
    if not own:
        raise BilateralViolation("the cached result carries no hash of its own side's inputs")
    return t


def reuse_side_result(cache, namespace: str, side: str, deps: dict):
    """Fetch side `side`'s own cached result; deps must name `side` and hash that side's inputs."""
    check_transfer(Transfer("unchanged_side_result", side, side, deps=deps))
    return cache.get(namespace, f"side.{side}", deps)


def store_side_result(cache, namespace: str, side: str, deps: dict, value):
    check_transfer(Transfer("unchanged_side_result", side, side, deps=deps))
    return cache.put(namespace, f"side.{side}", deps, value)


def use_on_side(value_side: str, value_provenance: dict, target_side: str, kind: str):
    """Guard for adapters: a side-specific value used on another side is refused."""
    if value_side != target_side:
        raise BilateralViolation(f"{kind}: a {value_side} value may not be used on the {target_side} side")
    taint = _taint(value_provenance or {})
    if taint:
        raise BilateralViolation(f"{kind}: provenance carries {taint!r}")
