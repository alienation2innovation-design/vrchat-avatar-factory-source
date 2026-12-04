"""Operations the Relay workflow NAMES but does not yet have, and the one place that says so (Codex review of 5b8c9d99, items 2 and 3).

A schema, a state-machine table or a record-shape validator is NOT an operation. `face_assembly.transition_allowed` says which edges exist; it records nothing. `region_acceptance_problems`
checks the shape and staleness of a record someone else wrote; it does not look up a human verdict. `baseline_construction_report` reports what a CALLER asserts; it builds no face.
Until an operation below really exists, calling its entry point raises `OperationUnavailable`, and every consumer that would need it refuses (fail closed).

Registering an operation as available is a deliberate, reviewed edit of THIS file together with the operation itself and its negative tests; no consumer reads a flag to decide that
something is safe -- a gate that depends on one of these operations must also resolve the real receipt, so flipping a flag alone opens nothing.
"""
from __future__ import annotations


class OperationUnavailable(Exception):
    """The operation does not exist yet: nothing was recorded, produced or verified."""


#: name -> (gap id in docs/afgen/shared-avatar-skills-spec.md, what is missing)
UNAVAILABLE = {
    "complete_face_producer": ("GAP-3", "no assembly stage builds a complete face (BASELINE_CONSTRUCTION has no producer)"),
    "fidelity_measurement_tool": ("GAP-5", "no registered tool measures an exact candidate against the approved source (numeric evidence, capture hashes, operation record); fidelity-record and baseline verification are therefore unavailable"),
    "mission_card_emitter": ("GAP-1", "no emitter derives an avatar-mission-card/1 from live state; the schema is validated by tests only"),
    "vrchat_runtime_audits": ("GAP-6", "no factory command audits the VRChat descriptor, visemes, eye-look, blink, FX, menu, parameters or PhysBones"),
}


def available(name: str) -> bool:
    """Always False for a listed operation. A name that is not listed is an error (a typo must not read as available)."""
    if name not in UNAVAILABLE:
        raise KeyError(f"unknown operation {name!r}; known: {sorted(UNAVAILABLE)}")
    return False


def require(name: str) -> None:
    """Raise OperationUnavailable naming the gap and what is missing."""
    gap, why = UNAVAILABLE[name] if name in UNAVAILABLE else (None, None)
    if gap is None:
        raise KeyError(f"unknown operation {name!r}; known: {sorted(UNAVAILABLE)}")
    raise OperationUnavailable(f"operation {name!r} is not implemented ({gap}): {why}. Nothing was produced, recorded or verified.")


def describe() -> list:
    return [{"operation": n, "gap": g, "missing": w} for n, (g, w) in sorted(UNAVAILABLE.items())]
