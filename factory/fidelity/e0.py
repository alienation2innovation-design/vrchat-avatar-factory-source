"""Whether a route's answer is bound to a mission, said out loud.

THE PROBLEM WITH MAKING THE BINDING MANDATORY EVERYWHERE AT ONCE. Every
route in this repository -- frontier, board, refill, lease, broker, wave,
scheduler -- currently answers without one, and 239 task manifests and
1,600-odd tests depend on that. A change that made the binding required
would turn a real improvement into a mass edit nobody can review, and the
first thing anyone would reach for is a default. A default binding is
worse than none: it is indistinguishable from a real one.

So the binding is ADDITIVE and the ABSENCE IS LABELLED. A route that was
given a mission context reports `BOUND` and carries the digest; a route
that was not reports `UNRESOLVED` and carries none. Nothing breaks, and
the difference is visible in the record rather than being something a
reader has to know.

WHAT MAKES IT MORE THAN A LABEL. `require_bound` refuses. Any caller
about to treat a route's answer as AUTHORITY -- to advance a frontier,
to admit a lane, to call something current -- asks for the digest through
it, and an unresolved answer raises instead of returning None. None is
the value every caller treats as "nothing was wrong".

This mirrors what `factory/fidelity/dagprojection.py` does one level
down: `require_authority_digest` refuses a record that offers only the
provenance hash. Leaving a field unused is never enough when the field is
sitting right there looking like an identity.

Pure: stdlib only. No `bpy`, no `jsonschema`.
"""
from __future__ import annotations

from factory.fidelity import context as _context
from factory.fidelity import e0quarantine as _quarantine
from factory.fidelity.identity import FidelityRefused

BOUND = "BOUND"
UNRESOLVED = "UNRESOLVED"

#: The key every bound route writes into its own output, so a reader
#: never has to work out which of several near-synonyms a given module
#: chose.
AUTHORITY_KEY = "authority"
DIGEST_KEY = "mission_authority_digest"

_QUARANTINE_WHY = (
    "E0 is quarantined: the current-context resolver has no durable "
    "approval, so no answer in this repository is bound to a mission. "
    "This is a report and not authority -- nothing may be advanced, "
    "admitted, adopted or called current on the strength of it."
)

_UNRESOLVED_WHY = (
    "no mission authority context was resolved for this call, so this "
    "answer describes the repository and not a mission. It is a report, "
    "not authority: nothing may be advanced, admitted, adopted or called "
    "current on the strength of it."
)


def binding(mission=None) -> dict:
    """UNRESOLVED, always, while E0 is quarantined.

    The mission argument is ACCEPTED AND IGNORED rather than refused, on
    purpose: every existing caller keeps working, and every one of them
    now gets the honest answer instead of a binding nobody approved.
    Refusing here would turn a quarantine into an outage, and an outage
    is what gets a guard removed.
    """
    return {AUTHORITY_KEY: UNRESOLVED, DIGEST_KEY: None,
            "authority_why": _QUARANTINE_WHY}


def is_bound(record) -> bool:
    """False, unconditionally.

    THIS WAS THE SECOND DOOR, and closing construction alone left it
    open. It used to answer by reading the record's own `authority`
    field -- but that field is a CLAIM, so any frozen, forged or stale
    record carrying {"authority": "BOUND"} walked straight back in. A
    claim that is believed is an authority path.
    """
    return False


def require_bound(record, what="act on this") -> str:
    """A refusal. NEVER a digest, and never None, while E0 is quarantined.

    None is the value every caller treats as "nothing was wrong", which
    is exactly how an unbound answer becomes an authoritative one three
    calls later. The refusal names the act so the caller's message says
    what was actually being attempted.
    """
    _quarantine.refuse_e0("SPAWN", "requested: %s" % what)


def same_mission(left, right, what="compare these") -> str:
    """Both bound, and bound to the SAME mission. Refuses otherwise."""
    a = require_bound(left, what)
    b = require_bound(right, what)
    if a != b:
        raise FidelityRefused(
            "cannot %s: they are bound to different missions (%s vs %s)"
            % (what, a[:12], b[:12]))
    return a
