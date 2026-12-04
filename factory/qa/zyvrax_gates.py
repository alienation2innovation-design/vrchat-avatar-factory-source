"""MOVED. The gates now live in `factory.motion.gates`.

WHY THE MOVE. These rules were never really about one avatar. Every
one of them came from a defect somebody wore, and every one of them
applies to the next avatar that makes the same mistake. What WAS
Zyvrax-specific was the shape of the module: a flat `GATES` list that
ran against everything, with anatomy baked into the thresholds. That
list is now a LIBRARY, and a motion contract chooses from it.

WHY THIS FILE STILL EXISTS. `blender_scripts/authoring/lb_correct/
c9_verify.py` imports it, `factory.qa` re-exports it, and the promoted
master's own record at `builds/_work/lord-beeruz/CURRENT-PC-MASTER
.json` names it in prose as the module whose gates the superseded
builds have to keep failing. Breaking that import to make a rename
tidy would be trading a working provenance chain for a cosmetic one.

`GATES` here is the ORIGINAL 23 gates in their ORIGINAL order, and
`evaluate` runs exactly those, so this module's verdicts are unchanged
by the move. New work should import `factory.motion` and select its
gates through a motion contract; nothing new should add a gate here.
"""
from __future__ import annotations

from factory.motion.gates import (  # noqa: F401
    FAIL,
    GATE_LIBRARY,
    NOT_APPLICABLE,
    PASS,
    UNMEASURED,
    ZYVRAX_GATE_ORDER,
    Gate,
    summarise,
)

#: The original list, in the original order, resolved out of the
#: library rather than duplicated -- so there is exactly one definition
#: of each rule and the two modules cannot drift apart.
GATES = [GATE_LIBRARY[name] for name in ZYVRAX_GATE_ORDER]


def evaluate(facts: dict) -> dict:
    """Every ORIGINAL gate, against one build's measured facts.

    Deliberately NOT the whole library: a caller that has been reading
    this function since the Zyvrax wave must keep getting the same
    gates, or a new gate added for some other archetype would appear
    in its results as an UNMEASURED row it never asked for.
    """
    return {gate.name: gate.evaluate(facts) for gate in GATES}
