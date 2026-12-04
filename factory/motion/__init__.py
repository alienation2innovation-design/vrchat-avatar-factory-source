"""Motion certification.

This package is the generalisation of the Zyvrax forensic wave. Every
rule in it started as a defect somebody wore, and the numbers the
failing builds measured are kept beside the rules so that "this gate
works" stays checkable rather than asserted.

THREE RULES ABOUT THE RULES, inherited from `factory.qa.zyvrax_gates`
and now enforced by the contracts rather than by a module-level list.

  * EVERY THRESHOLD IS A RATIO OF THE AVATAR'S OWN MEASUREMENTS where
    a ratio is meaningful. The exceptions are genuinely absolute -- a
    spike is a spike in millimetres, a count of zero is zero -- and a
    motion contract that overrides one must say `absolute: true` and
    say why.

  * A GATE THAT HAS NEVER FAILED HAS NEVER BEEN TESTED. Each gate
    names, in `fails_on`, a build it is known to fail and the value it
    measured there.

  * ANATOMY COMES FROM THE CONTRACT, NEVER FROM A CONSTANT. A
    five-finger threshold may not fire on a four-digit paw, and
    "differs from a human hand" is not a defect.

PURE PYTHON ON PURPOSE. Everything here takes dicts of measured facts,
not Blender objects, so the unit suite exercises every branch without
launching anything.
"""
from factory.motion.gates import (  # noqa: F401
    GATE_LIBRARY,
    Gate,
    GateSet,
    NOT_APPLICABLE,
    PASS,
    FAIL,
    UNMEASURED,
    evaluate,
    summarise,
)
